"""Five-stage drum transcription shared by the `autodrum` CLI and the local web app."""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from drumunet.config import FPS
from drumunet.infer import DrumUNetTranscriber

if TYPE_CHECKING:
    from rhythmquant.types import QuantizedBar, QuantizeResult

STAGES: tuple[str, ...] = ('AudioPrep', 'BarDecoder', 'DrumUNet', 'RhythmQuant', 'ScoreCraft')
WARMUP_STEPS: tuple[str, ...] = ('BS-RoFormer-SW', 'Beat This!', 'DrumUNet', 'Kernels')

# report(stage, state, info): state is running / done / skipped / error, info holds plain data.
Report = Callable[[str, str, dict[str, Any]], None]


def _ignore(*_args: Any) -> None:
    return None


def trim_empty_virtual_edge_bars(
    raw_bars: Sequence[dict[str, Any]],
    q_res: QuantizeResult,
    *,
    duration_seconds: float | None = None,
) -> tuple[list[dict[str, Any]], QuantizeResult]:
    """Drop empty virtual leading/trailing edge bars while keeping real pickups and intros."""
    score_bars = q_res.score_bars
    playback_bars = q_res.playback_bars
    n_bars = len(score_bars)
    if n_bars <= 1 or len(raw_bars) != n_bars or len(playback_bars) != n_bars:
        return [dict(bar) for bar in raw_bars], q_res

    lo = 0
    while lo + 1 < n_bars:
        s_sec = float(score_bars[lo].start_seconds)
        if s_sec < -1e-6 and not score_bars[lo].events and not playback_bars[lo].events:
            lo += 1
        else:
            break

    hi = n_bars
    if duration_seconds is not None:
        dur_limit = float(duration_seconds) + 0.05
        while hi - 1 > lo:
            e_sec = float(score_bars[hi - 1].end_seconds)
            if (
                e_sec > dur_limit
                and not score_bars[hi - 1].events
                and not playback_bars[hi - 1].events
            ):
                hi -= 1
            else:
                break

    if lo == 0 and hi == n_bars:
        return [dict(bar) for bar in raw_bars], q_res

    def _rebase_bars(bars: tuple[QuantizedBar, ...]) -> tuple[QuantizedBar, ...]:
        sliced = bars[lo:hi]
        tick_shift = int(sliced[0].start_tick)
        out: list[QuantizedBar] = []
        for new_idx, bar in enumerate(sliced):
            shifted_events = tuple(
                replace(ev, tick=int(ev.tick) - tick_shift) for ev in bar.events
            )
            out.append(
                replace(
                    bar,
                    bar_index=new_idx,
                    start_tick=int(bar.start_tick) - tick_shift,
                    events=shifted_events,
                )
            )
        return tuple(out)

    new_score_bars = _rebase_bars(score_bars)
    new_playback_bars = _rebase_bars(playback_bars)
    new_state_counts = dict(
        Counter(state for bar in new_score_bars for state in bar.beat_states)
    )
    new_raw_bars = [
        {**dict(bar), 'bar_index': new_idx}
        for new_idx, bar in enumerate(raw_bars[lo:hi])
    ]
    new_q_res = replace(
        q_res,
        playback_bars=new_playback_bars,
        score_bars=new_score_bars,
        diagnostics=replace(q_res.diagnostics, state_counts=new_state_counts),
    )
    return new_raw_bars, new_q_res


# Files a run can keep: musicxml, mxl, mid, json, plus MuseScore renders pdf, png (one per page),
# thumbnail (every page in one image) and mscz.
DEFAULT_FORMATS = frozenset({'musicxml', 'mid', 'json'})
MUSESCORE_FORMATS = ('mscz', 'pdf', 'png')


@dataclass(frozen=True)
class RunOptions:
    """What one run transcribes and which files it keeps."""

    kind: Literal['song', 'drums', 'mel'] = 'song'
    bars: list[dict[str, Any]] | None = None
    threshold: float | None = None
    min_gap_ms: float | None = None
    score: bool = True
    formats: frozenset[str] = DEFAULT_FORMATS
    # Score header: the title defaults to the file name; the byline is printed under it.
    title: str | None = None
    byline: str | None = None
    cache_dir: Path | None = None
    scrub_paths: bool = False
    copy_source_video: bool = False
    max_duration_seconds: float | None = None


DEFAULT_OPTIONS = RunOptions()


@dataclass(frozen=True)
class RunResult:
    """JSON payload of one run plus what a caller needs to summarise it."""

    result: dict[str, Any]
    files: list[Path]
    meter_bpm: tuple[int, int, float] | None
    warning: str | None


def _write_json(path: Path, result: dict[str, Any]) -> Path:
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return path


@contextmanager
def _stage(report: Report, name: str) -> Iterator[dict[str, Any]]:
    info: dict[str, Any] = {}
    report(name, 'running', {})
    start = time.perf_counter()
    try:
        yield info
    except Exception as exc:
        report(name, 'error', {'message': str(exc) or type(exc).__name__})
        raise
    info['seconds'] = round(time.perf_counter() - start, 3)
    report(name, 'done', info)


class Pipeline:
    """Models stay loaded between runs, so only the first song pays for loading them."""

    def __init__(
        self,
        weights: Path | str | None = None,
        *,
        device: str | None = None,
        precision: str = 'auto',
        model_cache: Path | str | None = None,
        offline: bool = False,
        separation: bool = True,
        beat_tracking: bool = True,
        separator_overlap: float | None = None,
        separator_batch_size: int | None = None,
    ) -> None:
        if separator_overlap is not None and not (0.0 <= float(separator_overlap) < 1.0):
            raise ValueError(
                f'separator_overlap must be in [0.0, 1.0), got {separator_overlap!r}'
            )
        if separator_batch_size is not None and int(separator_batch_size) < 1:
            raise ValueError(
                f'separator_batch_size must be >= 1, got {separator_batch_size!r}'
            )
        self._weights = weights
        self._device = device
        self._precision = precision
        self._model_cache = model_cache
        self._offline = offline
        self._separation = separation
        self._beat_tracking = beat_tracking
        self._separator_overlap = (
            None if separator_overlap is None else float(separator_overlap)
        )
        self._separator_batch_size = (
            None if separator_batch_size is None else int(separator_batch_size)
        )
        self._transcriber: DrumUNetTranscriber | None = None
        self._frontend: Any = None

    @property
    def transcriber(self) -> DrumUNetTranscriber:
        if self._transcriber is None:
            self._transcriber = DrumUNetTranscriber(
                self._weights,
                device=self._device,
                precision=self._precision,
                model_cache=self._model_cache,
                allow_download=not self._offline,
            )
        return self._transcriber

    @property
    def frontend(self) -> Any:
        if self._frontend is None:
            from audioprep import AudioFrontend

            self._frontend = AudioFrontend(
                device=self._device,
                precision=self._precision,
                model_cache=self._model_cache,
                separator_overlap=self._separator_overlap,
                separator_batch_size=self._separator_batch_size,
                enable_separation=self._separation,
                enable_beat_tracking=self._beat_tracking,
                allow_download=not self._offline,
            )
        return self._frontend

    def load(self) -> None:
        """Load the DrumUNet weights now, so a missing file fails before minutes of separation."""
        _ = self.transcriber

    def warmup(self, report: Callable[[str, str], None] = _ignore) -> None:
        """Load every model and compile the native kernels before the first song."""
        from bardecoder import warmup_bar_decoder
        from rhythmquant import warmup_rhythm_quantizer
        from scorecraft import warmup_scorecraft

        steps: dict[str, Callable[[], object]] = {
            'BS-RoFormer-SW': lambda: self.frontend.separator.warmup(),
            'Beat This!': lambda: self.frontend.beat_this.warmup(),
            'DrumUNet': lambda: self.transcriber.warmup(),
            'Kernels': lambda: (
                warmup_bar_decoder(),
                warmup_rhythm_quantizer(),
                warmup_scorecraft(),
            ),
        }
        for name, step in steps.items():
            report(name, 'running')
            step()
            report(name, 'done')

    def run(
        self,
        source: Path,
        out_dir: Path,
        options: RunOptions = DEFAULT_OPTIONS,
        *,
        name: str | None = None,
        report: Report = _ignore,
    ) -> RunResult:
        """Transcribe one file and write `<name>.json` plus the score files into `out_dir`."""
        name = name or source.stem
        bars = options.bars
        grid: Any = None
        grid_info: dict[str, Any] | None = None
        prepared: Any = None

        if options.kind == 'mel':
            report('AudioPrep', 'skipped', {'reason': 'mel'})
            model_mel = np.load(source)
            raw_mel = model_mel[0] if model_mel.ndim == 3 else model_mel
        else:
            with _stage(report, 'AudioPrep') as info:
                drums_only = options.kind == 'drums'
                prepare_kwargs: dict[str, Any] = {
                    'run_separation': not drums_only,
                    'run_beat_tracking': bars is None,
                }
                if options.max_duration_seconds is not None:
                    prepare_kwargs['max_duration_seconds'] = options.max_duration_seconds
                prepared = self.frontend.prepare_file(source, **prepare_kwargs)
                drums = prepared.mix_stereo if drums_only else prepared.drums_stereo
                assert drums is not None
                model_mel = self.transcriber.extract_features_from_waveform(
                    drums, int(prepared.sample_rate)
                )
                raw_mel = model_mel[0] if model_mel.ndim == 3 else model_mel
                evidence = prepared.beat_evidence
                info.update(
                    duration=round(prepared.duration_seconds, 2),
                    separation=None if drums_only else round(prepared.separation_ms / 1000.0, 2),
                    beat_tracking=(
                        None if evidence is None else round(prepared.beat_this_ms / 1000.0, 2)
                    ),
                    beats=0 if evidence is None else len(evidence.raw_beats),
                    downbeats=0 if evidence is None else len(evidence.raw_downbeats),
                )

        if bars is not None:
            report('BarDecoder', 'skipped', {'reason': 'bars'})
        else:
            with _stage(report, 'BarDecoder') as info:
                from bardecoder import decode_bar_grid

                assert prepared is not None and prepared.beat_evidence is not None
                grid, bars, grid_info = decode_bar_grid(
                    prepared.beat_evidence,
                    prepared.duration_seconds,
                    drum_logmel=raw_mel,
                    align_flux=True,
                )
                info.update(
                    bpm=round(float(grid.bpm), 1),
                    meter=[int(grid.numerator), int(grid.denominator)],
                    bars=len(bars),
                )

        with _stage(report, 'DrumUNet') as info:
            min_dist = (
                None if options.min_gap_ms is None
                else max(1, round(options.min_gap_ms * FPS / 1000.0))
            )
            result = self.transcriber.transcribe_mel(
                model_mel,
                bars=bars,
                threshold=options.threshold,
                min_dist_frames=min_dist,
            )
            counts = Counter(label for ev in result['events'] for label in ev['labels'])
            info.update(
                hits=len(result['events']),
                instruments={k: counts[k] for k in result['label_vocabulary'] if counts[k]},
            )
        if grid is not None and options.bars is None:
            from bardecoder import refine_meter_from_events

            refined_bars, refined_grid, mr_meta = refine_meter_from_events(
                result['bars'], result['events'], grid=grid
            )
            result['bars'] = refined_bars
            grid = refined_grid
            if grid_info is not None:
                grid_info['meter'] = f'{grid.numerator}/{grid.denominator}'
                grid_info['bpm'] = round(grid.bpm, 2)
                grid_info['meter_refined'] = bool(mr_meta['changed'])
                if mr_meta['changed']:
                    grid_info['meter_before'] = mr_meta['meter_before']
        if grid_info is not None:
            result['grid_resolution'] = grid_info

        out_dir.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        warning: str | None = None
        meter_bpm = (
            None if grid is None else (int(grid.numerator), int(grid.denominator), float(grid.bpm))
        )
        cached_score_bars: Any = None
        cached_meta: Any = None
        if not options.score:
            report('RhythmQuant', 'skipped', {'reason': 'no-score'})
            report('ScoreCraft', 'skipped', {'reason': 'no-score'})
        else:
            from rhythmquant import (
                QuantizeConfig,
                bars_from_bar_grid,
                bars_from_dicts,
                events_from_transcription,
                quantize_song,
            )
            from scorecraft import (
                STANDARD_PERCUSSION_KIT,
                MuseScoreInstallError,
                ScoreMetadata,
                bars_from_quantized_bars,
                engrave_quantize_result,
                ensure_musescore,
                find_musescore,
                infer_score_metadata,
            )

            with _stage(report, 'RhythmQuant') as info:
                spans = (
                    bars_from_dicts(result['bars']) if grid is None else bars_from_bar_grid(grid)
                )
                q_res = quantize_song(
                    events_from_transcription(result['events']),
                    spans,
                    config=QuantizeConfig(
                        flam_eligible_labels=STANDARD_PERCUSSION_KIT.flam_eligible_labels,
                        flam_exclusive_labels=STANDARD_PERCUSSION_KIT.hand_labels,
                    ),
                )
                duration_seconds = (
                    float(prepared.duration_seconds)
                    if prepared is not None
                    else float(raw_mel.shape[-1]) / float(FPS)
                )
                trimmed_bars, q_res = trim_empty_virtual_edge_bars(
                    result['bars'],
                    q_res,
                    duration_seconds=duration_seconds,
                )
                result['bars'] = trimmed_bars
                result['quantized'] = q_res.to_dict()
                if grid_info is not None:
                    grid_info['bar_count'] = len(trimmed_bars)
                swing = q_res.diagnostics.swing
                info.update(
                    notes=sum(len(b.events) for b in q_res.score_bars),
                    swing=swing.mode,
                    swing8=swing.swing8_feel_ratio,
                    flams=q_res.diagnostics.flam_count,
                )

            with _stage(report, 'ScoreCraft') as info:
                from .web.revise import (
                    finalize_score_artifacts,
                    redact_local_paths,
                    scrub_score_doc_paths,
                )

                title = options.title or name
                score_bars = bars_from_quantized_bars(q_res.score_bars)
                if grid is None:
                    meta = infer_score_metadata(score_bars, title=title, artist=options.byline)
                else:
                    meta = ScoreMetadata(
                        title=title,
                        artist=options.byline,
                        bpm=float(grid.bpm),
                        numerator=int(grid.numerator),
                        denominator=int(grid.denominator),
                    )
                cached_score_bars = score_bars
                cached_meta = meta
                meter_bpm = (int(meta.numerator), int(meta.denominator), float(meta.bpm))
                wanted = options.formats
                renders = tuple(fmt for fmt in MUSESCORE_FORMATS if fmt in wanted)
                ms_download_error: str | None = None
                if renders and not self._offline and find_musescore() is None:
                    report('ScoreCraft', 'running', {'substep': 'downloading_musescore'})
                    try:
                        ensure_musescore(allow_download=True)
                    except MuseScoreInstallError as exc:
                        ms_download_error = f'MuseScore not installed (auto-install failed: {exc})'
                    finally:
                        report('ScoreCraft', 'running', {})
                artifacts = engrave_quantize_result(
                    out_dir,
                    q_res,
                    metadata=meta,
                    basename=name,
                    export_mxl='mxl' in wanted,
                    export_musescore=bool(renders),
                    musescore_formats=renders or ('pdf',),
                    export_thumbnail='thumbnail' in wanted,
                    allow_download=not self._offline and ms_download_error is None,
                )
                files, warning, score_doc = finalize_score_artifacts(
                    artifacts, wanted, renders
                )
                if ms_download_error is not None and (
                    warning is None or 'MuseScore not installed' in warning
                ):
                    warning = ms_download_error
                if options.scrub_paths:
                    score_doc = scrub_score_doc_paths(score_doc)
                    if warning is not None:
                        warning = redact_local_paths(warning)
                result['score'] = score_doc
                if 'json' in wanted:
                    files.insert(0, _write_json(out_dir / f'{name}.json', result))
                info.update(
                    files=[p.name for p in files],
                    valid=bool(artifacts.validation.valid),
                    warning=warning,
                )

        if not options.score and 'json' in options.formats:
            files.insert(0, _write_json(out_dir / f'{name}.json', result))
        if options.cache_dir is not None:
            from .web.revise import capture_revision_assets

            capture_revision_assets(
                options.cache_dir,
                source=source,
                kind=options.kind,
                raw_mel=raw_mel,
                prepared=prepared,
                result=result,
                score_bars=cached_score_bars,
                meta=cached_meta,
                title=options.title or name,
                byline=options.byline,
                copy_source_video=options.copy_source_video,
                scrub_paths=options.scrub_paths,
            )
        return RunResult(result=result, files=files, meter_bpm=meter_bpm, warning=warning)
