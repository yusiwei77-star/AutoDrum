"""High-level bundling helpers exporting MusicXML, `.mxl`, MIDI, validation, and renders."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from .adapters import from_rhythmquant
from .midi import write_midi
from .musicxml import _build_musicxml_bytes_with_lock_hint, write_mxl_bytes
from .presets import STANDARD_PERCUSSION_KIT
from .render import render_with_musescore
from .types import (
    TPQ,
    EngraveConfig,
    NotationProfile,
    ScoreArtifacts,
    ScoreBar,
    ScoreMetadata,
    SwingSpec,
)
from .validate import validate_musicxml_bytes


def _infer_metadata_from_bars(
    bars: Sequence[ScoreBar], metadata: ScoreMetadata | None
) -> ScoreMetadata:
    if metadata is not None:
        return metadata
    return infer_score_metadata(bars)


def infer_score_metadata(
    bars: Sequence[ScoreBar],
    *,
    title: str = 'Untitled',
    artist: str | None = None,
) -> ScoreMetadata:
    """Infer header `bpm` (median over bars of ticks vs. seconds) and opening meter from bars."""
    num = int(bars[0].numerator) if bars else 4
    den = int(bars[0].denominator) if bars else 4
    bpm = 120.0
    durations = [
        (b.end_seconds - b.start_seconds, b.duration_ticks)
        for b in bars
        if (
            b.start_seconds is not None
            and b.end_seconds is not None
            and b.end_seconds > b.start_seconds
        )
    ]
    if durations:
        bpms = sorted(
            (ticks / float(TPQ)) * 60.0 / sec for sec, ticks in durations if sec > 1e-3
        )
        if bpms:
            bpm = max(20.0, min(400.0, float(bpms[len(bpms) // 2])))
    return ScoreMetadata(
        title=title, artist=artist, bpm=round(bpm, 3), numerator=num, denominator=den
    )


def write_score_bundle(
    output_dir: Path | str,
    score_bars: Sequence[ScoreBar],
    *,
    playback_bars: Sequence[ScoreBar] | None = None,
    metadata: ScoreMetadata | None = None,
    swing: SwingSpec | None = None,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    config: EngraveConfig | None = None,
    export_mxl: bool = False,
    export_musescore: bool = False,
    musescore_formats: Sequence[str] = ('mscz', 'pdf', 'png'),
    png_dpi: int = 150,
    export_thumbnail: bool = True,
    thumbnail_layout: Literal['grid', 'vertical'] = 'grid',
    allow_download: bool = True,
    tool_cache: Path | str | None = None,
    basename: str = 'score',
) -> ScoreArtifacts:
    """Engrave MusicXML 4.0 + dual/playback MIDI + optional `.mxl`/MuseScore + validation.

    Every file is named `<basename>.<ext>` inside `output_dir` (MuseScore pages and the
    thumbnail follow the same stem: `<basename>-1.png`, `<basename>-thumbnail.png`).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _infer_metadata_from_bars(score_bars, metadata)
    cfg = config or EngraveConfig()

    xml_bytes, lock_system_breaks = _build_musicxml_bytes_with_lock_hint(
        score_bars,
        meta,
        profile=profile,
        swing=swing,
        config=cfg,
    )
    xml_path = out_dir / f'{basename}.musicxml'
    xml_path.write_bytes(xml_bytes)
    mxl_path = write_mxl_bytes(xml_bytes, out_dir / f'{basename}.mxl') if export_mxl else None

    midi_source = playback_bars if playback_bars is not None else score_bars
    midi_path = write_midi(
        out_dir / f'{basename}.mid',
        midi_source,
        meta.bpm,
        profile=profile,
        numerator=meta.numerator,
        denominator=meta.denominator,
        tempo_map=cfg.midi_tempo_map,
    )
    validation = validate_musicxml_bytes(xml_bytes, strict_xsd=cfg.strict_xsd)
    ms_report = (
        render_with_musescore(
            xml_path,
            out_dir,
            formats=musescore_formats,
            png_dpi=png_dpi,
            export_thumbnail=export_thumbnail,
            thumbnail_layout=thumbnail_layout,
            allow_download=allow_download,
            tool_cache=tool_cache,
            lock_system_breaks=lock_system_breaks,
        )
        if export_musescore
        else None
    )
    return ScoreArtifacts(
        musicxml=xml_path,
        mxl=mxl_path,
        midi=midi_path,
        validation=validation,
        musescore=ms_report,
    )


def engrave_quantize_result(
    output_dir: Path | str,
    quantize_result: Any,
    *,
    metadata: ScoreMetadata | None = None,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    config: EngraveConfig | None = None,
    export_mxl: bool = False,
    export_musescore: bool = False,
    musescore_formats: Sequence[str] = ('mscz', 'pdf', 'png'),
    png_dpi: int = 150,
    export_thumbnail: bool = True,
    thumbnail_layout: Literal['grid', 'vertical'] = 'grid',
    allow_download: bool = True,
    tool_cache: Path | str | None = None,
    basename: str = 'score',
) -> ScoreArtifacts:
    """Engrave dual-track score/MIDI directly from a `rhythmquant.QuantizeResult`."""
    score_bars, playback_bars, swing = from_rhythmquant(quantize_result)
    return write_score_bundle(
        output_dir,
        score_bars,
        playback_bars=playback_bars,
        metadata=metadata,
        swing=swing,
        profile=profile,
        config=config,
        export_mxl=export_mxl,
        export_musescore=export_musescore,
        musescore_formats=musescore_formats,
        png_dpi=png_dpi,
        export_thumbnail=export_thumbnail,
        thumbnail_layout=thumbnail_layout,
        allow_download=allow_download,
        tool_cache=tool_cache,
        basename=basename,
    )
