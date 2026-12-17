"""`autodrum` command: transcribe the drums of a song into a drum score."""
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from drumunet.features import load_bar_boundaries
from drumunet.infer import VALID_PRECISIONS

from .pipeline import DEFAULT_FORMATS, Pipeline, RunOptions, RunResult

DEFAULT_OUTPUT_DIR = Path('autodrum_output')

# Flags of the earlier CLI. They are rejected with a pointer to their replacement instead of
# being silently reinterpreted (e.g. `--out` must never turn into `--output-dir`).
REMOVED_FLAGS: dict[str, str] = {
    '--mix': 'pass the song as the first argument, e.g. `autodrum song.mp3`',
    '--audio': 'pass the drum track as the first argument and add --drums-only',
    '--mel-npy': 'use --mel together with --bars',
    '--bars-json': 'use --bars',
    '--bar-seconds': 'bars are detected automatically; pass --bars to set them yourself',
    '--ckpt': 'use --weights',
    '--score-dir': 'use -o/--output-dir',
    '--out': 'the JSON result is written to <output-dir>/<name>.json',
    '--quantize': 'the score is produced by default (use --no-score to skip it)',
    '--musescore': 'use --pdf',
    '--min-dist-frames': 'use --min-gap-ms',
}


def build_parser() -> argparse.ArgumentParser:
    """Create the `autodrum` argument parser."""
    parser = argparse.ArgumentParser(
        prog='autodrum',
        description=(
            'Transcribe the drums of a song into a drum score: MusicXML and MIDI, plus a JSON '
            'file listing every detected hit.'
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        'input',
        nargs='?',
        type=Path,
        help=(
            'Song to transcribe (mp3, wav, flac, m4a, ...). Add --drums-only if it is already '
            'an isolated drum track.'
        ),
    )
    parser.add_argument(
        '-o',
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help='Folder for all results, each named after the input file (default: autodrum_output).',
    )
    parser.add_argument(
        '--drums-only',
        action='store_true',
        help='The input is already an isolated drum track: skip drum separation.',
    )
    parser.add_argument(
        '--bars',
        type=Path,
        default=None,
        help=(
            'JSON list of bars [{"start_seconds": ..., "end_seconds": ...}, ...] (optional '
            'per-bar "numerator"/"denominator", default 4/4) to use instead of detecting them.'
        ),
    )

    score = parser.add_argument_group('score output')
    score.add_argument(
        '--no-score',
        action='store_true',
        help='Only write the JSON result, without MusicXML or MIDI.',
    )
    score.add_argument(
        '--mxl',
        action='store_true',
        help='Also write a compressed MusicXML file (.mxl).',
    )
    score.add_argument(
        '--pdf',
        action='store_true',
        help=(
            'Also render PDF, PNG pages and a MuseScore file (.mscz) with MuseScore 4 '
            '(a portable copy is downloaded if missing, unless --offline).'
        ),
    )
    score.add_argument(
        '--no-thumbnail',
        action='store_true',
        help='With --pdf, skip the overview image that combines all pages.',
    )
    score.add_argument(
        '--save-revision',
        action='store_true',
        help=(
            'Save a persistent revision workspace (drum_logmel.npz, mix/drums MP3, '
            'raw_prediction.json) in <output-dir>/<name>.revision.'
        ),
    )
    score.add_argument(
        '--revision-dir',
        type=Path,
        default=None,
        help='Save persistent revision workspace to a custom directory (implies saving assets).',
    )

    transcription = parser.add_argument_group('transcription')
    transcription.add_argument(
        '--threshold',
        type=float,
        default=None,
        help='Hit detection threshold between 0 and 1 (default: the model setting, 0.36).',
    )
    transcription.add_argument(
        '--min-gap-ms',
        type=float,
        default=None,
        help='Shortest allowed gap between two detected hits, in ms (default: about 23 ms).',
    )

    runtime = parser.add_argument_group('model and runtime')
    runtime.add_argument(
        '--weights',
        type=Path,
        default=None,
        help=(
            'DrumUNet weights file (.pt). Default: $DRUMUNET_CHECKPOINT, else the cached or '
            'downloaded release weights.'
        ),
    )
    runtime.add_argument(
        '--model-cache',
        type=Path,
        default=None,
        help='Folder for downloaded models (DrumUNet, BS-RoFormer-SW, Beat This!).',
    )
    runtime.add_argument(
        '--offline',
        action='store_true',
        help='Never download; all models (and MuseScore for --pdf) must already be cached.',
    )
    runtime.add_argument(
        '--device',
        type=str,
        default=None,
        help='cuda, mps or cpu (default: the fastest available).',
    )
    runtime.add_argument(
        '--setup',
        action='store_true',
        help=(
            'Download and verify all 3 AI models (BS-RoFormer-SW, Beat This!, DrumUNet) and '
            'MuseScore 4 with progress, then exit.'
        ),
    )
    runtime.add_argument(
        '--separator-overlap',
        type=float,
        default=None,
        help='BS-RoFormer-SW separator chunk overlap ratio in [0, 1) (default: 0.15).',
    )
    runtime.add_argument(
        '--precision',
        choices=VALID_PRECISIONS,
        default='auto',
        help='Numeric precision (default: auto).',
    )

    advanced = parser.add_argument_group('advanced')
    advanced.add_argument(
        '--mel',
        type=Path,
        default=None,
        help=(
            'Use a precomputed [3, 128, T] stereo log-mel .npy instead of audio. Bars cannot be '
            'detected without audio, so --bars is required.'
        ),
    )
    return parser


def _validate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Path:
    if (args.input is None) == (args.mel is None):
        parser.error('give one song (or drum track) file, or --mel together with --bars')
    if args.mel is not None and args.bars is None:
        parser.error('--mel needs --bars: bars cannot be detected without audio')
    if args.mel is not None and args.drums_only:
        parser.error('--drums-only only applies to audio input')
    if args.min_gap_ms is not None and args.min_gap_ms <= 0:
        parser.error('--min-gap-ms must be positive')
    if args.separator_overlap is not None and not (0.0 <= args.separator_overlap < 1.0):
        parser.error('--separator-overlap must be in [0, 1)')
    source: Path = args.mel if args.mel is not None else args.input
    for label, path in (('input', source), ('--bars', args.bars), ('--weights', args.weights)):
        if path is not None and not path.is_file():
            parser.error(f'{label} file not found: {path}')
    return source


def _print_summary(source: Path, run: RunResult, *, revision_dir: Path | None = None) -> None:
    parts = [f"{len(run.result['bars'])} bars"]
    if run.meter_bpm is not None:
        num, den, bpm = run.meter_bpm
        parts.append(f'{num}/{den} at {bpm:.0f} BPM')
    parts.append(f"{len(run.result['events'])} drum hits")
    print(f'{source.name}: ' + ', '.join(parts))
    for path in run.files:
        print(f'  {path}')
    if revision_dir is not None:
        print(f'  revision: {revision_dir}')
    if run.warning:
        print(f'warning: {run.warning}', file=sys.stderr)


class _TerminalProgress:
    """Render clean single-line download progress to stderr without external dependencies."""

    def __init__(self, label: str) -> None:
        self.label = label
        self._start = time.monotonic()
        self._last_draw = 0.0
        self._drawn = False
        self._tty = bool(getattr(sys.stderr, 'isatty', lambda: False)())
        enc = (getattr(sys.stderr, 'encoding', None) or '').lower()
        self._fill, self._empty = ('█', '░') if 'utf' in enc else ('#', '-')

    def __call__(self, downloaded: int, total: int | None) -> None:
        now = time.monotonic()
        done = total is not None and total > 0 and downloaded >= total
        min_interval = 0.12 if self._tty else 1.0
        if downloaded > 0 and not done and (now - self._last_draw) < min_interval:
            return
        self._last_draw = now
        elapsed = max(now - self._start, 1e-6)
        rate_mb = downloaded / elapsed / (1024 * 1024)
        dl_mb = downloaded / (1024 * 1024)
        if total is not None and total > 0:
            frac = min(1.0, downloaded / total)
            filled = round(frac * 20)
            bar = self._fill * filled + self._empty * (20 - filled)
            tot_mb = total / (1024 * 1024)
            pct = round(frac * 100)
            text = (
                f'  {self.label}: [{bar}] '
                f'{dl_mb:5.1f} / {tot_mb:5.1f} MB ({pct:3d}%) {rate_mb:4.1f} MB/s'
            )
        else:
            text = f'  {self.label}: {dl_mb:5.1f} MB ({rate_mb:4.1f} MB/s)'
        if self._tty:
            sys.stderr.write(f'\r{text}   ')
        else:
            sys.stderr.write(f'{text}\n')
        sys.stderr.flush()
        self._drawn = True

    def finish(self) -> None:
        if self._drawn and self._tty:
            sys.stderr.write('\n')
            sys.stderr.flush()
        self._drawn = False


def _run_setup(*, model_cache: Path | None, weights: Path | None) -> int:
    from audioprep.resources import require_beat_this_checkpoint, require_bs_roformer_model
    from drumunet.resources import require_drumunet_checkpoint
    from scorecraft import ensure_musescore, find_musescore

    print('[1/4] BS-RoFormer-SW', flush=True)
    sep_bar = _TerminalProgress('BS-RoFormer-SW')
    try:
        _, sep_wt = require_bs_roformer_model(model_cache, allow_download=True, progress=sep_bar)
    finally:
        sep_bar.finish()
    print(f'  ready: {sep_wt}', flush=True)

    print('[2/4] Beat This!', flush=True)
    bt_bar = _TerminalProgress('Beat This!')
    try:
        bt_path = require_beat_this_checkpoint(model_cache, allow_download=True, progress=bt_bar)
    finally:
        bt_bar.finish()
    print(f'  ready: {bt_path}', flush=True)

    print('[3/4] DrumUNet', flush=True)
    du_bar = _TerminalProgress('DrumUNet')
    try:
        du_path = require_drumunet_checkpoint(
            weights, model_cache=model_cache, allow_download=True, progress=du_bar
        )
    finally:
        du_bar.finish()
    print(f'  ready: {du_path}', flush=True)

    print('[4/4] MuseScore 4', flush=True)
    ms_path = find_musescore()
    if ms_path is None:
        ms_bar = _TerminalProgress('MuseScore 4')

        def _on_stage(stage: str) -> None:
            if stage == 'extracting':
                ms_bar.finish()
                print('  extracting MuseScore...', flush=True)

        try:
            ms_path = ensure_musescore(allow_download=True, progress=ms_bar, on_stage=_on_stage)
        finally:
            ms_bar.finish()
    print(f'  ready: {ms_path}', flush=True)
    print("Setup complete. You can now run 'autodrum-web' or 'autodrum <song>'.", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the `autodrum` command and return its exit status."""
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    for token in raw:
        flag = token.split('=', 1)[0]
        if flag in REMOVED_FLAGS:
            parser.error(f'{flag} was removed: {REMOVED_FLAGS[flag]}')
    args = parser.parse_args(raw)
    if args.setup:
        if args.offline:
            parser.error('--setup cannot be combined with --offline')
        if args.input is not None or args.mel is not None:
            parser.error('--setup does not take an input file')
        return _run_setup(model_cache=args.model_cache, weights=args.weights)
    source = _validate(parser, args)

    formats = set(DEFAULT_FORMATS)
    if args.mxl:
        formats.add('mxl')
    if args.pdf:
        formats |= {'pdf', 'png', 'mscz'} | (set() if args.no_thumbnail else {'thumbnail'})
    cache_dir: Path | None = (
        args.revision_dir
        if args.revision_dir is not None
        else (args.output_dir / f'{source.stem}.revision' if args.save_revision else None)
    )
    options = RunOptions(
        kind='mel' if args.mel is not None else ('drums' if args.drums_only else 'song'),
        bars=load_bar_boundaries(0, args.bars) if args.bars is not None else None,
        threshold=args.threshold,
        min_gap_ms=args.min_gap_ms,
        score=not args.no_score,
        formats=frozenset(formats),
        cache_dir=cache_dir,
    )
    pipeline = Pipeline(
        args.weights,
        device=args.device,
        precision=args.precision,
        model_cache=args.model_cache,
        offline=args.offline,
        separation=not args.drums_only,
        beat_tracking=args.bars is None,
        separator_overlap=args.separator_overlap,
    )
    pipeline.load()
    _print_summary(
        source,
        pipeline.run(source, args.output_dir, options),
        revision_dir=cache_dir,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
