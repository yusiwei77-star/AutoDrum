"""`autodrum-web`: a local page that transcribes uploaded songs with the models kept loaded."""
from __future__ import annotations

import argparse
import os
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from drumunet.infer import VALID_PRECISIONS

from ..pipeline import Pipeline
from .server import App, default_revise_cache, make_server


def _default_output_dir() -> Path:
    music = Path.home() / 'Music'
    return (music if music.is_dir() else Path.home()) / 'AutoDrum'


def build_parser() -> argparse.ArgumentParser:
    """Create the `autodrum-web` argument parser."""
    parser = argparse.ArgumentParser(
        prog='autodrum-web',
        description='Open a local page for transcribing drums; models load while it starts.',
        allow_abbrev=False,
    )
    parser.add_argument(
        '--port', type=int, default=8765, help='Port (default: 8765, or the next free one).'
    )
    parser.add_argument(
        '--host',
        default=None,
        help='Address to listen on (default: 127.0.0.1, or 0.0.0.0 with --hosted).',
    )
    parser.add_argument(
        '-o',
        '--output-dir',
        type=Path,
        default=_default_output_dir(),
        help='Folder the page suggests for results (default: ~/Music/AutoDrum).',
    )
    parser.add_argument('--no-browser', action='store_true', help='Do not open a browser window.')
    parser.add_argument(
        '--hosted',
        action='store_true',
        help='Public multi-user demo mode (per-session isolation, limits, browser downloads).',
    )
    parser.add_argument(
        '--allow-url-downloads',
        action='store_true',
        help='In --hosted mode, keep Bilibili/YouTube/URL downloads enabled (off by default).',
    )
    parser.add_argument(
        '--max-upload-mb',
        type=float,
        default=30.0,
        help='Max upload size in MB under --hosted (default: 30; 0 disables).',
    )
    parser.add_argument(
        '--max-duration-seconds',
        type=float,
        default=420.0,
        help='Max audio duration in seconds under --hosted (default: 420; 0 disables).',
    )
    parser.add_argument(
        '--max-queue-jobs',
        type=int,
        default=10,
        help=(
            'Max total queued/running jobs across all sessions under --hosted '
            '(default: 10; 0 disables).'
        ),
    )
    parser.add_argument(
        '--allowed-hosts',
        help='Comma-separated Host header patterns (or AUTODRUM_ALLOWED_HOSTS env).',
    )
    parser.add_argument(
        '--log-file',
        type=Path,
        help='Optional file path to append --hosted event logs (or AUTODRUM_LOG_FILE env).',
    )
    parser.add_argument(
        '--donate-dir',
        type=Path,
        help=(
            'Optional folder with wechat/alipay QR images shown in --hosted mode '
            '(or AUTODRUM_DONATE_DIR env).'
        ),
    )
    parser.add_argument(
        '--contrib-dir',
        type=Path,
        help=(
            'Optional folder to spool --hosted contribution ZIPs locally and sync '
            'asynchronously (or AUTODRUM_CONTRIB_DIR env).'
        ),
    )
    parser.add_argument(
        '--state-dir',
        type=Path,
        help=(
            'Optional persistent directory for --hosted sessions, outputs, and '
            'revision drafts across server restarts (or AUTODRUM_STATE_DIR env).'
        ),
    )
    parser.add_argument('--weights', type=Path, help='DrumUNet weights file (.pt).')
    parser.add_argument('--model-cache', type=Path, help='Folder for downloaded models.')
    parser.add_argument('--offline', action='store_true', help='Never download anything.')
    parser.add_argument('--device', help='cuda, mps or cpu (default: the fastest available).')
    parser.add_argument(
        '--separator-overlap',
        type=float,
        default=None,
        help='BS-RoFormer-SW separator chunk overlap ratio in [0, 1) (default: 0.15).',
    )
    parser.add_argument(
        '--separator-batch-size',
        type=int,
        default=None,
        help=(
            'BS-RoFormer-SW chunk batch size '
            '(default: auto; 1 under --hosted to keep peak VRAM low).'
        ),
    )
    parser.add_argument('--precision', choices=VALID_PRECISIONS, default='auto')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Serve the page until Ctrl+C."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.separator_overlap is not None and not (0.0 <= args.separator_overlap < 1.0):
        parser.error('--separator-overlap must be in [0, 1)')
    if args.separator_batch_size is not None and args.separator_batch_size < 1:
        parser.error('--separator-batch-size must be >= 1')
    separator_batch_size = (
        args.separator_batch_size
        if args.separator_batch_size is not None
        else (1 if args.hosted else None)
    )
    host = args.host or ('0.0.0.0' if args.hosted else '127.0.0.1')
    raw_hosts = (
        args.allowed_hosts
        if args.allowed_hosts is not None
        else os.environ.get('AUTODRUM_ALLOWED_HOSTS', '')
    )
    allowed_hosts = [item.strip() for item in raw_hosts.split(',') if item.strip()]
    raw_log_file = (
        str(args.log_file)
        if args.log_file is not None
        else os.environ.get('AUTODRUM_LOG_FILE', '').strip()
    )
    log_file = Path(raw_log_file).expanduser() if raw_log_file else None
    raw_donate_dir = (
        str(args.donate_dir)
        if args.donate_dir is not None
        else os.environ.get('AUTODRUM_DONATE_DIR', '').strip()
    )
    donate_dir = Path(raw_donate_dir).expanduser() if raw_donate_dir else None
    raw_contrib_dir = (
        str(args.contrib_dir)
        if args.contrib_dir is not None
        else os.environ.get('AUTODRUM_CONTRIB_DIR', '').strip()
    )
    contrib_dir = Path(raw_contrib_dir).expanduser() if raw_contrib_dir else None
    raw_state_dir = (
        str(args.state_dir)
        if args.state_dir is not None
        else os.environ.get('AUTODRUM_STATE_DIR', '').strip()
    )
    state_dir = Path(raw_state_dir).expanduser() if raw_state_dir else None
    max_upload_bytes = (
        int(args.max_upload_mb * 1024 * 1024) if args.hosted and args.max_upload_mb > 0 else None
    )
    max_duration_seconds = (
        float(args.max_duration_seconds)
        if args.hosted and args.max_duration_seconds > 0
        else None
    )
    app = App(
        lambda: Pipeline(
            args.weights,
            device=args.device,
            precision=args.precision,
            model_cache=args.model_cache,
            offline=args.offline,
            separator_overlap=args.separator_overlap,
            separator_batch_size=separator_batch_size,
        ),
        args.output_dir.expanduser().resolve(),
        offline=args.offline,
        hosted=args.hosted,
        allow_url_downloads=True if (args.allow_url_downloads or not args.hosted) else False,
        max_upload_bytes=max_upload_bytes,
        max_duration_seconds=max_duration_seconds,
        max_queue_jobs=max(0, int(args.max_queue_jobs)),
        allowed_hosts=allowed_hosts,
        log_file=log_file,
        donate_dir=donate_dir,
        revise_dir=None if args.hosted else default_revise_cache(),
        state_dir=state_dir if args.hosted else None,
        contrib_dir=contrib_dir,
    )
    server = make_server(app, host, args.port)
    shown_host = '127.0.0.1' if host in ('0.0.0.0', '::') else host
    url = f'http://{shown_host}:{server.server_port}/'
    mode = 'hosted' if args.hosted else 'local'
    print(f'AutoDrum ({mode}): {url} (loading models, Ctrl+C to stop)', flush=True)
    if (
        args.weights is not None
        or args.separator_overlap is not None
        or separator_batch_size is not None
    ):
        ov_note = (
            f' overlap={args.separator_overlap}' if args.separator_overlap is not None else ''
        )
        bs_note = (
            f' batch={separator_batch_size}' if separator_batch_size is not None else ''
        )
        wt_note = str(args.weights) if args.weights is not None else 'default'
        print(
            f'AutoDrum ({mode}): separator=BS-RoFormer-SW{ov_note}{bs_note} weights={wt_note}',
            flush=True,
        )
    if args.hosted and log_file is not None:
        print(f'AutoDrum (hosted): logging events to {log_file}', flush=True)
    if args.hosted and contrib_dir is not None and not args.offline:
        print(f'AutoDrum (hosted): spooling contributions to {contrib_dir}', flush=True)
    if args.hosted and state_dir is not None:
        print(f'AutoDrum (hosted): persisting state in {state_dir}', flush=True)
    app.start()
    if not args.no_browser and not args.hosted:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()
    return 0
