"""Persistent anonymous feedback store and author reply CLI for hosted AutoDrum web."""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

FEEDBACK_FILENAME = 'feedback.json'
FEEDBACK_COOKIE = 'autodrum_fb'
FEEDBACK_COOKIE_MAX_AGE = 365 * 24 * 3600  # 31536000s (sliding 1-year renewal)
FEEDBACK_MAX_CHARS = 1000
FEEDBACK_REPLY_MAX_CHARS = 2000
FEEDBACK_MAX_ITEMS = 5000
_SCHEMA_VERSION = 1

_CLIENT_ID_RE = re.compile(r'^[A-Za-z0-9_-]{16,64}$')


def is_valid_feedback_client_id(value: str | None) -> bool:
    return isinstance(value, str) and _CLIENT_ID_RE.match(value) is not None


def generate_feedback_client_id() -> str:
    return secrets.token_urlsafe(24)


def normalize_feedback_text(text: str) -> str:
    return text.replace('\r\n', '\n').replace('\r', '\n').strip()


@contextmanager
def _file_lock(lock_path: Path, *, timeout: float = 5.0) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+b') as fp:
        if os.name == 'nt':
            import msvcrt

            fp.seek(0, os.SEEK_END)
            if fp.tell() == 0:
                fp.write(b'\0')
                fp.flush()
            deadline = time.monotonic() + timeout
            while True:
                fp.seek(0)
                try:
                    msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f'could not acquire lock: {lock_path}') from exc
                    time.sleep(0.025)
            try:
                yield
            finally:
                fp.seek(0)
                try:
                    msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}-', dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as fp:
            fp.write(raw)
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.03 * (attempt + 1))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _format_local_iso(ts: float) -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts))


class FeedbackStore:
    """Thread-safe, cross-process-locked JSON store with mtime-keyed hot reload."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_name(self.path.name + '.lock')
        self._thread_lock = threading.Lock()
        self._cache_stat: tuple[int, int] | None = None
        self._cache_items: list[dict[str, Any]] = []

    def _read_disk_unlocked(self) -> tuple[list[dict[str, Any]], tuple[int, int] | None]:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return [], None
        stat_key = (st.st_mtime_ns, st.st_size)
        try:
            raw = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            return [], stat_key
        items = raw.get('items') if isinstance(raw, dict) else None
        if not isinstance(items, list):
            return [], stat_key
        return [item for item in items if isinstance(item, dict)], stat_key

    def _load_cached(self) -> list[dict[str, Any]]:
        try:
            st = self.path.stat()
            stat_key: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            with self._thread_lock:
                self._cache_stat = None
                self._cache_items = []
            return []
        with self._thread_lock:
            if self._cache_stat == stat_key:
                return list(self._cache_items)
            items, loaded_key = self._read_disk_unlocked()
            self._cache_stat = loaded_key
            self._cache_items = items
            return list(items)

    def _save_unlocked(self, items: list[dict[str, Any]]) -> None:
        _atomic_write_json(self.path, {'version': _SCHEMA_VERSION, 'items': items})
        try:
            st = self.path.stat()
            self._cache_stat = (st.st_mtime_ns, st.st_size)
        except OSError:
            self._cache_stat = None
        self._cache_items = [dict(item) for item in items]

    def _make_id(self, now: float, existing_ids: set[str]) -> str:
        day = time.strftime('%Y%m%d', time.localtime(now))
        for _ in range(16):
            cand = f'fb_{day}_{secrets.token_hex(4)}'
            if cand not in existing_ids:
                return cand
        return f'fb_{day}_{secrets.token_hex(8)}'

    def _match_item_index(self, items: list[dict[str, Any]], id_or_prefix: str) -> int:
        query = id_or_prefix.strip()
        if not query:
            raise KeyError('empty feedback id')
        exact = [idx for idx, item in enumerate(items) if str(item.get('id') or '') == query]
        if len(exact) == 1:
            return exact[0]
        matches = [
            idx
            for idx, item in enumerate(items)
            if str(item.get('id') or '').startswith(query)
        ]
        if not matches:
            raise KeyError(f'feedback not found: {query}')
        if len(matches) > 1:
            found = ', '.join(str(items[idx].get('id') or '') for idx in matches[:5])
            raise ValueError(f'ambiguous feedback id prefix {query!r}: {found}')
        return matches[0]

    def submit(
        self,
        *,
        client_id: str,
        text: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not is_valid_feedback_client_id(client_id):
            raise ValueError('invalid feedback client id')
        cleaned = normalize_feedback_text(text)
        if not cleaned:
            raise ValueError('feedback text is empty')
        if len(cleaned) > FEEDBACK_MAX_CHARS:
            raise ValueError('feedback text is too long')
        now = time.time()
        with self._thread_lock, _file_lock(self._lock_path):
            items, _ = self._read_disk_unlocked()
            if len(items) >= FEEDBACK_MAX_ITEMS:
                pruned = False
                for idx, existing in enumerate(items):
                    if existing.get('reply_ack_at') is not None:
                        del items[idx]
                        pruned = True
                        break
                if not pruned:
                    raise RuntimeError('feedback store full')
            existing_ids = {str(it.get('id') or '') for it in items}
            item: dict[str, Any] = {
                'id': self._make_id(now, existing_ids),
                'client_id': client_id,
                'created_at': now,
                'created_iso': _format_local_iso(now),
                'text': cleaned,
                'meta': dict(meta) if isinstance(meta, dict) else {},
                'reply': None,
                'replied_at': None,
                'replied_iso': None,
                'reply_ack_at': None,
            }
            items.append(item)
            self._save_unlocked(items)
            return dict(item)

    def has_client(self, client_id: str | None) -> bool:
        if not is_valid_feedback_client_id(client_id):
            return False
        assert client_id is not None
        for item in self._load_cached():
            stored = item.get('client_id')
            if isinstance(stored, str) and secrets.compare_digest(stored, client_id):
                return True
        return False

    def unread_replies(self, client_id: str | None) -> list[dict[str, Any]]:
        if not is_valid_feedback_client_id(client_id):
            return []
        assert client_id is not None
        out: list[dict[str, Any]] = []
        for item in self._load_cached():
            stored = item.get('client_id')
            if not isinstance(stored, str) or not secrets.compare_digest(stored, client_id):
                continue
            reply = item.get('reply')
            if not isinstance(reply, str) or not reply.strip():
                continue
            if item.get('reply_ack_at') is not None:
                continue
            out.append(
                {
                    'id': str(item.get('id') or ''),
                    'text': str(item.get('text') or ''),
                    'reply': reply,
                    'created_at': item.get('created_at'),
                    'replied_at': item.get('replied_at'),
                }
            )
        out.sort(key=lambda entry: float(entry.get('replied_at') or 0.0))
        return out

    def ack_reply(self, *, feedback_id: str, client_id: str | None) -> bool:
        fid = feedback_id.strip()
        if not fid or not is_valid_feedback_client_id(client_id):
            return False
        assert client_id is not None
        with self._thread_lock, _file_lock(self._lock_path):
            items, _ = self._read_disk_unlocked()
            for item in items:
                if str(item.get('id') or '') != fid:
                    continue
                stored = item.get('client_id')
                if not isinstance(stored, str) or not secrets.compare_digest(stored, client_id):
                    return False
                reply = item.get('reply')
                if not isinstance(reply, str) or not reply.strip():
                    return False
                if item.get('reply_ack_at') is None:
                    item['reply_ack_at'] = time.time()
                    self._save_unlocked(items)
                return True
        return False

    def list_items(self, *, pending_only: bool = False) -> list[dict[str, Any]]:
        items = self._load_cached()
        if pending_only:
            items = [
                item
                for item in items
                if not (isinstance(item.get('reply'), str) and item['reply'].strip())
            ]
        return items

    def get_item(self, id_or_prefix: str) -> dict[str, Any]:
        items = self._load_cached()
        idx = self._match_item_index(items, id_or_prefix)
        return dict(items[idx])

    def reply(
        self,
        id_or_prefix: str,
        reply_text: str,
        *,
        keep_ack: bool = False,
    ) -> dict[str, Any]:
        cleaned = normalize_feedback_text(reply_text)
        if not cleaned:
            raise ValueError('reply text is empty')
        if len(cleaned) > FEEDBACK_REPLY_MAX_CHARS:
            raise ValueError(
                f'reply text exceeds {FEEDBACK_REPLY_MAX_CHARS} characters'
            )
        now = time.time()
        with self._thread_lock, _file_lock(self._lock_path):
            items, _ = self._read_disk_unlocked()
            idx = self._match_item_index(items, id_or_prefix)
            item = items[idx]
            item['reply'] = cleaned
            item['replied_at'] = now
            item['replied_iso'] = _format_local_iso(now)
            if not keep_ack:
                item['reply_ack_at'] = None
            self._save_unlocked(items)
            return dict(item)


def _item_status_tag(item: dict[str, Any]) -> str:
    reply = item.get('reply')
    if not (isinstance(reply, str) and reply.strip()):
        return '[NEW]'
    if item.get('reply_ack_at') is not None:
        return '[READ]'
    return '[UNREAD]'


def _format_item_summary(item: dict[str, Any]) -> str:
    meta = item.get('meta') if isinstance(item.get('meta'), dict) else {}
    lang = str(meta.get('lang') or 'zh')
    ts = str(item.get('created_iso') or '')
    fid = str(item.get('id') or '')
    text = str(item.get('text') or '')
    lines = [f'{_item_status_tag(item)} {fid}  {ts}  lang={lang}', f'  {text}']
    reply = item.get('reply')
    if isinstance(reply, str) and reply.strip():
        rts = str(item.get('replied_iso') or '')
        lines.append(f'  -> Reply ({rts}): {reply}')
    return '\n'.join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m autodrum.web.feedback',
        description='Inspect and reply to hosted AutoDrum user feedback.',
    )
    parser.add_argument(
        '--file',
        type=Path,
        default=Path('hosted_state') / FEEDBACK_FILENAME,
        help='Path to feedback.json (default: hosted_state/feedback.json)',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p_list = sub.add_parser('list', help='List feedback entries.')
    grp = p_list.add_mutually_exclusive_group()
    grp.add_argument('--pending', action='store_true', help='Show unreplied entries (default).')
    grp.add_argument('--all', action='store_true', help='Show all entries.')
    p_list.add_argument('--json', action='store_true', help='Print raw JSON array.')

    p_show = sub.add_parser('show', help='Show full details for one feedback entry.')
    p_show.add_argument('id', help='Feedback id or unique prefix.')
    p_show.add_argument('--json', action='store_true', help='Print raw JSON object.')

    p_reply = sub.add_parser('reply', help='Write or update a reply to a feedback entry.')
    p_reply.add_argument('id', help='Feedback id or unique prefix.')
    p_reply.add_argument('message', nargs='?', help='Reply text (omit when using --stdin).')
    p_reply.add_argument('--stdin', action='store_true', help='Read reply text from stdin (UTF-8).')
    p_reply.add_argument(
        '--keep-ack',
        action='store_true',
        help='Keep existing reply_ack_at instead of re-notifying the user.',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    store = FeedbackStore(args.file)
    if args.command == 'list':
        pending_only = not args.all
        items = store.list_items(pending_only=pending_only)
        if args.json:
            print(json.dumps(items, indent=2, ensure_ascii=False))
        elif not items:
            print('No pending feedback.' if pending_only else 'No feedback recorded.')
        else:
            print('\n\n'.join(_format_item_summary(item) for item in items))
        return 0
    if args.command == 'show':
        try:
            item = store.get_item(args.id)
        except (KeyError, ValueError) as exc:
            print(f'Error: {exc}', file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(item, indent=2, ensure_ascii=False))
        else:
            print(_format_item_summary(item))
            print(f'  meta: {json.dumps(item.get("meta") or {}, ensure_ascii=False)}')
        return 0
    if args.command == 'reply':
        if args.stdin:
            message = sys.stdin.read()
        elif args.message is not None:
            message = args.message
        else:
            print('Error: provide a reply message or --stdin', file=sys.stderr)
            return 1
        try:
            updated = store.reply(args.id, message, keep_ack=bool(args.keep_ack))
        except (KeyError, ValueError) as exc:
            print(f'Error: {exc}', file=sys.stderr)
            return 1
        print(f'Replied to {updated["id"]} ({updated["replied_iso"]}): {updated["reply"]}')
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
