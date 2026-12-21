"""Cross-platform optional MuseScore CLI discovery and score rendering."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from .musescore_install import (
    MuseScoreInstallError,
    find_cached_musescore,
    install_portable_musescore,
    resolve_tool_cache,
)
from .types import RenderReport
from .validate import validate_musicxml


def _find_system_musescore() -> str | None:
    """Locate an existing MuseScore installation on `PATH` or standard OS app directories."""
    for name in (
        'musescore4',
        'mscore4',
        'MuseScore4',
        'musescore',
        'mscore',
        'MuseScore',
        'MuseScore3',
    ):
        if executable := shutil.which(name):
            return executable
    if sys.platform == 'darwin':
        for root in (Path('/Applications'), Path.home() / 'Applications'):
            for application in sorted(root.glob('MuseScore*.app'), reverse=True):
                for binary_name in ('mscore', 'MuseScore', 'MuseScore Studio'):
                    binary = application / 'Contents' / 'MacOS' / binary_name
                    if binary.is_file():
                        return str(binary)
    elif sys.platform == 'win32':
        roots: list[Path] = []
        for env_var in ('ProgramFiles', 'ProgramFiles(x86)'):
            if raw := os.environ.get(env_var):
                roots.append(Path(raw))
        if local_app_data := os.environ.get('LOCALAPPDATA'):
            roots.append(Path(local_app_data) / 'Programs')
        rel_bins = (
            Path('MuseScore 4') / 'bin' / 'MuseScore4.exe',
            Path('MuseScore Studio 4') / 'bin' / 'MuseScore4.exe',
            Path('MuseScore 3') / 'bin' / 'MuseScore3.exe',
        )
        for root in roots:
            for rel_bin in rel_bins:
                candidate = root / rel_bin
                if candidate.is_file():
                    return str(candidate)
    return None


def find_musescore(tool_cache: Path | str | None = None) -> str | None:
    """Locate MuseScore on `MUSESCORE_BIN`, `PATH`, standard app dirs, or tools cache."""
    if env_bin := os.environ.get('MUSESCORE_BIN'):
        candidate = Path(env_bin).expanduser()
        if candidate.is_file():
            return str(candidate)
    if system_bin := _find_system_musescore():
        return system_bin
    return find_cached_musescore(tool_cache)


def ensure_musescore(
    *,
    tool_cache: Path | str | None = None,
    allow_download: bool = True,
    timeout: float = 300.0,
    progress: Callable[[int, int | None], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> str:
    """Return a local MuseScore executable or download a portable build when permitted."""
    executable = find_musescore() if tool_cache is None else find_musescore(tool_cache=tool_cache)
    if executable is not None:
        return executable
    if not allow_download:
        ms_root = resolve_tool_cache(tool_cache) / 'musescore'
        raise MuseScoreInstallError(
            'MuseScore not installed and auto-download disabled. Install MuseScore 4, '
            'set MUSESCORE_BIN, or omit --offline to auto-download portable MuseScore '
            f'into {ms_root}.'
        )
    return install_portable_musescore(
        tool_cache=tool_cache,
        timeout=timeout,
        progress=progress,
        on_stage=on_stage,
    )


def _musescore_env() -> dict[str, str] | None:
    if (
        sys.platform.startswith('linux')
        and not os.environ.get('DISPLAY')
        and not os.environ.get('WAYLAND_DISPLAY')
        and not os.environ.get('QT_QPA_PLATFORM')
    ):
        env = os.environ.copy()
        env['QT_QPA_PLATFORM'] = 'offscreen'
        return env
    return None


_SHORT_LAST_SYSTEM_MAX_CELLS = 3
_SHORT_LAST_SYSTEM_FILL_LIMIT = 0.9
_SHORT_LAST_SYSTEM_STRETCH = 1.3


def _collect_mscx_systems(
    staff: ET.Element,
) -> list[tuple[list[ET.Element], int, set[int], list[ET.Element]]]:
    systems: list[tuple[list[ET.Element], int, set[int], list[ET.Element]]] = []
    cur_real: list[ET.Element] = []
    cur_mmr_extra = 0
    cur_in_mmr: set[int] = set()
    cur_mmr_wrappers: list[ET.Element] = []
    remaining_mmr = 0

    for measure in staff.findall('Measure'):
        mmr_el = measure.find('multiMeasureRest')
        if mmr_el is not None:
            try:
                mmr_n = max(1, int((mmr_el.text or '').strip()))
            except ValueError:
                mmr_n = 1
            cur_mmr_extra += mmr_n - 1
            if cur_real:
                cur_in_mmr.add(len(cur_real) - 1)
            cur_mmr_wrappers.append(measure)
            remaining_mmr = mmr_n - 1
            continue

        idx_in_sys = len(cur_real)
        cur_real.append(measure)
        if remaining_mmr > 0:
            cur_in_mmr.add(idx_in_sys)
            remaining_mmr -= 1
        if any(
            (lb.findtext('subtype') or '').strip() in ('line', 'page')
            for lb in measure.findall('LayoutBreak')
        ):
            if cur_real:
                systems.append((cur_real, cur_mmr_extra, cur_in_mmr, cur_mmr_wrappers))
            cur_real = []
            cur_mmr_extra = 0
            cur_in_mmr = set()
            cur_mmr_wrappers = []
            remaining_mmr = 0

    if cur_real:
        systems.append((cur_real, cur_mmr_extra, cur_in_mmr, cur_mmr_wrappers))
    return systems


def _inspect_musicxml_systems(src_xml: Path) -> list[tuple[int, int]]:
    """Return `(visual_cells, mmr_count)` per MusicXML system split by new-system/new-page."""
    try:
        raw = src_xml.read_bytes()
    except OSError:
        return []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []

    part = root.find('part')
    if part is None:
        return []

    systems: list[tuple[int, int]] = []
    cells = 0
    mmrs = 0
    skip_mmr = 0
    for measure in part.findall('measure'):
        if skip_mmr > 0:
            skip_mmr -= 1
            continue
        pr = measure.find('print')
        if (
            pr is not None
            and (pr.attrib.get('new-system') == 'yes' or pr.attrib.get('new-page') == 'yes')
            and cells > 0
        ):
            systems.append((cells, mmrs))
            cells = 0
            mmrs = 0
        cells += 1
        mr_text = measure.findtext('./attributes/measure-style/multiple-rest')
        if mr_text is not None:
            try:
                mr_n = int(mr_text.strip())
            except ValueError:
                mr_n = 0
            if mr_n >= 2:
                mmrs += 1
                skip_mmr = mr_n - 1

    if cells > 0:
        systems.append((cells, mmrs))
    return systems


def _has_sparse_multirest_systems(systems: Sequence[tuple[int, int]]) -> bool:
    return any(
        n_mmr >= 1 and n_cells <= 3 and (n_cells - n_mmr) >= 1
        for n_cells, n_mmr in systems[:-1]
    )


def _musicxml_has_sparse_multirest_system(src_xml: Path) -> bool:
    """Return True if any non-last system pairs a multirest with 1-2 content bars."""
    return _has_sparse_multirest_systems(_inspect_musicxml_systems(src_xml))


def _apply_mscx_system_locks(
    score: ET.Element,
    lockable: Sequence[tuple[list[ET.Element], set[int]]],
) -> None:
    """Apply MuseScore `<SystemLocks>` (or legacy nobreak `<LayoutBreak>`) to systems."""
    use_system_locks = all(
        bool((real_ms[0].findtext('eid') or '').strip())
        and bool((real_ms[-1].findtext('eid') or '').strip())
        for real_ms, _ in lockable
    )
    if use_system_locks:
        for old_locks in list(score.findall('SystemLocks')):
            score.remove(old_locks)
        locks_el = ET.SubElement(score, 'SystemLocks')
        for real_ms, _ in lockable:
            lock_el = ET.SubElement(locks_el, 'systemLock')
            ET.SubElement(lock_el, 'startMeasure').text = (
                real_ms[0].findtext('eid') or ''
            ).strip()
            ET.SubElement(lock_el, 'endMeasure').text = (
                real_ms[-1].findtext('eid') or ''
            ).strip()
        return

    for real_ms, in_mmr in lockable:
        for idx in range(len(real_ms) - 1):
            if idx in in_mmr and (idx + 1) in in_mmr:
                continue
            measure = real_ms[idx]
            if any(
                (lb.findtext('subtype') or '').strip() == 'nobreak'
                for lb in measure.findall('LayoutBreak')
            ):
                continue
            lb_el = ET.Element('LayoutBreak')
            ET.SubElement(lb_el, 'subtype').text = 'nobreak'
            insert_pos = 1 if measure.find('eid') is not None else 0
            measure.insert(insert_pos, lb_el)


def _balance_sparse_mmr_in_root(
    systems: Sequence[tuple[list[ET.Element], int, set[int], list[ET.Element]]],
) -> list[tuple[list[ET.Element], set[int]]]:
    """Widen multimeasure rests on non-last sparse systems so content bars aren't over-stretched."""
    balanced: list[tuple[list[ET.Element], set[int]]] = []
    for real_ms, mmr_extra, in_mmr, mmr_wrappers in systems[:-1]:
        visual_cells = len(real_ms) - mmr_extra
        n_mmr = len(mmr_wrappers)
        n_content = visual_cells - n_mmr
        if n_mmr < 1 or n_content < 1 or visual_cells > 3:
            continue
        target_stretch = (9.0 if n_content == 1 else 3.0) / n_mmr
        stretch_text = f'{target_stretch:.4g}'
        for wrapper in mmr_wrappers:
            for old in list(wrapper.findall('stretch')):
                wrapper.remove(old)
            ET.SubElement(wrapper, 'stretch').text = stretch_text
        balanced.append((real_ms, in_mmr))
    return balanced


def _balance_short_last_system_in_root(
    systems: Sequence[tuple[list[ET.Element], int, set[int], list[ET.Element]]],
) -> tuple[bool, list[tuple[list[ET.Element], set[int]]]]:
    """Apply comfortable stretch and lock to multi-system endings shorter than 4 visual cells."""
    if len(systems) < 2:
        return False, []
    real_ms, mmr_extra, in_mmr, _mmr_wrappers = systems[-1]
    visual_cells = len(real_ms) - mmr_extra
    if not (1 <= visual_cells <= _SHORT_LAST_SYSTEM_MAX_CELLS):
        return False, []

    stretch_text = f'{_SHORT_LAST_SYSTEM_STRETCH:.4g}'
    modified = False
    for idx, measure in enumerate(real_ms):
        if idx in in_mmr:
            continue
        for old in list(measure.findall('stretch')):
            measure.remove(old)
        ET.SubElement(measure, 'stretch').text = stretch_text
        modified = True
    lock_entries = [(real_ms, in_mmr)] if visual_cells >= 2 else []
    return modified, lock_entries


def _repair_mscx_title_credit(
    staff: ET.Element,
    expected_title: tuple[str, str, str, bool] | None,
) -> bool:
    """Restore `<style>title</style>` if MuseScore reclassified the header title credit."""
    if expected_title is None:
        return False
    expected_text, font_size, font_family, is_bold = expected_title
    normalized_expected = ' '.join(expected_text.split())
    if not normalized_expected:
        return False

    for vbox in staff.findall('VBox'):
        text_boxes = vbox.findall('Text')
        for tb in text_boxes:
            style_val = (tb.findtext('style') or '').strip().lower()
            tb_text = tb.find('text')
            if style_val == 'title' and tb_text is not None:
                tb_norm = ' '.join(''.join(tb_text.itertext()).split())
                if tb_norm == normalized_expected:
                    return False

        for tb in text_boxes:
            text_el = tb.find('text')
            if text_el is None:
                continue
            current_text = ' '.join(''.join(text_el.itertext()).split())
            if current_text != normalized_expected:
                continue

            style_el = tb.find('style')
            if style_el is None:
                style_el = ET.Element('style')
                eid_idx = next((i + 1 for i, ch in enumerate(tb) if ch.tag == 'eid'), 0)
                tb.insert(eid_idx, style_el)
            style_el.text = 'title'

            for child in list(text_el):
                text_el.remove(child)
            text_el.text = None
            last_child: ET.Element | None = None
            if font_size:
                size_el = ET.SubElement(text_el, 'font')
                size_el.set('size', font_size)
                last_child = size_el
            if font_family:
                family_el = ET.SubElement(text_el, 'font')
                family_el.set('face', font_family)
                last_child = family_el
            if is_bold:
                bold_el = ET.SubElement(text_el, 'b')
                bold_el.text = expected_text
            elif last_child is not None:
                last_child.tail = expected_text
            else:
                text_el.text = expected_text

            children = list(vbox)
            first_text_idx = next((i for i, ch in enumerate(children) if ch.tag == 'Text'), -1)
            target_idx = children.index(tb)
            if first_text_idx >= 0 and target_idx > first_text_idx:
                vbox.remove(tb)
                vbox.insert(first_text_idx, tb)
            return True
    return False


def _rewrite_mscz_systems(
    mscz_path: Path,
    *,
    lock_all: bool,
    balance_sparse_mmr: bool,
    balance_short_last: bool = False,
    expected_title: tuple[str, str, str, bool] | None = None,
) -> bool:
    """Apply system locks, stretch balancing, and title credit repair to an `.mscz` file."""
    try:
        with zipfile.ZipFile(mscz_path, 'r') as zf:
            entries = [(info, zf.read(info.filename)) for info in zf.infolist()]
    except (OSError, zipfile.BadZipFile):
        return False

    mscx_idx = next(
        (i for i, (info, _) in enumerate(entries) if info.filename.endswith('.mscx')), -1
    )
    if mscx_idx < 0:
        return False
    try:
        root = ET.fromstring(entries[mscx_idx][1])
    except ET.ParseError:
        return False

    score = root.find('.//Score')
    if score is None:
        return False
    staff = score.find('Staff')
    if staff is None:
        return False

    title_repaired = _repair_mscx_title_credit(staff, expected_title)
    systems = _collect_mscx_systems(staff)
    balanced = _balance_sparse_mmr_in_root(systems) if balance_sparse_mmr else []
    short_last_modified, short_last_lock = (
        _balance_short_last_system_in_root(systems) if balance_short_last else (False, [])
    )
    if lock_all:
        lockable = [
            (real_ms, in_mmr)
            for real_ms, mmr_extra, in_mmr, _wrappers in systems
            if len(real_ms) - mmr_extra >= 2
        ]
    else:
        seen_first_ids: set[int] = set()
        lockable = []
        for entry in (*balanced, *short_last_lock):
            first_id = id(entry[0][0])
            if first_id not in seen_first_ids:
                seen_first_ids.add(first_id)
                lockable.append(entry)
    if not lockable and not short_last_modified and not title_repaired:
        return True

    if lockable:
        _apply_mscx_system_locks(score, lockable)

    updated_mscx = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f'.{mscz_path.stem}-', suffix='.mscz', dir=mscz_path.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, 'w') as zout:
            for idx, (info, payload) in enumerate(entries):
                data = updated_mscx if idx == mscx_idx else payload
                zout.writestr(info, data)
        os.replace(tmp_path, mscz_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return False
    return True


def _lock_mscz_systems(mscz_path: Path) -> bool:
    """Lock multi-cell systems and balance sparse multimeasure rests / short endings in `.mscz`."""
    return _rewrite_mscz_systems(
        mscz_path,
        lock_all=True,
        balance_sparse_mmr=True,
        balance_short_last=True,
    )


def _balance_mscz_sparse_multirests(mscz_path: Path) -> bool:
    """Widen sparse multimeasure rests and lock those rows in an `.mscz` archive."""
    return _rewrite_mscz_systems(
        mscz_path,
        lock_all=False,
        balance_sparse_mmr=True,
        balance_short_last=False,
    )


def _balance_mscz_systems(
    mscz_path: Path,
    *,
    balance_sparse_mmr: bool,
    balance_short_last: bool,
) -> bool:
    """Apply sparse-MMR and/or short-ending stretch balancing in an `.mscz` archive."""
    return _rewrite_mscz_systems(
        mscz_path,
        lock_all=False,
        balance_sparse_mmr=balance_sparse_mmr,
        balance_short_last=balance_short_last,
    )


def _musescore_style_xml(
    disable_first_indent: bool = True,
    *,
    last_system_fill_limit: float | None = None,
) -> str:
    indent_line = (
        '    <enableIndentationOnFirstSystem>0</enableIndentationOnFirstSystem>\n'
        if disable_first_indent
        else ''
    )
    fill_line = (
        f'    <lastSystemFillLimit>{last_system_fill_limit:.4g}</lastSystemFillLimit>\n'
        if last_system_fill_limit is not None
        else ''
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<museScore version="4.00">\n'
        '  <Style>\n'
        '    <minEmptyMeasures>2</minEmptyMeasures>\n'
        '    <minMMRestWidth>5</minMMRestWidth>\n'
        '    <mmRestConstantWidth>1</mmRestConstantWidth>\n'
        '    <titleAlign>center,center</titleAlign>\n'
        f'{indent_line}'
        f'{fill_line}'
        '  </Style>\n'
        '</museScore>\n'
    )


def _musicxml_has_part_name(src_xml: Path) -> bool:
    try:
        with src_xml.open('rb') as fp:
            prefix = fp.read(65536).decode('utf-8', errors='replace')
    except OSError:
        return False

    start = prefix.find('<part-list')
    if start != -1:
        end = prefix.find('</part-list>', start)
        if end != -1:
            snippet = prefix[start : end + len('</part-list>')]
            try:
                part_list_root = ET.fromstring(snippet)
                return any(
                    (el.text or '').strip()
                    for el in part_list_root.findall('./score-part/part-name')
                )
            except ET.ParseError:
                pass

    try:
        tree = ET.parse(src_xml)
    except (OSError, ET.ParseError):
        return False
    return any(
        (el.text or '').strip()
        for el in tree.getroot().findall('.//part-list/score-part/part-name')
    )


_TITLE_CREDIT_GUARD_RE = re.compile(
    r'\b(?:by|arr|music|lyrics|words|arranged|transcribed|adapted|cover)\b|©',
    re.IGNORECASE,
)


def _read_musicxml_credits_root(src_xml: Path) -> ET.Element | None:
    """Parse MusicXML header `<credit>` blocks without reading the full measure body."""
    try:
        with src_xml.open('r', encoding='utf-8', errors='replace') as fh:
            prefix = fh.read(65536)
    except OSError:
        return None
    part_idx = prefix.find('<part-list')
    if part_idx >= 0:
        head = prefix[:part_idx]
        first_idx = head.find('<credit')
        if first_idx < 0:
            return None
        last_idx = head.rfind('</credit>')
        if last_idx > first_idx:
            snippet = f'<credits>{head[first_idx : last_idx + 9]}</credits>'
            try:
                return ET.fromstring(snippet)
            except ET.ParseError:
                pass
    try:
        return ET.parse(src_xml).getroot()
    except (OSError, ET.ParseError):
        return None


def _extract_musicxml_title_credit(src_xml: Path) -> tuple[str, str, str, bool] | None:
    """Return `(text, font_size, font_family, is_bold)` for page-1 `title` credit."""
    root = _read_musicxml_credits_root(src_xml)
    if root is None:
        return None
    for credit in root.findall('.//credit'):
        page = (credit.get('page') or '1').strip()
        if page != '1':
            continue
        credit_type = (credit.findtext('credit-type') or '').strip().lower()
        if credit_type != 'title':
            continue
        words_els = credit.findall('credit-words')
        text = ''.join(el.text or '' for el in words_els).strip()
        if not text:
            continue
        font_size = '22'
        font_family = 'Edwin'
        for el in words_els:
            if el.get('font-size'):
                font_size = el.get('font-size', font_size).strip()
                break
        for el in words_els:
            if el.get('font-family'):
                font_family = el.get('font-family', font_family).strip()
                break
        is_bold = any(
            (el.get('font-weight') or '').strip().lower() == 'bold' for el in words_els
        )
        return (text, font_size, font_family, is_bold)
    return None


def _title_needs_credit_guard(expected_title: tuple[str, str, str, bool] | None) -> bool:
    """Return whether a title credit may trigger MuseScore's composer-heuristic override."""
    if expected_title is None:
        return False
    return bool(_TITLE_CREDIT_GUARD_RE.search(expected_title[0]))


_MULTIPAGE_FORMATS: frozenset[str] = frozenset({'png', 'svg'})
_PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


def compose_score_thumbnail(
    page_images: Sequence[Path | str],
    output_path: Path | str,
    *,
    layout: Literal['grid', 'vertical'] = 'grid',
    page_width: int = 600,
    max_cols: int = 3,
    padding: int = 24,
    gap: int = 18,
    background: tuple[int, int, int] = (241, 243, 245),
    border_color: tuple[int, int, int] = (208, 215, 222),
) -> Path:
    """Compose multi-page score PNGs into a single overview thumbnail image."""
    if not page_images:
        raise ValueError('page_images must be non-empty')
    if layout not in ('grid', 'vertical'):
        raise ValueError(f'layout ({layout!r}) must be "grid" or "vertical"')
    if int(page_width) <= 0:
        raise ValueError(f'page_width ({page_width}) must be positive')
    if int(max_cols) <= 0:
        raise ValueError(f'max_cols ({max_cols}) must be positive')
    if int(padding) < 1:
        raise ValueError(f'padding ({padding}) must be at least 1')
    if int(gap) < 0:
        raise ValueError(f'gap ({gap}) must be non-negative')

    from PIL import Image, ImageDraw

    pw = int(page_width)
    mc = int(max_cols)
    pad = int(padding)
    sp = int(gap)

    tiles: list[Image.Image] = []
    for raw_path in page_images:
        with Image.open(raw_path) as img:
            if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
                rgba = img if img.mode == 'RGBA' else img.convert('RGBA')
                rgb = Image.new('RGB', rgba.size, (255, 255, 255))
                rgb.paste(rgba, mask=rgba.getchannel('A'))
            else:
                rgb = img if img.mode == 'RGB' else img.convert('RGB')
            orig_w, orig_h = rgb.size
            target_h = max(1, round(orig_h * (pw / max(1, orig_w))))
            tiles.append(rgb.resize((pw, target_h), Image.Resampling.LANCZOS, reducing_gap=3.0))

    n_pages = len(tiles)
    cols = 1 if layout == 'vertical' else (2 if n_pages == 4 and mc >= 2 else min(mc, n_pages))
    rows = (n_pages + cols - 1) // cols
    row_heights = [
        max(tiles[r * cols + c].height for c in range(cols) if r * cols + c < n_pages)
        for r in range(rows)
    ]
    canvas_w = pad * 2 + cols * pw + max(0, cols - 1) * sp
    canvas_h = pad * 2 + sum(row_heights) + max(0, rows - 1) * sp

    canvas = Image.new('RGB', (canvas_w, canvas_h), background)
    draw = ImageDraw.Draw(canvas)
    y_cursor = pad
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if idx >= n_pages:
                break
            tile = tiles[idx]
            x_pos = pad + c * (pw + sp)
            canvas.paste(tile, (x_pos, y_cursor))
            draw.rectangle(
                [(x_pos - 1, y_cursor - 1), (x_pos + tile.width, y_cursor + tile.height)],
                outline=border_color,
                width=1,
            )
        y_cursor += row_heights[r] + sp

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format='PNG', compress_level=3)
    return out_path


def _is_valid_render_file(path: Path, fmt: str) -> bool:
    if not path.is_file():
        return False
    try:
        if fmt == 'pdf':
            with path.open('rb') as fp:
                return fp.read(5) == b'%PDF-'
        if fmt == 'png':
            with path.open('rb') as fp:
                return fp.read(8) == _PNG_MAGIC
        return path.stat().st_size > 0
    except OSError:
        return False


def _collect_format_outputs(out_dir: Path, fmt: str, stem: str = 'score') -> list[Path]:
    single = out_dir / f'{stem}.{fmt}'
    if fmt in _MULTIPAGE_FORMATS and out_dir.is_dir():
        pattern = re.compile(rf'{re.escape(stem)}-(\d+)\.{re.escape(fmt)}')
        numbered: list[tuple[int, Path]] = []
        for candidate in out_dir.iterdir():
            if match := pattern.fullmatch(candidate.name):
                if _is_valid_render_file(candidate, fmt):
                    numbered.append((int(match.group(1)), candidate))
        if numbered:
            numbered.sort(key=lambda item: item[0])
            return [path for _, path in numbered]
    return [single] if _is_valid_render_file(single, fmt) else []


def _clear_format_outputs(out_dir: Path, fmt: str, stem: str = 'score') -> None:
    (out_dir / f'{stem}.{fmt}').unlink(missing_ok=True)
    if fmt in _MULTIPAGE_FORMATS and out_dir.is_dir():
        pattern = re.compile(rf'{re.escape(stem)}-(\d+)\.{re.escape(fmt)}')
        for candidate in out_dir.iterdir():
            if pattern.fullmatch(candidate.name):
                candidate.unlink(missing_ok=True)


def _run_musescore_cmd(
    cmd: Sequence[str],
    *,
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Run MuseScore with file-backed output so Crashpad children cannot stall PIPE EOF."""
    with tempfile.TemporaryFile(mode='w+b') as log_fp:
        try:
            subprocess.run(
                cmd,
                check=True,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
            )
            return 0, ''
        except subprocess.CalledProcessError as error:
            raw_detail = error.stderr or error.stdout
            detail_text = (
                raw_detail.decode('utf-8', errors='replace')
                if isinstance(raw_detail, bytes)
                else str(raw_detail or '')
            ).strip()
            if not detail_text:
                try:
                    log_fp.seek(0)
                    detail_text = log_fp.read().decode('utf-8', errors='replace').strip()
                except OSError:
                    detail_text = ''
            lines = [s for ln in detail_text.splitlines() if (s := ln.strip())]
            return int(error.returncode), (lines[0] if lines else 'conversion failed')


def _run_musescore_export(
    executable: str,
    src_xml: Path,
    out_dir: Path,
    dst: Path,
    fmt: str,
    *,
    style_path: Path | None = None,
    png_dpi: int | None = None,
    env: dict[str, str] | None = None,
) -> tuple[list[Path], list[str], list[str]]:
    cmd = [executable]
    if style_path is not None:
        cmd.extend(['-S', str(style_path)])
    if fmt == 'png' and png_dpi is not None:
        cmd.extend(['-r', str(int(png_dpi))])
    cmd.extend(['-o', str(dst), str(src_xml)])
    warnings: list[str] = []
    errors: list[str] = []
    rc, msg = _run_musescore_cmd(cmd, env=env)
    if rc != 0:
        produced = _collect_format_outputs(out_dir, fmt, dst.stem)
        if produced:
            warnings.append(f'{fmt} exited {rc}: {msg}')
        else:
            errors.append(f'{fmt}: {msg}')
        return produced, warnings, errors
    return _collect_format_outputs(out_dir, fmt, dst.stem), warnings, errors


def _record_produced(
    fmt: str,
    produced: list[Path],
    outputs: dict[str, str],
    pages: dict[str, tuple[str, ...]],
) -> None:
    if not produced:
        return
    outputs[fmt] = str(produced[0])
    if fmt in _MULTIPAGE_FORMATS:
        pages[fmt] = tuple(str(path) for path in produced)


def _export_formats(
    executable: str,
    src_xml: Path,
    out_dir: Path,
    targets: dict[str, Path],
    formats_to_run: Sequence[str],
    *,
    style_path: Path,
    png_dpi: int,
    env: dict[str, str] | None,
    outputs: dict[str, str],
    pages: dict[str, tuple[str, ...]],
    warnings: list[str],
    errors: list[str],
) -> None:
    results: list[tuple[str, list[Path], list[str], list[str]]] = []
    if len(formats_to_run) == 1:
        fmt = formats_to_run[0]
        produced, fmt_warn, fmt_err = _run_musescore_export(
            executable,
            src_xml,
            out_dir,
            targets[fmt],
            fmt,
            style_path=style_path,
            png_dpi=png_dpi,
            env=env,
        )
        results.append((fmt, produced, fmt_warn, fmt_err))
    else:
        with ThreadPoolExecutor(max_workers=min(3, len(formats_to_run))) as pool:
            futures = [
                (
                    fmt,
                    pool.submit(
                        _run_musescore_export,
                        executable,
                        src_xml,
                        out_dir,
                        targets[fmt],
                        fmt,
                        style_path=style_path,
                        png_dpi=png_dpi,
                        env=env,
                    ),
                )
                for fmt in formats_to_run
            ]
            for fmt, fut in futures:
                produced, fmt_warn, fmt_err = fut.result()
                results.append((fmt, produced, fmt_warn, fmt_err))

    for fmt, produced, fmt_warn, fmt_err in results:
        if produced:
            _record_produced(fmt, produced, outputs, pages)
            warnings.extend(fmt_warn)
            continue
        _clear_format_outputs(out_dir, fmt, targets[fmt].stem)
        retry_produced, retry_warn, retry_err = _run_musescore_export(
            executable,
            src_xml,
            out_dir,
            targets[fmt],
            fmt,
            style_path=style_path,
            png_dpi=png_dpi,
            env=env,
        )
        if retry_produced:
            _record_produced(fmt, retry_produced, outputs, pages)
            warnings.extend(retry_warn)
            warnings.append(f'{fmt} recovered on retry')
        else:
            errors.extend(retry_err or fmt_err)


def render_with_musescore(
    musicxml: Path | str,
    output_dir: Path | str,
    *,
    formats: Sequence[str] = ('mscz', 'pdf', 'png'),
    png_dpi: int = 150,
    export_thumbnail: bool = True,
    thumbnail_layout: Literal['grid', 'vertical'] = 'grid',
    thumbnail_page_width: int = 600,
    thumbnail_max_cols: int = 3,
    verify_roundtrip: bool = False,
    allow_download: bool = True,
    tool_cache: Path | str | None = None,
    lock_system_breaks: bool = False,
) -> RenderReport:
    """Render a MusicXML score into `.mscz`, `.pdf`, or multi-page `.png`/`.svg`.

    Outputs share the MusicXML file stem: `<stem>.pdf`, `<stem>-1.png`, `<stem>-thumbnail.png`.
    """
    if int(png_dpi) <= 0:
        raise ValueError(f'png_dpi ({png_dpi}) must be positive')
    src_xml = Path(musicxml)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_formats = list(dict.fromkeys(fmt.lower().lstrip('.') for fmt in formats))
    stem = src_xml.stem
    targets = {fmt: out_dir / f'{stem}.{fmt}' for fmt in norm_formats}
    for fmt in norm_formats:
        _clear_format_outputs(out_dir, fmt, stem)
    thumb_path = out_dir / f'{stem}-thumbnail.png'
    if export_thumbnail:
        thumb_path.unlink(missing_ok=True)

    executable = find_musescore() if tool_cache is None else find_musescore(tool_cache=tool_cache)
    if executable is None:
        if not allow_download:
            return RenderReport(available=False, error='MuseScore not installed')
        try:
            executable = install_portable_musescore(tool_cache=tool_cache)
        except MuseScoreInstallError as exc:
            return RenderReport(
                available=False,
                error=f'MuseScore not installed (auto-install failed: {exc})',
            )

    errors: list[str] = []
    warnings: list[str] = []
    outputs: dict[str, str] = {}
    pages: dict[str, tuple[str, ...]] = {}
    disable_first_indent = not _musicxml_has_part_name(src_xml)
    env = _musescore_env()
    expected_title = _extract_musicxml_title_credit(src_xml) if norm_formats else None
    needs_title_guard = _title_needs_credit_guard(expected_title)
    xml_systems = _inspect_musicxml_systems(src_xml) if norm_formats else []
    last_cells = xml_systems[-1][0] if xml_systems else 0
    last_fill_limit = (
        _SHORT_LAST_SYSTEM_FILL_LIMIT
        if 1 <= last_cells <= _SHORT_LAST_SYSTEM_MAX_CELLS
        else None
    )
    needs_sparse_mmr = bool(norm_formats) and _has_sparse_multirest_systems(xml_systems)
    needs_short_last = (
        bool(norm_formats)
        and len(xml_systems) >= 2
        and 1 <= last_cells <= _SHORT_LAST_SYSTEM_MAX_CELLS
    )
    with tempfile.TemporaryDirectory(prefix='scorecraft-mss-') as style_dir:
        style_path = Path(style_dir) / 'scorecraft.mss'
        style_path.write_text(
            _musescore_style_xml(disable_first_indent, last_system_fill_limit=last_fill_limit),
            encoding='utf-8',
        )
        render_source = src_xml
        formats_to_render = list(norm_formats)
        if (
            lock_system_breaks
            or needs_sparse_mmr
            or needs_short_last
            or needs_title_guard
        ) and norm_formats:
            locked_mscz = Path(style_dir) / f'{stem}.mscz'
            _run_musescore_export(
                executable,
                src_xml,
                Path(style_dir),
                locked_mscz,
                'mscz',
                style_path=style_path,
                png_dpi=png_dpi,
                env=env,
            )
            if lock_system_breaks:
                post_ok = locked_mscz.is_file() and _lock_mscz_systems(locked_mscz)
            elif needs_sparse_mmr or needs_short_last:
                post_ok = locked_mscz.is_file() and _balance_mscz_systems(
                    locked_mscz,
                    balance_sparse_mmr=needs_sparse_mmr,
                    balance_short_last=needs_short_last,
                )
            else:
                post_ok = locked_mscz.is_file()
            if post_ok and expected_title is not None:
                post_ok = _rewrite_mscz_systems(
                    locked_mscz,
                    lock_all=False,
                    balance_sparse_mmr=False,
                    balance_short_last=False,
                    expected_title=expected_title,
                )
            if post_ok:
                render_source = locked_mscz
                if 'mscz' in formats_to_render:
                    shutil.copy2(locked_mscz, targets['mscz'])
                    _record_produced('mscz', [targets['mscz']], outputs, pages)
                    formats_to_render = [f for f in formats_to_render if f != 'mscz']
            elif lock_system_breaks:
                warnings.append('system-lock fallback: rendering unlocked MusicXML')
        if len(formats_to_render) >= 2:
            # Order read-only exports before `.mscz` so saving `.mscz` never mutates engine state
            # prior to PDF/PNG/SVG emission inside MuseScore batch mode (`-j`).
            batch_formats = [f for f in formats_to_render if f != 'mscz'] + (
                ['mscz'] if 'mscz' in formats_to_render else []
            )
            job_path = Path(style_dir) / 'job.json'
            job_path.write_text(
                json.dumps(
                    [{'in': str(render_source), 'out': [str(targets[f]) for f in batch_formats]}]
                ),
                encoding='utf-8',
            )
            batch_cmd = [executable, '-S', str(style_path)]
            if 'png' in batch_formats:
                batch_cmd.extend(['-r', str(int(png_dpi))])
            batch_cmd.extend(['-j', str(job_path)])
            batch_rc, batch_msg = _run_musescore_cmd(batch_cmd, env=env)
            for fmt in formats_to_render:
                _record_produced(fmt, _collect_format_outputs(out_dir, fmt, stem), outputs, pages)
            if batch_rc != 0 and outputs:
                warnings.append(f'batch exited {batch_rc}: {batch_msg}')
            missing = [fmt for fmt in formats_to_render if fmt not in outputs]
            if missing:
                for fmt in missing:
                    _clear_format_outputs(out_dir, fmt, stem)
                _export_formats(
                    executable,
                    render_source,
                    out_dir,
                    targets,
                    missing,
                    style_path=style_path,
                    png_dpi=png_dpi,
                    env=env,
                    outputs=outputs,
                    pages=pages,
                    warnings=warnings,
                    errors=errors,
                )
        elif formats_to_render:
            _export_formats(
                executable,
                render_source,
                out_dir,
                targets,
                formats_to_render,
                style_path=style_path,
                png_dpi=png_dpi,
                env=env,
                outputs=outputs,
                pages=pages,
                warnings=warnings,
                errors=errors,
            )

    if export_thumbnail and pages.get('png'):
        try:
            composed = compose_score_thumbnail(
                pages['png'],
                thumb_path,
                layout=thumbnail_layout,
                page_width=thumbnail_page_width,
                max_cols=thumbnail_max_cols,
            )
            outputs['thumbnail'] = str(composed)
        except ImportError:
            warnings.append('thumbnail skipped: Pillow not installed')
        except (OSError, ValueError) as exc:
            warnings.append(f'thumbnail: {exc}')

    roundtrip_doc: dict[str, object] | None = None
    if verify_roundtrip and 'mscz' in targets:
        mscz_path = targets['mscz']
        if mscz_path.is_file():
            with tempfile.TemporaryDirectory(prefix='scorecraft-rt-') as directory:
                exported = Path(directory) / 'roundtrip.musicxml'
                rt_rc, rt_msg = _run_musescore_cmd(
                    [executable, '-o', str(exported), str(mscz_path)], env=env
                )
                if rt_rc == 0 or exported.is_file():
                    roundtrip_doc = validate_musicxml(exported).to_dict()
                else:
                    roundtrip_doc = {
                        'valid': False,
                        'errors': [rt_msg or 'round-trip export failed'],
                    }
        else:
            roundtrip_doc = {
                'valid': False,
                'errors': ['MSCZ import failed before round-trip export'],
            }
        if not roundtrip_doc['valid']:
            rt_errs = roundtrip_doc.get('errors', [])
            errors.append('roundtrip: ' + '; '.join(str(x) for x in rt_errs))

    return RenderReport(
        available=True,
        outputs=outputs,
        pages=pages,
        roundtrip=roundtrip_doc,
        warnings=tuple(warnings),
        error='; '.join(errors) or None,
    )
