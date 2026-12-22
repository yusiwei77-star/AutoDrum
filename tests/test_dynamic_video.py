"""Unit, rendering, and CLI tests for dynamic drum score MP4 exports."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from audioprep.decode import find_ffmpeg
from autodrum import dynamic_video as dv
from autodrum import revise_cli
from autodrum.web.revise import atomic_write_json

FFMPEG = find_ffmpeg()


def _make_sine_mp3(path: Path, *, duration: float = 2.0, freq: int = 440) -> Path:
    assert FFMPEG is not None
    subprocess.run(
        [
            FFMPEG,
            '-hide_banner',
            '-loglevel',
            'error',
            '-y',
            '-f',
            'lavfi',
            '-i',
            f'sine=frequency={freq}:duration={duration}:sample_rate=44100',
            '-ac',
            '2',
            '-c:a',
            'libmp3lame',
            '-b:a',
            '128k',
            str(path),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    return path


def _make_test_mp4(
    path: Path,
    *,
    width: int,
    height: int,
    duration: float = 2.0,
    color: str = '0x2080d0',
    with_audio: bool = True,
) -> Path:
    assert FFMPEG is not None
    cmd = [
        FFMPEG,
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-f',
        'lavfi',
        '-i',
        f'color=c={color}:s={width}x{height}:r=15:d={duration}',
    ]
    if with_audio:
        cmd.extend(
            [
                '-f',
                'lavfi',
                '-i',
                f'sine=frequency=220:duration={duration}:sample_rate=44100',
            ]
        )
    cmd.extend(['-c:v', 'libx264', '-pix_fmt', 'yuv420p'])
    if with_audio:
        cmd.extend(['-c:a', 'aac', '-shortest'])
    cmd.append(str(path))
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    return path


def _decode_frame_rgb(video_path: Path, *, time_sec: float, width: int, height: int) -> np.ndarray:
    assert FFMPEG is not None
    proc = subprocess.run(
        [
            FFMPEG,
            '-hide_banner',
            '-loglevel',
            'error',
            '-ss',
            f'{time_sec:.3f}',
            '-i',
            str(video_path),
            '-frames:v',
            '1',
            '-f',
            'rawvideo',
            '-pix_fmt',
            'rgb24',
            'pipe:1',
        ],
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
    )
    frame = np.frombuffer(proc.stdout, dtype=np.uint8)
    assert frame.size == width * height * 3
    return frame.reshape(height, width, 3)


def _make_synthetic_score(
    root: Path,
    *,
    n_rows: int = 6,
    include_multirest_bar: bool = False,
) -> tuple[dict[str, Any], list[Path], list[dict[str, Any]], float]:
    """Generate 2 crisp synthetic score pages + layout JSON matching `parse_musescore_layout`."""
    page_w, page_h = 1000, 1400
    rows_per_page = max(1, (n_rows + 1) // 2)
    pages_meta: list[dict[str, Any]] = []
    png_paths: list[Path] = []
    measures_meta: list[dict[str, Any]] = []
    rows_meta: list[dict[str, Any]] = []
    bars: list[dict[str, Any]] = []

    bar_cursor = 0
    cell_cursor = 0
    bar_dur = 0.5
    for p_idx in range(2):
        r_start = p_idx * rows_per_page
        r_end = min(n_rows, (p_idx + 1) * rows_per_page)
        if r_start >= r_end:
            continue
        pno = p_idx + 1
        img = Image.new('RGB', (page_w, page_h), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        if pno == 1:
            draw.rectangle([320, 40, 680, 95], fill=(20, 20, 20))
            draw.rectangle([740, 110, 900, 130], fill=(80, 80, 80))

        for local_i, r_idx in enumerate(range(r_start, r_end)):
            staff_y = (210 if pno == 1 else 130) + local_i * 210
            staff_h = 44
            for line_i in range(5):
                ly = staff_y + line_i * (staff_h // 4)
                draw.line([(90, ly), (910, ly)], fill=(40, 40, 40), width=1)

            is_mr_row = include_multirest_bar and r_idx == 1
            if is_mr_row:
                m_x, m_w = 90.0, 820.0
                draw.rectangle(
                    [m_x + 280, staff_y + 14, m_x + 540, staff_y + 28], fill=(10, 10, 10)
                )
                measures_meta.append(
                    {
                        'id': cell_cursor,
                        'page': pno,
                        'x': m_x,
                        'y': float(staff_y),
                        'w': m_w,
                        'h': float(staff_h),
                        'bar_start': bar_cursor,
                        'bar_end': bar_cursor + 2,
                        'is_multirest': True,
                        'segments': [],
                    }
                )
                for off in range(2):
                    b_num = bar_cursor + off
                    bars.append(
                        {
                            'bar_index': b_num,
                            'bar_number': b_num + 1,
                            'start_tick': b_num * 1920,
                            'duration_ticks': 1920,
                            'numerator': 4,
                            'denominator': 4,
                            'start_seconds': b_num * bar_dur,
                            'end_seconds': (b_num + 1) * bar_dur,
                            'events': [],
                        }
                    )
                rows_meta.append(
                    {
                        'row_index': r_idx,
                        'page': pno,
                        'cell_start': cell_cursor,
                        'cell_end': cell_cursor + 1,
                        'bar_start': bar_cursor,
                        'bar_end': bar_cursor + 2,
                        'count': 1,
                        'bar_count': 2,
                        'y': float(staff_y),
                        'h': float(staff_h),
                        'right_x': 910.0,
                    }
                )
                cell_cursor += 1
                bar_cursor += 2
            else:
                n_cols = 2
                col_w = 820.0 / n_cols
                for c_i in range(n_cols):
                    mx = 90.0 + c_i * col_w
                    draw.line(
                        [(mx + col_w, staff_y), (mx + col_w, staff_y + staff_h)],
                        fill=(0, 0, 0),
                        width=2,
                    )
                    segs = []
                    for s_i, frac in enumerate((0.1, 0.35, 0.6, 0.85)):
                        sx = mx + frac * col_w
                        draw.ellipse(
                            [sx - 4, staff_y + 20, sx + 4, staff_y + 28], fill=(15, 15, 15)
                        )
                        segs.append(
                            {'x': sx, 'w': 8.0, 'bar_tick': s_i * 480, 'frac': frac, 'pos_ms': 0.0}
                        )
                    measures_meta.append(
                        {
                            'id': cell_cursor + c_i,
                            'page': pno,
                            'x': mx,
                            'y': float(staff_y),
                            'w': col_w,
                            'h': float(staff_h),
                            'bar_start': bar_cursor + c_i,
                            'bar_end': bar_cursor + c_i + 1,
                            'is_multirest': False,
                            'segments': segs,
                        }
                    )
                    b_num = bar_cursor + c_i
                    bars.append(
                        {
                            'bar_index': b_num,
                            'bar_number': b_num + 1,
                            'start_tick': b_num * 1920,
                            'duration_ticks': 1920,
                            'numerator': 4,
                            'denominator': 4,
                            'start_seconds': b_num * bar_dur,
                            'end_seconds': (b_num + 1) * bar_dur,
                            'events': [],
                        }
                    )
                rows_meta.append(
                    {
                        'row_index': r_idx,
                        'page': pno,
                        'cell_start': cell_cursor,
                        'cell_end': cell_cursor + n_cols,
                        'bar_start': bar_cursor,
                        'bar_end': bar_cursor + n_cols,
                        'count': n_cols,
                        'bar_count': n_cols,
                        'y': float(staff_y),
                        'h': float(staff_h),
                        'right_x': 910.0,
                    }
                )
                cell_cursor += n_cols
                bar_cursor += n_cols

        png_path = root / f'page-{pno}.png'
        img.save(png_path, format='PNG')
        png_paths.append(png_path)
        pages_meta.append(
            {
                'page': pno,
                'file': f'page-{pno}.svg',
                'width': float(page_w),
                'height': float(page_h),
            }
        )

    duration = len(bars) * bar_dur
    layout = {'pages': pages_meta, 'measures': measures_meta, 'rows': rows_meta, 'header': None}
    return layout, png_paths, bars, duration


def test_probe_video_stream_handles_video_audio_cover_art_and_invalid(tmp_path: Path) -> None:
    if FFMPEG is None:
        pytest.skip('ffmpeg unavailable')

    vid = _make_test_mp4(
        tmp_path / 'clip.mp4', width=360, height=640, duration=0.8, with_audio=True
    )
    info = dv.probe_video_stream(vid)
    assert info is not None
    assert info['width'] == 360 and info['height'] == 640
    assert info['has_audio'] is True
    assert info['duration'] is not None and info['duration'] > 0.5

    # Audio MP3 with embedded attached-pic album cover must NOT be treated as a video stream.
    audio = _make_sine_mp3(tmp_path / 'song.mp3', duration=0.8)
    cover = tmp_path / 'cover.png'
    Image.new('RGB', (200, 200), (20, 120, 200)).save(cover)
    mp3_cover = tmp_path / 'with_cover.mp3'
    subprocess.run(
        [
            FFMPEG,
            '-hide_banner',
            '-loglevel',
            'error',
            '-y',
            '-i',
            str(audio),
            '-i',
            str(cover),
            '-map',
            '0:a',
            '-map',
            '1:v',
            '-c:a',
            'copy',
            '-c:v',
            'mjpeg',
            '-disposition:v',
            'attached_pic',
            str(mp3_cover),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    assert dv.probe_video_stream(mp3_cover) is None

    bogus = tmp_path / 'bogus.mp4'
    bogus.write_bytes(b'not a real video')
    assert dv.probe_video_stream(bogus) is None
    assert dv.probe_video_stream(tmp_path / 'missing.mp4') is None


def test_geometry_timing_camera_and_split_helpers() -> None:
    m_segs = {
        'x': 100.0,
        'w': 200.0,
        'is_multirest': False,
        'segments': [
            {'x': 130.0, 'w': 10.0, 'frac': 0.25},
            {'x': 210.0, 'w': 10.0, 'frac': 0.75},
        ],
    }
    anchors = dv.build_measure_anchors(m_segs)
    assert anchors[0] == (0.0, 100.0)
    assert anchors[-1] == (1.0, 300.0)
    assert all(anchors[i][0] <= anchors[i + 1][0] for i in range(len(anchors) - 1))
    assert all(anchors[i][1] <= anchors[i + 1][1] for i in range(len(anchors) - 1))
    assert dv._interpolate_anchors(anchors, 0.25) == pytest.approx(135.0)

    m_mr = {'x': 50.0, 'w': 300.0, 'is_multirest': True, 'segments': []}
    mr_anchors = dv.build_measure_anchors(m_mr)
    assert mr_anchors == [(0.0, 68.0), (1.0, 332.0)]

    bars = [
        {'start_seconds': 0.0, 'end_seconds': 1.0},
        {'start_seconds': 1.0, 'end_seconds': 2.5},
        {'start_seconds': 2.5, 'end_seconds': 4.0},
    ]
    ends = [b['end_seconds'] for b in bars]
    assert dv.find_bar_at_time(ends, bars, 0.5) == (0, pytest.approx(0.5))
    assert dv.find_bar_at_time(ends, bars, 1.75) == (1, pytest.approx(0.5))
    assert dv.find_bar_at_time(ends, bars, 9.0) == (2, pytest.approx(1.0))

    cam = dv.compute_camera_timeline([(0.0, 0.0), (2.0, 240.0), (4.0, 500.0)], 6.0)
    ys = [cam(t * 0.1) for t in range(61)]
    assert ys[0] == pytest.approx(0.0)
    assert ys[-1] == pytest.approx(500.0)
    assert all(ys[i] <= ys[i + 1] + 1e-6 for i in range(len(ys) - 1))

    ink = np.zeros(100, dtype=np.float32)
    ink[10:25] = 40.0
    ink[60:80] = 40.0
    cut = dv.find_clean_split_y(ink, 20, 70, preference='longest')
    assert 25 <= cut < 60

    stub = {'bar_start': 0}
    assert dv.build_strip_row_fallback([(0, stub), (1, stub), None, None]) == ([0, 1, 1, 1], 1)
    assert dv.build_strip_row_fallback([None, (0, stub), (1, stub), None]) == ([0, 0, 1, 1], 1)
    assert dv.build_strip_row_fallback([(0, stub), None, (2, stub)]) == ([0, 0, 2], 2)
    assert dv.build_strip_row_fallback([None, None], default_row=0) == ([0, 0], 0)
    assert dv.build_strip_row_fallback([], default_row=0) == ([], 0)

    canvas = np.full((270, 1280, 3), 255, dtype=np.uint8)
    mr_meas = {
        'bar_start': 10,
        'bar_end': 42,
        'is_multirest': True,
        'x_canvas': 100.0,
        'y_canvas': 110.0,
        'w_canvas': 400.0,
        'h_canvas': 40.0,
        'anchors_canvas': [(0.0, 124.0), (1.0, 476.0)],
        'segments_canvas': [],
    }
    dv._draw_playhead_and_progress(
        canvas,
        measure=mr_meas,
        bar_idx=20,
        bar_frac=0.5,
        y_offset=0.0,
        progress_frac=0.4,
    )
    assert np.any(canvas[88:172, 100:500] < 250)
    assert np.all(canvas[:88, :] == 255)


def test_render_full_score_video_scrolls_and_moves_playhead(tmp_path: Path) -> None:
    if FFMPEG is None:
        pytest.skip('ffmpeg unavailable')

    layout, pngs, bars, duration = _make_synthetic_score(
        tmp_path, n_rows=8, include_multirest_bar=True
    )
    audio = _make_sine_mp3(tmp_path / 'mix.mp3', duration=duration)
    out_mp4 = tmp_path / 'full.mp4'
    progress_events: list[dict[str, Any]] = []

    res_path = dv.render_full_score_video(
        layout,
        pngs,
        bars,
        duration,
        audio,
        out_mp4,
        width=1280,
        height=720,
        fps=15,
        on_progress=progress_events.append,
    )
    assert res_path == out_mp4 and out_mp4.is_file()
    info = dv.probe_video_stream(out_mp4)
    assert info is not None
    assert info['width'] == 1280 and info['height'] == 720
    assert info['has_audio'] is True
    assert any(
        ev['phase'] == 'rendering_full_score' and ev['percent'] >= 90 for ev in progress_events
    )

    f_early = _decode_frame_rgb(out_mp4, time_sec=0.2, width=1280, height=720)
    f_late = _decode_frame_rgb(out_mp4, time_sec=duration - 0.3, width=1280, height=720)
    # Bottom progress hairline advances and playhead/scroll change visual pixels cleanly.
    assert int(np.mean(np.abs(f_late.astype(np.int16) - f_early.astype(np.int16)))) >= 1
    assert not np.array_equal(f_early[-2, 100], f_late[-2, 1000])


@pytest.mark.parametrize(
    ('vid_w', 'vid_h', 'tag'),
    [
        (360, 640, 'portrait_9_16'),
        (480, 360, 'sd_4_3'),
    ],
)
def test_render_video_strip_black_pads_mismatched_aspect_ratios(
    tmp_path: Path, vid_w: int, vid_h: int, tag: str
) -> None:
    if FFMPEG is None:
        pytest.skip('ffmpeg unavailable')

    layout, pngs, bars, duration = _make_synthetic_score(tmp_path, n_rows=4)
    src_video = _make_test_mp4(
        tmp_path / f'{tag}.mp4',
        width=vid_w,
        height=vid_h,
        duration=duration,
        color='0x22aa44',
        with_audio=True,
    )
    drums_audio = _make_sine_mp3(tmp_path / 'drums.mp3', duration=duration, freq=660)
    out_mp4 = tmp_path / f'{tag}_strip.mp4'

    dv.render_video_strip_video(
        layout,
        pngs,
        bars,
        duration,
        src_video,
        drums_audio,
        out_mp4,
        audio_track='drums',
        width=1280,
        height=720,
        fps=15,
    )
    info = dv.probe_video_stream(out_mp4)
    assert info is not None
    assert info['width'] == 1280 and info['height'] == 720
    assert info['has_audio'] is True

    frame = _decode_frame_rgb(out_mp4, time_sec=0.5, width=1280, height=720)
    top_zone = frame[:540]
    bot_strip = frame[540:]

    # Left & right letterbox/pillarbox margins in top 75% zone must be pure black (RGB ~ 0).
    assert float(np.mean(top_zone[:, :100])) < 6.0
    assert float(np.mean(top_zone[:, -100:])) < 6.0
    # Centered source video inside top 75% preserves non-black green channel.
    center_patch = top_zone[180:360, 560:720]
    assert float(np.mean(center_patch[:, :, 1])) > 120.0
    # Bottom 25% score strip is predominantly crisp white paper with dark staff/notes.
    assert float(np.mean(bot_strip[20:-10])) > 220.0


def test_render_video_strip_holds_last_row_during_trailing_silence(tmp_path: Path) -> None:
    """Keep last engraved row (no jump to row 0, no playhead) across trimmed trailing bars/audio."""
    if FFMPEG is None:
        pytest.skip('ffmpeg unavailable')

    layout, pngs, bars, active_duration = _make_synthetic_score(tmp_path, n_rows=4)

    # Paint unmistakable high-contrast markers on row 0 (left) vs last row (right) using dark ink.
    with Image.open(pngs[0]) as im0:
        draw0 = ImageDraw.Draw(im0)
        draw0.rectangle([130, 218, 250, 246], fill=(10, 10, 20))
        im0.save(pngs[0])
    last_row_y = 130 + 1 * 210  # page 2, local_i=1 (row_index=3)
    with Image.open(pngs[1]) as im1:
        draw1 = ImageDraw.Draw(im1)
        draw1.rectangle([720, last_row_y + 8, 840, last_row_y + 36], fill=(10, 10, 20))
        im1.save(pngs[1])

    # Append 4 unmapped trailing empty bars (simulating ScoreCraft trim_trailing_empty_bars)
    # plus 0.5s extra audio tail beyond the final bar.
    bar_dur = 0.5
    base_count = len(bars)
    for extra_i in range(4):
        b_num = base_count + extra_i
        bars.append(
            {
                'bar_index': b_num,
                'bar_number': b_num + 1,
                'start_tick': b_num * 1920,
                'duration_ticks': 1920,
                'numerator': 4,
                'denominator': 4,
                'start_seconds': b_num * bar_dur,
                'end_seconds': (b_num + 1) * bar_dur,
                'events': [],
            }
        )
    total_duration = len(bars) * bar_dur + 0.5

    src_video = _make_test_mp4(
        tmp_path / 'clip.mp4',
        width=640,
        height=480,
        duration=total_duration,
        color='0x224488',
        with_audio=True,
    )
    mix_audio = _make_sine_mp3(tmp_path / 'mix.mp3', duration=total_duration, freq=440)
    out_mp4 = tmp_path / 'trailing_strip.mp4'

    dv.render_video_strip_video(
        layout,
        pngs,
        bars,
        total_duration,
        src_video,
        mix_audio,
        out_mp4,
        audio_track='mix',
        width=1280,
        height=720,
        fps=15,
    )

    f_row0 = _decode_frame_rgb(out_mp4, time_sec=0.25, width=1280, height=720)
    f_last_active = _decode_frame_rgb(
        out_mp4, time_sec=active_duration - 0.15, width=1280, height=720
    )
    f_outro_bars = _decode_frame_rgb(
        out_mp4, time_sec=active_duration + 0.8, width=1280, height=720
    )
    f_outro_tail = _decode_frame_rgb(
        out_mp4, time_sec=total_duration - 0.15, width=1280, height=720
    )

    # Bottom strip body (excluding top divider & bottom progress hairline).
    row0_body = f_row0[548:712]
    last_body = f_last_active[548:712]
    for f_outro in (f_outro_bars, f_outro_tail):
        outro_body = f_outro[548:712].astype(np.int16)
        diff_to_last = float(np.mean(np.abs(outro_body - last_body.astype(np.int16))))
        diff_to_row0 = float(np.mean(np.abs(outro_body - row0_body.astype(np.int16))))
        assert diff_to_last < diff_to_row0 * 0.45

        # Right-side marker from last row must be present; left-side marker from row 0 must not.
        right_dark = int(np.sum(np.mean(outro_body[:, 920:1140], axis=2) < 90))
        left_dark = int(np.sum(np.mean(outro_body[:, 140:360], axis=2) < 90))
        assert right_dark > 200
        assert left_dark < right_dark * 0.6

        # Playhead warm-brown hue (R - B) must be absent on unmapped outro frames.
        outro_warm = outro_body[:, :, 0].astype(np.int16) - outro_body[:, :, 2].astype(np.int16)
        assert int(np.max(outro_warm)) < 25

    active_warm = last_body[:, :, 0].astype(np.int16) - last_body[:, :, 2].astype(np.int16)
    assert int(np.max(active_warm)) > 35

    # Bottom progress hairline still advances between active tail and outro tail.
    assert not np.array_equal(f_last_active[-2, 1150], f_outro_tail[-2, 1150])


def test_revise_cli_init_video_and_export_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if FFMPEG is None:
        pytest.skip('ffmpeg unavailable')

    synth_dir = tmp_path / 'synth'
    synth_dir.mkdir(exist_ok=True)
    layout, pngs, bars, duration = _make_synthetic_score(synth_dir, n_rows=4)

    mix_mp3 = _make_sine_mp3(tmp_path / 'mix.mp3', duration=duration)
    drums_mp3 = _make_sine_mp3(tmp_path / 'drums.mp3', duration=duration, freq=520)
    src_vid = _make_test_mp4(tmp_path / 'take.mp4', width=360, height=640, duration=duration)

    pred_json = tmp_path / 'demo.json'
    pred_json.write_text(
        json.dumps(
            {
                'bpm': 120.0,
                'meter': [4, 4],
                'bars': [
                    {
                        'bar_index': b['bar_index'],
                        'numerator': 4,
                        'denominator': 4,
                        'start_seconds': b['start_seconds'],
                        'end_seconds': b['end_seconds'],
                    }
                    for b in bars
                ],
                'events': [],
                'quantized': {'score_bars': [{**b, 'events': []} for b in bars], 'diagnostics': {}},
            }
        ),
        encoding='utf-8',
    )

    ws = tmp_path / 'demo.revision'
    rc_init = revise_cli.main(
        [
            'init',
            str(pred_json),
            '-o',
            str(ws),
            '--audio',
            str(mix_mp3),
            '--drums',
            str(drums_mp3),
            '--video',
            str(src_vid),
            '--title',
            'CLI Demo',
            '--json',
        ]
    )
    assert rc_init == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out['assets']['has_video'] is True
    raw_doc = json.loads((ws / 'raw_prediction.json').read_text(encoding='utf-8'))
    assert raw_doc['revision_meta']['has_video'] is True
    assert raw_doc['revision_meta']['source_video_path'] == str(src_vid.resolve())

    # Also store cached draft copy test via atomic_write_json sanity
    assert dv.resolve_source_video(ws) == src_vid.resolve()

    monkeypatch.setattr(
        dv,
        'ensure_score_png_layout',
        lambda *_a, **_kw: (layout, pngs, bars, duration),
    )

    out_dir = tmp_path / 'exports'
    rc_vid = revise_cli.main(
        [
            'video',
            str(ws),
            '-o',
            str(out_dir),
            '--mode',
            'both',
            '--track',
            'drums',
            '--resolution',
            '720p',
            '--fps',
            '15',
            '--json',
        ]
    )
    assert rc_vid == 0
    vid_out = json.loads(capsys.readouterr().out)
    assert [v['mode'] for v in vid_out['videos']] == ['full_score', 'video_strip']
    for item in vid_out['videos']:
        p = Path(item['path'])
        assert p.is_file() and p.stat().st_size > 1000
        info = dv.probe_video_stream(p)
        assert info is not None and info['width'] == 1280 and info['height'] == 720
        assert info['has_audio'] is True
    atomic_write_json(tmp_path / 'done.json', vid_out)
