"""Unit, schema, feature, preset, adapter, and CLI tests for standalone `scorecraft`."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

from autodrum.cli import main as cli_main
from rhythmquant import BarSpan, Event, QuantizeConfig, quantize_song
from scorecraft import (
    CANONICAL_9_MAP,
    EXTENDED_PERCUSSION_KIT,
    MUSESCORE_VERSION,
    MUSICXML_VALIDATOR,
    STANDARD_PERCUSSION_KIT,
    EngraveConfig,
    MuseScoreInstallError,
    RenderReport,
    ScoreBar,
    ScoreMetadata,
    ScoreNote,
    SwingSpec,
    bars_from_dicts,
    bars_from_quantized_bars,
    build_musicxml,
    compose_score_thumbnail,
    compute_auto_system_breaks,
    engrave_quantize_result,
    ensure_musescore,
    find_cached_musescore,
    find_musescore,
    from_rhythmquant,
    get_scorecraft_backend,
    pitched_profile,
    read_midi_meta,
    read_midi_notes,
    render_with_musescore,
    validate_musicxml,
    validate_musicxml_bytes,
    warmup_scorecraft,
    write_midi,
    write_mxl,
    write_score_bundle,
)
from scorecraft.midi import TEMPO_MAP_TOLERANCE_SECONDS, seconds_converter
from tests.test_drumunet import _save_dummy_drumunet_ckpt, _tiny_cfg


def test_scorecraft_is_standalone_with_zero_heavy_imports() -> None:
    src_root = str(Path(__file__).resolve().parent.parent / 'src')
    proc = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import sys, scorecraft\n'
                "for mod in ('torch', 'pydantic', 'numba', 'drumunet', 'bardecoder', "
                "'rhythmquant', 'lxml'):\n"
                '    assert mod not in sys.modules, f"{mod} unexpectedly imported"\n'
            ),
        ],
        env={**os.environ, 'PYTHONPATH': src_root},
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_scorecraft_percussion_beams_tuplets_multirest_mxl_and_xsd(tmp_path: Path) -> None:
    # Build bars exercising: leading 2-bar rest, 9 canonical classes, 16th beams,
    # T8 triplets with rest in beat, flam + double_stroke, interior 2-bar rest, 6/8, 5/8, 5/4
    bars = [
        ScoreBar(1, 0, 1920, 4, 4, ()),
        ScoreBar(2, 1920, 1920, 4, 4, ()),
        ScoreBar(
            3,
            3840,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'kick'),
                ScoreNote(0, 'crash'),
                ScoreNote(120, 'hihat_closed'),
                ScoreNote(240, 'snare', flam=True),
                ScoreNote(360, 'hihat_open'),
                ScoreNote(480, 'side_stick', double_stroke=True),
                ScoreNote(640, 'tom_high_or_mid'),
                # Leave 800..960 empty inside T8 triplet beat to test balanced tuplet bracket
                ScoreNote(960, 'ride_or_bell'),
                ScoreNote(1200, 'tom_floor'),
                ScoreNote(1440, 'kick'),
                ScoreNote(1520, 'snare'),
                ScoreNote(1600, 'hihat_closed'),
            ),
        ),
        ScoreBar(4, 5760, 1920, 4, 4, ()),
        ScoreBar(5, 7680, 1920, 4, 4, ()),
        ScoreBar(
            6,
            9600,
            1440,
            6,
            8,
            (
                ScoreNote(0, 'kick'),
                ScoreNote(240, 'hihat_closed'),
                ScoreNote(480, 'hihat_closed'),
                ScoreNote(720, 'snare'),
                ScoreNote(960, 'hihat_open'),
                ScoreNote(1200, 'ride_or_bell'),
            ),
        ),
        ScoreBar(
            7,
            11040,
            1200,
            5,
            8,
            (
                ScoreNote(0, 'kick'),
                ScoreNote(240, 'hihat_closed'),
                ScoreNote(480, 'snare'),
                ScoreNote(720, 'hihat_closed'),
                ScoreNote(960, 'tom_floor'),
            ),
        ),
        ScoreBar(8, 12240, 2400, 5, 4, ()),
    ]

    xml_path = tmp_path / 'complex.musicxml'
    build_musicxml(
        xml_path,
        bars,
        ScoreMetadata(title='Complex Drums', artist='ScoreCraft', bpm=124.0),
        swing=SwingSpec(mode='NONE', swing8_feel_ratio=2.0 / 3.0),
        config=EngraveConfig(trim_trailing_empty_bars=False),
    )
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors
    assert rep.validator == MUSICXML_VALIDATOR

    root = ET.parse(xml_path).getroot()
    # Intro + interior multi-rest collapsed cleanly
    mr_nodes = root.findall('.//measure-style/multiple-rest')
    assert [int(n.text or '0') for n in mr_nodes] == [2, 2]
    # Zero first-system indent for unlabeled single drum staff + unified tempo/swing direction
    assert root.findtext('./defaults/system-layout/system-margins/left-margin') == '0'
    m1 = root.find('./part/measure[@number="1"]')
    assert m1 is not None and m1.find('print') is None
    m1_dirs = m1.findall('direction')
    assert len(m1_dirs) == 1
    words_el = m1_dirs[0].find('./direction-type/words')
    assert words_el is not None and words_el.text == 'Swing 8ths'
    assert 'relative-x' not in words_el.attrib
    assert m1_dirs[0].find('./direction-type/metronome/per-minute') is not None
    assert m1_dirs[0].find('./sound[@tempo]/swing/swing-type') is not None

    sw8_xml = tmp_path / 'sw8.musicxml'
    build_musicxml(
        sw8_xml,
        bars[:4],
        ScoreMetadata(title='Swing 8', artist='ScoreCraft', bpm=120.0),
        swing=SwingSpec(mode='SW8', playback_ratio=2.0 / 3.0, swing8_feel_ratio=2.0 / 3.0),
        config=EngraveConfig(trim_trailing_empty_bars=False),
    )
    sw8_rep = validate_musicxml(sw8_xml, strict_xsd=True)
    assert sw8_rep.valid is True, sw8_rep.errors
    sw8_root = ET.parse(sw8_xml).getroot()
    assert (
        sw8_root.findtext('./part/measure[@number="1"]/direction/sound/swing/swing-type')
        == 'eighth'
    )
    assert (
        sw8_root.findtext('./part/measure[@number="1"]/direction/direction-type/words')
        == 'Swing 8ths'
    )
    assert m1_dirs[0].findtext('./sound/swing/swing-type') == 'eighth'
    assert m1_dirs[0].findtext('./sound/swing/first') == '2'
    assert m1_dirs[0].findtext('./sound/swing/second') == '1'
    # Beams, matched tuplet brackets, grace flam, and whole-bar rest in 5/4
    assert len(root.findall('.//beam')) >= 6
    tuplet_types = [t.get('type') for t in root.findall('.//notations/tuplet')]
    assert 'start' in tuplet_types and tuplet_types.count('start') == tuplet_types.count('stop')
    assert root.find('.//grace[@slash="yes"]') is not None
    assert root.find('.//ornaments/tremolo') is not None
    assert root.find('./part/measure[@number="8"]/note/rest[@measure="yes"]') is not None

    # MXL archive packaging
    mxl_path = write_mxl(xml_path, tmp_path / 'complex.mxl')
    with zipfile.ZipFile(mxl_path, 'r') as zf:
        names = set(zf.namelist())
        assert {'META-INF/container.xml', 'score.musicxml'} <= names


def test_scorecraft_pitched_profile_and_tempo_mapped_midi(tmp_path: Path) -> None:
    profile = pitched_profile(['C4', 'F#4', 'Bb3'], name='piano_trio', part_name='Piano')
    bars = [
        ScoreBar(
            1,
            0,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'C4', velocity=100),
                ScoreNote(0, 'F#4', velocity=95),
                ScoreNote(480, 'Bb3'),
            ),
            start_seconds=0.0,
            end_seconds=2.0,  # 120 BPM
        ),
        ScoreBar(
            2,
            1920,
            1920,
            4,
            4,
            (ScoreNote(0, 'C4'), ScoreNote(960, 'F#4')),
            start_seconds=2.0,
            end_seconds=4.5,  # 96 BPM tempo step
        ),
    ]
    artifacts = write_score_bundle(
        tmp_path / 'pitched',
        bars,
        metadata=ScoreMetadata(title='Pitched Trio', bpm=120.0),
        profile=profile,
        config=EngraveConfig(midi_tempo_map=True),
        export_mxl=True,
    )
    assert artifacts.validation.valid is True, artifacts.validation.errors
    assert artifacts.mxl is not None and artifacts.mxl.is_file()

    root = ET.parse(artifacts.musicxml).getroot()
    assert root.findtext('.//clef/sign') == 'G'
    assert root.find('.//pitch/alter') is not None
    assert root.find('./defaults/system-layout') is None

    tempos, _tsigs, _tpb = read_midi_meta(artifacts.midi)
    assert len(tempos) == 2
    notes = read_midi_notes(artifacts.midi, channel=0)
    assert [n[1] for n in notes] == [60, 66, 58, 60, 66]


def _timed_bars(lengths: list[float]) -> list[ScoreBar]:
    starts = np.concatenate([[0.0], np.cumsum(lengths)])
    return [
        ScoreBar(
            i + 1, i * 1920, 1920, 4, 4, (ScoreNote(960, 'snare'),),
            start_seconds=float(starts[i]), end_seconds=float(starts[i + 1]),
        )
        for i in range(len(lengths))
    ]


def _bar_line_errors(path: Path, bars: list[ScoreBar]) -> np.ndarray:
    tempos, _sigs, tpq = read_midi_meta(path)
    to_seconds = seconds_converter(tempos, tpq)
    return np.array([to_seconds(bar.start_tick) - bar.start_seconds for bar in bars])


def test_tempo_mapped_midi_keeps_bar_lines_on_the_recording(tmp_path: Path) -> None:
    # A 320 BPM lead-in bar; bars 0.24 BPM slower than the score tempo, which the earlier 0.5 BPM
    # update threshold ignored while the drift added up; then a jump to 92 BPM.
    bars = _timed_bars([0.75] + [2.004] * 30 + [2.6] * 4)
    mapped = write_midi(tmp_path / 'mapped.mid', bars, 120.0)
    assert np.abs(_bar_line_errors(mapped, bars)).max() <= TEMPO_MAP_TOLERANCE_SECONDS
    assert [tick for tick, _us in read_midi_meta(mapped)[0]] == [0, 1920, 31 * 1920]
    middles = [(bar.start_seconds + bar.end_seconds) / 2 for bar in bars]
    assert np.allclose([t for t, _n, _v in read_midi_notes(mapped)], middles, atol=1e-3)

    fixed = write_midi(tmp_path / 'fixed.mid', bars, 120.0, tempo_map=False)
    assert read_midi_meta(fixed)[0] == [(0, 500_000)]
    assert _bar_line_errors(fixed, bars)[-1] == pytest.approx(-0.67, abs=1e-3)

    # Bar lines wobbling a couple of milliseconds around 120 BPM keep a single tempo.
    jitter = _timed_bars([2.002, 1.998, 2.001, 1.999] * 6)
    assert read_midi_meta(write_midi(tmp_path / 'jitter.mid', jitter, 120.0))[0] == [(0, 500_000)]

    # Four beats in 0.3 s would need 800 BPM; the bar stays at 400 and the next one catches up.
    short = _timed_bars([0.3] + [2.0] * 6)
    errors = _bar_line_errors(write_midi(tmp_path / 'short.mid', short, 120.0), short)
    assert errors[1] == pytest.approx(0.3, abs=1e-3)
    assert np.abs(errors[2:]).max() <= TEMPO_MAP_TOLERANCE_SECONDS


def test_rhythmquant_dual_engrave_and_legacy_adapters_and_cli(tmp_path: Path) -> None:
    bars = [BarSpan(i * 2.0, (i + 1) * 2.0, 4, 4, i) for i in range(10)]
    sw_events: list[Event] = []
    for bi in range(10):
        b0 = bi * 2.0
        for beat in range(4):
            tq = b0 + beat * 0.5
            for off in (0.0, 0.25 * 0.625, 0.25, 0.25 * 1.625):
                sw_events.append(Event(tq + off, 'hihat_closed', 0.9, 100))
    res = quantize_song(sw_events, bars, QuantizeConfig(detect_swing16=True))

    artifacts = engrave_quantize_result(
        tmp_path / 'rq_bundle',
        res,
        metadata=ScoreMetadata(title='Swing 16 Test', artist='AutoDrum', bpm=120.0),
        export_mxl=True,
    )
    assert artifacts.validation.valid is True, artifacts.validation.errors
    assert artifacts.mxl is not None and artifacts.mxl.is_file()

    root = ET.parse(artifacts.musicxml).getroot()
    assert root.findtext('.//direction-type/words') == 'Swing 16ths'
    assert root.findtext('.//sound/swing/swing-type') == '16th'

    # Playback MIDI preserves swung offbeat timing (~0.156s -> 150 ticks) while score uses 120/360
    midi_notes = read_midi_notes(artifacts.midi, channel=9)
    assert any(abs(t - 0.15625) < 1e-3 for t, _n, _v in midi_notes)

    # Adapter round-trip helpers
    sb_q, pb_q, sw_q = from_rhythmquant(res)
    assert len(sb_q) == 10 and len(pb_q) == 10 and sw_q.mode == 'SW16'
    assert len(bars_from_quantized_bars(res.score_bars)) == 10
    dict_bars = bars_from_dicts(
        [{'bar_number': 1, 'duration_ticks': 1920, 'notes': [{'bar_tick': 0, 'label': 'kick'}]}]
    )
    assert dict_bars[0].notes[0].label == 'kick'
    mid_p = write_midi(tmp_path / 'direct.mid', dict_bars, 120.0, profile=STANDARD_PERCUSSION_KIT)
    assert mid_p.stat().st_size > 0

    # CLI --score-dir --mxl end-to-end
    cfg = _tiny_cfg()
    ckpt = tmp_path / 'cli_sc.pt'
    _save_dummy_drumunet_ckpt(ckpt, cfg, seed=9)
    mel_path = tmp_path / 'mel.npy'
    np.save(
        mel_path,
        np.random.default_rng(13).normal(-28.0, 4.0, size=(3, 128, 480)).astype(np.float32),
    )
    bars_path = tmp_path / 'bars.json'
    bars_path.write_text(
        json.dumps(
            [{'start_seconds': 0.1, 'end_seconds': 1.2}, {'start_seconds': 1.2, 'end_seconds': 2.4}]
        ),
        encoding='utf-8',
    )
    score_dir = tmp_path / 'cli_scores'
    cli_main(
        [
            '--mel',
            str(mel_path),
            '--bars',
            str(bars_path),
            '--weights',
            str(ckpt),
            '--device',
            'cpu',
            '--precision',
            'fp32',
            '--mxl',
            '-o',
            str(score_dir),
        ]
    )
    doc = json.loads((score_dir / 'mel.json').read_text(encoding='utf-8'))
    assert doc['score']['validation']['valid'] is True
    assert Path(doc['score']['mxl']) == score_dir / 'mel.mxl' and (score_dir / 'mel.mxl').is_file()


def test_cli_non_grid_branch_infers_tempo_and_keeps_bar_meter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import drumunet.model as model_mod

    cfg = _tiny_cfg()
    ckpt = tmp_path / 'cli_tempo.pt'
    _save_dummy_drumunet_ckpt(ckpt, cfg, seed=9)
    mel_path = tmp_path / 'mel.npy'
    np.save(
        mel_path,
        np.random.default_rng(29).normal(-28.0, 4.0, size=(3, 128, 760)).astype(np.float32),
    )
    # Two 3/4 bars of 1.8 s -> 100 BPM; the non-grid branch must not fall back to 120 BPM.
    bars_path = tmp_path / 'bars_34.json'
    bars_path.write_text(
        json.dumps(
            [
                {'start_seconds': 0.2, 'end_seconds': 2.0, 'numerator': 3, 'denominator': 4},
                {'start_seconds': 2.0, 'end_seconds': 3.8, 'numerator': 3, 'denominator': 4},
            ]
        ),
        encoding='utf-8',
    )
    decoded_meters: list[set[tuple[int, int]]] = []
    orig_infer = model_mod.DrumUNet.infer_song_bars

    def _spy_infer(self, h1, h2, p2_tf, b1, bars, *args, **kwargs):  # type: ignore[no-untyped-def]
        decoded_meters.append({(int(b['numerator']), int(b['denominator'])) for b in bars})
        return orig_infer(self, h1, h2, p2_tf, b1, bars, *args, **kwargs)

    monkeypatch.setattr(model_mod.DrumUNet, 'infer_song_bars', _spy_infer)
    score_dir = tmp_path / 'tempo_scores'
    cli_main(
        [
            '--mel',
            str(mel_path),
            '--bars',
            str(bars_path),
            '--weights',
            str(ckpt),
            '--device',
            'cpu',
            '--precision',
            'fp32',
            '-o',
            str(score_dir),
        ]
    )
    doc = json.loads((score_dir / 'mel.json').read_text(encoding='utf-8'))
    assert decoded_meters == [{(3, 4)}]
    xml = Path(doc['score']['musicxml']).read_text(encoding='utf-8')
    assert '<beats>3</beats>' in xml and '<beat-type>4</beat-type>' in xml
    assert '<sound tempo="100.000"' in xml
    tempo_events, time_sigs, _division = read_midi_meta(Path(doc['score']['midi']))
    assert tempo_events[0][1] == 600000
    assert time_sigs[0][1:] == (3, 4)


def test_find_musescore_and_missing_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.render as render_mod

    monkeypatch.setattr(render_mod.sys, 'platform', 'win32')
    monkeypatch.setattr(render_mod.shutil, 'which', lambda _name: None)
    prog_files = tmp_path / 'ProgramFiles'
    ms4 = prog_files / 'MuseScore 4' / 'bin' / 'MuseScore4.exe'
    ms4.parent.mkdir(parents=True)
    ms4.write_bytes(b'MZ')
    monkeypatch.setenv('ProgramFiles', str(prog_files))
    monkeypatch.delenv('ProgramFiles(x86)', raising=False)
    monkeypatch.delenv('LOCALAPPDATA', raising=False)
    assert find_musescore() == str(ms4)

    monkeypatch.setattr(render_mod, 'find_musescore', lambda: None)
    rep = render_with_musescore(
        tmp_path / 'missing.musicxml', tmp_path / 'out', allow_download=False
    )
    assert rep.available is False and rep.error == 'MuseScore not installed'


def test_render_with_musescore_collects_multipage_pngs_and_cleans_stale_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from PIL import Image

    import scorecraft.render as render_mod

    xml_path = tmp_path / 'score.musicxml'
    build_musicxml(xml_path, [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'kick'),))])
    out_dir = tmp_path / 'out'
    out_dir.mkdir(parents=True)
    stale_png = out_dir / 'score-99.png'
    stale_png.write_bytes(b'\x89PNG\r\n\x1a\nstale')
    stale_thumb = out_dir / 'score-thumbnail.png'
    stale_thumb.write_bytes(b'stale')

    monkeypatch.setattr(render_mod, 'find_musescore', lambda: '/usr/bin/mscore')
    batch_calls: list[list[str]] = []
    batch_out_suffixes: list[str] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        assert '-j' in cmd
        batch_calls.append(list(cmd))
        job = json.loads(Path(cmd[cmd.index('-j') + 1]).read_text(encoding='utf-8'))
        outs = [Path(p) for p in job[0]['out']]
        batch_out_suffixes.extend(p.suffix for p in outs)
        for out_arg in outs:
            if out_arg.suffix == '.pdf':
                out_arg.write_bytes(b'%PDF-1.4\n')
            elif out_arg.suffix == '.png':
                for idx in range(1, 11):
                    page_img = Image.new('RGBA', (40, 60), (0, 0, 0, 0))
                    page_img.putpixel((20, 30), (15, 20, 25, 255))
                    page_img.save(out_arg.parent / f'score-{idx}.png', format='PNG')
            elif out_arg.suffix == '.mscz':
                out_arg.write_bytes(b'PK\x03\x04mscz')
        raise subprocess.CalledProcessError(returncode=-6, cmd=cmd, stderr='mutex aborted')

    monkeypatch.setattr(render_mod.subprocess, 'run', fake_run)
    rep = render_with_musescore(
        xml_path, out_dir, png_dpi=150, thumbnail_page_width=40, thumbnail_max_cols=3
    )

    assert not stale_png.exists()
    assert rep.available is True
    assert rep.error is None
    assert rep.roundtrip is None
    assert len(batch_calls) == 1
    assert '-S' in batch_calls[0]
    assert '-r' in batch_calls[0] and batch_calls[0][batch_calls[0].index('-r') + 1] == '150'
    assert batch_out_suffixes == ['.pdf', '.png', '.mscz']
    assert any('batch exited -6' in w for w in rep.warnings)
    assert Path(rep.outputs['png']).name == 'score-1.png'
    assert Path(rep.outputs['thumbnail']).name == 'score-thumbnail.png'
    assert [Path(p).name for p in rep.pages['png']] == [f'score-{i}.png' for i in range(1, 11)]
    assert rep.to_dict()['pages']['png'] == list(rep.pages['png'])
    with Image.open(rep.outputs['thumbnail']) as thumb_img:
        assert thumb_img.size == (24 * 2 + 3 * 40 + 2 * 18, 24 * 2 + 4 * 60 + 3 * 18)
        assert thumb_img.getpixel((26, 26)) == (255, 255, 255)


def test_scorecraft_warmup_and_backend_and_xml_escaping(tmp_path: Path) -> None:
    assert get_scorecraft_backend() == 'lxml'
    assert warmup_scorecraft() == 'lxml'

    bars = [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'C4'), ScoreNote(480, 'C4')))]
    meta = ScoreMetadata(
        title='Rock & Roll "Live" <2026>',
        artist='AC/DC & Co > All',
        software='AutoDrum <v2 & "fast">',
        bpm=120.0,
    )
    prof = pitched_profile(['C4'], part_name='Drums & "Perc" <1>')
    xml_path = tmp_path / 'escaped.musicxml'
    build_musicxml(
        xml_path,
        bars,
        meta,
        profile=prof,
        config=EngraveConfig(title_font_family='Edwin & "Serif"'),
    )
    raw = xml_path.read_bytes()
    rep_strict = validate_musicxml_bytes(raw, strict_xsd=True)
    rep_fast = validate_musicxml_bytes(raw, strict_xsd=False)
    assert rep_strict.valid is True, rep_strict.errors
    assert rep_fast.valid is True, rep_fast.errors

    root = ET.parse(xml_path).getroot()
    assert root.findtext('./work/work-title') == meta.title
    assert root.findtext('./identification/creator') == meta.artist
    assert root.findtext('./identification/encoding/software') == meta.software
    assert root.findtext('./part-list/score-part/part-name') == prof.part_name

    # Structural error detection parity via validate_musicxml_bytes
    assert validate_musicxml_bytes(b'<broken', strict_xsd=False).valid is False
    bad_dur = raw.replace(b'<duration>480</duration>', b'<duration>240</duration>', 1)
    rep_bad_dur = validate_musicxml_bytes(bad_dur, strict_xsd=False)
    assert rep_bad_dur.valid is False and rep_bad_dur.validator == 'structural-precheck'
    bad_tup = raw.replace(
        b'<staff>1</staff>',
        b'<staff>1</staff>\n        <notations><tuplet type="start"/></notations>',
        1,
    )
    rep_bad_tup = validate_musicxml_bytes(bad_tup, strict_xsd=False)
    assert rep_bad_tup.valid is False and 'unbalanced tuplet' in rep_bad_tup.errors[0]


def test_render_with_musescore_batch_partial_fallback_roundtrip_and_linux_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from PIL import Image

    import scorecraft.render as render_mod

    xml_path = tmp_path / 'score.musicxml'
    build_musicxml(xml_path, [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'kick'),))])
    out_dir = tmp_path / 'out_fallback'
    monkeypatch.setattr(render_mod, 'find_musescore', lambda: '/usr/bin/mscore')
    monkeypatch.setattr(render_mod.sys, 'platform', 'linux')
    monkeypatch.delenv('DISPLAY', raising=False)
    monkeypatch.delenv('WAYLAND_DISPLAY', raising=False)
    monkeypatch.delenv('QT_QPA_PLATFORM', raising=False)

    calls: list[list[str]] = []
    envs: list[dict[str, str] | None] = []
    stdins: list[object] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        envs.append(kwargs.get('env'))  # type: ignore[arg-type]
        stdins.append(kwargs.get('stdin'))
        if '-j' in cmd:
            job = json.loads(Path(cmd[cmd.index('-j') + 1]).read_text(encoding='utf-8'))
            for out_arg in [Path(p) for p in job[0]['out']]:
                if out_arg.suffix == '.pdf':
                    out_arg.write_bytes(b'%PDF-1.4\n')
                elif out_arg.suffix == '.png':
                    page_img = Image.new('RGB', (40, 60), (255, 255, 255))
                    page_img.save(out_arg.parent / 'score-1.png', format='PNG')
            raise subprocess.CalledProcessError(returncode=-10, cmd=cmd, stderr='bus error on mscz')
        out_arg = Path(cmd[cmd.index('-o') + 1])
        if out_arg.suffix == '.mscz':
            out_arg.write_bytes(b'PK\x03\x04mscz')
        elif out_arg.name == 'roundtrip.musicxml':
            out_arg.write_text(xml_path.read_text(encoding='utf-8'), encoding='utf-8')
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(render_mod.subprocess, 'run', fake_run)
    rep = render_with_musescore(
        xml_path,
        out_dir,
        export_thumbnail=False,
        verify_roundtrip=True,
    )

    assert rep.available is True
    assert rep.error is None
    assert set(rep.outputs) == {'mscz', 'pdf', 'png'}
    assert rep.roundtrip is not None and rep.roundtrip['valid'] is True
    assert any('batch exited -10' in w for w in rep.warnings)
    # 1 batch (-j) + 1 fallback (-o score.mscz) + 1 roundtrip (-o roundtrip.musicxml)
    assert len(calls) == 3
    assert Path(calls[1][calls[1].index('-o') + 1]).suffix == '.mscz'
    assert calls[2][calls[2].index('-o') + 1].endswith('roundtrip.musicxml')
    assert all(e is not None and e.get('QT_QPA_PLATFORM') == 'offscreen' for e in envs)
    assert all(s is subprocess.DEVNULL for s in stdins)


def test_render_with_musescore_recovers_flaky_fallback_on_sequential_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import threading

    from PIL import Image

    import scorecraft.render as render_mod

    xml_path = tmp_path / 'score.musicxml'
    build_musicxml(xml_path, [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'kick'),))])
    out_dir = tmp_path / 'out_retry'
    monkeypatch.setattr(render_mod, 'find_musescore', lambda: '/usr/bin/mscore')

    lock = threading.Lock()
    mscz_attempts = 0

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal mscz_attempts
        if '-j' in cmd:
            job = json.loads(Path(cmd[cmd.index('-j') + 1]).read_text(encoding='utf-8'))
            pdf_out = next(Path(p) for p in job[0]['out'] if str(p).endswith('.pdf'))
            pdf_out.write_bytes(b'%PDF-1.4\n')
            raise subprocess.CalledProcessError(returncode=-11, cmd=cmd, stderr='batch segfault')
        out_arg = Path(cmd[cmd.index('-o') + 1])
        if out_arg.suffix == '.png':
            page_img = Image.new('RGB', (40, 60), (255, 255, 255))
            page_img.save(out_arg.parent / 'score-1.png', format='PNG')
            return subprocess.CompletedProcess(cmd, 0)
        if out_arg.suffix == '.mscz':
            with lock:
                mscz_attempts += 1
                attempt = mscz_attempts
            if attempt == 1:
                raise subprocess.CalledProcessError(returncode=-11, cmd=cmd, stderr='first abort')
            out_arg.write_bytes(b'PK\x03\x04mscz')
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(render_mod.subprocess, 'run', fake_run)
    rep = render_with_musescore(xml_path, out_dir, export_thumbnail=False)

    assert rep.available is True
    assert rep.error is None
    assert set(rep.outputs) == {'mscz', 'pdf', 'png'}
    assert mscz_attempts == 2
    assert 'mscz recovered on retry' in rep.warnings


def test_compose_score_thumbnail_grid_and_vertical_layouts(tmp_path: Path) -> None:
    from PIL import Image

    pages: list[Path] = []
    for idx in range(4):
        p = tmp_path / f'p{idx + 1}.png'
        img = Image.new('RGBA', (100, 150), (0, 0, 0, 0))
        img.putpixel((10, 10), (0, 0, 0, 255))
        img.save(p, format='PNG')
        pages.append(p)

    # 1 page -> 1x1
    t1 = compose_score_thumbnail(pages[:1], tmp_path / 't1.png', page_width=100, padding=10, gap=8)
    with Image.open(t1) as im1:
        assert im1.size == (120, 170)
        assert im1.getpixel((12, 12)) == (255, 255, 255)

    # 3 pages grid -> 3x1
    t3 = compose_score_thumbnail(pages[:3], tmp_path / 't3.png', page_width=100, padding=10, gap=8)
    with Image.open(t3) as im3:
        assert im3.size == (10 * 2 + 3 * 100 + 2 * 8, 10 * 2 + 150)

    # 4 pages grid -> 2x2
    t4 = compose_score_thumbnail(pages, tmp_path / 't4.png', page_width=100, padding=10, gap=8)
    with Image.open(t4) as im4:
        assert im4.size == (10 * 2 + 2 * 100 + 8, 10 * 2 + 2 * 150 + 8)

    # 3 pages vertical -> 1x3
    tv = compose_score_thumbnail(
        pages[:3], tmp_path / 'tv.png', layout='vertical', page_width=100, padding=10, gap=8
    )
    with Image.open(tv) as imv:
        assert imv.size == (10 * 2 + 100, 10 * 2 + 3 * 150 + 2 * 8)


def test_render_with_musescore_disables_first_indent_only_when_part_name_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.render as render_mod

    monkeypatch.setattr(render_mod, 'find_musescore', lambda: '/usr/bin/mscore')
    captured_styles: list[str] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if '-S' in cmd:
            captured_styles.append(Path(cmd[cmd.index('-S') + 1]).read_text(encoding='utf-8'))
        out_arg = Path(cmd[cmd.index('-o') + 1])
        out_arg.write_bytes(b'%PDF-1.4\n')
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(render_mod.subprocess, 'run', fake_run)

    drum_xml = tmp_path / 'drums.musicxml'
    build_musicxml(drum_xml, [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'kick'),))])
    piano_xml = tmp_path / 'piano.musicxml'
    build_musicxml(
        piano_xml,
        [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'C4'),))],
        profile=pitched_profile(['C4'], part_name='Piano'),
    )

    render_with_musescore(
        drum_xml, tmp_path / 'out_drums', formats=('pdf',), export_thumbnail=False
    )
    render_with_musescore(
        piano_xml, tmp_path / 'out_piano', formats=('pdf',), export_thumbnail=False
    )

    assert len(captured_styles) == 2
    indent_tag = '<enableIndentationOnFirstSystem>0</enableIndentationOnFirstSystem>'
    assert indent_tag in captured_styles[0]
    assert indent_tag not in captured_styles[1]


def test_triplet_half_beat_boundary_zero_orphan_time_modification(tmp_path: Path) -> None:
    bars = [
        ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(400, 'kick'),)),
        ScoreBar(
            2,
            1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'snare'),
                ScoreNote(80, 'snare'),
                ScoreNote(160, 'snare'),
                ScoreNote(400, 'snare'),
            ),
        ),
        ScoreBar(
            3,
            3840,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'snare'),
                ScoreNote(80, 'snare'),
                ScoreNote(320, 'snare'),
            ),
        ),
        ScoreBar(
            4,
            5760,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'snare'),
                ScoreNote(160, 'snare'),
                ScoreNote(320, 'snare'),
            ),
        ),
    ]
    xml_path = tmp_path / 'triplet_boundary.musicxml'
    build_musicxml(xml_path, bars, ScoreMetadata(title='Triplet Boundary'))
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    for measure in root.findall('./part/measure'):
        in_tuplet = False
        for note in measure.findall('note'):
            if note.find('chord') is not None or note.find('grace') is not None:
                continue
            tuplet_types = [t.attrib.get('type') for t in note.findall('./notations/tuplet')]
            if 'start' in tuplet_types:
                assert not in_tuplet
                in_tuplet = True
            if note.find('time-modification') is not None:
                assert in_tuplet, f'Orphan time-modification in bar {measure.attrib["number"]}'
            if 'stop' in tuplet_types:
                assert in_tuplet
                in_tuplet = False
        assert not in_tuplet

    # Bar 1 beat 0: note at tick 400 -> leading rest is [240 (eighth), 160 (T8)], zero 40-tick 32nd
    bar1_rests = [
        int(n.findtext('duration') or '0')
        for n in root.findall('./part/measure[@number="1"]/note')
        if n.find('rest') is not None
    ]
    assert bar1_rests[:2] == [240, 160]
    assert 40 not in bar1_rests

    # Bar 4 keeps standard 3-note 480-tick triplet with single start/stop pair
    bar4_tuplets = [
        t.attrib.get('type') for t in root.findall('./part/measure[@number="4"]//tuplet')
    ]
    assert bar4_tuplets == ['start', 'stop']


def test_shuffle_and_subbeat_beam_hook_direction(tmp_path: Path) -> None:
    bars = [
        ScoreBar(
            1,
            0,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'hihat_closed'),
                ScoreNote(160, 'hihat_closed'),
                ScoreNote(240, 'hihat_closed'),
                ScoreNote(400, 'hihat_closed'),
            ),
        )
    ]
    xml_path = tmp_path / 'shuffle_hooks.musicxml'
    build_musicxml(xml_path, bars)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    notes = [
        n
        for n in root.findall('./part/measure[@number="1"]/note')
        if n.find('rest') is None and n.find('chord') is None
    ]
    level2_hooks = [
        next((b.text for b in n.findall('beam') if b.attrib.get('number') == '2'), None)
        for n in notes
    ]
    assert level2_hooks == [None, 'backward hook', None, 'backward hook']


def test_omit_empty_secondary_voice_and_legacy_override(tmp_path: Path) -> None:
    bars = [
        ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'snare'),)),
        ScoreBar(2, 1920, 1920, 4, 4, (ScoreNote(0, 'kick'),)),
        ScoreBar(3, 3840, 1920, 4, 4, ()),
    ]
    xml_clean = tmp_path / 'clean_voices.musicxml'
    build_musicxml(xml_clean, bars, config=EngraveConfig(trim_trailing_empty_bars=False))
    rep_clean = validate_musicxml(xml_clean, strict_xsd=True)
    assert rep_clean.valid is True, rep_clean.errors

    root = ET.parse(xml_clean).getroot()
    assert [n.findtext('voice') for n in root.findall('./part/measure[@number="1"]/note')] == [
        '1',
        '1',
        '1',
    ]
    assert [n.findtext('voice') for n in root.findall('./part/measure[@number="2"]/note')] == [
        '2',
        '2',
        '2',
    ]
    assert [n.findtext('voice') for n in root.findall('./part/measure[@number="3"]/note')] == ['1']

    xml_both = tmp_path / 'both_voices.musicxml'
    build_musicxml(
        xml_both,
        bars,
        config=EngraveConfig(omit_empty_secondary_voice=False, trim_trailing_empty_bars=False),
    )
    rep_both = validate_musicxml(xml_both, strict_xsd=True)
    assert rep_both.valid is True, rep_both.errors
    root_both = ET.parse(xml_both).getroot()
    assert {n.findtext('voice') for n in root_both.findall('./part/measure[@number="1"]/note')} == {
        '1',
        '2',
    }
    assert {n.findtext('voice') for n in root_both.findall('./part/measure[@number="3"]/note')} == {
        '1',
        '2',
    }


def test_half_rest_consolidation_respects_bar_center(tmp_path: Path) -> None:
    bars = [
        ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(960, 'snare'),)),
        ScoreBar(2, 1920, 1920, 4, 4, (ScoreNote(0, 'snare'),)),
        ScoreBar(3, 3840, 1920, 4, 4, (ScoreNote(0, 'snare'), ScoreNote(1440, 'snare'))),
    ]
    xml_path = tmp_path / 'half_rests.musicxml'
    build_musicxml(xml_path, bars)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()

    def _rest_types(bar_num: int) -> list[str | None]:
        return [
            n.findtext('type')
            for n in root.findall(f'./part/measure[@number="{bar_num}"]/note')
            if n.find('rest') is not None
        ]

    # Beats 1-2 empty -> single half rest; Beat 3 has snare(480); Beat 4 quarter rest
    assert _rest_types(1) == ['half', 'quarter']
    # Beat 1 has snare(480), Beat 2 quarter rest, Beats 3-4 empty -> single half rest
    assert _rest_types(2) == ['quarter', 'half']
    # Beats 2-3 empty across center (480..1440) -> two separate quarter rests; Beat 4 is snare(480)
    assert _rest_types(3) == ['quarter', 'quarter']


def test_midi_fast_roll_same_pitch_no_overlap(tmp_path: Path) -> None:
    import mido

    bars = [
        ScoreBar(
            1,
            0,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'snare', duration_ticks=60),
                ScoreNote(30, 'snare', duration_ticks=60),
                ScoreNote(60, 'snare', duration_ticks=60),
            ),
        )
    ]
    mid_path = write_midi(tmp_path / 'fast_roll.mid', bars, 120.0, profile=STANDARD_PERCUSSION_KIT)
    mf = mido.MidiFile(mid_path)
    abs_tick = 0
    active_count = 0
    on_ticks: list[int] = []
    for msg in mf.tracks[0]:
        abs_tick += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            assert active_count == 0, f'Overlapping same-pitch note_on at tick {abs_tick}'
            active_count += 1
            on_ticks.append(abs_tick)
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            active_count -= 1
    assert on_ticks == [0, 30, 60]
    assert active_count == 0


def test_tom_floor_voice1_preserves_cymbals_and_beams_fill(tmp_path: Path) -> None:
    kit = STANDARD_PERCUSSION_KIT.instruments
    assert kit['tom_floor'].voice == 1
    assert kit['crash'].notehead == 'circle-x'
    assert kit['hihat_open'].open_hihat_mark is True
    assert kit['ride_or_bell'].notehead == 'diamond'

    bars = [
        ScoreBar(
            1,
            0,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'kick'),
                ScoreNote(0, 'tom_high_or_mid'),
                ScoreNote(120, 'tom_high_or_mid'),
                ScoreNote(240, 'tom_floor'),
                ScoreNote(360, 'tom_floor'),
            ),
        )
    ]
    xml_path = tmp_path / 'tom_fill.musicxml'
    build_musicxml(xml_path, bars)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    v1_notes = [
        n
        for n in root.findall('./part/measure[@number="1"]/note')
        if n.find('rest') is None and n.findtext('voice') == '1'
    ]
    assert len(v1_notes) == 4
    assert all(n.findtext('stem') == 'up' for n in v1_notes)
    beam_l1 = [
        next(b.text for b in n.findall('beam') if b.attrib.get('number') == '1') for n in v1_notes
    ]
    beam_l2 = [
        next(b.text for b in n.findall('beam') if b.attrib.get('number') == '2') for n in v1_notes
    ]
    assert beam_l1 == ['begin', 'continue', 'continue', 'end']
    assert beam_l2 == ['begin', 'continue', 'continue', 'end']

    v2_notes = [
        n
        for n in root.findall('./part/measure[@number="1"]/note')
        if n.find('rest') is None and n.findtext('voice') == '2'
    ]
    assert len(v2_notes) == 1 and v2_notes[0].findtext('stem') == 'down'


def test_velocity_ghost_notes_and_accents(tmp_path: Path) -> None:
    bars = [
        ScoreBar(
            1,
            0,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'snare', velocity=35),
                ScoreNote(240, 'snare', velocity=90),
                ScoreNote(480, 'snare', velocity=120),
                ScoreNote(720, 'hihat_closed', velocity=90),
                ScoreNote(720, 'snare', velocity=35),
            ),
        )
    ]
    xml_path = tmp_path / 'dynamics.musicxml'
    build_musicxml(xml_path, bars)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    pitched_notes = [
        n for n in root.findall('./part/measure[@number="1"]/note') if n.find('rest') is None
    ]
    assert len(pitched_notes) == 5

    # Note 0: snare vel 35 -> parentheses="yes", no accent
    nh0 = pitched_notes[0].find('notehead')
    assert nh0 is not None and nh0.attrib.get('parentheses') == 'yes'
    assert pitched_notes[0].find('./notations/articulations/accent') is None

    # Note 1: snare vel 90 -> plain normal head, no parentheses, no accent
    nh1 = pitched_notes[1].find('notehead')
    assert nh1 is not None and 'parentheses' not in nh1.attrib
    assert pitched_notes[1].find('./notations/articulations/accent') is None

    # Note 2: snare vel 120 -> <accent/> inside <articulations>
    assert pitched_notes[2].find('./notations/articulations/accent') is not None

    # Notes 3 & 4 (chord at tick 720): hihat_closed(vel 90) has no parentheses; snare(vel 35) has it
    nh3 = pitched_notes[3].find('notehead')
    nh4 = pitched_notes[4].find('notehead')
    assert nh3 is not None and 'parentheses' not in nh3.attrib
    assert nh4 is not None and nh4.attrib.get('parentheses') == 'yes'

    xml_disabled = tmp_path / 'dynamics_disabled.musicxml'
    build_musicxml(
        xml_disabled,
        bars,
        config=EngraveConfig(ghost_velocity_max=None, accent_velocity_min=None),
    )
    root_dis = ET.parse(xml_disabled).getroot()
    assert root_dis.find('.//notehead[@parentheses="yes"]') is None
    assert root_dis.find('.//articulations/accent') is None


def test_triplet_quarter_320_swing_beats_and_rests(tmp_path: Path) -> None:
    bars = [
        ScoreBar(
            1,
            0,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'hihat_closed'),
                ScoreNote(320, 'hihat_closed'),
                ScoreNote(480, 'snare'),
                ScoreNote(800, 'snare'),
                ScoreNote(1280, 'kick'),
            ),
        )
    ]
    xml_path = tmp_path / 'triplet_320.musicxml'
    build_musicxml(xml_path, bars)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    m1 = root.find('./part/measure[@number="1"]')
    assert m1 is not None

    # Voice 1 beat 0 (0, 320): clean quarter(320) + eighth(160) with zero rests and matched tuplet
    v1_notes = [
        n for n in m1.findall('note') if n.findtext('voice') == '1' and n.find('chord') is None
    ]
    assert v1_notes[0].find('rest') is None and v1_notes[0].findtext('duration') == '320'
    assert v1_notes[0].findtext('type') == 'quarter'
    assert v1_notes[1].find('rest') is None and v1_notes[1].findtext('duration') == '160'
    assert v1_notes[1].findtext('type') == 'eighth'
    assert v1_notes[0].find('./notations/tuplet') is not None
    assert v1_notes[1].find('./notations/tuplet') is not None

    # Voice 2 beat 2 (kick at 1280 = 960 + 320): single 320 quarter triplet rest + 160 kick
    v2_notes = [
        n for n in m1.findall('note') if n.findtext('voice') == '2' and n.find('chord') is None
    ]
    v2_beat2 = [n for n in v2_notes if n.find('time-modification') is not None]
    v2_summary = [
        (n.find('rest') is not None, n.findtext('duration'), n.findtext('type')) for n in v2_beat2
    ]
    assert v2_summary == [(True, '320', 'quarter'), (False, '160', 'eighth')]


def test_non_44_rest_consolidation_and_compound_tempo(tmp_path: Path) -> None:
    bars_54 = [
        ScoreBar(1, 0, 2400, 5, 4, (ScoreNote(0, 'snare'),)),
        ScoreBar(2, 2400, 2400, 5, 4, (ScoreNote(0, 'snare'), ScoreNote(480, 'snare'))),
    ]
    xml_54 = tmp_path / 'five_four.musicxml'
    build_musicxml(
        xml_54,
        bars_54,
        ScoreMetadata(title='Five Four', bpm=120.0, numerator=5, denominator=4),
    )
    rep_54 = validate_musicxml(xml_54, strict_xsd=True)
    assert rep_54.valid is True, rep_54.errors

    r54 = ET.parse(xml_54).getroot()
    rests_m1 = [
        n.findtext('type')
        for n in r54.findall('./part/measure[@number="1"]/note')
        if n.find('rest') is not None
    ]
    rests_m2 = [
        n.findtext('type')
        for n in r54.findall('./part/measure[@number="2"]/note')
        if n.find('rest') is not None
    ]
    assert rests_m1 == ['half', 'half']
    assert rests_m2 == ['quarter', 'half']

    bars_34 = [ScoreBar(1, 0, 1440, 3, 4, (ScoreNote(960, 'snare'),))]
    xml_34 = tmp_path / 'three_four.musicxml'
    build_musicxml(
        xml_34,
        bars_34,
        ScoreMetadata(title='Three Four', bpm=120.0, numerator=3, denominator=4),
    )
    assert validate_musicxml(xml_34, strict_xsd=True).valid is True
    r34 = ET.parse(xml_34).getroot()
    assert [
        n.findtext('type')
        for n in r34.findall('./part/measure[@number="1"]/note')
        if n.find('rest') is not None
    ] == ['half']

    bars_68 = [ScoreBar(1, 0, 1440, 6, 8, (ScoreNote(0, 'kick'), ScoreNote(720, 'snare')))]
    xml_68 = tmp_path / 'six_eight.musicxml'
    build_musicxml(
        xml_68,
        bars_68,
        ScoreMetadata(title='Six Eight', bpm=82.3, numerator=6, denominator=8),
    )
    rep_68 = validate_musicxml(xml_68, strict_xsd=True)
    assert rep_68.valid is True, rep_68.errors
    r68 = ET.parse(xml_68).getroot()
    metro = r68.find('.//metronome')
    assert metro is not None
    assert metro.findtext('beat-unit') == 'quarter'
    assert metro.find('beat-unit-dot') is not None
    assert metro.findtext('per-minute') == str(round(82.3 * 2.0 / 3.0))
    sound = r68.find('.//sound')
    assert sound is not None and sound.attrib.get('tempo') == '82.300'


def test_adaptive_system_breaks_and_large_multirest(tmp_path: Path) -> None:
    # 1. Auto mode caps sparse bars at 4 per line (4 + 3) and avoids 4+1 ending (3 + 2)
    bars_sparse = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(25)] + [
        ScoreBar(26 + i, (25 + i) * 1920, 1920, 4, 4, (ScoreNote(0, 'kick'),)) for i in range(6)
    ]
    xml_auto = tmp_path / 'adaptive_sparse.musicxml'
    build_musicxml(xml_auto, bars_sparse)
    rep_auto = validate_musicxml(xml_auto, strict_xsd=True)
    assert rep_auto.valid is True, rep_auto.errors
    r_auto = ET.parse(xml_auto).getroot()
    assert [int(n.text or '0') for n in r_auto.findall('.//measure-style/multiple-rest')] == [25]
    # Visible bars: [MR(1..25), 26, 27, 28, 29] | [30, 31] -> 1 rest + 4 played, break on bar 30
    auto_breaks = [
        m.attrib['number'] for m in r_auto.findall('./part/measure') if m.find('print') is not None
    ]
    assert auto_breaks == ['30']

    # 2. Five visible sparse bars fit on a single 5-bar line when width is comfortable
    bars_five = [
        ScoreBar(i + 1, i * 1920, 1920, 4, 4, (ScoreNote(0, 'kick'),)) for i in range(5)
    ]
    xml_five = tmp_path / 'adaptive_five.musicxml'
    build_musicxml(xml_five, bars_five)
    assert validate_musicxml(xml_five, strict_xsd=True).valid is True
    r_five = ET.parse(xml_five).getroot()
    assert [
        m.attrib['number'] for m in r_five.findall('./part/measure') if m.find('print') is not None
    ] == []

    # 3. Dense 16th 4-bar phrase (>60 budget) breaks at 3 bars; ultra-dense 32nd breaks at 2
    dense_16 = tuple(
        ScoreNote(t, 'snare' if i % 4 else 'hihat_closed')
        for i, t in enumerate(range(0, 1920, 120))
    )
    bars_dense = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, dense_16) for i in range(6)]
    xml_dense = tmp_path / 'adaptive_dense.musicxml'
    build_musicxml(xml_dense, bars_dense)
    assert validate_musicxml(xml_dense, strict_xsd=True).valid is True
    r_dense = ET.parse(xml_dense).getroot()
    assert [
        m.attrib['number'] for m in r_dense.findall('./part/measure') if m.find('print') is not None
    ] == ['5']

    dense_32 = tuple(
        ScoreNote(t, 'snare' if i % 4 else 'hihat_closed')
        for i, t in enumerate([*range(0, 1920, 120), 60, 180, 300, 420, 540])
    )
    bars_ultra = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, dense_32) for i in range(6)]
    xml_ultra = tmp_path / 'adaptive_ultra.musicxml'
    build_musicxml(xml_ultra, bars_ultra)
    assert validate_musicxml(xml_ultra, strict_xsd=True).valid is True
    r_ultra = ET.parse(xml_ultra).getroot()
    assert [
        m.attrib['number'] for m in r_ultra.findall('./part/measure') if m.find('print') is not None
    ] == ['4']

    # 4. bars_per_system=None disables all forced breaks; int overrides cleanly
    xml_flow = tmp_path / 'flow_none.musicxml'
    build_musicxml(xml_flow, bars_sparse, config=EngraveConfig(bars_per_system=None))
    assert validate_musicxml(xml_flow, strict_xsd=True).valid is True
    assert ET.parse(xml_flow).getroot().findall('.//print[@new-system="yes"]') == []

    xml_fixed = tmp_path / 'fixed4.musicxml'
    build_musicxml(xml_fixed, bars_sparse, config=EngraveConfig(bars_per_system=4))
    assert validate_musicxml(xml_fixed, strict_xsd=True).valid is True
    r_fixed = ET.parse(xml_fixed).getroot()
    print_bars = [
        m.attrib['number'] for m in r_fixed.findall('./part/measure') if m.find('print') is not None
    ]
    assert print_bars == ['29']


def test_title_and_artist_typography_options(tmp_path: Path) -> None:
    bars = [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'kick'),))]
    meta = ScoreMetadata(title='Rock Me Baby', artist='Tina Turner', bpm=120.0)

    xml_def = tmp_path / 'typo_default.musicxml'
    build_musicxml(xml_def, bars, meta)
    rep_def = validate_musicxml(xml_def, strict_xsd=True)
    assert rep_def.valid is True, rep_def.errors
    r_def = ET.parse(xml_def).getroot()
    for side in ('even', 'odd'):
        pm = r_def.find(f'./defaults/page-layout/page-margins[@type="{side}"]')
        assert pm is not None
        assert {child.tag: child.text for child in pm} == {
            'left-margin': '93.75',
            'right-margin': '93.75',
            'top-margin': '93.75',
            'bottom-margin': '93.75',
        }
    wf = r_def.find('./defaults/word-font')
    assert wf is not None and wf.attrib == {'font-family': 'Edwin', 'font-size': '10'}
    credits_def = r_def.findall('./credit')
    assert len(credits_def) == 2
    assert credits_def[0].findtext('credit-type') == 'title'
    cw_title = credits_def[0].find('credit-words')
    assert cw_title is not None
    assert cw_title.attrib.get('justify') == 'center'
    assert cw_title.attrib.get('valign') == 'middle'
    assert cw_title.attrib.get('font-family') == 'Edwin'
    assert cw_title.attrib.get('font-size') == '22'
    assert 'font-weight' not in cw_title.attrib
    assert credits_def[1].findtext('credit-type') == 'composer'
    cw_artist = credits_def[1].find('credit-words')
    assert cw_artist is not None
    assert cw_artist.attrib.get('justify') == 'right'
    assert cw_artist.attrib.get('font-size') == '11'

    xml_custom = tmp_path / 'typo_custom.musicxml'
    custom_cfg = EngraveConfig(
        title_font_family='Georgia',
        title_font_size=20,
        title_font_weight='bold',
        artist_font_size=12,
    )
    build_musicxml(xml_custom, bars, meta, config=custom_cfg)
    rep_custom = validate_musicxml(xml_custom, strict_xsd=True)
    assert rep_custom.valid is True, rep_custom.errors
    r_custom = ET.parse(xml_custom).getroot()
    wf_c = r_custom.find('./defaults/word-font')
    assert wf_c is not None and wf_c.attrib.get('font-family') == 'Georgia'
    cw_custom_title = r_custom.findall('./credit')[0].find('credit-words')
    assert cw_custom_title is not None
    assert cw_custom_title.attrib.get('font-family') == 'Georgia'
    assert cw_custom_title.attrib.get('font-size') == '20'
    assert cw_custom_title.attrib.get('font-weight') == 'bold'
    cw_custom_artist = r_custom.findall('./credit')[1].find('credit-words')
    assert cw_custom_artist is not None and cw_custom_artist.attrib.get('font-size') == '12'


def test_phrase_aware_dp_aligns_fills_to_line_ends(tmp_path: Path) -> None:
    def _groove(hh: str, *, crash_b1: bool = False) -> tuple[ScoreNote, ...]:
        notes = [ScoreNote(t, hh) for t in range(0, 1920, 240)]
        notes.extend([ScoreNote(0, 'kick'), ScoreNote(480, 'snare'), ScoreNote(960, 'kick')])
        notes.append(ScoreNote(1440, 'snare'))
        if crash_b1:
            notes.append(ScoreNote(0, 'crash'))
        return tuple(notes)

    def _fill(hh: str, *, crash_b1: bool = False) -> tuple[ScoreNote, ...]:
        notes = [ScoreNote(0, hh), ScoreNote(240, hh), ScoreNote(480, hh), ScoreNote(720, hh)]
        notes.extend([ScoreNote(0, 'kick'), ScoreNote(480, 'snare')])
        if crash_b1:
            notes.append(ScoreNote(0, 'crash'))
        notes.extend(
            [
                ScoreNote(960, 'snare'),
                ScoreNote(1080, 'snare'),
                ScoreNote(1200, 'tom_high_or_mid'),
                ScoreNote(1320, 'tom_high_or_mid'),
                ScoreNote(1440, 'tom_floor'),
                ScoreNote(1560, 'tom_floor'),
                ScoreNote(1680, 'snare'),
                ScoreNote(1800, 'snare'),
            ]
        )
        return tuple(notes)

    raw_patterns = [
        _groove('hihat_closed'),
        _groove('hihat_closed'),
        _fill('hihat_closed'),
        _groove('hihat_open', crash_b1=True),
        _groove('hihat_open'),
        _groove('hihat_open'),
        _fill('hihat_open'),
        _groove('hihat_open', crash_b1=True),
        _groove('hihat_open'),
        _groove('hihat_open'),
        _fill('hihat_open'),
        _groove('hihat_closed'),
        _groove('hihat_closed'),
        _groove('hihat_closed'),
        _groove('hihat_closed'),
    ]
    bars = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, pat) for i, pat in enumerate(raw_patterns)]
    xml_path = tmp_path / 'phrase_dp.musicxml'
    build_musicxml(xml_path, bars)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    break_bars = [
        m.attrib['number'] for m in root.findall('./part/measure') if m.find('print') is not None
    ]
    assert break_bars == ['4', '8', '12']


def test_phrase_aware_dp_alternating_groove_and_trailing_multirest_tail(tmp_path: Path) -> None:
    def _bar_a(*, crash_b1: bool = False) -> tuple[ScoreNote, ...]:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend([ScoreNote(0, 'kick'), ScoreNote(480, 'snare'), ScoreNote(720, 'kick')])
        notes.extend([ScoreNote(960, 'kick'), ScoreNote(1440, 'snare')])
        if crash_b1:
            notes.append(ScoreNote(0, 'crash'))
        return tuple(notes)

    def _bar_b() -> tuple[ScoreNote, ...]:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend([ScoreNote(0, 'kick'), ScoreNote(480, 'snare')])
        notes.extend([ScoreNote(960, 'kick'), ScoreNote(1200, 'kick'), ScoreNote(1440, 'snare')])
        return tuple(notes)

    def _fill() -> tuple[ScoreNote, ...]:
        notes = [ScoreNote(0, 'hihat_closed'), ScoreNote(240, 'hihat_closed')]
        notes.extend([ScoreNote(0, 'kick'), ScoreNote(480, 'snare')])
        notes.extend(
            [
                ScoreNote(960, 'snare'),
                ScoreNote(1080, 'snare'),
                ScoreNote(1200, 'tom_high_or_mid'),
                ScoreNote(1320, 'tom_high_or_mid'),
                ScoreNote(1440, 'tom_floor'),
                ScoreNote(1560, 'tom_floor'),
                ScoreNote(1680, 'snare'),
                ScoreNote(1800, 'snare'),
            ]
        )
        return tuple(notes)

    raw_patterns: list[tuple[ScoreNote, ...]] = [
        _bar_a(),
        _bar_b(),
        _bar_a(),
        _fill(),
        _bar_a(crash_b1=True),
        _bar_b(),
        _bar_a(),
        _fill(),
        _bar_a(crash_b1=True),
        _bar_b(),
        _bar_a(),
        _bar_a(crash_b1=True),
        *(() for _ in range(5)),
    ]
    bars = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, pat) for i, pat in enumerate(raw_patterns)]
    xml_path = tmp_path / 'alt_groove_tail.musicxml'
    build_musicxml(xml_path, bars, config=EngraveConfig(trim_trailing_empty_bars=False))
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    break_bars = [
        m.attrib['number'] for m in root.findall('./part/measure') if m.find('print') is not None
    ]
    assert break_bars == ['5', '9']


def test_phrase_aware_dp_does_not_flag_crash_entry_after_fill_as_turnaround(
    tmp_path: Path,
) -> None:
    def _qh(*, crash_b1: bool = False, open_b4: bool = False) -> tuple[ScoreNote, ...]:
        notes = [
            ScoreNote(0, 'hihat_closed'),
            ScoreNote(480, 'hihat_closed'),
            ScoreNote(960, 'hihat_closed'),
            ScoreNote(1440, 'hihat_open' if open_b4 else 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(1440, 'snare'),
        ]
        if crash_b1:
            notes.append(ScoreNote(0, 'crash'))
        return tuple(notes)

    def _snare_fill() -> tuple[ScoreNote, ...]:
        return (
            ScoreNote(0, 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'snare'),
            ScoreNote(480, 'hihat_closed'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'hihat_closed'),
            ScoreNote(960, 'snare'),
            ScoreNote(1320, 'snare'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'snare'),
        )

    def _open_break(*, crash_b1: bool = False) -> tuple[ScoreNote, ...]:
        notes = [
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(960, 'kick'),
            ScoreNote(960, 'hihat_open'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1440, 'hihat_open'),
        ]
        if crash_b1:
            notes.append(ScoreNote(0, 'crash'))
        return tuple(notes)

    raw_patterns: list[tuple[ScoreNote, ...]] = [
        _qh(crash_b1=True),
        _qh(),
        _qh(),
        _qh(),
        _qh(),
        _qh(),
        _qh(),
        _snare_fill(),
        _qh(crash_b1=True, open_b4=True),
        _qh(),
        _qh(),
        _qh(),
        _qh(crash_b1=True),
        _qh(),
        _open_break(crash_b1=True),
        _open_break(),
        _open_break(),
        (),
    ]
    bars = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, pat) for i, pat in enumerate(raw_patterns)]
    xml_path = tmp_path / 'entry_after_fill.musicxml'
    build_musicxml(xml_path, bars, config=EngraveConfig(trim_trailing_empty_bars=False))
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    break_bars = [
        m.attrib['number'] for m in root.findall('./part/measure') if m.find('print') is not None
    ]
    assert break_bars == ['5', '9', '13', '15']


def test_flam_rendering_enforces_instrument_and_two_hand_constraints(tmp_path: Path) -> None:
    bars = [
        ScoreBar(
            1,
            0,
            1920,
            4,
            4,
            (
                # Beat 0: kick(flam=True) + snare(flam=True) -> grace only on snare (C5)
                ScoreNote(0, 'kick', flam=True),
                ScoreNote(0, 'snare', flam=True),
                # Beat 1: hihat_open(flam=True) + snare(flam=True) -> 4-hand conflict -> suppressed
                ScoreNote(480, 'hihat_open', flam=True),
                ScoreNote(480, 'snare', flam=True),
                # Beat 2: solo hihat_closed(flam=True) -> cymbal cannot flam -> suppressed
                ScoreNote(960, 'hihat_closed', flam=True),
                # Beat 3: solo tom_floor(flam=True) -> grace on tom_floor (A4)
                ScoreNote(1440, 'tom_floor', flam=True),
            ),
        )
    ]
    xml_path = tmp_path / 'flam_constraints.musicxml'
    build_musicxml(xml_path, bars)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    m1 = root.find('./part/measure[@number="1"]')
    assert m1 is not None
    grace_notes = [n for n in m1.findall('note') if n.find('grace') is not None]
    grace_steps = [
        (
            n.findtext('./unpitched/display-step'),
            n.findtext('./unpitched/display-octave'),
            n.findtext('voice'),
        )
        for n in grace_notes
    ]
    assert grace_steps == [('C', '5', '1'), ('A', '4', '1')]
    stop_slurs = [
        n.findtext('./unpitched/display-step')
        for n in m1.findall('note')
        if n.find('./notations/slur[@type="stop"]') is not None
    ]
    assert stop_slurs == ['C', 'A']


def test_trim_trailing_empty_bars_and_leading_rest_four_played_bars(tmp_path: Path) -> None:
    played_pat = (
        ScoreNote(0, 'kick'),
        ScoreNote(0, 'hihat_open'),
        ScoreNote(480, 'snare'),
        ScoreNote(960, 'kick'),
        ScoreNote(1440, 'snare'),
    )
    bars = [
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(9)),
        *(ScoreBar(10 + i, (9 + i) * 1920, 1920, 4, 4, played_pat) for i in range(8)),
        *(ScoreBar(18 + i, (17 + i) * 1920, 1920, 4, 4, ()) for i in range(3)),
    ]
    xml_path = tmp_path / 'trim_and_lead.musicxml'
    build_musicxml(xml_path, bars)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    measures = root.findall('./part/measure')
    assert [m.attrib['number'] for m in measures][-1] == '17'
    assert [int(n.text or '0') for n in root.findall('.//measure-style/multiple-rest')] == [9]
    breaks = [m.attrib['number'] for m in measures if m.find('print') is not None]
    assert breaks == ['14']

    # All-empty piece keeps 1 valid measure (never trims down to zero measures)
    all_empty = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(3)]
    xml_empty = tmp_path / 'all_empty.musicxml'
    build_musicxml(xml_empty, all_empty)
    assert validate_musicxml(xml_empty, strict_xsd=True).valid is True
    empty_measures = ET.parse(xml_empty).getroot().findall('./part/measure')
    assert [m.attrib['number'] for m in empty_measures] == ['1']


def test_trim_trailing_empty_bars_preserves_one_rest_to_complete_final_four_bar_phrase(
    tmp_path: Path,
) -> None:
    played_pat = (
        ScoreNote(0, 'kick'),
        ScoreNote(0, 'hihat_open'),
        ScoreNote(480, 'snare'),
        ScoreNote(960, 'kick'),
        ScoreNote(1440, 'snare'),
    )
    # Positive case: 4 + 3 substantive bars followed by trailing empty bars keeps 1 rest bar.
    bars_pos = [
        *(ScoreBar(1 + i, i * 1920, 1920, 4, 4, played_pat) for i in range(7)),
        *(ScoreBar(8 + i, (7 + i) * 1920, 1920, 4, 4, ()) for i in range(3)),
    ]
    xml_pos = tmp_path / 'keep_trailing_cadence.musicxml'
    build_musicxml(xml_pos, bars_pos)
    assert validate_musicxml(xml_pos, strict_xsd=True).valid is True
    root_pos = ET.parse(xml_pos).getroot()
    measures_pos = root_pos.findall('./part/measure')
    assert [m.attrib['number'] for m in measures_pos][-1] == '8'
    assert [m.attrib['number'] for m in measures_pos if m.find('print') is not None] == ['5']
    assert root_pos.find('./part/measure[@number="8"]/note/rest[@measure="yes"]') is not None

    # Negative case 1: downbeat-only final button trims all trailing empty bars.
    bars_btn = [
        *(ScoreBar(1 + i, i * 1920, 1920, 4, 4, played_pat) for i in range(6)),
        ScoreBar(7, 6 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        *(ScoreBar(8 + i, (7 + i) * 1920, 1920, 4, 4, ()) for i in range(3)),
    ]
    xml_btn = tmp_path / 'trim_downbeat_button.musicxml'
    build_musicxml(xml_btn, bars_btn)
    assert validate_musicxml(xml_btn, strict_xsd=True).valid is True
    measures_btn = ET.parse(xml_btn).getroot().findall('./part/measure')
    assert [m.attrib['number'] for m in measures_btn][-1] == '7'
    assert [m.attrib['number'] for m in measures_btn if m.find('print') is not None] == ['5']

    # Negative case 2: trailing empty bar with mismatched meter is still trimmed.
    bars_meter = [
        *(ScoreBar(1 + i, i * 1920, 1920, 4, 4, played_pat) for i in range(7)),
        *(ScoreBar(8 + i, 7 * 1920 + i * 1440, 1440, 3, 4, ()) for i in range(3)),
    ]
    xml_meter = tmp_path / 'trim_meter_mismatch.musicxml'
    build_musicxml(xml_meter, bars_meter)
    assert validate_musicxml(xml_meter, strict_xsd=True).valid is True
    measures_meter = ET.parse(xml_meter).getroot().findall('./part/measure')
    assert [m.attrib['number'] for m in measures_meter][-1] == '7'


def test_leading_pickup_bar_packs_five_then_four_on_system_one_and_two(tmp_path: Path) -> None:
    def groove_68(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(bar_tick=0, label='crash' if crash else 'ride_or_bell'),
            ScoreNote(bar_tick=0, label='kick'),
            ScoreNote(bar_tick=240, label='ride_or_bell'),
            ScoreNote(bar_tick=480, label='ride_or_bell'),
            ScoreNote(bar_tick=720, label='ride_or_bell'),
            ScoreNote(bar_tick=720, label='snare'),
            ScoreNote(bar_tick=960, label='ride_or_bell'),
            ScoreNote(bar_tick=1200, label='ride_or_bell'),
            ScoreNote(bar_tick=1200, label='kick'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1440, 1440, 6, 8, tuple(notes))

    bars = [
        ScoreBar(
            1,
            0,
            1440,
            6,
            8,
            (
                ScoreNote(bar_tick=240, label='snare'),
                ScoreNote(bar_tick=720, label='tom_high_or_mid'),
                ScoreNote(bar_tick=1200, label='tom_floor'),
            ),
        ),
        groove_68(1, crash=True),
        *(groove_68(i) for i in range(2, 8)),
        ScoreBar(
            9,
            8 * 1440,
            1440,
            6,
            8,
            (ScoreNote(bar_tick=0, label='crash'), ScoreNote(bar_tick=0, label='kick')),
        ),
    ]
    out_xml = tmp_path / 'pickup_6_8.musicxml'
    build_musicxml(out_xml, bars)
    assert validate_musicxml(out_xml, strict_xsd=True).valid is True
    root = ET.parse(out_xml).getroot()
    new_sys = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert new_sys == ['6']


def test_interior_multirest_allows_four_played_bars_plus_multirest(tmp_path: Path) -> None:
    def ride_68(
        bar_idx: int, *, crash: bool = False, turnaround: bool = False
    ) -> ScoreBar:
        if turnaround:
            notes = [
                ScoreNote(bar_tick=0, label='ride_or_bell'),
                ScoreNote(bar_tick=0, label='kick'),
                ScoreNote(bar_tick=240, label='ride_or_bell'),
                ScoreNote(bar_tick=480, label='ride_or_bell'),
                ScoreNote(bar_tick=720, label='ride_or_bell'),
                ScoreNote(bar_tick=720, label='snare'),
                ScoreNote(bar_tick=960, label='tom_high_or_mid'),
                ScoreNote(bar_tick=1200, label='tom_floor'),
            ]
        else:
            notes = [
                ScoreNote(bar_tick=0, label='crash' if crash else 'ride_or_bell'),
                ScoreNote(bar_tick=0, label='kick'),
                ScoreNote(bar_tick=240, label='ride_or_bell'),
                ScoreNote(bar_tick=480, label='ride_or_bell'),
                ScoreNote(bar_tick=720, label='ride_or_bell'),
                ScoreNote(bar_tick=720, label='snare'),
                ScoreNote(bar_tick=960, label='ride_or_bell'),
                ScoreNote(bar_tick=1200, label='ride_or_bell'),
                ScoreNote(bar_tick=1200, label='kick'),
            ]
        return ScoreBar(bar_idx + 1, bar_idx * 1440, 1440, 6, 8, tuple(notes))

    bars = [
        ride_68(0, crash=True),
        ride_68(1),
        ride_68(2),
        ride_68(3, turnaround=True),
        ScoreBar(
            5,
            4 * 1440,
            1440,
            6,
            8,
            (ScoreNote(bar_tick=0, label='crash'), ScoreNote(bar_tick=0, label='kick')),
        ),
        ScoreBar(
            6,
            5 * 1440,
            1440,
            6,
            8,
            (ScoreNote(bar_tick=1200, label='crash'), ScoreNote(bar_tick=1200, label='kick')),
        ),
        ScoreBar(7, 6 * 1440, 1440, 6, 8, ()),
        ScoreBar(8, 7 * 1440, 1440, 6, 8, ()),
        ScoreBar(
            9,
            8 * 1440,
            1440,
            6,
            8,
            (
                ScoreNote(bar_tick=0, label='snare'),
                ScoreNote(bar_tick=480, label='snare'),
                ScoreNote(bar_tick=960, label='snare'),
            ),
        ),
        ScoreBar(
            10,
            9 * 1440,
            1440,
            6,
            8,
            (
                ScoreNote(bar_tick=0, label='snare'),
                ScoreNote(bar_tick=240, label='snare'),
                ScoreNote(bar_tick=360, label='snare'),
                ScoreNote(bar_tick=480, label='tom_high_or_mid'),
                ScoreNote(bar_tick=720, label='tom_high_or_mid'),
                ScoreNote(bar_tick=960, label='tom_high_or_mid'),
                ScoreNote(bar_tick=1080, label='tom_floor'),
                ScoreNote(bar_tick=1200, label='tom_floor'),
            ),
        ),
        ride_68(10, crash=True),
        ride_68(11),
        ride_68(12),
        ride_68(13),
    ]
    out_xml = tmp_path / 'interior_mr_6_8.musicxml'
    build_musicxml(out_xml, bars)
    assert validate_musicxml(out_xml, strict_xsd=True).valid is True
    root = ET.parse(out_xml).getroot()
    assert [int(n.text or '0') for n in root.findall('.//measure-style/multiple-rest')] == [2]
    new_sys = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert new_sys == ['5', '7', '11']


def test_long_interior_multirest_starts_sustained_reentry_on_new_system(
    tmp_path: Path,
) -> None:
    def _crash_44(bar_idx: int, *, fill: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'crash'),
            ScoreNote(480, 'crash'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'crash'),
            ScoreNote(960, 'kick'),
        ]
        if fill:
            notes.extend(
                [
                    ScoreNote(960, 'snare'),
                    ScoreNote(1200, 'tom_high_or_mid'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1680, 'tom_floor'),
                ]
            )
        else:
            notes.extend(
                [
                    ScoreNote(960, 'crash'),
                    ScoreNote(1200, 'crash'),
                    ScoreNote(1440, 'crash'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1680, 'crash'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _hh_44(bar_idx: int, *, turnaround: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_closed'),
            ScoreNote(480, 'hihat_closed'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'hihat_closed'),
            ScoreNote(960, 'hihat_closed'),
            ScoreNote(960, 'kick'),
            ScoreNote(1200, 'hihat_closed'),
        ]
        if turnaround:
            notes.extend(
                [
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1680, 'tom_high_or_mid'),
                    ScoreNote(1800, 'tom_floor'),
                ]
            )
        else:
            notes.extend(
                [
                    ScoreNote(1440, 'hihat_closed'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1680, 'hihat_closed'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars_sustained = [
        _crash_44(0),
        _crash_44(1, fill=True),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(2, 14)),
        _hh_44(14),
        _hh_44(15, turnaround=True),
        *(_crash_44(i) for i in range(16, 20)),
    ]
    xml_sustained = tmp_path / 'long_mr_reentry.musicxml'
    build_musicxml(xml_sustained, bars_sustained)
    assert validate_musicxml(xml_sustained, strict_xsd=True).valid is True
    root_s = ET.parse(xml_sustained).getroot()
    assert [int(n.text or '0') for n in root_s.findall('.//measure-style/multiple-rest')] == [12]
    breaks_s = [
        m.attrib['number']
        for m in root_s.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert '15' in breaks_s
    assert breaks_s == ['15', '17']

    # Sparse 1-bar pickup after an 8-bar rest must stay with the rest, not form an orphan system.
    bars_pickup = [
        _hh_44(0),
        _hh_44(1, turnaround=True),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(2, 10)),
        ScoreBar(
            11,
            10 * 1920,
            1920,
            4,
            4,
            (ScoreNote(1440, 'snare'), ScoreNote(1680, 'tom_floor')),
        ),
        *(_crash_44(i) for i in range(11, 15)),
    ]
    xml_pickup = tmp_path / 'long_mr_pickup.musicxml'
    build_musicxml(xml_pickup, bars_pickup)
    assert validate_musicxml(xml_pickup, strict_xsd=True).valid is True
    root_p = ET.parse(xml_pickup).getroot()
    assert [int(n.text or '0') for n in root_p.findall('.//measure-style/multiple-rest')] == [8]
    breaks_p = [
        m.attrib['number']
        for m in root_p.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert '11' not in breaks_p
    assert breaks_p == ['3', '12']


def test_repeating_aabb_compound_ostinato_keeps_four_bar_phase(tmp_path: Path) -> None:
    def _a_bar(
        bar_idx: int,
        *,
        crash_b1: bool = False,
        pickup: bool = False,
    ) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_closed'),
            ScoreNote(240, 'kick'),
            ScoreNote(240, 'tom_floor'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'hihat_closed'),
            ScoreNote(960, 'kick'),
            ScoreNote(960, 'tom_floor'),
            ScoreNote(1200, 'hihat_closed'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1200, 'tom_floor'),
            ScoreNote(1440, 'snare'),
        ]
        if not crash_b1:
            notes.append(ScoreNote(0, 'tom_floor'))
        if pickup:
            notes.extend(
                [
                    ScoreNote(1440, 'crash'),
                    ScoreNote(1680, 'snare'),
                    ScoreNote(1800, 'snare'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _b_crash_bar(
        bar_idx: int,
        *,
        fill_snare: bool = False,
        turnaround: bool = False,
    ) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'crash'),
            ScoreNote(240, 'kick'),
            ScoreNote(480, 'crash'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'crash'),
            ScoreNote(960, 'kick'),
            ScoreNote(1200, 'crash'),
            ScoreNote(1200, 'kick'),
        ]
        if turnaround:
            notes.extend(
                [
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1560, 'snare'),
                    ScoreNote(1680, 'tom_high_or_mid'),
                    ScoreNote(1800, 'tom_floor'),
                ]
            )
        elif fill_snare:
            notes.extend(
                [
                    ScoreNote(840, 'snare'),
                    ScoreNote(1440, 'crash'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1680, 'snare'),
                    ScoreNote(1800, 'snare'),
                ]
            )
        else:
            notes.extend([ScoreNote(1440, 'crash'), ScoreNote(1440, 'snare')])
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _hh_open_bar(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(t, 'hihat_open') for t in range(0, 1920, 240)
        ] + [
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'kick'),
            ScoreNote(1440, 'snare'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # Case 1: 12-bar multirest followed by 4x(A-A-B-B) + 2-bar outro (4*4 + 2 bars).
    bars_tail = [
        _b_crash_bar(0),
        _b_crash_bar(1, turnaround=True),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(2, 14)),
    ]
    for c in range(4):
        base = 14 + 4 * c
        bars_tail.extend(
            [
                _a_bar(base, crash_b1=c > 0),
                _a_bar(base + 1, pickup=True),
                _b_crash_bar(base + 2),
                _b_crash_bar(base + 3, fill_snare=(c % 2 == 0)),
            ]
        )
    bars_tail.extend(
        [
            _b_crash_bar(30),
            ScoreBar(32, 31 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        ]
    )

    xml_tail = tmp_path / 'aabb_after_mr12.musicxml'
    build_musicxml(xml_tail, bars_tail)
    assert validate_musicxml(xml_tail, strict_xsd=True).valid is True
    root_tail = ET.parse(xml_tail).getroot()
    assert [int(n.text or '0') for n in root_tail.findall('.//measure-style/multiple-rest')] == [12]
    breaks_tail = [
        m.attrib['number']
        for m in root_tail.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks_tail == ['15', '19', '23', '27', '31']

    # Case 2: Interior 2x(A-A-B-B) + 2-bar tag before a new section groove.
    bars_mid: list[ScoreBar] = []
    for c in range(2):
        base = 4 * c
        bars_mid.extend(
            [
                _a_bar(base, crash_b1=c > 0),
                _a_bar(base + 1, pickup=True),
                _b_crash_bar(base + 2),
                _b_crash_bar(base + 3, fill_snare=(c == 0)),
            ]
        )
    bars_mid.extend(
        [
            _b_crash_bar(8),
            _b_crash_bar(9, turnaround=True),
            *(_hh_open_bar(i) for i in range(10, 14)),
        ]
    )

    xml_mid = tmp_path / 'aabb_mid_tag.musicxml'
    build_musicxml(xml_mid, bars_mid)
    assert validate_musicxml(xml_mid, strict_xsd=True).valid is True
    root_mid = ET.parse(xml_mid).getroot()
    breaks_mid = [
        m.attrib['number']
        for m in root_mid.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks_mid == ['5', '11']


def test_midphrase_sparse_stop_same_groove_does_not_split_four_bar_lines(tmp_path: Path) -> None:
    def _hh_groove(
        bar_idx: int,
        *,
        cymbal: str = 'hihat_closed',
        crash_b1: bool = False,
        fill_snare: bool = False,
    ) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
        ]
        if not crash_b1:
            notes.append(ScoreNote(240, cymbal))
        notes.extend(
            [
                ScoreNote(480, cymbal),
                ScoreNote(480, 'snare'),
                ScoreNote(720, cymbal),
                ScoreNote(960, cymbal),
                ScoreNote(960, 'kick'),
            ]
        )
        if fill_snare:
            notes.extend(
                [
                    ScoreNote(1200, 'snare'),
                    ScoreNote(1320, 'snare'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1560, 'snare'),
                    ScoreNote(1680, 'snare'),
                    ScoreNote(1800, 'snare'),
                ]
            )
        else:
            notes.extend(
                [
                    ScoreNote(1200, cymbal),
                    ScoreNote(1200, 'kick'),
                    ScoreNote(1440, cymbal),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1680, cymbal),
                    ScoreNote(1680, 'kick'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # Case 1: Mid-phrase 1-bar rhythmic drop (bar 10) inside an 8-bar section
    # transitioning to hihat_open fill on bars 15-16 before the bar-17 chorus.
    bars_mid = [
        _hh_groove(0, crash_b1=True),
        *(_hh_groove(i) for i in range(1, 8)),
        _hh_groove(8, crash_b1=True),
        ScoreBar(10, 9 * 1920, 1920, 4, 4, (ScoreNote(1440, 'hihat_open'),)),
        _hh_groove(10, crash_b1=True),
        *(_hh_groove(i) for i in range(11, 14)),
        _hh_groove(14, cymbal='hihat_open'),
        _hh_groove(15, cymbal='hihat_open', fill_snare=True),
        _hh_groove(16, cymbal='hihat_open', crash_b1=True),
        *(_hh_groove(i, cymbal='hihat_open') for i in range(17, 20)),
    ]
    xml_mid = tmp_path / 'midphrase_sparse_stop.musicxml'
    build_musicxml(xml_mid, bars_mid)
    assert validate_musicxml(xml_mid, strict_xsd=True).valid is True
    root_mid = ET.parse(xml_mid).getroot()
    breaks_mid = [
        m.attrib['number']
        for m in root_mid.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks_mid == ['5', '9', '13', '17']

    # Case 2: Phrase-ending 4th-bar sparse stop still breaks cleanly after bar 4.
    bars_end = [
        *(_hh_groove(i) for i in range(3)),
        ScoreBar(4, 3 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        _hh_groove(4, crash_b1=True),
        *(_hh_groove(i) for i in range(5, 8)),
    ]
    xml_end = tmp_path / 'endphrase_sparse_stop.musicxml'
    build_musicxml(xml_end, bars_end)
    assert validate_musicxml(xml_end, strict_xsd=True).valid is True
    root_end = ET.parse(xml_end).getroot()
    breaks_end = [
        m.attrib['number']
        for m in root_end.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks_end == ['5']


def test_four_bar_cadence_crash_plus_trailing_multirest_fits_one_system(
    tmp_path: Path,
) -> None:
    def _ride_44(bar_idx: int, *, crash_b1: bool = False, fill: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'ride_or_bell'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'ride_or_bell'),
            ScoreNote(480, 'ride_or_bell'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'ride_or_bell'),
            ScoreNote(960, 'kick'),
        ]
        if fill:
            notes.extend(
                [
                    ScoreNote(960, 'snare'),
                    ScoreNote(1200, 'tom_floor'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1680, 'tom_floor'),
                ]
            )
        else:
            notes.extend(
                [
                    ScoreNote(960, 'ride_or_bell'),
                    ScoreNote(1200, 'ride_or_bell'),
                    ScoreNote(1200, 'kick'),
                    ScoreNote(1440, 'ride_or_bell'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1680, 'ride_or_bell'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # Positive case: 4-bar turnaround phrase (5-8) + beat-1 crash resolution (9) + MR7 (10-16)
    bars_fit = [
        _ride_44(0, crash_b1=True),
        _ride_44(1),
        _ride_44(2),
        _ride_44(3, fill=True),
        _ride_44(4, crash_b1=True),
        _ride_44(5),
        _ride_44(6),
        _ride_44(7, fill=True),
        ScoreBar(9, 8 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(9, 16)),
        _ride_44(16, crash_b1=True),
        _ride_44(17),
        _ride_44(18),
        _ride_44(19),
    ]
    xml_fit = tmp_path / 'cadence_crash_mr7.musicxml'
    build_musicxml(xml_fit, bars_fit)
    assert validate_musicxml(xml_fit, strict_xsd=True).valid is True
    root_fit = ET.parse(xml_fit).getroot()
    assert [int(n.text or '0') for n in root_fit.findall('.//measure-style/multiple-rest')] == [7]
    breaks_fit = [
        m.attrib['number']
        for m in root_fit.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks_fit == ['5', '9', '17']

    # Guard case: full played bar before the multirest does not get pulled into a 6-cell line.
    bars_guard = list(bars_fit)
    bars_guard[8] = _ride_44(8)
    xml_guard = tmp_path / 'cadence_full_bar_mr7.musicxml'
    build_musicxml(xml_guard, bars_guard)
    assert validate_musicxml(xml_guard, strict_xsd=True).valid is True
    root_guard = ET.parse(xml_guard).getroot()
    breaks_guard = [
        m.attrib['number']
        for m in root_guard.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert '17' in breaks_guard
    assert len(breaks_guard) >= 3


def test_four_bar_phrase_plus_long_multirest_and_sparse_pickup_fits_one_system(
    tmp_path: Path,
) -> None:
    def _ride_44(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'ride_or_bell'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'ride_or_bell'),
            ScoreNote(480, 'ride_or_bell'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'ride_or_bell'),
            ScoreNote(960, 'ride_or_bell'),
            ScoreNote(960, 'kick'),
            ScoreNote(1200, 'ride_or_bell'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1440, 'ride_or_bell'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'ride_or_bell'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _hh_pedal_44(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (ScoreNote(480, 'hihat_closed'), ScoreNote(1440, 'hihat_closed')),
        )

    bars = [
        _ride_44(0, crash_b1=True),
        *(_ride_44(i) for i in range(1, 7)),
        ScoreBar(8, 7 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(8, 16)),
        ScoreBar(17, 16 * 1920, 1920, 4, 4, (ScoreNote(1440, 'hihat_open'),)),
        _ride_44(17, crash_b1=True),
        *(_ride_44(i) for i in range(18, 21)),
        _ride_44(21, crash_b1=True),
        *(_ride_44(i) for i in range(22, 25)),
        ScoreBar(26, 25 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(26, 33)),
        *(_hh_pedal_44(i) for i in range(33, 37)),
    ]
    xml_path = tmp_path / 'phrase_mr8_pickup_and_quiet_bridge.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    assert [int(n.text or '0') for n in root.findall('.//measure-style/multiple-rest')] == [8, 7]
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['5', '9', '18', '22', '26']


def test_syncopated_three_crash_bar_keeps_crash_riding_four_five_outro(tmp_path: Path) -> None:
    def _hh_open(bar_idx: int, *, crash_b1: bool = False, fill: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
            ScoreNote(0 if crash_b1 else 240, 'kick'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(480, 'snare'),
        ]
        if fill:
            notes.extend(
                [
                    ScoreNote(960, 'crash'),
                    ScoreNote(960, 'kick'),
                    ScoreNote(1200, 'snare'),
                    ScoreNote(1320, 'snare'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1560, 'snare'),
                    ScoreNote(1680, 'snare'),
                    ScoreNote(1800, 'snare'),
                ]
            )
        else:
            notes.extend(
                [
                    ScoreNote(840, 'snare'),
                    ScoreNote(960, 'hihat_open'),
                    ScoreNote(960, 'kick'),
                    ScoreNote(1200, 'kick'),
                    ScoreNote(1440, 'hihat_open'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1680, 'kick'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _crash_ride(bar_idx: int, *, omit_beat1: bool = False) -> ScoreBar:
        notes: list[ScoreNote] = []
        if omit_beat1:
            notes.append(ScoreNote(240, 'kick'))
        else:
            notes.extend([ScoreNote(0, 'crash'), ScoreNote(0, 'kick')])
        notes.extend(
            [
                ScoreNote(480, 'crash'),
                ScoreNote(480, 'snare'),
                ScoreNote(840, 'snare'),
                ScoreNote(960, 'crash'),
                ScoreNote(960, 'kick'),
                ScoreNote(1200, 'kick'),
                ScoreNote(1440, 'crash'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1680, 'kick'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bar16 = ScoreBar(
        16,
        15 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(240, 'kick'),
            ScoreNote(480, 'crash'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'crash'),
            ScoreNote(960, 'kick'),
            ScoreNote(1200, 'crash'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1440, 'crash'),
            ScoreNote(1440, 'kick'),
            ScoreNote(1680, 'crash'),
            ScoreNote(1680, 'kick'),
        ),
    )
    bars = [
        _hh_open(0, crash_b1=True),
        *(_hh_open(i) for i in range(1, 7)),
        _hh_open(7, fill=True),
        _crash_ride(8),
        _crash_ride(9, omit_beat1=True),
        *(_crash_ride(i) for i in range(10, 15)),
        bar16,
        ScoreBar(17, 16 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
    ]
    xml_path = tmp_path / 'syncopated_crash_ride_outro.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['5', '9', '13']


def test_short_multirest_four_bar_phrase_keeps_following_four_bar_lines(
    tmp_path: Path,
) -> None:
    def _verse_open_hh(bar_idx: int, *, extra_open: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'kick'),
            ScoreNote(360, 'kick'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'kick'),
            ScoreNote(1080, 'kick'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1440, 'hihat_open'),
            ScoreNote(1440, 'snare'),
        ]
        if extra_open:
            notes.extend([ScoreNote(240, 'hihat_open'), ScoreNote(1560, 'kick')])
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _verse_closed_hh(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_closed'),
            ScoreNote(360, 'kick'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'kick'),
            ScoreNote(1080, 'kick'),
            ScoreNote(1200, 'hihat_closed'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1440, 'hihat_open'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'hihat_closed'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _verse_closed_hh(0, crash_b1=True),
        *(_verse_closed_hh(i) for i in range(1, 4)),
        ScoreBar(5, 4 * 1920, 1920, 4, 4, ()),
        ScoreBar(6, 5 * 1920, 1920, 4, 4, ()),
        _verse_open_hh(6),
        _verse_open_hh(7),
        _verse_open_hh(8, extra_open=True),
        *(_verse_closed_hh(i) for i in range(9, 19)),
        ScoreBar(
            20,
            19 * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'kick'),
                ScoreNote(360, 'kick'),
                ScoreNote(480, 'hihat_open'),
                ScoreNote(480, 'snare'),
                ScoreNote(720, 'kick'),
            ),
        ),
        _verse_closed_hh(20, crash_b1=True),
        *(_verse_closed_hh(i) for i in range(21, 24)),
    ]
    xml_path = tmp_path / 'short_mr_four_bar_phrase.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    assert [int(n.text or '0') for n in root.findall('.//measure-style/multiple-rest')] == [2]
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['5', '9', '13', '17', '21']


def test_repeating_floor_tom_groove_and_trailing_empty_bar_keep_four_four_five(
    tmp_path: Path,
) -> None:
    def _chorus_closed_hh(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_closed'),
            ScoreNote(360, 'kick'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'hihat_closed'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'hihat_closed'),
            ScoreNote(1080, 'kick'),
            ScoreNote(1200, 'hihat_closed'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1440, 'hihat_open'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'hihat_closed'),
        ]
        if bar_idx % 2 == 1:
            notes.append(ScoreNote(1560, 'kick'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _floor_tom_bridge(bar_idx: int, *, odd: bool) -> ScoreBar:
        ticks = [0, 360, 480, 720, 1080, 1200]
        if odd:
            ticks.append(1560)
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            tuple(ScoreNote(t, 'tom_floor') for t in ticks),
        )

    bar5 = ScoreBar(
        5,
        4 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(360, 'kick'),
            ScoreNote(480, 'hihat_closed'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'tom_floor'),
            ScoreNote(960, 'hihat_closed'),
            ScoreNote(1080, 'tom_floor'),
            ScoreNote(1200, 'tom_floor'),
            ScoreNote(1560, 'tom_floor'),
        ),
    )
    bars = [
        _chorus_closed_hh(0, crash_b1=True),
        *(_chorus_closed_hh(i) for i in range(1, 4)),
        bar5,
        *(_floor_tom_bridge(i, odd=(i % 2 == 0)) for i in range(5, 12)),
        ScoreBar(13, 12 * 1920, 1920, 4, 4, ()),
        _chorus_closed_hh(13, crash_b1=True),
        *(_chorus_closed_hh(i) for i in range(14, 17)),
    ]
    xml_path = tmp_path / 'floor_tom_bridge_445.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['6', '10', '14']


def test_sustained_tom_ostinato_outro_starts_on_new_system_and_keeps_four_bar_lines(
    tmp_path: Path,
) -> None:
    def _open_swing_bar(
        bar_idx: int,
        *,
        crash_b1: bool = False,
        fill_snare: bool = False,
        closed_sync: bool = False,
        crash_end: bool = False,
    ) -> ScoreBar:
        if fill_snare:
            notes = [
                ScoreNote(0, 'hihat_open'),
                ScoreNote(0, 'kick'),
                ScoreNote(320, 'kick'),
                ScoreNote(480, 'hihat_open'),
                ScoreNote(480, 'snare'),
                ScoreNote(800, 'kick'),
                ScoreNote(960, 'hihat_open'),
                ScoreNote(960, 'kick'),
                ScoreNote(1120, 'snare'),
                ScoreNote(1280, 'snare'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1600, 'snare'),
                ScoreNote(1760, 'snare'),
            ]
        elif closed_sync:
            notes = [
                ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
                ScoreNote(0, 'kick'),
                ScoreNote(320, 'kick'),
                ScoreNote(480, 'hihat_open'),
                ScoreNote(480, 'snare'),
                ScoreNote(800, 'kick'),
                ScoreNote(960, 'hihat_closed'),
                ScoreNote(960, 'kick'),
                ScoreNote(1280, 'hihat_closed'),
                ScoreNote(1280, 'kick'),
                ScoreNote(1440, 'hihat_open'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1760, 'hihat_closed'),
                ScoreNote(1760, 'kick'),
            ]
        elif crash_end:
            notes = [
                ScoreNote(0, 'crash'),
                ScoreNote(0, 'kick'),
                ScoreNote(320, 'kick'),
                ScoreNote(480, 'hihat_open'),
                ScoreNote(480, 'snare'),
                ScoreNote(800, 'kick'),
                ScoreNote(960, 'hihat_open'),
                ScoreNote(960, 'kick'),
                ScoreNote(1280, 'crash'),
                ScoreNote(1280, 'kick'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1600, 'crash'),
                ScoreNote(1600, 'kick'),
            ]
        else:
            notes = [
                ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
                ScoreNote(0, 'kick'),
                ScoreNote(320, 'kick'),
                ScoreNote(480, 'hihat_open'),
                ScoreNote(480, 'snare'),
                ScoreNote(800, 'kick'),
                ScoreNote(960, 'hihat_open'),
                ScoreNote(960, 'kick'),
                ScoreNote(1280, 'kick'),
                ScoreNote(1440, 'hihat_open'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1760, 'kick'),
            ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _tom_outro_bar(bar_idx: int, *, variant: str) -> ScoreBar:
        if variant == 'entry':
            notes = [
                ScoreNote(160, 'tom_high_or_mid'),
                ScoreNote(320, 'tom_high_or_mid'),
                ScoreNote(480, 'tom_high_or_mid'),
                ScoreNote(600, 'tom_high_or_mid'),
                ScoreNote(720, 'tom_high_or_mid'),
                ScoreNote(960, 'tom_floor'),
                ScoreNote(1080, 'tom_floor'),
                ScoreNote(1440, 'kick'),
                ScoreNote(1440, 'tom_floor'),
            ]
        elif variant == 'mid_hihat':
            notes = [
                ScoreNote(0, 'tom_high_or_mid'),
                ScoreNote(160, 'tom_high_or_mid'),
                ScoreNote(320, 'tom_high_or_mid'),
                ScoreNote(480, 'tom_high_or_mid'),
                ScoreNote(640, 'tom_high_or_mid'),
                ScoreNote(800, 'tom_floor'),
                ScoreNote(960, 'tom_floor'),
                ScoreNote(1280, 'hihat_closed'),
                ScoreNote(1280, 'kick'),
                ScoreNote(1760, 'hihat_closed'),
            ]
        elif variant == 'exit':
            notes = [
                ScoreNote(0, 'tom_high_or_mid'),
                ScoreNote(160, 'tom_high_or_mid'),
                ScoreNote(320, 'tom_high_or_mid'),
                ScoreNote(480, 'tom_high_or_mid'),
                ScoreNote(600, 'tom_high_or_mid'),
                ScoreNote(720, 'tom_floor'),
                ScoreNote(960, 'tom_floor'),
                ScoreNote(1200, 'crash'),
                ScoreNote(1200, 'kick'),
            ]
        else:
            notes = [
                ScoreNote(160, 'tom_high_or_mid'),
                ScoreNote(320, 'tom_high_or_mid'),
                ScoreNote(480, 'tom_high_or_mid'),
                ScoreNote(640, 'tom_high_or_mid'),
                ScoreNote(800, 'tom_floor'),
                ScoreNote(960, 'tom_floor'),
                ScoreNote(1280, 'tom_floor'),
                ScoreNote(1760, 'hihat_closed'),
            ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _open_swing_bar(0, crash_b1=True),
        _open_swing_bar(1, crash_b1=True),
        _open_swing_bar(2, crash_b1=True),
        _open_swing_bar(3, fill_snare=True),
        _open_swing_bar(4, crash_b1=True, closed_sync=True),
        _open_swing_bar(5),
        _open_swing_bar(6, crash_b1=True),
        _open_swing_bar(7, crash_b1=True),
        _open_swing_bar(8, crash_b1=True),
        _open_swing_bar(9, crash_end=True),
        _open_swing_bar(10, crash_b1=True),
        _open_swing_bar(11, crash_b1=True),
        _tom_outro_bar(12, variant='entry'),
        _tom_outro_bar(13, variant='steady'),
        _tom_outro_bar(14, variant='steady'),
        _tom_outro_bar(15, variant='mid_hihat'),
        _tom_outro_bar(16, variant='steady'),
        _tom_outro_bar(17, variant='steady'),
        _tom_outro_bar(18, variant='mid_hihat'),
        _tom_outro_bar(19, variant='exit'),
        ScoreBar(21, 20 * 1920, 1920, 4, 4, ()),
    ]
    xml_path = tmp_path / 'tom_ostinato_outro_4444.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    measures = root.findall('./part/measure')
    assert len(measures) == 20
    breaks = [
        m.attrib['number']
        for m in measures
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['5', '9', '13', '17']


def test_repeating_two_bar_snare_pickup_groove_keeps_four_bar_lines(tmp_path: Path) -> None:
    def _hh_intro_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'side_stick'),
                ScoreNote(720, 'kick'),
                ScoreNote(1440, 'side_stick'),
                ScoreNote(1680, 'kick'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _ride_a_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'ride_or_bell') for t in (0, 480, 960, 1440)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(720, 'kick'),
                ScoreNote(960, 'snare'),
                ScoreNote(1680, 'snare'),
                ScoreNote(1800, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _ride_b_bar(bar_idx: int, *, steady_end: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'ride_or_bell') for t in (0, 480, 960, 1440)]
        notes.extend([ScoreNote(0, 'kick'), ScoreNote(720, 'kick'), ScoreNote(960, 'snare')])
        if not steady_end:
            notes.append(ScoreNote(240, 'snare'))
        notes.append(ScoreNote(1680, 'kick'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    fill_bar = ScoreBar(
        20,
        19 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'kick'),
            ScoreNote(0, 'ride_or_bell'),
            ScoreNote(240, 'snare'),
            ScoreNote(360, 'snare'),
            ScoreNote(600, 'snare'),
            ScoreNote(720, 'snare'),
            ScoreNote(840, 'tom_high_or_mid'),
            ScoreNote(960, 'tom_high_or_mid'),
            ScoreNote(1200, 'tom_high_or_mid'),
            ScoreNote(1440, 'snare'),
        ),
    )

    def _open_chorus_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        cym = 'crash' if crash_b1 else 'hihat_open'
        notes = [
            ScoreNote(0, cym),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'hihat_open'),
            ScoreNote(960, 'snare'),
            ScoreNote(1440, 'hihat_open'),
            ScoreNote(1680, 'kick'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    ride_section = [
        _ride_a_bar(i) if (i - 4) % 2 == 0 else _ride_b_bar(i) for i in range(4, 18)
    ]
    bars = [
        *(_hh_intro_bar(i) for i in range(4)),
        *ride_section,
        _ride_b_bar(18, steady_end=True),
        fill_bar,
        _open_chorus_bar(20, crash_b1=True),
        *(_open_chorus_bar(i) for i in range(21, 24)),
    ]
    xml_path = tmp_path / 'two_bar_snare_pickup_4444.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['5', '9', '13', '17', '21']


def test_same_cymbal_sparse_pickup_after_long_multirest_starts_reentry_on_new_system(
    tmp_path: Path,
) -> None:
    def _verse_hh_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    dense_fill = ScoreBar(
        4,
        3 * 1920,
        1920,
        4,
        4,
        tuple(
            [ScoreNote(t, 'snare') for t in range(0, 1920, 120)]
            + [ScoreNote(t, 'kick') for t in range(0, 1920, 480)]
        ),
    )
    pickup_bar = ScoreBar(
        12,
        11 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(1200, 'hihat_closed'),
            ScoreNote(1440, 'hihat_closed'),
            ScoreNote(1680, 'hihat_closed'),
        ),
    )

    def _reentry_groove_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(t, 'kick') for t in (0, 480, 960, 1440)
            ]
            + [
                ScoreNote(t, 'side_stick') for t in (0, 480, 960, 1440)
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        *(_verse_hh_bar(i) for i in range(3)),
        dense_fill,
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(4, 11)),
        pickup_bar,
        *(_reentry_groove_bar(i) for i in range(12, 28)),
    ]
    xml_path = tmp_path / 'same_cymbal_pickup_mr7_4444.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    assert [int(n.text or '0') for n in root.findall('.//measure-style/multiple-rest')] == [7]
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['5', '13', '17', '21', '25']


def test_mixed_open_closed_hihat_chorus_starts_on_new_system_and_keeps_four_bar_lines(
    tmp_path: Path,
) -> None:
    def _closed_ticks(
        bar_idx: int, ticks: tuple[int, ...], *, crash_b1: bool = False
    ) -> ScoreBar:
        notes: list[ScoreNote] = []
        for t in ticks:
            if t == 0 and crash_b1:
                notes.append(ScoreNote(0, 'crash'))
            elif t not in (480, 1440):
                notes.append(ScoreNote(t, 'hihat_closed'))
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _mixed_disco_bar(
        bar_idx: int,
        hhc_ticks: tuple[int, ...],
        hho_ticks: tuple[int, ...],
        *,
        crash_b1: bool = False,
        tom_fill: bool = False,
        extra_snare_ticks: tuple[int, ...] = (),
    ) -> ScoreBar:
        notes: list[ScoreNote] = [ScoreNote(t, 'kick') for t in (0, 480, 960, 1440)]
        if crash_b1:
            notes.append(ScoreNote(0, 'crash'))
        notes.extend(ScoreNote(t, 'hihat_closed') for t in hhc_ticks)
        notes.extend(ScoreNote(t, 'hihat_open') for t in hho_ticks)
        snare_ticks = (480,) if tom_fill else (480, 1440, *extra_snare_ticks)
        notes.extend(ScoreNote(t, 'snare') for t in snare_ticks)
        if tom_fill:
            notes.extend(ScoreNote(t, 'tom_high_or_mid') for t in (1440, 1560, 1680, 1800))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    ticks12 = (0, 240, 360, 480, 600, 720, 960, 1080, 1200, 1440, 1560, 1680)
    ticks16 = tuple(range(0, 1920, 120))
    ticks14 = (0, 240, 360, 480, 600, 720, 840, 960, 1200, 1320, 1440, 1560, 1680, 1800)

    bar4_pre = _mixed_disco_bar(
        3,
        hhc_ticks=(0, 240, 360, 600, 720, 840),
        hho_ticks=(960, 1080, 1200, 1320, 1560, 1680, 1800),
    )
    bar5_snare_fill = ScoreBar(
        4 + 1,
        4 * 1920,
        1920,
        4,
        4,
        tuple(
            [ScoreNote(t, 'kick') for t in (0, 480, 960, 1440)]
            + [ScoreNote(t, 'snare') for t in range(960, 1920, 120)]
        ),
    )

    chorus1 = [
        _mixed_disco_bar(
            5,
            crash_b1=True,
            hhc_ticks=(240, 600, 720, 840),
            hho_ticks=(1200, 1320, 1560, 1680, 1800, 960),
        ),
        _mixed_disco_bar(
            6,
            hhc_ticks=(0, 240, 360, 600, 720, 840),
            hho_ticks=(960, 1200, 1320, 1560, 1680, 1800),
        ),
        _mixed_disco_bar(
            7,
            hhc_ticks=(0, 240, 360, 600, 720, 840),
            hho_ticks=(960, 1200, 1320, 1560, 1680, 1800),
        ),
        _mixed_disco_bar(
            8,
            hhc_ticks=(0, 240, 360, 600, 720),
            hho_ticks=(840, 960, 1080, 1200, 1320),
            tom_fill=True,
        ),
    ]
    chorus2 = [
        _mixed_disco_bar(
            9,
            crash_b1=True,
            hhc_ticks=(240, 600, 720, 840),
            hho_ticks=(960, 1200, 1320, 1560, 1680, 1800),
        ),
        _mixed_disco_bar(
            10,
            hhc_ticks=(0, 240, 360, 600, 720, 840),
            hho_ticks=(960, 1080, 1200, 1320, 1560, 1680),
            extra_snare_ticks=(1800,),
        ),
        _mixed_disco_bar(
            11,
            hhc_ticks=(0, 240, 360, 600, 720, 840),
            hho_ticks=tuple(t for t in ticks14 if t not in (0, 240, 360, 480, 600, 720, 840, 1440)),
        ),
        _mixed_disco_bar(
            12,
            hhc_ticks=(240,),
            hho_ticks=(600, 720),
            extra_snare_ticks=(1200, 1560, 1680, 1800),
        ),
    ]

    bars = [
        _closed_ticks(0, ticks12, crash_b1=True),
        _closed_ticks(1, ticks16),
        _closed_ticks(2, ticks16),
        bar4_pre,
        bar5_snare_fill,
        *chorus1,
        *chorus2,
    ]
    xml_path = tmp_path / 'mixed_hihat_chorus_44.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['6', '10']

    # Occasional (<40%) open hi-hat accents inside a closed hi-hat groove stay in closed ostinato.
    base_hhc = (0, 240, 360, 480, 600, 720, 960, 1200, 1440, 1680)
    accented_closed = [
        ScoreBar(
            i + 1,
            i * 1920,
            1920,
            4,
            4,
            tuple(
                [ScoreNote(t, 'kick') for t in (0, 960)]
                + [ScoreNote(t, 'snare') for t in (480, 1440)]
                + [ScoreNote(t, 'hihat_closed') for t in base_hhc]
                + ([ScoreNote(t, 'hihat_open') for t in (840, 1080, 1320)] if i == 1 else [])
            ),
        )
        for i in range(4)
    ]
    xml_closed = tmp_path / 'occasional_open_accent_stays_single_line.musicxml'
    build_musicxml(xml_closed, accented_closed)
    assert validate_musicxml(xml_closed, strict_xsd=True).valid is True
    root_closed = ET.parse(xml_closed).getroot()
    assert [
        m.attrib['number']
        for m in root_closed.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ] == []


def test_beat4_fill_turnaround_and_dense_four_bar_auto_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _bar1_mixed(bar_idx: int) -> ScoreBar:
        # 11 distinct ticks (idx 0 adds +3.0 -> width 16.5) matching bar 41 in a 4-bar phrase
        notes = [ScoreNote(t, 'kick') for t in (0, 480, 960, 1440)]
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        notes.append(ScoreNote(0, 'crash'))
        notes.extend(ScoreNote(t, 'hihat_closed') for t in (240, 600, 960, 1080))
        notes.extend(ScoreNote(t, 'hihat_open') for t in (720, 1200, 1560, 1680))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _mixed_bar(
        bar_idx: int, *, n_ticks: int = 15, crash_b1: bool = False, tom_b4: bool = False
    ) -> ScoreBar:
        notes = [ScoreNote(t, 'kick') for t in (0, 480, 960, 1440)]
        notes.append(ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'))
        notes.append(ScoreNote(480, 'snare'))
        if not tom_b4:
            notes.append(ScoreNote(1440, 'snare'))
        else:
            notes.extend(ScoreNote(t, 'tom_high_or_mid') for t in (1440, 1560, 1680, 1800))
        if n_ticks == 15:
            notes.extend(ScoreNote(t, 'hihat_closed') for t in (240, 360, 600, 720, 840))
            notes.extend(
                ScoreNote(t, 'hihat_open')
                for t in (960, 1080, 1200, 1320) + (() if tom_b4 else (1560, 1680, 1800))
            )
        elif n_ticks == 14:
            notes.extend(ScoreNote(t, 'hihat_closed') for t in (240, 360, 600, 720, 840))
            notes.extend(
                ScoreNote(t, 'hihat_open') for t in (960, 1200, 1320, 1560, 1680, 1800)
            )
        else:  # 13 ticks with beat-1 crash
            notes.extend(ScoreNote(t, 'hihat_closed') for t in (240, 600, 720, 840))
            notes.extend(
                ScoreNote(t, 'hihat_open') for t in (960, 1200, 1320, 1560, 1680, 1800)
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # Mirror bar 48: beats 1-3 steady mixed hi-hat (cym_1=6, cym_2=3) + beat-4 4x16th snare fill
    bar8_beat4_snare_fill = ScoreBar(
        8,
        7 * 1920,
        1920,
        4,
        4,
        tuple(
            [ScoreNote(t, 'kick') for t in (0, 480, 960, 1440)]
            + [ScoreNote(t, 'hihat_closed') for t in (0, 240, 360, 600, 720)]
            + [ScoreNote(t, 'hihat_open') for t in (840, 960, 1200, 1320)]
            + [ScoreNote(t, 'snare') for t in (480, 1440, 1560, 1680, 1800)]
        ),
    )
    bar9_stop = ScoreBar(
        9, 8 * 1920, 1920, 4, 4, tuple(ScoreNote(t, 'kick') for t in (0, 480, 960))
    )

    def _verse_closed(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'kick') for t in (0, 480, 960, 1440)]
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        notes.append(ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'))
        notes.extend(ScoreNote(t, 'hihat_closed') for t in (240, 720, 1200, 1680))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _bar1_mixed(0),
        _mixed_bar(1, n_ticks=15),
        _mixed_bar(2, n_ticks=15),
        _mixed_bar(3, n_ticks=15, tom_b4=True),
        _mixed_bar(4, n_ticks=13, crash_b1=True),
        _mixed_bar(5, n_ticks=15),
        _mixed_bar(6, n_ticks=14),
        bar8_beat4_snare_fill,
        bar9_stop,
        _verse_closed(9, crash_b1=True),
        *(_verse_closed(i) for i in range(10, 13)),
    ]
    xml_path = tmp_path / 'beat4_fill_4234.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['5', '10']

    import scorecraft.engraver as engraver_mod

    lock_flags: list[bool] = []

    def _fake_render(musicxml: Path, output_dir: Path, **kwargs: object) -> RenderReport:
        lock_flags.append(bool(kwargs.get('lock_system_breaks', False)))
        return RenderReport(available=True, outputs={})

    monkeypatch.setattr(engraver_mod, 'render_with_musescore', _fake_render)
    write_score_bundle(tmp_path / 'dense', bars, export_musescore=True, basename='dense')
    sparse = [_verse_closed(i) for i in range(4)]
    write_score_bundle(tmp_path / 'sparse', sparse, export_musescore=True, basename='sparse')
    assert lock_flags == [True, False]


def test_prelude_five_cell_system_packs_first_phrase_and_auto_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _crash_ride_bar(bar_idx: int, *, n_ticks: int, fill_end: bool = False) -> ScoreBar:
        # Quarter-note kicks in voice 2 avoid dotted durations; voice 1 has 11 or 12 exact ticks.
        notes = [ScoreNote(t, 'kick') for t in (0, 480, 960, 1440)]
        cym_ticks = (0, 240, 480, 720, 960, 1200) if fill_end else (
            0, 240, 480, 720, 960, 1200, 1440, 1680
        )
        notes.extend(ScoreNote(t, 'crash') for t in cym_ticks)
        notes.append(ScoreNote(480, 'snare'))
        if fill_end:
            notes.extend(ScoreNote(t, 'snare') for t in (1440, 1560, 1680, 1800))
            notes.extend(ScoreNote(t, 'hihat_closed') for t in (360, 600))
        elif n_ticks == 12:
            notes.append(ScoreNote(1440, 'snare'))
            notes.extend(ScoreNote(t, 'hihat_closed') for t in (360, 600, 1080, 1560))
        else:
            notes.append(ScoreNote(1440, 'snare'))
            notes.extend(ScoreNote(t, 'hihat_closed') for t in (360, 600, 1080))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _closed_groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'kick') for t in (0, 480, 960, 1440)]
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        notes.append(ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'))
        notes.extend(ScoreNote(t, 'hihat_closed') for t in (240, 720, 1200, 1680))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # System 1 = [MR7(1..7), 8, 9, 10, 11] with sum_w = 9.5 + 14.5 + 13.5 + 13.5 + 14.5 = 65.5.
    bars = [
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(7)),
        _crash_ride_bar(7, n_ticks=12),
        _crash_ride_bar(8, n_ticks=11),
        _crash_ride_bar(9, n_ticks=11),
        _crash_ride_bar(10, n_ticks=12, fill_end=True),
        _closed_groove(11, crash_b1=True),
        *(_closed_groove(i) for i in range(12, 15)),
    ]
    xml_path = tmp_path / 'prelude_five_cell_auto_lock.musicxml'
    build_musicxml(xml_path, bars)
    assert validate_musicxml(xml_path, strict_xsd=True).valid is True
    root = ET.parse(xml_path).getroot()
    assert [int(n.text or '0') for n in root.findall('.//measure-style/multiple-rest')] == [7]
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['12']

    import scorecraft.engraver as engraver_mod

    lock_flags: list[bool] = []

    def _fake_render(musicxml: Path, output_dir: Path, **kwargs: object) -> RenderReport:
        lock_flags.append(bool(kwargs.get('lock_system_breaks', False)))
        return RenderReport(available=True, outputs={})

    monkeypatch.setattr(engraver_mod, 'render_with_musescore', _fake_render)
    write_score_bundle(tmp_path / 'prelude', bars, export_musescore=True, basename='prelude')
    assert lock_flags == [True]


def test_systems_need_lock_protects_five_cell_systems_above_sixty() -> None:
    from scorecraft.musicxml import _systems_need_lock

    assert _systems_need_lock(5, {}, set(), [12.5, 12.75, 12.75, 12.75, 12.75]) is True
    assert _systems_need_lock(5, {}, set(), [9.5, 9.5, 10.75, 11.5, 21.55]) is True
    assert _systems_need_lock(5, {}, set(), [10.5, 11.0, 11.0, 11.0, 11.0]) is True
    assert _systems_need_lock(5, {}, set(), [10.0, 10.5, 11.0, 11.0, 10.5]) is False
    assert _systems_need_lock(6, {}, set(), [9.5, 9.5, 9.5, 9.5, 9.5, 7.5]) is True
    assert _systems_need_lock(6, {}, set(), [6.5, 6.5, 7.0, 7.0, 7.0, 7.0]) is False
    assert _systems_need_lock(4, {}, set(), [16.25, 16.25, 16.25, 16.25]) is False
    assert _systems_need_lock(4, {}, set(), [16.75, 16.75, 16.75, 16.75]) is True


def test_six_bar_phrase_with_strong_turnaround_stop_tag_splits_four_two() -> None:
    def _closed_groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'kick') for t in (0, 960)]
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        notes.append(ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'))
        notes.extend(ScoreNote(t, 'hihat_closed') for t in range(240, 1920, 240))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _crash_ride(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'crash') for t in (0, 480, 960, 1440)]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # 4-bar groove (0..3) + 6-bar section (4..7 crash ride, 8 strong fill, 9 sparse stop)
    # + 4-bar groove (10..13) -> 6-bar phrase splits 4+2 at bars 4, 8, 10.
    fill_notes = [
        ScoreNote(0, 'crash'),
        ScoreNote(0, 'kick'),
        ScoreNote(480, 'crash'),
        ScoreNote(480, 'snare'),
        ScoreNote(960, 'kick'),
        ScoreNote(960, 'snare'),
        ScoreNote(1080, 'snare'),
        ScoreNote(1200, 'snare'),
        ScoreNote(1320, 'snare'),
        ScoreNote(1440, 'snare'),
        ScoreNote(1560, 'tom_floor'),
        ScoreNote(1680, 'tom_floor'),
    ]
    bars = [
        _closed_groove(0, crash_b1=True),
        *(_closed_groove(i) for i in range(1, 4)),
        *(_crash_ride(i) for i in range(4, 8)),
        ScoreBar(9, 8 * 1920, 1920, 4, 4, tuple(fill_notes)),
        ScoreBar(10, 9 * 1920, 1920, 4, 4, (ScoreNote(0, 'snare'), ScoreNote(120, 'kick'))),
        _closed_groove(10, crash_b1=True),
        *(_closed_groove(i) for i in range(11, 14)),
    ]
    # Comfortable 6-bar section (4..9, width <= 75.5) fits cleanly on one line -> [4, 10]
    assert compute_auto_system_breaks(bars) == [4, 10]


def test_non_cymbal_tom_bridge_single_voice_16ths_and_crash_reentry_keep_four_bar_lines() -> None:
    from scorecraft.musicxml import _build_musicxml_str_with_lock_hint

    def _closed_groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'kick') for t in (0, 960)]
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        notes.append(ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'))
        notes.extend(ScoreNote(t, 'hihat_closed') for t in range(240, 1920, 240))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _tom_bridge_16th(bar_idx: int, n_ticks: int) -> ScoreBar:
        ticks = [i * 120 for i in range(n_ticks)]
        notes = [
            ScoreNote(t, 'snare' if t in (480, 1440) else 'tom_floor')
            for t in ticks
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _crash_bar(bar_idx: int, n_crashes: int) -> ScoreBar:
        crash_ticks = (0, 480, 960) if n_crashes == 3 else (0, 480, 960, 1440)
        notes = [ScoreNote(t, 'crash') for t in crash_ticks]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 360, 840, 1200, 1560))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1080, 1440, 1800))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _closed_groove(0, crash_b1=True),
        *(_closed_groove(i) for i in range(1, 4)),
        # Dense single-voice 16th tom bridge (raw widths sum to 72.0, discounted to 67.0 <= 69.0).
        _tom_bridge_16th(4, 16),
        _tom_bridge_16th(5, 15),
        _tom_bridge_16th(6, 16),
        _tom_bridge_16th(7, 15),
        # Second 4-bar bridge system ending on a whole-bar rest before crash-riding re-entry.
        _tom_bridge_16th(8, 12),
        _tom_bridge_16th(9, 10),
        _tom_bridge_16th(10, 8),
        ScoreBar(12, 11 * 1920, 1920, 4, 4, ()),
        # Crash-riding phrase starting with 3 crash hits after the empty bar.
        _crash_bar(12, 3),
        _crash_bar(13, 4),
        _crash_bar(14, 4),
        _crash_bar(15, 4),
    ]
    assert compute_auto_system_breaks(bars) == [4, 8, 12]
    _xml, needs_lock = _build_musicxml_str_with_lock_hint(bars)
    assert needs_lock is True


def test_stripped_kick_backbeat_groove_skeleton_starts_verse_on_four_bar_line() -> None:
    from scorecraft.musicxml import (
        _bar_rhythmic_signature,
        _structural_turnaround_score,
    )

    def _open_chorus(bar_idx: int, *, fill: bool = False) -> ScoreBar:
        notes = [ScoreNote(0, 'crash' if bar_idx in (0, 12) else 'hihat_open')]
        cym_ticks = (240, 480, 720, 960) if fill else (240, 480, 720, 960, 1200, 1440, 1680)
        notes.extend(ScoreNote(t, 'hihat_open') for t in cym_ticks)
        notes.extend(ScoreNote(t, 'kick') for t in (0, 840, 1200, 1320))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1080, 1440))
        if fill:
            notes.extend(
                [
                    ScoreNote(1320, 'tom_high_or_mid'),
                    ScoreNote(1560, 'tom_high_or_mid'),
                    ScoreNote(1680, 'tom_floor'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _verse_closed(bar_idx: int, *, stripped: bool = False, drop_end: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'side_stick'),
            ScoreNote(1320, 'kick'),
            ScoreNote(1440, 'side_stick'),
            ScoreNote(1800, 'side_stick'),
        ]
        if not stripped:
            notes.extend(
                [
                    ScoreNote(0, 'hihat_closed'),
                    ScoreNote(240, 'hihat_closed'),
                    ScoreNote(480, 'hihat_closed'),
                    ScoreNote(720, 'hihat_closed'),
                    ScoreNote(840, 'side_stick'),
                    ScoreNote(960, 'hihat_closed'),
                    ScoreNote(960, 'kick'),
                ]
                if not drop_end
                else [
                    ScoreNote(960, 'hihat_closed'),
                ]
            )
            if not drop_end:
                notes.extend(
                    [
                        ScoreNote(1200, 'hihat_closed'),
                        ScoreNote(1440, 'hihat_closed'),
                        ScoreNote(1680, 'hihat_closed'),
                    ]
                )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _open_chorus(0),
        _open_chorus(1),
        _open_chorus(2),
        _open_chorus(3, fill=True),
        _verse_closed(4, stripped=True),
        *(_verse_closed(i) for i in range(5, 11)),
        _verse_closed(11, drop_end=True),
        *(_open_chorus(i) for i in range(12, 16)),
    ]
    assert compute_auto_system_breaks(bars) == [4, 8, 12]

    # A kick-only four-on-the-floor cadence stop must still score as a turnaround.
    kick_drop_bars = [
        _open_chorus(0, fill=True),
        ScoreBar(2, 1920, 1920, 4, 4, tuple(ScoreNote(t, 'kick') for t in (0, 480, 960, 1440))),
        _open_chorus(2),
    ]
    sigs = [_bar_rhythmic_signature(b) for b in kick_drop_bars]
    assert (
        _structural_turnaround_score(1, kick_drop_bars, [0, 1, 2], [False, False, False], sigs)
        == 1.8
    )


def test_auto_system_breaks_frontloads_four_bar_phrases_on_ties(tmp_path: Path) -> None:
    def _groove_68(bar_idx: int, cymbal: str) -> ScoreBar:
        notes = [
            ScoreNote(0, cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(240, cymbal),
            ScoreNote(480, cymbal),
            ScoreNote(720, cymbal),
            ScoreNote(720, 'snare'),
            ScoreNote(960, cymbal),
            ScoreNote(1200, cymbal),
            ScoreNote(1200, 'kick'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1440, 1440, 6, 8, tuple(notes))

    bars_68 = [
        *(_groove_68(i, 'ride_or_bell') for i in range(9)),
        ScoreBar(10, 9 * 1440, 1440, 6, 8, (ScoreNote(0, 'snare'), ScoreNote(720, 'hihat_closed'))),
        *(_groove_68(i, 'hihat_closed') for i in range(10, 14)),
    ]
    xml_68 = tmp_path / 'frontload_6_8.musicxml'
    build_musicxml(xml_68, bars_68)
    assert validate_musicxml(xml_68, strict_xsd=True).valid is True
    root_68 = ET.parse(xml_68).getroot()
    breaks_68 = [
        m.attrib['number']
        for m in root_68.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks_68 == ['5', '11']

    def _groove_44(bar_idx: int, cymbal: str) -> ScoreBar:
        notes = [ScoreNote(t, cymbal) for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars_44 = [
        *(_groove_44(i, 'hihat_closed') for i in range(6)),
        ScoreBar(7, 6 * 1920, 1920, 4, 4, (ScoreNote(0, 'snare'), ScoreNote(960, 'hihat_closed'))),
        *(_groove_44(i, 'ride_or_bell') for i in range(7, 11)),
    ]
    xml_44 = tmp_path / 'frontload_4_4.musicxml'
    build_musicxml(xml_44, bars_44)
    assert validate_musicxml(xml_44, strict_xsd=True).valid is True
    root_44 = ET.parse(xml_44).getroot()
    breaks_44 = [
        m.attrib['number']
        for m in root_44.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks_44 == ['5', '8']


def test_crash_riding_ostinato_and_section_cadence_five_bar_system(tmp_path: Path) -> None:
    def _hh_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _crash_chorus_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'crash') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1080, 'snare'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1680, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bar16 = ScoreBar(
        16,
        15 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_closed'),
            ScoreNote(480, 'hihat_closed'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'hihat_closed'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'tom_floor'),
        ),
    )
    bar17 = ScoreBar(
        17,
        16 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'snare'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1440, 'tom_high_or_mid'),
            ScoreNote(1680, 'tom_floor'),
        ),
    )
    bars_chorus = [
        *(_hh_bar(i) for i in range(15)),
        bar16,
        bar17,
        *(_crash_chorus_bar(i) for i in range(17, 25)),
    ]
    xml_chorus = tmp_path / 'crash_chorus.musicxml'
    build_musicxml(xml_chorus, bars_chorus)
    assert validate_musicxml(xml_chorus, strict_xsd=True).valid is True
    root_c = ET.parse(xml_chorus).getroot()
    breaks_c = [
        m.attrib['number']
        for m in root_c.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks_c == ['5', '9', '13', '18', '22']

    # Repeating 6-note sparse bridge after a dense fill must not look like a turnaround stop.
    fill_bar = ScoreBar(
        2,
        1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_closed'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'snare'),
            ScoreNote(1080, 'snare'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1320, 'tom_high_or_mid'),
            ScoreNote(1440, 'tom_high_or_mid'),
            ScoreNote(1560, 'tom_floor'),
            ScoreNote(1680, 'tom_floor'),
            ScoreNote(1800, 'tom_floor'),
        ),
    )
    bridge_notes = (
        ScoreNote(0, 'kick'),
        ScoreNote(480, 'snare'),
        ScoreNote(720, 'snare'),
        ScoreNote(960, 'kick'),
        ScoreNote(1440, 'snare'),
        ScoreNote(1680, 'snare'),
    )
    bars_bridge = [
        _hh_bar(0),
        fill_bar,
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, bridge_notes) for i in range(2, 10)),
        _crash_chorus_bar(10),
        *(_crash_chorus_bar(i) for i in range(11, 14)),
    ]
    xml_bridge = tmp_path / 'sparse_bridge.musicxml'
    build_musicxml(xml_bridge, bars_bridge)
    assert validate_musicxml(xml_bridge, strict_xsd=True).valid is True
    root_b = ET.parse(xml_bridge).getroot()
    breaks_b = [
        m.attrib['number']
        for m in root_b.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks_b == ['3', '7', '11']


def test_post_fill_beat1_crash_resolution_starts_next_phrase(tmp_path: Path) -> None:
    def _hh_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _ride_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'ride_or_bell') for t in range(0, 1920, 240)]
        if crash_b1:
            notes[0] = ScoreNote(0, 'crash')
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    fill_8 = ScoreBar(
        8,
        7 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_open'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'hihat_open'),
            ScoreNote(960, 'kick'),
            ScoreNote(960, 'snare'),
            ScoreNote(1080, 'snare'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1320, 'snare'),
            ScoreNote(1440, 'kick'),
            ScoreNote(1440, 'tom_high_or_mid'),
            ScoreNote(1560, 'tom_high_or_mid'),
            ScoreNote(1680, 'tom_floor'),
            ScoreNote(1800, 'tom_floor'),
            ScoreNote(1860, 'snare'),
        ),
    )
    crash_res_9 = ScoreBar(
        9,
        8 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'crash'),
            ScoreNote(960, 'kick'),
        ),
    )
    ride_fill_12 = ScoreBar(
        12,
        11 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'ride_or_bell'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'ride_or_bell'),
            ScoreNote(480, 'ride_or_bell'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'snare'),
            ScoreNote(1200, 'tom_high_or_mid'),
            ScoreNote(1440, 'tom_floor'),
            ScoreNote(1680, 'tom_floor'),
        ),
    )
    bars = [
        *(_hh_bar(i) for i in range(7)),
        fill_8,
        crash_res_9,
        _ride_bar(9, crash_b1=True),
        _ride_bar(10),
        ride_fill_12,
        _ride_bar(12, crash_b1=True),
        *(_ride_bar(i) for i in range(13, 16)),
    ]
    xml_p = tmp_path / 'crash_resolution.musicxml'
    build_musicxml(xml_p, bars)
    assert validate_musicxml(xml_p, strict_xsd=True).valid is True
    root = ET.parse(xml_p).getroot()
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['5', '9', '13']


def test_half1_tom_fill_stop_and_strong_section_boundary_protection(tmp_path: Path) -> None:
    def _ride_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'ride_or_bell') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(600, 'kick'),
                ScoreNote(960, 'kick'),
                ScoreNote(1080, 'snare'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _crash_chorus_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'crash') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bar9 = ScoreBar(
        9,
        8 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(120, 'snare'),
            ScoreNote(240, 'snare'),
            ScoreNote(360, 'snare'),
            ScoreNote(480, 'tom_high_or_mid'),
            ScoreNote(600, 'tom_high_or_mid'),
            ScoreNote(720, 'tom_high_or_mid'),
            ScoreNote(840, 'tom_floor'),
            ScoreNote(960, 'snare'),
            ScoreNote(1200, 'hihat_closed'),
        ),
    )
    bars = [
        *(_ride_bar(i) for i in range(8)),
        bar9,
        *(_crash_chorus_bar(i) for i in range(9, 17)),
    ]
    xml_p = tmp_path / 'half1_tom_stop.musicxml'
    build_musicxml(xml_p, bars)
    assert validate_musicxml(xml_p, strict_xsd=True).valid is True
    root = ET.parse(xml_p).getroot()
    breaks = [
        m.attrib['number']
        for m in root.findall('./part/measure')
        if any(p.attrib.get('new-system') == 'yes' for p in m.findall('print'))
    ]
    assert breaks == ['5', '10', '14']


def test_portable_musescore_discovery_and_offline_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.musescore_install as ms_mod

    monkeypatch.setattr(ms_mod.shutil, 'which', lambda _name: None)
    monkeypatch.delenv('MUSESCORE_BIN', raising=False)
    monkeypatch.setenv('AUTODRUM_TOOL_CACHE', str(tmp_path / 'tools'))

    # 1. MUSESCORE_BIN override wins before PATH/app dirs
    override_bin = tmp_path / 'custom' / 'mscore4'
    override_bin.parent.mkdir(parents=True)
    override_bin.write_bytes(b'bin')
    monkeypatch.setenv('MUSESCORE_BIN', str(override_bin))
    assert find_musescore() == str(override_bin)
    monkeypatch.delenv('MUSESCORE_BIN', raising=False)

    # 2. Private tools cache lookup across darwin, linux, and win32
    darwin_cache = tmp_path / 'cache_darwin'
    darwin_bin = (
        darwin_cache / 'musescore' / MUSESCORE_VERSION / 'MuseScore 4.app' / 'Contents' / 'MacOS'
        / 'mscore'
    )
    darwin_bin.parent.mkdir(parents=True)
    darwin_bin.write_bytes(b'macho')
    monkeypatch.setattr(ms_mod.sys, 'platform', 'darwin')
    assert find_cached_musescore(darwin_cache) == str(darwin_bin)

    linux_cache = tmp_path / 'cache_linux'
    linux_bin = linux_cache / 'musescore' / MUSESCORE_VERSION / 'squashfs-root' / 'AppRun'
    linux_bin.parent.mkdir(parents=True)
    linux_bin.write_bytes(b'#!/bin/sh\n')
    monkeypatch.setattr(ms_mod.sys, 'platform', 'linux')
    assert find_cached_musescore(linux_cache) == str(linux_bin)

    win_cache = tmp_path / 'cache_win'
    win_bin = (
        win_cache
        / 'musescore'
        / MUSESCORE_VERSION
        / 'PFiles64'
        / 'MuseScore 4'
        / 'bin'
        / 'MuseScore4.exe'
    )
    win_bin.parent.mkdir(parents=True)
    win_bin.write_bytes(b'MZ')
    monkeypatch.setattr(ms_mod.sys, 'platform', 'win32')
    assert find_cached_musescore(win_cache) == str(win_bin)

    # 3. ensure_musescore(allow_download=False) fails cleanly without invoking downloader
    empty_cache = tmp_path / 'empty_tools'
    called = False

    def _forbid_install(**_kw: object) -> str:
        nonlocal called
        called = True
        return ''

    monkeypatch.setattr('scorecraft.render.find_musescore', lambda **_kw: None)
    monkeypatch.setattr('scorecraft.render.install_portable_musescore', _forbid_install)
    with pytest.raises(MuseScoreInstallError, match='auto-download disabled'):
        ensure_musescore(tool_cache=empty_cache, allow_download=False)
    assert called is False


def test_portable_musescore_install_sha256_and_cross_platform_unpack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import io

    import scorecraft.musescore_install as ms_mod
    import scorecraft.render as render_mod

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    monkeypatch.setattr(ms_mod.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(render_mod, '_find_system_musescore', lambda: None)
    monkeypatch.delenv('MUSESCORE_BIN', raising=False)

    # 1. SHA-256 mismatch aborts and cleans up staging dirs
    bad_cache = tmp_path / 'bad_sha'
    monkeypatch.setattr(ms_mod.sys, 'platform', 'linux')
    monkeypatch.setattr(ms_mod.platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(ms_mod.urllib.request, 'urlopen', lambda *_a, **_kw: _FakeResp(b'corrupt'))
    with pytest.raises(MuseScoreInstallError, match='SHA-256 check'):
        ms_mod.install_portable_musescore(tool_cache=bad_cache)
    assert list((bad_cache / 'musescore').glob('*')) == []

    # 2. Mocked end-to-end extraction & cache reuse on darwin, linux, and win32
    payload = b'portable-musescore-archive'
    payload_sha = hashlib.sha256(payload).hexdigest()

    for plat, arch, rel_suffix in (
        ('darwin', 'arm64', 'MuseScore 4.app/Contents/MacOS/mscore'),
        ('linux', 'x86_64', 'squashfs-root/AppRun'),
        ('win32', 'AMD64', 'PFiles64/MuseScore 4/bin/MuseScore4.exe'),
    ):
        tool_cache = tmp_path / f'cache_{plat}'
        dl_calls = 0
        cmds: list[list[str]] = []

        monkeypatch.setattr(ms_mod.sys, 'platform', plat)
        monkeypatch.setattr(ms_mod.platform, 'machine', lambda a=arch: a)

        def _fake_urlopen(*_a: object, **_kw: object) -> _FakeResp:
            nonlocal dl_calls
            dl_calls += 1
            return _FakeResp(payload)

        def _fake_run(
            cmd: list[str],
            recorded: list[list[str]] = cmds,
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            recorded.append(list(cmd))
            exe_name = Path(cmd[0]).name
            if exe_name == 'hdiutil' and len(cmd) > 1 and cmd[1] == 'attach':
                mnt = Path(cmd[cmd.index('-mountpoint') + 1])
                app_bin = mnt / 'MuseScore 4.app' / 'Contents' / 'MacOS' / 'mscore'
                app_bin.parent.mkdir(parents=True, exist_ok=True)
                app_bin.write_bytes(b'macho-ms4')
            elif '--appimage-extract' in cmd:
                cwd = Path(str(kwargs['cwd']))
                app_run = cwd / 'squashfs-root' / 'AppRun'
                app_run.parent.mkdir(parents=True, exist_ok=True)
                app_run.write_bytes(b'#!/bin/sh\n')
            elif exe_name == 'msiexec':
                target_arg = next(arg for arg in cmd if arg.startswith('TARGETDIR='))
                target_dir = Path(target_arg.split('=', 1)[1])
                exe = target_dir / 'PFiles64' / 'MuseScore 4' / 'bin' / 'MuseScore4.exe'
                exe.parent.mkdir(parents=True, exist_ok=True)
                exe.write_bytes(b'MZ')
                (target_dir / 'cached_installer.msi').write_bytes(b'msi')
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr(ms_mod.urllib.request, 'urlopen', _fake_urlopen)
        monkeypatch.setattr(ms_mod.subprocess, 'run', _fake_run)

        spec = ms_mod.select_musescore_asset(plat, arch)
        installed = ms_mod.install_portable_musescore(
            tool_cache=tool_cache,
            expected_sha256=payload_sha,
        )
        assert dl_calls == 1
        assert Path(installed).is_file()
        assert Path(installed).as_posix().endswith(rel_suffix)
        install_root = tool_cache / 'musescore' / MUSESCORE_VERSION
        assert not (install_root / 'cached_installer.msi').exists()
        assert list((tool_cache / 'musescore').glob('.install-*')) == []
        if plat == 'darwin':
            assert any(c[:2] == ['hdiutil', 'detach'] for c in cmds)
        elif plat == 'linux':
            assert spec.filename.endswith('-x86_64.AppImage')
        elif plat == 'win32':
            assert spec.filename.endswith('-x86_64.msi')

        # Second call reuses cached binary without downloading again
        assert ms_mod.install_portable_musescore(tool_cache=tool_cache) == installed
        assert find_musescore(tool_cache=tool_cache) == installed
        assert dl_calls == 1


def test_render_with_musescore_auto_install_and_cli_offline_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft
    import scorecraft.render as render_mod

    xml_path = tmp_path / 'score.musicxml'
    build_musicxml(xml_path, [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'kick'),))])

    # 1. render_with_musescore triggers auto-install when missing and handles failure gracefully
    monkeypatch.setattr(render_mod, 'find_musescore', lambda: None)
    monkeypatch.setattr(
        render_mod,
        'install_portable_musescore',
        lambda **_kw: (_ for _ in ()).throw(MuseScoreInstallError('network blocked')),
    )
    rep_err = render_with_musescore(xml_path, tmp_path / 'out_err', allow_download=True)
    assert rep_err.available is False
    assert rep_err.error is not None and 'network blocked' in rep_err.error

    install_calls = 0

    def _fake_install(**_kw: object) -> str:
        nonlocal install_calls
        install_calls += 1
        return '/opt/mscore/mscore'

    monkeypatch.setattr(render_mod, 'install_portable_musescore', _fake_install)
    monkeypatch.setattr(
        render_mod.subprocess,
        'run',
        lambda cmd, **_kw: Path(cmd[cmd.index('-o') + 1]).write_bytes(b'%PDF-1.4\n'),
    )
    rep_ok = render_with_musescore(
        xml_path,
        tmp_path / 'out_ok',
        formats=('pdf',),
        export_thumbnail=False,
        allow_download=True,
    )
    assert install_calls == 1
    assert rep_ok.available is True and Path(rep_ok.outputs['pdf']).is_file()

    # 2. CLI `--pdf` forwards `allow_download=True` vs `--offline` -> `allow_download=False`
    cfg = _tiny_cfg()
    ckpt = tmp_path / 'cli_ms.pt'
    _save_dummy_drumunet_ckpt(ckpt, cfg, seed=11)
    mel_path = tmp_path / 'mel.npy'
    np.save(
        mel_path,
        np.random.default_rng(17).normal(-28.0, 4.0, size=(3, 128, 480)).astype(np.float32),
    )
    recorded_allow_download: list[bool] = []
    real_engrave = scorecraft.engrave_quantize_result

    def _spy_engrave(*args: object, **kwargs: object) -> object:
        recorded_allow_download.append(bool(kwargs.get('allow_download', True)))
        kwargs['export_musescore'] = False
        return real_engrave(*args, **kwargs)

    monkeypatch.setattr(scorecraft, 'engrave_quantize_result', _spy_engrave)
    bars_path = tmp_path / 'ms_bars.json'
    bars_path.write_text(json.dumps([{'start_seconds': 0.0, 'end_seconds': 2.4}]), encoding='utf-8')
    cli_prefix = [
        '--mel',
        str(mel_path),
        '--bars',
        str(bars_path),
        '--weights',
        str(ckpt),
        '--device',
        'cpu',
        '--precision',
        'fp32',
    ]
    cli_main([*cli_prefix, '-o', str(tmp_path / 'sc1'), '--pdf'])
    cli_main([*cli_prefix, '-o', str(tmp_path / 'sc2'), '--pdf', '--offline'])
    assert recorded_allow_download == [True, False]


def test_extended_percussion_kit_musicxml_and_midi(tmp_path: Path) -> None:
    labels = list(EXTENDED_PERCUSSION_KIT.instruments)
    assert len(labels) == 20
    assert set(labels) == set(CANONICAL_9_MAP)
    assert len({spec.midi_note for spec in EXTENDED_PERCUSSION_KIT.instruments.values()}) == len(
        labels
    )

    notes_bar1 = tuple(
        ScoreNote((idx % 8) * 240, lbl) for idx, lbl in enumerate(labels[:10])
    )
    notes_bar2 = tuple(
        ScoreNote((idx % 8) * 240, lbl) for idx, lbl in enumerate(labels[10:])
    )
    bars = [
        ScoreBar(1, 0, 1920, 4, 4, notes_bar1),
        ScoreBar(2, 1920, 1920, 4, 4, notes_bar2),
    ]
    xml_path = tmp_path / 'extended_kit.musicxml'
    build_musicxml(xml_path, bars, profile=EXTENDED_PERCUSSION_KIT)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    xml_text = xml_path.read_text(encoding='utf-8')
    assert 'Cowbell' in xml_text and 'Snare Rimshot' in xml_text and 'Hi-Hat Pedal' in xml_text

    mid_path = tmp_path / 'extended_kit.mid'
    write_midi(mid_path, bars, 120.0, profile=EXTENDED_PERCUSSION_KIT)
    midi_notes = read_midi_notes(mid_path)
    emitted_pitches = {note for _t, note, _vel in midi_notes}
    assert {EXTENDED_PERCUSSION_KIT.instruments[lbl].midi_note for lbl in labels} <= emitted_pitches

    if find_musescore() is not None:
        ride_xml = tmp_path / 'extended_ride_notehead.musicxml'
        ride_bars = [
            ScoreBar(
                1,
                0,
                1920,
                4,
                4,
                (ScoreNote(0, 'ride_or_bell'), ScoreNote(480, 'ride')),
            )
        ]
        build_musicxml(ride_xml, ride_bars, profile=EXTENDED_PERCUSSION_KIT)
        rep_ms = render_with_musescore(
            ride_xml,
            tmp_path / 'ms_ride',
            formats=('mscz',),
            export_thumbnail=False,
            allow_download=False,
        )
        assert rep_ms.available and 'mscz' in rep_ms.outputs
        with zipfile.ZipFile(rep_ms.outputs['mscz'], 'r') as zf:
            mscx_name = next(n for n in zf.namelist() if n.endswith('.mscx'))
            mscx_root = ET.fromstring(zf.read(mscx_name))
        notes_by_pitch = {
            note_el.findtext('pitch'): note_el for note_el in mscx_root.findall('.//Measure//Note')
        }
        assert notes_by_pitch['51'].findtext('head') == 'diamond'
        assert notes_by_pitch['51'].findtext('headType') == 'half'
        assert notes_by_pitch['59'].findtext('head') == 'cross'


def test_explicit_system_breaks_and_auto_breaks(tmp_path: Path) -> None:
    hit_notes = (ScoreNote(0, 'kick'), ScoreNote(0, 'hihat_closed'), ScoreNote(480, 'snare'))
    bars = [
        ScoreBar(
            idx + 1,
            idx * 1920,
            1920,
            4,
            4,
            () if idx in (3, 4) else hit_notes,
        )
        for idx in range(8)
    ]
    auto_breaks = compute_auto_system_breaks(bars, profile=EXTENDED_PERCUSSION_KIT)
    assert all(0 < b < len(bars) for b in auto_breaks)

    xml_path = tmp_path / 'explicit_breaks.musicxml'
    cfg = EngraveConfig(
        system_breaks=(2, 5),
        collapse_empty_bars=False,
        trim_trailing_empty_bars=False,
    )
    build_musicxml(xml_path, bars, profile=EXTENDED_PERCUSSION_KIT, config=cfg)
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors

    root = ET.parse(xml_path).getroot()
    measures = root.findall('./part/measure')
    assert len(measures) == 8
    system_break_measures = [
        int(m.attrib['number'])
        for m in measures
        if m.find('./print[@new-system="yes"]') is not None
    ]
    assert system_break_measures == [3, 6]
    assert root.find('.//multiple-rest') is None


def test_explicit_system_breaks_preserves_multirest_folding(tmp_path: Path) -> None:
    hit_notes = (ScoreNote(0, 'kick'), ScoreNote(480, 'snare'))
    # Empty runs at 0..3 (4 bars), active at 4..7, empty run at 8..9 (2 bars), active tail at 10.
    bars = [
        ScoreBar(
            idx + 1,
            idx * 1920,
            1920,
            4,
            4,
            hit_notes if idx in (4, 5, 6, 7, 10) else (),
        )
        for idx in range(11)
    ]

    xml_path = tmp_path / 'breaks_keep_multirest.musicxml'
    build_musicxml(
        xml_path,
        bars,
        profile=EXTENDED_PERCUSSION_KIT,
        config=EngraveConfig(system_breaks=(6,)),
    )
    rep = validate_musicxml(xml_path, strict_xsd=True)
    assert rep.valid is True, rep.errors
    root = ET.parse(xml_path).getroot()
    mr_counts = [el.text for el in root.findall('.//multiple-rest')]
    assert mr_counts == ['4', '2']
    break_nums = [
        int(m.attrib['number'])
        for m in root.findall('./part/measure')
        if m.find('./print[@new-system="yes"]') is not None
    ]
    assert break_nums == [7]

    # Breaking mid-way inside an empty run splits it cleanly at the break boundary.
    split_bars = [
        ScoreBar(idx + 1, idx * 1920, 1920, 4, 4, hit_notes if idx == 6 else ())
        for idx in range(7)
    ]
    split_xml = tmp_path / 'breaks_split_multirest.musicxml'
    build_musicxml(
        split_xml,
        split_bars,
        profile=EXTENDED_PERCUSSION_KIT,
        config=EngraveConfig(system_breaks=(3,)),
    )
    rep_split = validate_musicxml(split_xml, strict_xsd=True)
    assert rep_split.valid is True, rep_split.errors
    split_root = ET.parse(split_xml).getroot()
    assert [el.text for el in split_root.findall('.//multiple-rest')] == ['3', '3']
    assert [
        int(m.attrib['number'])
        for m in split_root.findall('./part/measure')
        if m.find('./print[@new-system="yes"]') is not None
    ] == [4]


def test_lock_mscz_systems_handles_multirests_trailing_bar_and_fallback(tmp_path: Path) -> None:
    from scorecraft.render import _lock_mscz_systems

    def _write_mscz(path: Path, mscx_text: str) -> None:
        with zipfile.ZipFile(path, 'w') as zf:
            zf.writestr('score.mscx', mscx_text.encode('utf-8'))
            zf.writestr('META-INF/container.xml', b'<container/>')

    # 1. MuseScore 4.4+ with eid: leading MR + trailing MR (duplicated LayoutBreak on wrapper) +
    #    1-bar final system (should NOT be locked).
    mscx_eid = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.70">
  <Score>
    <Staff>
      <Measure><eid>S1_A</eid><voice/></Measure>
      <Measure len="8/4"><multiMeasureRest>2</multiMeasureRest><eid>W1</eid><voice/></Measure>
      <Measure><eid>S1_A2</eid><voice/></Measure>
      <Measure><eid>S1_B</eid><LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S2_A</eid><voice/></Measure>
      <Measure><eid>S2_M1</eid><voice/></Measure>
      <Measure len="12/4"><multiMeasureRest>3</multiMeasureRest><eid>W2</eid>
        <LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S2_M2</eid><voice/></Measure>
      <Measure><eid>S2_B</eid><LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S3_ONLY</eid><voice/></Measure>
    </Staff>
  </Score>
</museScore>"""
    modern = tmp_path / 'modern.mscz'
    _write_mscz(modern, mscx_eid)
    assert _lock_mscz_systems(modern) is True
    with zipfile.ZipFile(modern, 'r') as zf:
        assert zf.read('META-INF/container.xml') == b'<container/>'
        mod_root = ET.fromstring(zf.read('score.mscx'))
    locks = mod_root.findall('.//SystemLocks/systemLock')
    assert [
        (lk.findtext('startMeasure'), lk.findtext('endMeasure')) for lk in locks
    ] == [('S1_A', 'S1_B'), ('S2_A', 'S2_B')]
    assert [
        m.findtext('stretch')
        for m in mod_root.findall('.//Staff/Measure')
        if m.find('multiMeasureRest') is not None
    ] == ['9', '9']

    # 2. Legacy MuseScore (<4.4) without eid: inserts nobreak between visual cells, never inside MR.
    mscx_legacy = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.20">
  <Score>
    <Staff>
      <Measure><voice/></Measure>
      <Measure len="8/4"><multiMeasureRest>2</multiMeasureRest><voice/></Measure>
      <Measure><voice/></Measure>
      <Measure><LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><voice/></Measure>
    </Staff>
  </Score>
</museScore>"""
    legacy = tmp_path / 'legacy.mscz'
    _write_mscz(legacy, mscx_legacy)
    assert _lock_mscz_systems(legacy) is True
    with zipfile.ZipFile(legacy, 'r') as zf:
        leg_root = ET.fromstring(zf.read('score.mscx'))
    assert leg_root.find('.//SystemLocks') is None
    real_ms = [
        m for m in leg_root.findall('.//Staff/Measure') if m.find('multiMeasureRest') is None
    ]
    nobreaks = [
        [lb.findtext('subtype') for lb in m.findall('LayoutBreak')]
        for m in real_ms
    ]
    assert nobreaks == [[], ['nobreak'], ['line'], []]


def test_sparse_multirest_balancing_and_musescore_rendering(tmp_path: Path) -> None:
    from scorecraft.render import (
        _balance_mscz_sparse_multirests,
        _musicxml_has_sparse_multirest_system,
    )

    def _write_musicxml(name: str, body: str) -> Path:
        p = tmp_path / name
        p.write_text(f'<score-partwise version="4.0"><part id="P1">{body}</part></score-partwise>')
        return p

    # Non-last [1 content + 3-bar MMR] -> True
    xml_1_mmr = _write_musicxml(
        'one_mmr.musicxml',
        '<measure number="1"><print new-system="yes"/></measure>'
        '<measure number="2"><attributes><measure-style><multiple-rest>3</multiple-rest>'
        '</measure-style></attributes></measure>'
        '<measure number="3"/><measure number="4"/>'
        '<measure number="5"><print new-system="yes"/></measure>',
    )
    assert _musicxml_has_sparse_multirest_system(xml_1_mmr) is True

    # Non-last [2 content + 2-bar MMR] -> True
    xml_2_mmr = _write_musicxml(
        'two_mmr.musicxml',
        '<measure number="1"/><measure number="2"/>'
        '<measure number="3"><attributes><measure-style><multiple-rest>2</multiple-rest>'
        '</measure-style></attributes></measure><measure number="4"/>'
        '<measure number="5"><print new-system="yes"/></measure>',
    )
    assert _musicxml_has_sparse_multirest_system(xml_2_mmr) is True

    # Last system [1 content + 3-bar MMR], solo MMR, or 4-cell MMR row -> False
    xml_ignored = _write_musicxml(
        'ignored.musicxml',
        '<measure number="1"><attributes><measure-style><multiple-rest>4</multiple-rest>'
        '</measure-style></attributes></measure><measure number="2"/>'
        '<measure number="3"/><measure number="4"/>'
        '<measure number="5"><print new-system="yes"/></measure>'
        '<measure number="6"/><measure number="7"/>'
        '<measure number="8"><attributes><measure-style><multiple-rest>2</multiple-rest>'
        '</measure-style></attributes></measure><measure number="9"/>'
        '<measure number="10"><print new-system="yes"/></measure>'
        '<measure number="11"><attributes><measure-style><multiple-rest>2</multiple-rest>'
        '</measure-style></attributes></measure><measure number="12"/>',
    )
    assert _musicxml_has_sparse_multirest_system(xml_ignored) is False

    # _balance_mscz_sparse_multirests stretches & locks only non-last sparse MMR systems
    mscz_path = tmp_path / 'balance.mscz'
    mscx = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.70">
  <Score>
    <Staff>
      <Measure><eid>S0_A</eid><voice/></Measure>
      <Measure><eid>S0_M1</eid><voice/></Measure>
      <Measure len="8/4"><multiMeasureRest>2</multiMeasureRest><eid>W0</eid>
        <LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S0_B</eid><LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S1_A</eid><voice/></Measure>
      <Measure><eid>S1_B</eid><voice/></Measure>
      <Measure><eid>S1_M1</eid><voice/></Measure>
      <Measure len="12/4"><multiMeasureRest>3</multiMeasureRest><eid>W1</eid>
        <LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S1_M2</eid><voice/></Measure>
      <Measure><eid>S1_C</eid><LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S2_A</eid><voice/></Measure>
      <Measure><eid>S2_B</eid><voice/></Measure>
      <Measure><eid>S2_C</eid><voice/></Measure>
      <Measure><eid>S2_M1</eid><voice/></Measure>
      <Measure len="8/4"><multiMeasureRest>2</multiMeasureRest><eid>W2</eid>
        <LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S2_D</eid><LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S3_A</eid><voice/></Measure>
      <Measure><eid>S3_M1</eid><voice/></Measure>
      <Measure len="8/4"><multiMeasureRest>2</multiMeasureRest><eid>W3</eid><voice/></Measure>
      <Measure><eid>S3_B</eid><voice/></Measure>
    </Staff>
  </Score>
</museScore>"""
    with zipfile.ZipFile(mscz_path, 'w') as zf:
        zf.writestr('score.mscx', mscx.encode('utf-8'))
    assert _balance_mscz_sparse_multirests(mscz_path) is True
    with zipfile.ZipFile(mscz_path, 'r') as zf:
        bal_root = ET.fromstring(zf.read('score.mscx'))
    stretches = [
        (m.findtext('eid'), m.findtext('stretch'))
        for m in bal_root.findall('.//Staff/Measure')
        if m.find('multiMeasureRest') is not None
    ]
    assert stretches == [('W0', '9'), ('W1', '3'), ('W2', None), ('W3', None)]
    assert [
        (lk.findtext('startMeasure'), lk.findtext('endMeasure'))
        for lk in bal_root.findall('.//SystemLocks/systemLock')
    ] == [('S0_A', 'S0_B'), ('S1_A', 'S1_C')]

    if find_musescore() is None:
        return

    groove_notes = tuple(
        [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        + [
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
    )
    sparse_hit = (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'), ScoreNote(960, 'snare'))
    bars = [
        ScoreBar(1, 0, 1920, 4, 4, groove_notes),
        ScoreBar(2, 1920, 1920, 4, 4, groove_notes),
        ScoreBar(3, 3840, 1920, 4, 4, groove_notes),
        ScoreBar(4, 5760, 1920, 4, 4, groove_notes),
        ScoreBar(5, 7680, 1920, 4, 4, sparse_hit),
        ScoreBar(6, 9600, 1920, 4, 4, ()),
        ScoreBar(7, 11520, 1920, 4, 4, ()),
        ScoreBar(8, 13440, 1920, 4, 4, ()),
        ScoreBar(9, 15360, 1920, 4, 4, groove_notes),
        ScoreBar(10, 17280, 1920, 4, 4, groove_notes),
        ScoreBar(11, 19200, 1920, 4, 4, groove_notes),
        ScoreBar(12, 21120, 1920, 4, 4, groove_notes),
    ]
    real_xml = tmp_path / 'real_sparse_mmr.musicxml'
    build_musicxml(
        real_xml,
        bars,
        metadata=ScoreMetadata(title='Sparse MMR', bpm=108.0),
        profile=EXTENDED_PERCUSSION_KIT,
        config=EngraveConfig(system_breaks=(4, 8)),
    )
    rep = render_with_musescore(
        real_xml,
        tmp_path / 'out_sparse_mmr',
        formats=('mpos',),
        export_thumbnail=False,
        allow_download=False,
        lock_system_breaks=False,
    )
    assert rep.available and 'mpos' in rep.outputs
    els = ET.parse(rep.outputs['mpos']).getroot().findall('./elements/element')
    assert len(els) == 10
    assert abs(float(els[4].attrib['y']) - float(els[5].attrib['y'])) < 50.0
    w_bar = float(els[4].attrib['sx'])
    w_mmr = float(els[5].attrib['sx'])
    assert w_bar / (w_bar + w_mmr) < 0.40


def test_short_last_system_fill_limit_and_stretch_balancing(tmp_path: Path) -> None:
    from scorecraft.render import (
        _musescore_style_xml,
        _rewrite_mscz_systems,
    )

    assert '<lastSystemFillLimit>0.9</lastSystemFillLimit>' in _musescore_style_xml(
        True, last_system_fill_limit=0.9
    )
    assert 'lastSystemFillLimit' not in _musescore_style_xml(True)

    # 1. Multi-system with 3 visual cells on last system (MMR + 2 content bars):
    #    content measures get <stretch>1.3</stretch>, MMR measures stay untouched, last row locked.
    mscz_3 = tmp_path / 'short_last_3.mscz'
    mscx_3 = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.70">
  <Score>
    <Staff>
      <Measure><eid>S0_A</eid><voice/></Measure>
      <Measure><eid>S0_B</eid><LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S1_M1</eid><voice/></Measure>
      <Measure len="8/4"><multiMeasureRest>2</multiMeasureRest><eid>W1</eid><voice/></Measure>
      <Measure><eid>S1_M2</eid><voice/></Measure>
      <Measure><eid>S1_B</eid><voice/></Measure>
      <Measure><eid>S1_C</eid><voice/></Measure>
    </Staff>
  </Score>
</museScore>"""
    with zipfile.ZipFile(mscz_3, 'w') as zf:
        zf.writestr('score.mscx', mscx_3.encode('utf-8'))
    assert (
        _rewrite_mscz_systems(
            mscz_3, lock_all=False, balance_sparse_mmr=False, balance_short_last=True
        )
        is True
    )
    with zipfile.ZipFile(mscz_3, 'r') as zf:
        root_3 = ET.fromstring(zf.read('score.mscx'))
    stretches_3 = {
        m.findtext('eid'): m.findtext('stretch') for m in root_3.findall('.//Staff/Measure')
    }
    assert stretches_3['S1_M1'] is None
    assert stretches_3['S1_M2'] is None
    assert stretches_3['W1'] is None
    assert stretches_3['S1_B'] == '1.3'
    assert stretches_3['S1_C'] == '1.3'
    assert [
        (lk.findtext('startMeasure'), lk.findtext('endMeasure'))
        for lk in root_3.findall('.//SystemLocks/systemLock')
    ] == [('S1_M1', 'S1_C')]

    # 2. Multi-system with 1 visual cell on last system: stretched without SystemLocks.
    mscz_1 = tmp_path / 'short_last_1.mscz'
    mscx_1 = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.70">
  <Score>
    <Staff>
      <Measure><eid>S0_A</eid><voice/></Measure>
      <Measure><eid>S0_B</eid><LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S1_ONLY</eid><voice/></Measure>
    </Staff>
  </Score>
</museScore>"""
    with zipfile.ZipFile(mscz_1, 'w') as zf:
        zf.writestr('score.mscx', mscx_1.encode('utf-8'))
    assert (
        _rewrite_mscz_systems(
            mscz_1, lock_all=False, balance_sparse_mmr=False, balance_short_last=True
        )
        is True
    )
    with zipfile.ZipFile(mscz_1, 'r') as zf:
        root_1 = ET.fromstring(zf.read('score.mscx'))
    assert root_1.findall('.//SystemLocks/systemLock') == []
    stretches_1 = {
        m.findtext('eid'): m.findtext('stretch') for m in root_1.findall('.//Staff/Measure')
    }
    assert stretches_1['S1_ONLY'] == '1.3'

    # 3. Multi-system with 4 visual cells on last system: left completely untouched.
    mscz_4 = tmp_path / 'last_4.mscz'
    mscx_4 = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.70">
  <Score>
    <Staff>
      <Measure><eid>S0_A</eid><LayoutBreak><subtype>line</subtype></LayoutBreak><voice/></Measure>
      <Measure><eid>S1_A</eid><voice/></Measure>
      <Measure><eid>S1_B</eid><voice/></Measure>
      <Measure><eid>S1_C</eid><voice/></Measure>
      <Measure><eid>S1_D</eid><voice/></Measure>
    </Staff>
  </Score>
</museScore>"""
    with zipfile.ZipFile(mscz_4, 'w') as zf:
        zf.writestr('score.mscx', mscx_4.encode('utf-8'))
    assert (
        _rewrite_mscz_systems(
            mscz_4, lock_all=False, balance_sparse_mmr=False, balance_short_last=True
        )
        is True
    )
    with zipfile.ZipFile(mscz_4, 'r') as zf:
        root_4 = ET.fromstring(zf.read('score.mscx'))
    assert all(m.find('stretch') is None for m in root_4.findall('.//Staff/Measure'))
    assert root_4.findall('.//SystemLocks/systemLock') == []

    if find_musescore() is None:
        return

    groove_notes = tuple(
        [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        + [
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
    )
    sparse_notes = (
        ScoreNote(0, 'crash'),
        ScoreNote(0, 'kick'),
        ScoreNote(960, 'snare'),
    )

    def _render_sys_ratios(
        n_tail: int, tail_notes: tuple[ScoreNote, ...]
    ) -> list[tuple[int, float]]:
        bars = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, groove_notes) for i in range(4)] + [
            ScoreBar(5 + i, (4 + i) * 1920, 1920, 4, 4, tail_notes) for i in range(n_tail)
        ]
        xml_path = tmp_path / f'tail_{n_tail}.musicxml'
        build_musicxml(
            xml_path,
            bars,
            metadata=ScoreMetadata(title=f'Tail {n_tail}', bpm=120.0),
            profile=EXTENDED_PERCUSSION_KIT,
            config=EngraveConfig(system_breaks=(4,)),
        )
        rep = render_with_musescore(
            xml_path,
            tmp_path / f'out_tail_{n_tail}',
            formats=('mpos',),
            export_thumbnail=False,
            allow_download=False,
            lock_system_breaks=False,
        )
        assert rep.available and 'mpos' in rep.outputs
        els = ET.parse(rep.outputs['mpos']).getroot().findall('./elements/element')
        rows: list[list[tuple[float, float]]] = []
        last_y: float | None = None
        for el in els:
            x0 = float(el.attrib['x'])
            y0 = float(el.attrib['y'])
            w = float(el.attrib['sx'])
            if last_y is None or abs(y0 - last_y) > 200.0:
                rows.append([(x0, w)])
            else:
                rows[-1].append((x0, w))
            last_y = y0
        return [(len(r), max(x + w for x, w in r) - min(x for x, _ in r)) for r in rows]

    ratios_2 = _render_sys_ratios(2, groove_notes)
    assert len(ratios_2) == 2 and ratios_2[0][0] == 4 and ratios_2[1][0] == 2
    assert 0.35 <= ratios_2[1][1] / ratios_2[0][1] <= 0.65

    ratios_3 = _render_sys_ratios(3, groove_notes)
    assert len(ratios_3) == 2 and ratios_3[0][0] == 4 and ratios_3[1][0] == 3
    assert 0.50 <= ratios_3[1][1] / ratios_3[0][1] <= 0.80

    ratios_4 = _render_sys_ratios(4, sparse_notes)
    assert len(ratios_4) == 2 and ratios_4[0][0] == 4 and ratios_4[1][0] == 4
    assert ratios_4[1][1] / ratios_4[0][1] >= 0.95


def test_render_with_musescore_locks_dense_custom_system_breaks(tmp_path: Path) -> None:
    if find_musescore() is None:
        pytest.skip('MuseScore 4 binary not available')

    def _mpos_row_counts(mpos_path: Path) -> list[int]:
        root = ET.parse(mpos_path).getroot()
        rows: list[tuple[float, int]] = []
        for el in root.findall('./elements/element'):
            y = float(el.attrib['y'])
            if not rows or abs(rows[-1][0] - y) > 200.0:
                rows.append((y, 1))
            else:
                rows[-1] = (rows[-1][0], rows[-1][1] + 1)
        return [cnt for _, cnt in rows]

    dense_notes_list: list[ScoreNote] = []
    for step in range(16):
        tk = step * 120
        dense_notes_list.append(ScoreNote(tk, 'hihat_closed', velocity=90))
        if step in (0, 3, 6, 8, 10, 14):
            dense_notes_list.append(ScoreNote(tk, 'kick', velocity=100))
        if step in (4, 12):
            dense_notes_list.append(ScoreNote(tk, 'snare', velocity=100))
    dense_notes = tuple(dense_notes_list)
    dense_bars = [
        ScoreBar(idx + 1, idx * 1920, 1920, 4, 4, dense_notes) for idx in range(10)
    ]
    dense_xml = tmp_path / 'dense_5_5.musicxml'
    build_musicxml(
        dense_xml,
        dense_bars,
        metadata=ScoreMetadata(title='Dense 5+5', bpm=106.0),
        profile=EXTENDED_PERCUSSION_KIT,
        config=EngraveConfig(system_breaks=(5,)),
    )
    rep = render_with_musescore(
        dense_xml,
        tmp_path / 'out_dense',
        formats=('svg', 'mpos', 'mscz'),
        export_thumbnail=False,
        allow_download=False,
        lock_system_breaks=True,
    )
    assert rep.available and 'mpos' in rep.outputs and 'mscz' in rep.outputs
    assert _mpos_row_counts(Path(rep.outputs['mpos'])) == [5, 5]
    with zipfile.ZipFile(rep.outputs['mscz'], 'r') as zf:
        mscx_name = next(n for n in zf.namelist() if n.endswith('.mscx'))
        mscx_root = ET.fromstring(zf.read(mscx_name))
    assert len(mscx_root.findall('.//SystemLocks/systemLock')) == 2

    # Leading 4-bar multirest + 6 dense bars -> break at 8 gives [5, 2] visual cells
    mr_bars = [
        ScoreBar(idx + 1, idx * 1920, 1920, 4, 4, () if idx < 4 else dense_notes)
        for idx in range(10)
    ]
    mr_xml = tmp_path / 'mr_dense.musicxml'
    build_musicxml(
        mr_xml,
        mr_bars,
        metadata=ScoreMetadata(title='MR + 4 Dense', bpm=106.0),
        profile=EXTENDED_PERCUSSION_KIT,
        config=EngraveConfig(system_breaks=(8,)),
    )
    mr_rep = render_with_musescore(
        mr_xml,
        tmp_path / 'out_mr',
        formats=('mpos', 'mscz'),
        export_thumbnail=False,
        allow_download=False,
        lock_system_breaks=True,
    )
    assert mr_rep.available and 'mpos' in mr_rep.outputs
    assert _mpos_row_counts(Path(mr_rep.outputs['mpos'])) == [5, 2]


def test_run_musescore_cmd_avoids_pipe_and_recovers_error_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scorecraft.render as render_mod

    seen: list[dict[str, object]] = []
    mode = {'kind': 'stderr'}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        seen.append({'cmd': cmd, **kwargs})
        assert kwargs.get('stdout') is not subprocess.PIPE
        assert kwargs.get('stderr') is subprocess.STDOUT
        assert kwargs.get('stdin') is subprocess.DEVNULL
        if mode['kind'] == 'stderr':
            raise subprocess.CalledProcessError(returncode=-6, cmd=cmd, stderr='mutex abort\nmore')
        if mode['kind'] == 'log_fp':
            log_fp = kwargs['stdout']
            assert hasattr(log_fp, 'write')
            log_fp.write(b'\n  file-backed log detail  \nsecond line\n')
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr=None)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(render_mod.subprocess, 'run', fake_run)

    assert render_mod._run_musescore_cmd(['mscore', '-v']) == (-6, 'mutex abort')
    mode['kind'] = 'log_fp'
    assert render_mod._run_musescore_cmd(['mscore', '-v']) == (1, 'file-backed log detail')
    mode['kind'] = 'ok'
    assert render_mod._run_musescore_cmd(['mscore', '-v']) == (0, '')
    assert len(seen) == 3


def test_musicxml_schema_integrity_tolerates_crlf_lf_and_rejects_tampering(
    tmp_path: Path,
) -> None:
    import scorecraft.validate as validate_mod
    from scorecraft.validate import MUSICXML_SCHEMA_SHA256, _musicxml_schema

    bundled_dir = Path(validate_mod.__file__).resolve().parent / 'schemas' / 'musicxml-4.0'
    orig_bytes = {name: (bundled_dir / name).read_bytes() for name in MUSICXML_SCHEMA_SHA256}

    for name, raw in orig_bytes.items():
        crlf = raw.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        (tmp_path / name).write_bytes(crlf)
    assert _musicxml_schema(tmp_path) == tmp_path / 'musicxml.xsd'

    for name, raw in orig_bytes.items():
        (tmp_path / name).write_bytes(raw.replace(b'\r\n', b'\n'))
    assert _musicxml_schema(tmp_path) == tmp_path / 'musicxml.xsd'

    (tmp_path / 'xml.xsd').write_bytes(orig_bytes['xml.xsd'] + b' ')
    with pytest.raises(RuntimeError, match='failed integrity verification: xml.xsd'):
        _musicxml_schema(tmp_path)

    (tmp_path / 'xml.xsd').write_bytes(orig_bytes['xml.xsd'])
    (tmp_path / 'xlink.xsd').unlink()
    with pytest.raises(RuntimeError, match='schema is missing'):
        _musicxml_schema(tmp_path)


def test_install_portable_musescore_reports_progress_and_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import io

    import scorecraft.musescore_install as ms_mod
    import scorecraft.render as render_mod

    payload = b'portable-musescore-progress-archive'
    payload_sha = hashlib.sha256(payload).hexdigest()

    class _HeaderResp(io.BytesIO):
        headers = {'Content-Length': str(len(payload))}

        def __enter__(self) -> _HeaderResp:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    monkeypatch.setattr(ms_mod.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(render_mod, '_find_system_musescore', lambda: None)
    monkeypatch.delenv('MUSESCORE_BIN', raising=False)
    monkeypatch.setattr(ms_mod.sys, 'platform', 'linux')
    monkeypatch.setattr(ms_mod.platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(ms_mod.urllib.request, 'urlopen', lambda *_a, **_kw: _HeaderResp(payload))

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if '--appimage-extract' in cmd:
            cwd = Path(str(kwargs['cwd']))
            app_run = cwd / 'squashfs-root' / 'AppRun'
            app_run.parent.mkdir(parents=True, exist_ok=True)
            app_run.write_bytes(b'#!/bin/sh\n')
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ms_mod.subprocess, 'run', _fake_run)

    seen_progress: list[tuple[int, int | None]] = []
    seen_stages: list[str] = []
    installed = ms_mod.install_portable_musescore(
        tool_cache=tmp_path / 'cache',
        expected_sha256=payload_sha,
        progress=lambda dl, tot: seen_progress.append((dl, tot)),
        on_stage=seen_stages.append,
    )
    assert Path(installed).is_file()
    assert seen_stages == ['downloading', 'extracting']
    assert seen_progress[0] == (0, len(payload))
    assert seen_progress[-1] == (len(payload), len(payload))


def test_two_voice_straight_16th_four_bar_phrase_keeps_one_locked_line() -> None:
    from scorecraft.musicxml import _build_musicxml_str_with_lock_hint

    def _groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed')]
        notes.extend(ScoreNote(t, 'hihat_closed') for t in range(240, 1920, 240))
        notes.extend(ScoreNote(t, 'kick') for t in (0, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _dense_two_voice_16th(
        bar_idx: int, *, first_bar: bool = False, extra_32nd: bool = False
    ) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if first_bar else 'kick'),
            ScoreNote(0, 'kick'),
        ]
        # Offbeat open-hihat/snare on upper voice, dense straight-16th kicks on lower voice
        notes.extend(ScoreNote(t, 'snare') for t in (240, 720, 1200, 1680))
        notes.extend(ScoreNote(t, 'hihat_open') for t in (240, 720, 1200, 1680))
        kick_ticks = (
            (0, 360, 480, 600, 840, 960, 1080, 1320, 1440, 1560, 1800)
            if first_bar
            else (0, 120, 360, 480, 600, 840, 960, 1080, 1320, 1440, 1560, 1800)
        )
        notes.extend(ScoreNote(t, 'kick') for t in kick_ticks if not (first_bar and t == 0))
        if extra_32nd:
            notes.append(ScoreNote(1860, 'snare'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _groove(0, crash_b1=True),
        *(_groove(i) for i in range(1, 4)),
        _dense_two_voice_16th(4, first_bar=True),
        _dense_two_voice_16th(5),
        _dense_two_voice_16th(6),
        _dense_two_voice_16th(7),
        _groove(8, crash_b1=True),
        *(_groove(i) for i in range(9, 12)),
    ]
    assert compute_auto_system_breaks(bars) == [4, 8]
    _xml, needs_lock = _build_musicxml_str_with_lock_hint(bars)
    assert needs_lock is True

    bars_with_32nd = list(bars)
    dense32_5 = tuple(
        [ScoreNote(0, 'hihat_open'), ScoreNote(0, 'kick')]
        + [ScoreNote(t, 'snare' if t >= 960 else 'kick') for t in range(60, 1920, 60)]
    )
    bars_with_32nd[5] = ScoreBar(6, 5 * 1920, 1920, 4, 4, dense32_5)
    bars_with_32nd[6] = ScoreBar(7, 6 * 1920, 1920, 4, 4, dense32_5)
    breaks_32nd = compute_auto_system_breaks(bars_with_32nd)
    assert any(b in {5, 6, 7} for b in breaks_32nd)


def test_repeating_groove_after_rest_and_sparse_pickup_starts_new_four_bar_system() -> None:
    def _kick_snare_bar(bar_idx: int, *, extra_kick: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'kick'),
            ScoreNote(1440, 'snare'),
        ]
        if extra_kick:
            notes.append(ScoreNote(240, 'kick'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _hihat_groove_bar(bar_idx: int, *, extra_kick: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(720, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        if extra_kick:
            notes.append(ScoreNote(240, 'kick'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        ScoreBar(1, 0, 1920, 4, 4, ()),
        ScoreBar(2, 1920, 1920, 4, 4, (ScoreNote(1320, 'hihat_closed'),)),
        ScoreBar(3, 2 * 1920, 1920, 4, 4, ()),
        ScoreBar(4, 3 * 1920, 1920, 4, 4, ()),
        ScoreBar(5, 4 * 1920, 1920, 4, 4, (ScoreNote(960, 'hihat_closed'),)),
        *(_kick_snare_bar(i, extra_kick=(i in (8, 12))) for i in range(5, 13)),
        *(_hihat_groove_bar(i) for i in range(13, 17)),
    ]
    assert compute_auto_system_breaks(bars) == [5, 9, 13]


def test_locked_four_bar_phrase_with_32nd_kicks_keeps_one_line() -> None:
    from scorecraft.musicxml import _build_musicxml_str_with_lock_hint

    def _groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)
        ]
        if crash_b1:
            notes.append(ScoreNote(0, 'crash'))
        notes.extend(ScoreNote(t, 'kick') for t in (0, 360, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _bar_f32_end(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1440, 240)]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 360, 840, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440, 1560, 1680, 1740, 1800, 1860))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _bar_f32_heavy(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_open') for t in (0, 480, 960, 1440)]
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        kick_ticks = (
            0, 60, 120, 180, 240, 360, 480,
            600, 660, 720, 780, 840, 960,
            1080, 1140, 1200, 1260, 1320, 1440, 1680,
        )
        notes.extend(ScoreNote(t, 'kick') for t in kick_ticks)
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _bar_f32_fill(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'crash') for t in (0, 960)]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 360, 840, 960))
        notes.extend(
            ScoreNote(t, 'snare', flam=(t == 960))
            for t in (480, 600, 660, 720, 780, 960, 1200, 1320, 1440)
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _groove(0, crash_b1=True),
        *(_groove(i) for i in range(1, 4)),
        _groove(4, crash_b1=True),
        _bar_f32_end(5),
        _bar_f32_heavy(6),
        _bar_f32_fill(7),
        _groove(8, crash_b1=True),
        *(_groove(i) for i in range(9, 12)),
    ]
    assert compute_auto_system_breaks(bars) == [4, 8]
    _xml, needs_lock = _build_musicxml_str_with_lock_hint(bars)
    assert needs_lock is True


def test_five_bar_final_cadence_with_first_half_unison_tag_keeps_one_locked_line() -> None:
    from scorecraft.musicxml import _build_musicxml_str_with_lock_hint

    def _groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)
        ]
        if crash_b1:
            notes.append(ScoreNote(0, 'crash'))
        notes.extend(ScoreNote(t, 'kick') for t in (0, 360, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _cadence_bar(bar_idx: int, *, fill: bool = False) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(t, 'crash' if t == 0 else 'hihat_open') for t in (0, 480, 960, 1440)
        ]
        kick_ticks = (
            (0, 240, 360, 600, 720, 960, 1200)
            if not fill
            else (0, 240, 360, 720, 960, 1200)
        )
        snare_ticks = (
            (480, 1440, 1680)
            if not fill
            else (480, 600, 840, 1080, 1320, 1440, 1560, 1680, 1800)
        )
        notes.extend(ScoreNote(t, 'kick') for t in kick_ticks)
        notes.extend(ScoreNote(t, 'snare') for t in snare_ticks)
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    prefix_and_tail = [
        _groove(0, crash_b1=True),
        *(_groove(i) for i in range(1, 4)),
        _cadence_bar(4),
        _cadence_bar(5),
        _cadence_bar(6),
        _cadence_bar(7, fill=True),
    ]
    unison_tag_ticks = (0, 80, 160, 240)
    tag_notes = tuple(
        ScoreNote(t, label)
        for t in unison_tag_ticks
        for label in ('snare', 'tom_floor')
    )
    bars_short_tag = [*prefix_and_tail, ScoreBar(9, 8 * 1920, 1920, 4, 4, tag_notes)]
    assert compute_auto_system_breaks(bars_short_tag) == [4]
    _xml, needs_lock = _build_musicxml_str_with_lock_hint(bars_short_tag)
    assert needs_lock is True

    wide_tag_notes = tuple(
        ScoreNote(t, 'snare' if t >= 960 else 'kick') for t in range(0, 1920, 60)
    )
    bars_late_tag = [*prefix_and_tail, ScoreBar(9, 8 * 1920, 1920, 4, 4, wide_tag_notes)]
    assert len(compute_auto_system_breaks(bars_late_tag)) >= 2


def test_six_bar_phrase_with_bar4_turnaround_and_bar5_fill_prefers_four_two_over_two_four() -> None:
    def _ride_groove(
        bar_idx: int, *, crash_b1: bool = False, fill32: bool = False
    ) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else 'ride_or_bell'),
            ScoreNote(0, 'kick'),
        ]
        cymbal_ticks = (
            (240, 480, 720, 960, 1200, 1440)
            if fill32
            else (240, 480, 720, 960, 1200, 1440, 1680)
        )
        notes.extend(ScoreNote(t, 'ride_or_bell') for t in cymbal_ticks)
        kick_ticks = (360, 600, 840, 1080, 1320) if fill32 else (360, 840, 1200, 1560)
        notes.extend(ScoreNote(t, 'kick') for t in kick_ticks)
        notes.extend(ScoreNote(t, 'snare') for t in ((480, 960, 1440) if fill32 else (480, 1440)))
        if fill32:
            notes.extend(
                [
                    ScoreNote(1560, 'tom_high_or_mid'),
                    ScoreNote(1620, 'snare'),
                    ScoreNote(1680, 'snare'),
                    ScoreNote(1740, 'snare'),
                    ScoreNote(1800, 'tom_high_or_mid'),
                    ScoreNote(1860, 'tom_high_or_mid'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _bar_crash_and_tom_fill(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(360, 'kick'),
            ScoreNote(480, 'ride_or_bell'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'crash'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'ride_or_bell'),
            ScoreNote(1080, 'snare'),
            ScoreNote(1200, 'ride_or_bell'),
            ScoreNote(1320, 'kick'),
            ScoreNote(1440, 'snare', flam=True),
            ScoreNote(1560, 'kick'),
            ScoreNote(1680, 'tom_floor'),
            ScoreNote(1800, 'tom_floor'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _bar_mixed_fill(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(320, 'snare'),
            ScoreNote(400, 'snare'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'crash'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'ride_or_bell'),
            ScoreNote(1080, 'snare'),
            ScoreNote(1200, 'ride_or_bell'),
            ScoreNote(1320, 'kick'),
            ScoreNote(1440, 'crash'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'snare'),
            ScoreNote(1740, 'snare'),
            ScoreNote(1800, 'snare'),
            ScoreNote(1860, 'snare'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _outro(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(t, 'crash' if (crash_b1 and t == 0) else 'hihat_open')
            for t in (0, 240, 480, 720, 960, 1200, 1440, 1680)
        ]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _ride_groove(0, crash_b1=True),
        _ride_groove(1),
        _ride_groove(2),
        _ride_groove(3, fill32=True),
        _ride_groove(4, crash_b1=True),
        _ride_groove(5),
        _ride_groove(6, crash_b1=True),
        _ride_groove(7, crash_b1=True, fill32=True),
        _bar_crash_and_tom_fill(8),
        _bar_mixed_fill(9),
        _outro(10, crash_b1=True),
        _outro(11),
        _outro(12),
    ]
    assert compute_auto_system_breaks(bars) == [4, 9]


def test_sparse_two_bar_alternating_groove_after_dense_bar_keeps_four_four_three() -> None:
    def _alt_a(bar_idx: int) -> ScoreBar:
        notes = (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'crash'),
            ScoreNote(960, 'snare'),
            ScoreNote(1680, 'kick'),
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, notes)

    def _alt_b(bar_idx: int) -> ScoreBar:
        notes = (
            ScoreNote(240, 'kick'),
            ScoreNote(480, 'crash'),
            ScoreNote(480, 'kick'),
            ScoreNote(960, 'crash'),
            ScoreNote(960, 'snare'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1680, 'kick'),
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, notes)

    def _dense_crash_bar(bar_idx: int) -> ScoreBar:
        notes = (
            ScoreNote(0, 'crash'),
            ScoreNote(240, 'crash'),
            ScoreNote(240, 'snare'),
            ScoreNote(480, 'crash'),
            ScoreNote(480, 'kick'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'snare'),
            ScoreNote(1200, 'crash'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1440, 'crash'),
            ScoreNote(1680, 'kick'),
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, notes)

    bars = [
        _alt_a(0),
        _alt_b(1),
        _alt_a(2),
        _alt_b(3),
        _alt_a(4),
        _alt_b(5),
        _alt_a(6),
        _dense_crash_bar(7),
        _alt_a(8),
        _alt_b(9),
        _alt_a(10),
        _alt_b(11),
        _alt_a(12),
        _alt_b(13),
        ScoreBar(15, 14 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
    ]
    assert compute_auto_system_breaks(bars) == [4, 8, 12]


def test_straight_16th_four_bar_phrase_with_brief_32nd_turnaround_fill_keeps_one_locked_line(
) -> None:
    from scorecraft.musicxml import _build_musicxml_str_with_lock_hint

    def _groove_8th(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 360, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _groove_16th(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 120)]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 480, 960, 1440))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _brief_32nd_fill(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(0, 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'snare'),
            ScoreNote(300, 'snare'),
            ScoreNote(360, 'snare'),
            ScoreNote(480, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(600, 'snare'),
            ScoreNote(660, 'snare'),
            ScoreNote(720, 'snare'),
            ScoreNote(840, 'hihat_open'),
            ScoreNote(960, 'kick'),
            ScoreNote(1080, 'hihat_open'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1320, 'snare'),
            ScoreNote(1440, 'kick'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1560, 'tom_high_or_mid'),
            ScoreNote(1680, 'tom_floor'),
            ScoreNote(1800, 'tom_floor'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _heavy_32nd_fill(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 960, 120)]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 480))
        notes.extend(ScoreNote(t, 'snare') for t in range(960, 1920, 60))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        *(_groove_8th(i) for i in range(4)),
        _groove_16th(4),
        _groove_16th(5),
        _groove_16th(6),
        _brief_32nd_fill(7),
        *(_groove_8th(i) for i in range(8, 12)),
    ]
    assert compute_auto_system_breaks(bars) == [4, 8]
    _xml, needs_lock = _build_musicxml_str_with_lock_hint(bars)
    assert needs_lock is True

    bars_heavy = list(bars)
    bars_heavy[7] = _heavy_32nd_fill(7)
    assert compute_auto_system_breaks(bars_heavy) == [4, 8]

    bars_over_cap = [
        *(_groove_8th(i) for i in range(4)),
        *(_heavy_32nd_fill(i) for i in range(4, 8)),
        *(_groove_8th(i) for i in range(8, 12)),
    ]
    assert any(b in {5, 6, 7} for b in compute_auto_system_breaks(bars_over_cap))


def test_ride_groove_crash_accent_same_ostinato_fill_and_pickup_keep_four_bar_phrases() -> None:
    def _ride_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'ride_or_bell') for t in (240, 480, 960, 1200, 1440)]
        if crash_b1:
            notes.append(ScoreNote(0, 'crash'))
        else:
            notes.append(ScoreNote(0, 'ride_or_bell'))
        notes.extend(ScoreNote(t, 'kick') for t in (0, 720, 1680))
        notes.append(ScoreNote(960, 'snare'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _ride_crash3_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'ride_or_bell') for t in (0, 240, 720, 1440)]
        notes.extend(ScoreNote(t, 'kick') for t in (240, 480, 1200, 1680))
        notes.append(ScoreNote(960, 'crash'))
        notes.extend(ScoreNote(t, 'snare') for t in (960, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _snare_fill_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(0, 'ride_or_bell'), ScoreNote(240, 'kick'), ScoreNote(480, 'crash')]
        notes.extend(ScoreNote(t, 'kick') for t in (480, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 960, 1440, 1560, 1680, 1800))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _tom_turn_bar(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(120, 'snare'),
            ScoreNote(360, 'kick'),
            ScoreNote(480, 'crash'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'tom_floor'),
            ScoreNote(960, 'crash'),
            ScoreNote(960, 'kick'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1320, 'snare'),
            ScoreNote(1440, 'tom_high_or_mid'),
            ScoreNote(1680, 'tom_floor'),
            ScoreNote(1800, 'tom_floor'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _crash_res_pickup_bar(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'ride_or_bell'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'ride_or_bell'),
            ScoreNote(960, 'snare'),
            ScoreNote(1440, 'crash'),
            ScoreNote(1440, 'kick'),
            ScoreNote(1680, 'tom_high_or_mid'),
            ScoreNote(1800, 'tom_high_or_mid'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _full_tom_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'tom_high_or_mid') for t in range(0, 1560, 120)]
        notes.extend(ScoreNote(t, 'tom_floor') for t in (1680, 1800))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _hho_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_open') for t in (480, 960, 1440)]
        notes.append(ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'))
        notes.extend(ScoreNote(t, 'kick') for t in (0, 720, 1680))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 960, 1440, 1680))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars_21 = [
        _ride_bar(0, crash_b1=True),
        _ride_crash3_bar(1),
        _ride_bar(2, crash_b1=True),
        _tom_turn_bar(3),
        _ride_bar(4, crash_b1=True),
        _snare_fill_bar(5),
        _ride_bar(6, crash_b1=True),
        _tom_turn_bar(7),
        _ride_bar(8, crash_b1=True),
        _snare_fill_bar(9),
        _ride_bar(10, crash_b1=True),
        _tom_turn_bar(11),
        _crash_res_pickup_bar(12),
        _full_tom_bar(13),
        _ride_bar(14),
        _ride_bar(15),
        _hho_bar(16, crash_b1=True),
        _hho_bar(17),
        _hho_bar(18, crash_b1=True),
        _hho_bar(19),
        ScoreBar(21, 20 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
    ]
    assert compute_auto_system_breaks(bars_21) == [4, 8, 12, 16]

    bars_hho_12 = [
        _hho_bar(0, crash_b1=True),
        _hho_bar(1),
        _hho_bar(2),
        _full_tom_bar(3),
        _hho_bar(4, crash_b1=True),
        _full_tom_bar(5),
        _hho_bar(6, crash_b1=True),
        _full_tom_bar(7),
        _hho_bar(8, crash_b1=True),
        _hho_bar(9),
        _hho_bar(10),
        _hho_bar(11),
    ]
    assert compute_auto_system_breaks(bars_hho_12) == [4, 8]


def test_layout_abstractions_bar_width_config_and_prepare_parity() -> None:
    from scorecraft import DEFAULT_LAYOUT_CONFIG, BarWidth, LayoutConfig
    from scorecraft.layout import prepare_score_layout, systems_need_lock
    from scorecraft.musicxml import _build_musicxml_str_with_lock_hint

    bw = BarWidth(raw=17.5, fast32_surcharge=1.4, single_voice_discount=1.25)
    assert bw.effective == pytest.approx(16.25)
    assert bw.non_fast32_effective == pytest.approx(14.85)
    assert bw.non_fast32_raw == pytest.approx(16.10)

    assert DEFAULT_LAYOUT_CONFIG == LayoutConfig()
    assert DEFAULT_LAYOUT_CONFIG.max_bars_per_system == 4
    assert DEFAULT_LAYOUT_CONFIG.max_system_width == 66.0
    assert DEFAULT_LAYOUT_CONFIG.locked_max_width_extra == pytest.approx(14.0)
    assert DEFAULT_LAYOUT_CONFIG.locked_four_bar_hard_extra == pytest.approx(40.0)
    assert DEFAULT_LAYOUT_CONFIG.locked_five_bar_hard_extra == pytest.approx(22.0)
    assert DEFAULT_LAYOUT_CONFIG.locked_overwidth_penalty == pytest.approx(0.35)
    assert DEFAULT_LAYOUT_CONFIG.locked_six_bar_extra == pytest.approx(9.5)
    assert DEFAULT_LAYOUT_CONFIG.locked_seven_bar_extra == pytest.approx(6.0)
    assert DEFAULT_LAYOUT_CONFIG.mr_solo_cost == pytest.approx(1.8)

    widths_bw = [BarWidth(raw=w) for w in (16.75, 16.75, 16.75, 16.75)]
    widths_fl = [16.75, 16.75, 16.75, 16.75]
    assert systems_need_lock(4, {}, set(), widths_bw) is True
    assert systems_need_lock(4, {}, set(), widths_fl) is True

    def _groove_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [_groove_bar(i) for i in range(6)]
    auto_layout = prepare_score_layout(bars, auto_only=True)
    full_layout = prepare_score_layout(bars, auto_only=False)
    xml_str, needs_lock = _build_musicxml_str_with_lock_hint(bars)
    assert sorted(auto_layout.system_breaks) == compute_auto_system_breaks(bars)
    assert full_layout.system_breaks == auto_layout.system_breaks
    assert full_layout.needs_lock == needs_lock
    assert '<score-partwise version="4.0">' in xml_str


def test_p2_extended_half_rests_long_bar_width_layout_config_and_lock_fallback_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.render as render_mod
    from scorecraft import LayoutConfig
    from scorecraft.layout import estimate_bar_width
    from scorecraft.notation import rest_segments

    assert rest_segments(0, 960, 480, bar_meter=(2, 2)) == [960]
    assert rest_segments(0, 960, 480, bar_meter=(6, 4)) == [960]
    assert rest_segments(1920, 960, 480, bar_meter=(6, 4)) == [960]
    assert rest_segments(0, 960, 480, bar_meter=(7, 4)) == [960]
    assert rest_segments(1920, 960, 480, bar_meter=(7, 4)) == [960]

    odd_bars = [
        ScoreBar(1, 0, 2880, 6, 4, (ScoreNote(1440, 'kick'),)),
        ScoreBar(2, 2880, 3360, 7, 4, (ScoreNote(1440, 'kick'),)),
    ]
    odd_xml = tmp_path / 'odd_half_rests.musicxml'
    build_musicxml(odd_xml, odd_bars)
    assert validate_musicxml(odd_xml, strict_xsd=True).valid is True

    w_4_4 = estimate_bar_width(
        ScoreBar(2, 1920, 1920, 4, 4, (ScoreNote(0, 'kick'),)),
        1,
        (4, 4),
        (4, 4),
        {},
        {2: []},
    ).raw
    w_5_4 = estimate_bar_width(
        ScoreBar(2, 1920, 2400, 5, 4, (ScoreNote(0, 'kick'),)),
        1,
        (5, 4),
        (5, 4),
        {},
        {2: []},
    ).raw
    w_12_8 = estimate_bar_width(
        ScoreBar(2, 1920, 2880, 12, 8, (ScoreNote(0, 'kick'),)),
        1,
        (12, 8),
        (12, 8),
        {},
        {2: []},
    ).raw
    w_7_4 = estimate_bar_width(
        ScoreBar(2, 1920, 3360, 7, 4, (ScoreNote(0, 'kick'),)),
        1,
        (7, 4),
        (7, 4),
        {},
        {2: []},
    ).raw
    assert (w_5_4 - w_4_4) == pytest.approx(1.5)
    assert (w_12_8 - w_4_4) == pytest.approx(3.0)
    assert (w_7_4 - w_4_4) == pytest.approx(4.5)

    for bad_kwargs in (
        {'max_bars_per_system': 0},
        {'max_system_width': 0.0},
        {'five_cell_unlocked_margin': 66.0},
        {'locked_max_width_extra': -0.1},
        {'locked_four_bar_hard_extra': -0.1},
        {'locked_five_bar_hard_extra': -0.1},
        {'locked_overwidth_penalty': -0.1},
        {'locked_six_bar_extra': -0.1},
        {'locked_seven_bar_extra': -0.1},
        {'mr_solo_cost': -0.1},
        {'mr_groove_steal_penalty': -0.1},
    ):
        with pytest.raises(ValueError):
            LayoutConfig(**bad_kwargs)  # type: ignore[arg-type]

    src_xml = tmp_path / 'sample.musicxml'
    build_musicxml(src_xml, odd_bars)

    def _fake_export(
        _exe: str, _src: Path, _out: Path, dst: Path, _fmt: str, **_kw: object
    ) -> tuple[list[Path], list[str], list[str]]:
        dst.write_bytes(b'PK')
        return [dst], [], []

    def _fake_export_formats(
        _exe: str,
        render_source: Path,
        _out: Path,
        targets: dict[str, Path],
        formats_to_run: list[str],
        **kwargs: object,
    ) -> None:
        assert render_source == src_xml
        outputs = kwargs['outputs']
        assert isinstance(outputs, dict)
        for fmt in formats_to_run:
            targets[fmt].write_bytes(b'%PDF-1.4\n')
            outputs[fmt] = str(targets[fmt])

    monkeypatch.setattr(render_mod, 'find_musescore', lambda: '/usr/bin/mscore')
    monkeypatch.setattr(render_mod, '_run_musescore_export', _fake_export)
    monkeypatch.setattr(render_mod, '_lock_mscz_systems', lambda _p: False)
    monkeypatch.setattr(render_mod, '_export_formats', _fake_export_formats)

    rep = render_with_musescore(
        src_xml,
        tmp_path / 'out_fallback',
        formats=('pdf',),
        export_thumbnail=False,
        allow_download=False,
        lock_system_breaks=True,
    )
    assert rep.available is True
    assert 'system-lock fallback: rendering unlocked MusicXML' in rep.warnings


def test_voice1_4_4_half_bar_eighth_beaming() -> None:
    from scorecraft.musicxml import build_musicxml_bytes

    def _voice_beam_l1(
        bar: ScoreBar, voice_id: str, meta: ScoreMetadata | None = None
    ) -> list[str | None]:
        eff_meta = meta or ScoreMetadata(numerator=bar.numerator, denominator=bar.denominator)
        xml = build_musicxml_bytes([bar], metadata=eff_meta)
        root = ET.fromstring(xml.decode('utf-8'))
        out: list[str | None] = []
        for note in root.findall('.//part/measure/note'):
            if note.find('rest') is not None or note.find('chord') is not None:
                continue
            v_el = note.find('voice')
            if v_el is None or (v_el.text or '').strip() != voice_id:
                continue
            b1 = next((b.text for b in note.findall('beam') if b.attrib.get('number') == '1'), None)
            out.append(b1)
        return out

    # 1. Steady 8th notes in 4/4 Voice 1 -> two 4-note half-bar beams
    bar_steady = ScoreBar(
        1, 0, 1920, 4, 4,
        tuple(ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240))
        + (ScoreNote(0, 'kick'), ScoreNote(960, 'kick')),
    )
    assert _voice_beam_l1(bar_steady, '1') == [
        'begin', 'continue', 'continue', 'end',
        'begin', 'continue', 'continue', 'end',
    ]

    # 2. Offbeat 8th-after-rest groove ([rest] 1& 2 2& | [rest] 3& 4 4&) -> two clean 3-note beams
    bar_offbeat = ScoreBar(
        1, 0, 1920, 4, 4,
        tuple(ScoreNote(t, 'hihat_closed') for t in (240, 480, 720, 1200, 1440, 1680)),
    )
    assert _voice_beam_l1(bar_offbeat, '1') == [
        'begin', 'continue', 'end',
        'begin', 'continue', 'end',
    ]

    # 3. Beat 1 eighths + Beat 2 16ths -> must stay split on quarter-beat boundary
    bar_mixed = ScoreBar(
        1, 0, 1920, 4, 4,
        (
            ScoreNote(0, 'hihat_closed'),
            ScoreNote(240, 'hihat_closed'),
            ScoreNote(480, 'hihat_closed'),
            ScoreNote(600, 'hihat_closed'),
            ScoreNote(720, 'hihat_closed'),
            ScoreNote(840, 'hihat_closed'),
        ),
    )
    assert _voice_beam_l1(bar_mixed, '1') == [
        'begin', 'end',
        'begin', 'continue', 'continue', 'end',
    ]

    # 4. Voice 2 (kick) keeps quarter-beat beaming even on steady 8ths
    bar_kick8 = ScoreBar(
        1, 0, 1920, 4, 4,
        tuple(ScoreNote(t, 'kick') for t in (0, 240, 480, 720, 960, 1200, 1440, 1680)),
    )
    assert _voice_beam_l1(bar_kick8, '2') == [
        'begin', 'end', 'begin', 'end', 'begin', 'end', 'begin', 'end',
    ]

    # 5. 3/4 meter keeps quarter-beat beaming
    bar_3_4 = ScoreBar(
        1, 0, 1440, 3, 4,
        tuple(ScoreNote(t, 'hihat_closed') for t in range(0, 1440, 240)),
    )
    assert _voice_beam_l1(bar_3_4, '1') == [
        'begin', 'end', 'begin', 'end', 'begin', 'end',
    ]


def test_auto_breaks_locked_straight16_sec_cadence_five_bar_cap() -> None:
    from scorecraft.layout import prepare_score_layout

    def _s16_bar(bar_idx: int, *, cymbal: str = 'hihat_open', crash_b1: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        for t in range(240, 1920, 240):
            notes.append(ScoreNote(t, cymbal))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _s16_dense(
        bar_idx: int,
        *,
        extra_16ths: int = 2,
        crash_b1: bool = False,
        tom_turn: bool = False,
        add_32nd: bool = False,
    ) -> ScoreBar:
        extras = [1080, 1320, 1560, 1800, 120, 360, 600, 840][:extra_16ths]
        v1_ticks = sorted(set(range(0, 1920, 240)) | set(extras))
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
        ]
        for t in v1_ticks[1:]:
            if tom_turn and t >= 960:
                notes.append(ScoreNote(t, 'tom_high_or_mid' if t < 1440 else 'tom_floor'))
            else:
                notes.append(ScoreNote(t, 'hihat_open'))
        if not tom_turn:
            notes.extend([ScoreNote(480, 'snare'), ScoreNote(1440, 'snare')])
        if add_32nd:
            notes.append(ScoreNote(1860, 'snare'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # Bars 0..3: 4-bar ride intro; Bars 4..8: 5-bar straight-16th section ending in turnaround;
    # Bars 9..12: strong new section (hihat_closed + crash) -> allows 5-bar sec_cadence in (59, 69].
    bars = [
        *(_s16_bar(i, cymbal='ride_or_bell', crash_b1=(i == 0)) for i in range(4)),
        _s16_dense(4, extra_16ths=4, crash_b1=True),
        _s16_dense(5, extra_16ths=4),
        _s16_dense(6, extra_16ths=3),
        _s16_dense(7, extra_16ths=2),
        _s16_dense(8, extra_16ths=2, tom_turn=True),
        *(_s16_bar(i, cymbal='hihat_closed', crash_b1=(i == 9)) for i in range(9, 13)),
    ]
    layout_fit = prepare_score_layout(bars)
    line2_w = sum(layout_fit.prepared[i].width.raw for i in range(4, 9))
    assert 60.0 < line2_w <= 69.0
    assert sorted(layout_fit.system_breaks) == [4, 9]
    assert layout_fit.needs_lock is True

    # Above 80.0 locked cap -> cannot stay as a single 5-bar line
    bars_wide = list(bars)
    bars_wide[5] = _s16_dense(5, extra_16ths=6, tom_turn=True, add_32nd=True)
    bars_wide[6] = _s16_dense(6, extra_16ths=6, tom_turn=True, add_32nd=True)
    bars_wide[7] = _s16_dense(7, extra_16ths=6, tom_turn=True, add_32nd=True)
    line2_wide_w = sum(prepare_score_layout(bars_wide).prepared[i].width.raw for i in range(4, 9))
    assert line2_wide_w > 80.0
    assert any(b in {5, 6, 7, 8} for b in compute_auto_system_breaks(bars_wide))

    # 32nd-note subdivisions pushing 5-bar width > 80.0 must split rather than pack onto 1 line
    bars_32 = list(bars)
    bars_32[5] = _s16_dense(5, extra_16ths=6, tom_turn=True, add_32nd=True)
    bars_32[6] = _s16_dense(6, extra_16ths=6, tom_turn=True, add_32nd=True)
    bars_32[7] = _s16_dense(7, extra_16ths=6, tom_turn=True, add_32nd=True)
    bars_32[8] = _s16_dense(8, extra_16ths=2, tom_turn=True, add_32nd=True)
    assert any(b in {5, 6, 7, 8} for b in compute_auto_system_breaks(bars_32))


def test_locked_four_bar_base_cap_72_and_turnaround_cym2_eff_and_tom_chord() -> None:
    from scorecraft import DEFAULT_LAYOUT_CONFIG
    from scorecraft.layout import prepare_score_layout
    from scorecraft.phrasing import bar_rhythmic_signature, structural_turnaround_score

    assert DEFAULT_LAYOUT_CONFIG.locked_max_width_extra == pytest.approx(14.0)

    def _groove_s16(bar_idx: int, *, distinct_ticks: int = 13, crash_b1: bool = False) -> ScoreBar:
        # distinct_ticks in 12..16 stays straight-16th, 2-voice (snare + cymbal on beat 2/4)
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else 'ride_or_bell'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        all_16 = [t for t in range(120, 1920, 120)][: max(0, distinct_ticks - 1)]
        for t in all_16:
            notes.append(ScoreNote(t, 'ride_or_bell' if t % 240 == 0 else 'kick'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _triplet_32nd_bar(bar_idx: int) -> ScoreBar:
        # Non-straight-16th bar (beat-1 triplet + one 32nd slot) keeping the ride ostinato
        notes = [
            ScoreNote(0, 'ride_or_bell'),
            ScoreNote(0, 'kick'),
            ScoreNote(160, 'kick'),
            ScoreNote(320, 'snare'),
            ScoreNote(480, 'ride_or_bell'),
            ScoreNote(480, 'snare'),
            ScoreNote(600, 'kick'),
            ScoreNote(780, 'ride_or_bell'),
            ScoreNote(780, 'kick'),
            ScoreNote(960, 'ride_or_bell'),
            ScoreNote(960, 'kick'),
            ScoreNote(1080, 'kick'),
            ScoreNote(1200, 'ride_or_bell'),
            ScoreNote(1320, 'kick'),
            ScoreNote(1440, 'ride_or_bell'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1560, 'kick'),
            ScoreNote(1680, 'ride_or_bell'),
            ScoreNote(1800, 'kick'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # Bars 4..7 have 69.0 < non_fast32_effective <= 72.0 and raw <= 75.0 -> stays 4 bars locked
    bars_fit = [
        *(_groove_s16(i, distinct_ticks=8, crash_b1=(i == 0)) for i in range(4)),
        _groove_s16(4, distinct_ticks=14, crash_b1=True),
        _triplet_32nd_bar(5),
        _groove_s16(6, distinct_ticks=14),
        _groove_s16(7, distinct_ticks=14),
        *(_groove_s16(i, distinct_ticks=8, crash_b1=(i == 8)) for i in range(8, 12)),
    ]
    lay_fit = prepare_score_layout(bars_fit)
    non_f32_fit = sum(lay_fit.prepared[i].width.non_fast32_effective for i in range(4, 8))
    raw_fit = sum(lay_fit.prepared[i].width.raw for i in range(4, 8))
    assert 69.0 < non_f32_fit <= 72.0
    assert raw_fit <= 75.0
    assert sorted(lay_fit.system_breaks) == [4, 8]
    assert lay_fit.needs_lock is True

    # Adding 32nd-note density to push raw width > 80.0 must break bars 4..7
    bars_over = list(bars_fit)
    dense32_notes = [ScoreNote(0, 'ride_or_bell'), ScoreNote(0, 'kick')]
    dense32_notes.extend(
        ScoreNote(t, 'snare' if t >= 960 else 'kick') for t in range(60, 1920, 60)
    )
    bars_over[6] = ScoreBar(7, 6 * 1920, 1920, 4, 4, tuple(dense32_notes))
    bars_over[7] = _triplet_32nd_bar(7)
    lay_over = prepare_score_layout(bars_over)
    assert sum(lay_over.prepared[i].width.raw for i in range(4, 8)) > 80.0
    assert any(b in {5, 6, 7} for b in lay_over.system_breaks)

    # structural_turnaround_score: beat-4 crashes count in cym_2_eff for snare buildup check
    snare_with_crash = ScoreBar(
        1, 0, 1920, 4, 4,
        (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'ride_or_bell'),
            ScoreNote(480, 'ride_or_bell'),
            ScoreNote(720, 'ride_or_bell'),
            ScoreNote(960, 'ride_or_bell'),
            ScoreNote(960, 'snare'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1440, 'crash'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'crash'),
            ScoreNote(1680, 'kick'),
        ),
    )
    sigs_sn = [bar_rhythmic_signature(snare_with_crash)]
    assert structural_turnaround_score(0, [snare_with_crash], [0], [False], sigs_sn) == 0.0

    # structural_turnaround_score: single simultaneous tom double-stop at one tick != tom fill,
    # whereas two distinct second-half tom onset ticks triggers turnaround score 2.5.
    common_prefix = (
        ScoreNote(0, 'crash'),
        ScoreNote(0, 'kick'),
        ScoreNote(240, 'ride_or_bell'),
        ScoreNote(480, 'ride_or_bell'),
        ScoreNote(720, 'ride_or_bell'),
        ScoreNote(960, 'ride_or_bell'),
        ScoreNote(1080, 'snare'),
        ScoreNote(1200, 'hihat_open'),
        ScoreNote(1440, 'crash'),
        ScoreNote(1440, 'snare'),
    )
    bar_chord_tom = ScoreBar(
        1, 0, 1920, 4, 4,
        common_prefix + (ScoreNote(1680, 'tom_high_or_mid'), ScoreNote(1680, 'tom_floor')),
    )
    bar_two_tick_tom = ScoreBar(
        1, 0, 1920, 4, 4,
        common_prefix + (ScoreNote(1560, 'tom_high_or_mid'), ScoreNote(1680, 'tom_floor')),
    )
    assert (
        structural_turnaround_score(
            0, [bar_chord_tom], [0], [False], [bar_rhythmic_signature(bar_chord_tom)]
        )
        == 0.0
    )
    assert (
        structural_turnaround_score(
            0, [bar_two_tick_tom], [0], [False], [bar_rhythmic_signature(bar_two_tick_tom)]
        )
        == pytest.approx(2.5)
    )


def test_short_multirest_sparse_pickup_shifts_reentry_boundary_to_groove_start() -> None:
    from scorecraft.layout import multiple_rest_groups, visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _groove(
        bar_idx: int, *, cymbal: str = 'hihat_open', crash_b1: bool = False
    ) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'kick'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, cymbal) for t in range(240, 1920, 240))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _turnaround_fill(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(0, 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_open'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'snare'),
            ScoreNote(1080, 'snare'),
            ScoreNote(1200, 'tom_high_or_mid'),
            ScoreNote(1440, 'tom_high_or_mid'),
            ScoreNote(1680, 'tom_floor'),
            ScoreNote(1800, 'tom_floor'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        # Initial 4-bar groove + turnaround before MR2
        _groove(0, cymbal='hihat_closed', crash_b1=True),
        _groove(1, cymbal='hihat_closed'),
        _groove(2, cymbal='hihat_closed'),
        _turnaround_fill(3),
        # Interior MR2 (bars 4..5 empty) + sparse beat-4 pickup (bar 6)
        ScoreBar(5, 4 * 1920, 1920, 4, 4, ()),
        ScoreBar(6, 5 * 1920, 1920, 4, 4, ()),
        ScoreBar(7, 6 * 1920, 1920, 4, 4, (ScoreNote(1440, 'tom_floor'),)),
        # 4-bar chorus re-entry (bars 7..10): bar 7 closed hh -> bars 8..9 open hh -> bar 10 fill
        _groove(7, cymbal='hihat_closed', crash_b1=True),
        _groove(8, cymbal='hihat_open'),
        _groove(9, cymbal='hihat_open'),
        _turnaround_fill(10),
        # 5-bar final chorus (bars 11..15): 4 groove bars + sparse beat-1 ending cadence bar
        _groove(11, cymbal='hihat_open', crash_b1=True),
        _groove(12, cymbal='hihat_open'),
        _groove(13, cymbal='hihat_open'),
        _groove(14, cymbal='hihat_open'),
        ScoreBar(16, 15 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
    ]

    rest_groups = multiple_rest_groups(bars)
    assert rest_groups == {4: 2}
    vis = visible_bar_indices(len(bars), rest_groups)
    sigs = [bar_rhythmic_signature(bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in vis]
    is_empty = [vis[k] in rest_groups or not bars[vis[k]].notes for k in range(len(vis))]
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bars, vis, rest_groups, sigs, is_empty, turns)

    pickup_k = vis.index(6)
    reentry_k = vis.index(7)
    assert bnds[reentry_k] > bnds[pickup_k]
    assert compute_auto_system_breaks(bars) == [7, 11]


def test_auto_breaks_locked_tail_cadence_five_bar_cap() -> None:
    from scorecraft import DEFAULT_LAYOUT_CONFIG
    from scorecraft.layout import prepare_score_layout

    assert DEFAULT_LAYOUT_CONFIG.locked_max_width_extra == pytest.approx(14.0)

    def _s16_groove(
        bar_idx: int,
        *,
        distinct_ticks: int = 8,
        cymbal: str = 'hihat_closed',
        crash_b1: bool = False,
    ) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        for t in range(120, 1920, 120)[: max(0, distinct_ticks - 1)]:
            notes.append(ScoreNote(t, cymbal if t % 240 == 0 else 'kick'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    tail_stop = ScoreBar(
        9, 8 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))
    )
    bars_fit = [
        _s16_groove(0, distinct_ticks=8, cymbal='ride_or_bell', crash_b1=True),
        *(_s16_groove(i, distinct_ticks=8, cymbal='ride_or_bell') for i in range(1, 4)),
        _s16_groove(4, distinct_ticks=12, cymbal='hihat_open', crash_b1=True),
        *(_s16_groove(i, distinct_ticks=12, cymbal='hihat_open') for i in range(5, 8)),
        tail_stop,
    ]
    layout_fit = prepare_score_layout(bars_fit)
    tail_fit_w = sum(layout_fit.prepared[i].width.raw for i in range(4, 9))
    assert 66.0 < tail_fit_w <= 72.0
    assert sorted(layout_fit.system_breaks) == [4]
    assert layout_fit.needs_lock is True

    bars_wide = list(bars_fit)
    dense32_tail = tuple(
        [ScoreNote(0, 'hihat_open'), ScoreNote(0, 'kick')]
        + [ScoreNote(t, 'snare' if t >= 960 else 'kick') for t in range(60, 1920, 60)]
    )
    bars_wide[5] = ScoreBar(6, 5 * 1920, 1920, 4, 4, dense32_tail)
    bars_wide[6] = ScoreBar(7, 6 * 1920, 1920, 4, 4, dense32_tail)
    layout_wide = prepare_score_layout(bars_wide)
    tail_wide_w = sum(layout_wide.prepared[i].width.raw for i in range(4, 9))
    assert tail_wide_w > 80.0
    assert any(b in {5, 6, 7, 8} for b in layout_wide.system_breaks)


def test_single_bar_hh_ride_flicker_does_not_trigger_turnaround_or_break_four_bar_phrases() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _groove(
        bar_idx: int,
        *,
        cymbal: str = 'hihat_closed',
        crash_b1: bool = False,
        snare_pickup: bool = False,
        flicker_ride: bool = False,
        h2_open_lift: bool = False,
    ) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else ('ride_or_bell' if flicker_ride else cymbal)),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        for t in range(240, 1920, 240):
            if h2_open_lift and t >= 960:
                lbl = 'hihat_open'
            elif flicker_ride and t in (480, 720, 960, 1200, 1440):
                lbl = 'ride_or_bell'
            else:
                lbl = cymbal
            notes.append(ScoreNote(t, lbl))
        if snare_pickup:
            notes.append(ScoreNote(1680, 'snare'))
            notes.append(ScoreNote(1800, 'snare'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _groove(0, crash_b1=True),
        *(_groove(i) for i in range(1, 6)),
        _groove(6, cymbal='ride_or_bell'),
        _groove(7, cymbal='ride_or_bell', snare_pickup=True),
        _groove(8, cymbal='ride_or_bell', crash_b1=True),
        _groove(9),
        _groove(10),
        _groove(11),
        _groove(12, flicker_ride=True),
        _groove(13),
        _groove(14),
        _groove(15),
    ]
    vis = visible_bar_indices(len(bars), {})
    sigs = [bar_rhythmic_signature(bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in vis]
    is_empty = [False] * len(vis)
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bars, vis, {}, sigs, is_empty, turns)

    assert turns[12] == 0.0
    assert bnds[13] < 3.5
    assert compute_auto_system_breaks(bars) == [4, 8, 12]

    # Contrast: half-2 hihat_open lift inside closed hi-hat groove still scores as turnaround
    bars_hho = [
        _groove(0, crash_b1=True),
        _groove(1),
        _groove(2),
        _groove(3, h2_open_lift=True),
        _groove(4),
        _groove(5),
    ]
    vis_h = visible_bar_indices(len(bars_hho), {})
    sigs_h = [bar_rhythmic_signature(bars_hho[i]) for i in vis_h]
    sigs_h2_h = [bar_rhythmic_signature(bars_hho[i], half=2) for i in vis_h]
    turns_h = turnaround_scores(bars_hho, vis_h, sigs_h, sigs_h2_h, [False] * len(vis_h))
    assert turns_h[3] > 0.0


def test_dominant_ostinato_closed_majority_bar_keeps_four_plus_two_phrase_break() -> None:
    from scorecraft.phrasing import dominant_ostinato

    def _cym_bar(bar_idx: int, hhc_count: int, hho_count: int) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(t * 120, 'hihat_open') for t in range(hho_count)
        ] + [
            ScoreNote((hho_count + t) * 120, 'hihat_closed') for t in range(hhc_count)
        ] + [
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # Closed-majority 8th bar (4 closed / 3 open) must remain hihat_closed, whereas
    # 50/50 ties, beat-1 crash open-majority bars, and 16th grooves with >=40% & >=4
    # open hits promote to hihat_open; <40% stays hihat_closed.
    assert dominant_ostinato(_cym_bar(0, 4, 3)) == 'hihat_closed'
    assert dominant_ostinato(_cym_bar(1, 3, 3)) == 'hihat_open'
    assert dominant_ostinato(_cym_bar(2, 4, 4)) == 'hihat_open'
    assert dominant_ostinato(_cym_bar(3, 3, 4)) == 'hihat_open'
    assert dominant_ostinato(_cym_bar(4, 6, 4)) == 'hihat_open'
    assert dominant_ostinato(_cym_bar(5, 7, 4)) == 'hihat_closed'

    def _verse_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, 'hihat_closed') for t in range(240, 1920, 240))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _mixed_bar7(bar_idx: int) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, 'hihat_open') for t in (0, 480, 960))
        notes.extend(ScoreNote(t, 'hihat_closed') for t in (240, 720, 1200, 1680))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _open_tag_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, 'hihat_open') for t in (480, 960, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _verse_bar(0, crash_b1=True),
        *(_verse_bar(i) for i in range(1, 4)),
        _verse_bar(4, crash_b1=True),
        _verse_bar(5),
        _verse_bar(6),
        _mixed_bar7(7),
        _open_tag_bar(8, crash_b1=True),
        _open_tag_bar(9, crash_b1=True),
        _verse_bar(10, crash_b1=True),
        *(_verse_bar(i) for i in range(11, 14)),
    ]
    assert compute_auto_system_breaks(bars) == [4, 8, 10]


def test_crash_dominant_and_single_bar_open_crash_flicker_keep_four_bar_phrases() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        dominant_ostinato,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _cym_mix(bar_idx: int, crash_count: int, hho_count: int) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(t * 120, 'crash') for t in range(crash_count)
        ] + [
            ScoreNote((crash_count + t) * 120, 'hihat_open') for t in range(hho_count)
        ] + [
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    assert dominant_ostinato(_cym_mix(0, 4, 3)) == 'crash'
    assert dominant_ostinato(_cym_mix(1, 5, 2)) == 'crash'
    assert dominant_ostinato(_cym_mix(2, 4, 4)) == 'crash'
    assert dominant_ostinato(_cym_mix(3, 4, 5)) == 'hihat_open'

    def _hho_bar(
        bar_idx: int, *, crash_b1: bool = False, turnaround: bool = False, b4_crash: bool = False
    ) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        for t in range(240, 1920, 240):
            if turnaround and t >= 1440:
                continue
            lbl = 'crash' if (b4_crash and t >= 1200) else 'hihat_open'
            notes.append(ScoreNote(t, lbl))
        if turnaround:
            notes.extend([ScoreNote(1560, 'snare'), ScoreNote(1680, 'tom_high_or_mid')])
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _crash_bridge_bar(
        bar_idx: int,
        cym_slots: list[tuple[int, str]],
        *,
        extra_snare: bool = False,
        fill_b4: bool = False,
    ) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, lbl) for t, lbl in cym_slots)
        if extra_snare:
            notes.append(ScoreNote(840, 'snare'))
        if fill_b4:
            notes.extend([ScoreNote(1080, 'tom_high_or_mid'), ScoreNote(1200, 'tom_high_or_mid')])
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    eight_crash = [(t, 'crash') for t in range(0, 1920, 240)]
    mix_4cr_3hho = [
        (0, 'crash'), (240, 'crash'), (720, 'crash'), (1440, 'crash'),
        (480, 'hihat_open'), (960, 'hihat_open'), (1200, 'hihat_open'),
    ]
    six_crash = [(t, 'crash') for t in (0, 240, 480, 960, 1200, 1440)]
    eight_hho = [(t, 'hihat_open') for t in range(0, 1920, 240)]
    seven_crash = [(t, 'crash') for t in (0, 240, 480, 960, 1200, 1440, 1680)]
    mix_5cr_2hho = [
        (0, 'crash'), (240, 'crash'), (480, 'crash'), (960, 'crash'), (1440, 'crash'),
        (1200, 'hihat_open'), (1680, 'hihat_open'),
    ]
    fill_crash = [(0, 'crash'), (240, 'crash'), (1560, 'crash')]

    bridge_bars = [
        _hho_bar(0, crash_b1=True),
        _hho_bar(1),
        _hho_bar(2),
        _hho_bar(3, turnaround=True),
        _crash_bridge_bar(4, eight_crash),
        _crash_bridge_bar(5, mix_4cr_3hho),
        _crash_bridge_bar(6, six_crash),
        _crash_bridge_bar(7, six_crash, extra_snare=True),
        _crash_bridge_bar(8, eight_hho),
        _crash_bridge_bar(9, seven_crash),
        _crash_bridge_bar(10, mix_5cr_2hho),
        _crash_bridge_bar(11, fill_crash, fill_b4=True),
        _hho_bar(12, crash_b1=True),
        _hho_bar(13),
        _hho_bar(14),
        _hho_bar(15),
    ]
    vis = visible_bar_indices(len(bridge_bars), {})
    sigs = [bar_rhythmic_signature(bridge_bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bridge_bars[i], half=2) for i in vis]
    is_empty = [False] * len(vis)
    turns = turnaround_scores(bridge_bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bridge_bars, vis, {}, sigs, is_empty, turns)
    assert turns[8] <= 2.2
    assert bnds[9] < bnds[12]
    assert compute_auto_system_breaks(bridge_bars) == [4, 8, 12]

    # Contrast 1: single-bar 8-crash flicker inside an ongoing hihat_open chorus bridges cleanly.
    bars_cr_flicker = [
        _hho_bar(0, crash_b1=True),
        _hho_bar(1),
        _hho_bar(2),
        _hho_bar(3, turnaround=True),
        _hho_bar(4, crash_b1=True),
        _crash_bridge_bar(5, eight_crash),
        _hho_bar(6),
        _hho_bar(7),
    ]
    vis_cf = visible_bar_indices(len(bars_cr_flicker), {})
    turns_cf = turnaround_scores(
        bars_cr_flicker,
        vis_cf,
        [bar_rhythmic_signature(bars_cr_flicker[i]) for i in vis_cf],
        [bar_rhythmic_signature(bars_cr_flicker[i], half=2) for i in vis_cf],
        [False] * len(vis_cf),
    )
    assert turns_cf[5] <= 2.2
    assert compute_auto_system_breaks(bars_cr_flicker) == [4]

    # Contrast 2: beat-4 crash accents inside an ongoing hihat_open bar keep turnaround score.
    bars_b4_cr = [
        _hho_bar(0, crash_b1=True),
        _hho_bar(1),
        _hho_bar(2),
        _hho_bar(3, b4_crash=True),
        _hho_bar(4),
        _hho_bar(5),
    ]
    vis_b4 = visible_bar_indices(len(bars_b4_cr), {})
    turns_b4 = turnaround_scores(
        bars_b4_cr,
        vis_b4,
        [bar_rhythmic_signature(bars_b4_cr[i]) for i in vis_b4],
        [bar_rhythmic_signature(bars_b4_cr[i], half=2) for i in vis_b4],
        [False] * len(vis_b4),
    )
    assert turns_b4[3] > 0.0


def test_locked_prelude_five_bar_cap_and_mr_cadence_pair_eight_bars() -> None:
    from scorecraft import DEFAULT_LAYOUT_CONFIG
    from scorecraft.layout import prepare_score_layout

    assert DEFAULT_LAYOUT_CONFIG.locked_max_width_extra == pytest.approx(14.0)

    def _s16_groove(
        bar_idx: int,
        *,
        extra_16ths: int = 4,
        cymbal: str = 'hihat_closed',
        crash_b1: bool = False,
    ) -> ScoreBar:
        extras = [120, 360, 600, 840, 1080, 1320, 1560, 1800][:extra_16ths]
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, cymbal) for t in range(240, 1920, 240))
        notes.extend(ScoreNote(t, 'hihat_closed' if t % 240 else 'kick') for t in extras)
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # System 1 = [empty bar 1, bars 2..5 straight-16ths] with width in (66.0, 69.0],
    # followed by 4-bar groove (6..9) + stop (10) + MR7 (11..17) + re-entry (18..21).
    bars = [
        ScoreBar(1, 0, 1920, 4, 4, ()),
        _s16_groove(1, extra_16ths=4, crash_b1=True),
        _s16_groove(2, extra_16ths=5),
        _s16_groove(3, extra_16ths=6),
        _s16_groove(4, extra_16ths=5),
        _s16_groove(5, extra_16ths=3, crash_b1=True),
        _s16_groove(6, extra_16ths=3),
        _s16_groove(7, extra_16ths=3),
        _s16_groove(8, extra_16ths=3),
        ScoreBar(10, 9 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(10, 17)),
        _s16_groove(17, extra_16ths=2, cymbal='hihat_open', crash_b1=True),
        *(_s16_groove(i, extra_16ths=2, cymbal='hihat_open') for i in range(18, 21)),
    ]
    layout_fit = prepare_score_layout(bars)
    w_sys1 = sum(layout_fit.prepared[i].width.raw for i in range(5))
    assert 66.0 < w_sys1 <= 69.0
    assert sorted(layout_fit.system_breaks) == [5, 9, 17]
    assert layout_fit.needs_lock is True

    # Prelude width in (80.0, 88.0] fits 5 cells via soft crowding; > 88.0 must break before bar 5
    bars_wide = list(bars)
    bars_wide[1] = _s16_groove(1, extra_16ths=8, crash_b1=True)
    bars_wide[2] = _s16_groove(2, extra_16ths=8)
    bars_wide[3] = _s16_groove(3, extra_16ths=8)
    bars_wide[4] = _s16_groove(4, extra_16ths=8)
    layout_wide = prepare_score_layout(bars_wide)
    w_wide = sum(layout_wide.prepared[i].width.raw for i in range(5))
    assert 80.0 < w_wide <= 88.0
    assert sorted(layout_wide.system_breaks) == [5, 9, 17]
    assert layout_wide.needs_lock is True

    bars_over = list(bars_wide)
    for bi in range(1, 5):
        extra32 = tuple(ScoreNote(t, 'snare') for t in (60, 180, 300, 420))
        b = bars_wide[bi]
        bars_over[bi] = ScoreBar(
            b.bar_number,
            b.start_tick,
            b.duration_ticks,
            b.numerator,
            b.denominator,
            (*b.notes, *extra32),
        )
    layout_over = prepare_score_layout(bars_over)
    w_over = sum(layout_over.prepared[i].width.raw for i in range(5))
    assert w_over > 88.0
    assert 5 not in layout_over.system_breaks


def test_sec_cadence_five_bar_with_tuplet_fill_and_sparse_stop_fits_sixty_six() -> None:
    from scorecraft.layout import prepare_score_layout

    def _groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(120, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'kick'),
        ]
        for t in (240, 480, 720, 960, 1200, 1440, 1680):
            notes.append(ScoreNote(t, 'hihat_open'))
        for t in (360, 1080, 1200, 1560):
            notes.append(ScoreNote(t, 'kick'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _tuplet_fill(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'snare'),
            ScoreNote(360, 'snare'),
            ScoreNote(480, 'tom_high_or_mid'),
            ScoreNote(560, 'tom_high_or_mid'),
            ScoreNote(640, 'tom_high_or_mid'),
            ScoreNote(720, 'tom_high_or_mid'),
            ScoreNote(840, 'tom_high_or_mid'),
            ScoreNote(960, 'tom_high_or_mid'),
            ScoreNote(1080, 'tom_high_or_mid'),
            ScoreNote(1200, 'tom_high_or_mid'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1560, 'tom_floor'),
            ScoreNote(1680, 'tom_floor'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _dense_cadence(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_open'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'tom_high_or_mid'),
            ScoreNote(960, 'tom_high_or_mid'),
            ScoreNote(1200, 'tom_floor'),
            ScoreNote(1440, 'tom_floor'),
            ScoreNote(1680, 'tom_floor'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _ride_groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'ride_or_bell'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, 'ride_or_bell') for t in range(240, 1920, 240))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars_stop = [
        _ride_groove(0, crash_b1=True),
        *(_ride_groove(i) for i in range(1, 4)),
        _groove(4, crash_b1=True),
        _groove(5),
        _groove(6),
        _tuplet_fill(7),
        ScoreBar(9, 8 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        _ride_groove(9, crash_b1=True),
        *(_ride_groove(i) for i in range(10, 13)),
    ]
    layout_fit = prepare_score_layout(bars_stop)
    w_sec = sum(layout_fit.prepared[i].width.raw for i in range(4, 9))
    assert 59.0 < w_sec <= 66.0
    assert sorted(layout_fit.system_breaks) == [4, 9]
    assert layout_fit.needs_lock is True

    # Contrast: dense 32nd cadence pushing 5-bar width > 80.0 must split
    bars_non_stop = list(bars_stop)
    dense32_cad = tuple(
        [ScoreNote(0, 'crash'), ScoreNote(0, 'kick')]
        + [ScoreNote(t, 'snare' if t >= 960 else 'tom_floor') for t in range(60, 1920, 60)]
    )
    bars_non_stop[6] = ScoreBar(7, 6 * 1920, 1920, 4, 4, _dense_cadence(6).notes + dense32_cad[2:])
    bars_non_stop[8] = ScoreBar(9, 8 * 1920, 1920, 4, 4, dense32_cad)
    assert any(b in {5, 6, 7, 8} for b in compute_auto_system_breaks(bars_non_stop))


def test_sec_cadence_five_bar_drum_break_single_tuplet_and_sub_4_2_boundary() -> None:
    from scorecraft.layout import prepare_score_layout, visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        is_straight_16th_bar,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _ride_groove(
        bar_idx: int, *, crash_b1: bool = False, fill_b4: bool = False
    ) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'ride_or_bell'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        cym_ticks = (240, 480, 720, 960, 1200) if fill_b4 else range(240, 1920, 240)
        notes.extend(ScoreNote(t, 'ride_or_bell') for t in cym_ticks)
        if fill_b4:
            notes.extend(
                [
                    ScoreNote(1560, 'snare'),
                    ScoreNote(1680, 'tom_floor'),
                    ScoreNote(1800, 'tom_floor'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _bar(bar_idx: int, spec: list[tuple[int, str]]) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            tuple(ScoreNote(t, lbl) for t, lbl in spec),
        )

    def _b4(bar_idx: int) -> ScoreBar:
        return _bar(
            bar_idx,
            [
                (0, 'crash'),
                (0, 'kick'),
                (240, 'kick'),
                (480, 'snare'),
                (600, 'kick'),
                (960, 'kick'),
                (1080, 'kick'),
                (1440, 'snare'),
                (1560, 'kick'),
                (1680, 'kick'),
            ],
        )

    def _b5_tup(bar_idx: int) -> ScoreBar:
        return _bar(
            bar_idx,
            [
                (0, 'kick'),
                (240, 'kick'),
                (480, 'snare'),
                (720, 'kick'),
                (960, 'snare'),
                (1040, 'snare'),
                (1120, 'snare'),
                (1200, 'tom_high_or_mid'),
                (1440, 'tom_floor'),
                (1680, 'tom_floor'),
            ],
        )

    def _b6(bar_idx: int, *, match_b4: bool = False) -> ScoreBar:
        if match_b4:
            return _b4(bar_idx)
        return _bar(
            bar_idx,
            [
                (0, 'crash'),
                (0, 'kick'),
                (360, 'kick'),
                (480, 'snare'),
                (720, 'kick'),
                (840, 'kick'),
                (960, 'snare'),
                (1200, 'kick'),
                (1320, 'kick'),
                (1440, 'snare'),
                (1680, 'kick'),
            ],
        )

    def _b7(bar_idx: int, *, tup: bool = False) -> ScoreBar:
        if tup:
            spec = [
                (0, 'kick'),
                (240, 'kick'),
                (480, 'snare'),
                (720, 'kick'),
                (960, 'kick'),
                (1040, 'kick'),
                (1120, 'kick'),
                (1200, 'kick'),
                (1440, 'snare'),
                (1680, 'kick'),
                (1800, 'kick'),
            ]
        else:
            spec = [
                (0, 'kick'),
                (240, 'kick'),
                (480, 'snare'),
                (600, 'kick'),
                (840, 'kick'),
                (960, 'kick'),
                (1200, 'kick'),
                (1440, 'snare'),
                (1680, 'kick'),
                (1800, 'kick'),
            ]
        return _bar(bar_idx, spec)

    def _b8_fill(bar_idx: int) -> ScoreBar:
        return _bar(
            bar_idx,
            [
                (0, 'kick'),
                (240, 'kick'),
                (480, 'snare'),
                (720, 'kick'),
                (960, 'snare'),
                (1200, 'tom_high_or_mid'),
                (1440, 'tom_floor'),
                (1680, 'tom_floor'),
                (1800, 'kick'),
            ],
        )

    def _inspect_sec(seq: list[ScoreBar]) -> tuple[float, int, float, list[int], bool]:
        lay = prepare_score_layout(seq)
        vis = visible_bar_indices(len(lay.work_bars), lay.rest_groups)
        sigs = [bar_rhythmic_signature(seq[i]) for i in vis]
        sigs_h2 = [bar_rhythmic_signature(seq[i], half=2) for i in vis]
        is_empty = [False] * len(vis)
        turns = turnaround_scores(seq, vis, sigs, sigs_h2, is_empty)
        bnds = phrase_boundary_scores(seq, vis, {}, sigs, is_empty, turns)
        non_s16 = sum(1 for i in range(4, 9) if not is_straight_16th_bar(seq[i]))
        raw_w = sum(lay.prepared[i].width.raw for i in range(4, 9))
        return raw_w, non_s16, bnds[6], sorted(lay.system_breaks), lay.needs_lock

    bars_ok = [
        _ride_groove(0, crash_b1=True),
        _ride_groove(1),
        _ride_groove(2),
        _ride_groove(3, fill_b4=True),
        _b4(4),
        _b5_tup(5),
        _b6(6),
        _b7(7),
        _b8_fill(8),
        _ride_groove(9, crash_b1=True),
        *(_ride_groove(i) for i in range(10, 13)),
    ]
    raw_ok, non_s16_ok, bnd6_ok, breaks_ok, lock_ok = _inspect_sec(bars_ok)
    assert 59.0 < raw_ok <= 66.0
    assert non_s16_ok == 1
    assert 3.5 <= bnd6_ok < 4.2
    assert breaks_ok == [4, 9]
    assert lock_ok is True

    # Contrast A: 2 non-straight16 bars inside <= 80.0 keep [4, 9] without a brittle tuplet cliff
    bars_two_tup = list(bars_ok)
    bars_two_tup[7] = _b7(7, tup=True)
    raw_two, non_s16_two, bnd6_two, breaks_two, _ = _inspect_sec(bars_two_tup)
    assert 59.0 < raw_two <= 66.0
    assert non_s16_two == 2
    assert 3.5 <= bnd6_two < 4.2
    assert breaks_two == [4, 9]

    # Contrast B: strong interior boundary >= 4.2 raises boundary evidence; width > 80.0 splits
    bars_strong_bnd = list(bars_ok)
    bars_strong_bnd[6] = _b6(6, match_b4=True)
    raw_bnd, non_s16_bnd, bnd6_bnd, breaks_bnd, _ = _inspect_sec(bars_strong_bnd)
    assert 59.0 < raw_bnd <= 66.0
    assert non_s16_bnd == 1
    assert bnd6_bnd >= 4.2
    dense_over = tuple(
        [ScoreNote(0, 'crash'), ScoreNote(0, 'kick')]
        + [ScoreNote(t, 'snare' if t >= 960 else 'kick') for t in range(60, 1920, 60)]
    )
    bars_over = list(bars_ok)
    bars_over[6] = ScoreBar(7, 6 * 1920, 1920, 4, 4, dense_over)
    assert any(b in {5, 6, 7, 8} for b in compute_auto_system_breaks(bars_over))


def test_half2_fill_pickup_after_multirest_and_five_cell_mr_pickup() -> None:
    from scorecraft.layout import multiple_rest_groups, visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        is_multirest_pickup_bar,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, 'hihat_closed') for t in range(240, 1920, 240))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # Empty beat-1/2 + 4-note half-2 tom fill is a multirest pickup bar;
    # full-bar or cymbal-ostinato bars are not.
    half2_pickup = ScoreBar(
        15,
        14 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(1320, 'kick'),
            ScoreNote(1440, 'tom_floor'),
            ScoreNote(1680, 'tom_floor'),
            ScoreNote(1800, 'tom_floor'),
        ),
    )
    assert is_multirest_pickup_bar(half2_pickup) is True
    assert is_multirest_pickup_bar(_groove(0)) is False

    # 4 intro bars, then 3 sparse bars + MR6 + 4-note half-2 pickup -> 4-bar groove re-entry.
    # System 2 packs 5 cells [4, 5, 6, MR6, pickup] so groove re-entry starts on its own line.
    bars = [
        _groove(0, crash_b1=True),
        *(_groove(i) for i in range(1, 4)),
        ScoreBar(5, 4 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        ScoreBar(6, 5 * 1920, 1920, 4, 4, ()),
        ScoreBar(7, 6 * 1920, 1920, 4, 4, (ScoreNote(0, 'kick'),)),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(7, 13)),
        ScoreBar(
            14,
            13 * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(1320, 'kick'),
                ScoreNote(1440, 'tom_floor'),
                ScoreNote(1680, 'tom_floor'),
                ScoreNote(1800, 'tom_floor'),
            ),
        ),
        _groove(14, crash_b1=True),
        *(_groove(i) for i in range(15, 18)),
    ]
    rg = multiple_rest_groups(bars)
    assert rg == {7: 6}
    vis = visible_bar_indices(len(bars), rg)
    sigs = [bar_rhythmic_signature(bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in vis]
    is_empty = [vis[k] in rg or not bars[vis[k]].notes for k in range(len(vis))]
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bars, vis, rg, sigs, is_empty, turns)
    pickup_k = vis.index(13)
    reentry_k = vis.index(14)
    assert bnds[reentry_k] > bnds[pickup_k]
    assert compute_auto_system_breaks(bars) == [6, 14]


def test_breakdown_crash_sparse_continuation_incidental_fill_and_two_bar_cycle() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _side_stick_groove(
        bar_idx: int,
        *,
        crash_b1: bool = False,
        cymbal: str = 'hihat_closed',
        snare_hit: bool = False,
    ) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1680, 'kick'),
            ScoreNote(480, 'side_stick'),
            ScoreNote(960, 'side_stick'),
            ScoreNote(1440, 'side_stick'),
        ]
        if snare_hit:
            notes.append(ScoreNote(480, 'snare'))
        notes.extend(ScoreNote(t, cymbal) for t in range(240, 1920, 240))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _tom_fill_with_incidental_open_hh(bar_idx: int) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(720, 'kick'),
            ScoreNote(960, 'tom_high_or_mid'),
            ScoreNote(1080, 'tom_high_or_mid'),
            ScoreNote(1200, 'tom_floor'),
            ScoreNote(1440, 'hihat_open'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'tom_floor'),
            ScoreNote(1800, 'tom_floor'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # Align 4-bar phrases:
    # - bars 0..3 groove; bars 4..7 sparse breakdown (4 crash breakdown, 5..6 sparse, 7 fill)
    # - bars 8..11: 3 side-stick groove bars + 1 dense tom fill with incidental open hi-hats
    # - bars 12..17: 6-bar crash-anchored 2-bar cycle (A, B, A, B', A, B'') -> splits 4 + 2
    bars = [
        _side_stick_groove(0, crash_b1=True),
        _side_stick_groove(1),
        _side_stick_groove(2),
        _side_stick_groove(3),
        ScoreBar(
            5,
            4 * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'crash'),
                ScoreNote(0, 'kick'),
                ScoreNote(1200, 'hihat_closed'),
                ScoreNote(1200, 'side_stick'),
                ScoreNote(1440, 'hihat_closed'),
                ScoreNote(1680, 'hihat_closed'),
                ScoreNote(1680, 'side_stick'),
            ),
        ),
        ScoreBar(
            6,
            5 * 1920,
            1920,
            4,
            4,
            (ScoreNote(480, 'hihat_closed'), ScoreNote(960, 'side_stick')),
        ),
        ScoreBar(
            7,
            6 * 1920,
            1920,
            4,
            4,
            (ScoreNote(240, 'hihat_closed'), ScoreNote(480, 'kick')),
        ),
        ScoreBar(
            8,
            7 * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'hihat_closed'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'tom_floor'),
                ScoreNote(1200, 'tom_floor'),
                ScoreNote(1440, 'tom_floor'),
                ScoreNote(1680, 'tom_floor'),
            ),
        ),
        _side_stick_groove(8, crash_b1=True),
        _side_stick_groove(9),
        _side_stick_groove(10),
        _tom_fill_with_incidental_open_hh(11),
        _side_stick_groove(12, crash_b1=True),
        _side_stick_groove(13, snare_hit=True),
        _side_stick_groove(14, crash_b1=True),
        _side_stick_groove(15, snare_hit=True),
        _side_stick_groove(16, crash_b1=True),
        _side_stick_groove(17, snare_hit=True),
    ]
    vis = visible_bar_indices(len(bars), {})
    sigs = [bar_rhythmic_signature(bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in vis]
    is_empty = [False] * len(vis)
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bars, vis, {}, sigs, is_empty, turns)

    assert turns[4] == 0.0  # fresh beat-1 crash breakdown bar does not trigger turnaround
    assert bnds[6] < 2.0    # consecutive <=3-note sparse bars without crash do not break
    assert bnds[11] < 2.0   # incidental open-hihat hits in dense fill do not emit section boundary
    assert bnds[16] >= 0.8  # 6-bar crash-anchored cycle breaks ties toward 4+2
    assert compute_auto_system_breaks(bars) == [4, 8, 12, 16]


def test_single_bar_full_bar_hihat_articulation_flicker_keeps_four_bar_phrases() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _four_floor(
        bar_idx: int,
        *,
        cymbal: str = 'hihat_open',
        crash_b1: bool = False,
        h2_open_lift: bool = False,
    ) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'kick'),
            ScoreNote(1440, 'kick'),
            ScoreNote(1440, 'snare'),
        ]
        for t in range(240, 1920, 240):
            lbl = 'hihat_open' if (h2_open_lift and t >= 960) else cymbal
            notes.append(ScoreNote(t, lbl))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _four_floor(0, cymbal='hihat_open', crash_b1=True),
        _four_floor(1, cymbal='hihat_open'),
        _four_floor(2, cymbal='hihat_open'),
        _four_floor(3, cymbal='hihat_open'),
        _four_floor(4, cymbal='hihat_closed', crash_b1=True),
        _four_floor(5, cymbal='hihat_open'),
        _four_floor(6, cymbal='hihat_open'),
        _four_floor(7, cymbal='hihat_open'),
        _four_floor(8, cymbal='hihat_open', crash_b1=True),
        _four_floor(9, cymbal='hihat_closed'),
        _four_floor(10, cymbal='hihat_open'),
        _four_floor(11, cymbal='hihat_open'),
    ]
    vis = visible_bar_indices(len(bars), {})
    sigs = [bar_rhythmic_signature(bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in vis]
    is_empty = [False] * len(vis)
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bars, vis, {}, sigs, is_empty, turns)

    assert turns[4] <= 2.2
    assert turns[9] <= 2.2
    # Pure hi-hat articulation transition stays soft (0.5 before tanh) when single-bar flicker
    # is resolved; here 5..8 share hihat_open so breaks land cleanly at 5, 10.
    assert bnds[5] > bnds[1]
    assert bnds[10] > bnds[6]
    assert compute_auto_system_breaks(bars) == [5, 10]

    # Contrast: half-2 open-hihat lift still triggers turnaround score
    bars_lift = [
        _four_floor(0, cymbal='hihat_closed', crash_b1=True),
        _four_floor(1, cymbal='hihat_closed'),
        _four_floor(2, cymbal='hihat_closed'),
        _four_floor(3, cymbal='hihat_closed', h2_open_lift=True),
        _four_floor(4, cymbal='hihat_closed'),
        _four_floor(5, cymbal='hihat_closed'),
    ]
    vis_l = visible_bar_indices(len(bars_lift), {})
    turns_l = turnaround_scores(
        bars_lift,
        vis_l,
        [bar_rhythmic_signature(bars_lift[i]) for i in vis_l],
        [bar_rhythmic_signature(bars_lift[i], half=2) for i in vis_l],
        [False] * len(vis_l),
    )
    assert turns_l[3] > 0.0


def test_partial_half2_ostinato_entry_avoids_over_strong_mid_phrase_break() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _hho_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, 'hihat_open') for t in range(480, 1920, 480))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _hhc_bar(
        bar_idx: int, *, partial_h2: bool = False, crash_b1: bool = False
    ) -> ScoreBar:
        if partial_h2:
            notes = [
                ScoreNote(0, 'crash'),
                ScoreNote(0, 'snare'),
                ScoreNote(240, 'kick'),
                ScoreNote(720, 'crash'),
                ScoreNote(720, 'snare'),
                ScoreNote(960, 'hihat_closed'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'hihat_closed'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1680, 'kick'),
            ]
            return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, 'hihat_closed') for t in range(480, 1920, 480))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _buildup_bar(bar_idx: int) -> ScoreBar:
        notes = []
        for t in range(0, 1920, 240):
            notes.append(ScoreNote(t, 'snare'))
            notes.append(ScoreNote(t, 'tom_floor'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _tail_fill_bar(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'kick'),
                ScoreNote(240, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(480, 'tom_floor'),
                ScoreNote(960, 'snare'),
                ScoreNote(1200, 'tom_high_or_mid'),
                ScoreNote(1440, 'tom_floor'),
                ScoreNote(1680, 'tom_floor'),
            ),
        )

    def _sparse_crash_bar(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'crash'),
                ScoreNote(0, 'snare'),
                ScoreNote(960, 'snare'),
                ScoreNote(960, 'tom_floor'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1440, 'tom_floor'),
            ),
        )

    bars = [
        _hho_bar(0, crash_b1=True),
        _hho_bar(1),
        _hho_bar(2),
        _tail_fill_bar(3),
        _sparse_crash_bar(4),
        _buildup_bar(5),
        _hhc_bar(6, partial_h2=True),
        _hhc_bar(7),
        _sparse_crash_bar(8),
        _sparse_crash_bar(9),
        _sparse_crash_bar(10),
        _tail_fill_bar(11),
        _hho_bar(12, crash_b1=True),
        _hho_bar(13),
        _hho_bar(14),
        _hho_bar(15),
    ]
    vis = visible_bar_indices(len(bars), {})
    sigs = [bar_rhythmic_signature(bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in vis]
    is_empty = [False] * len(vis)
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bars, vis, {}, sigs, is_empty, turns)

    assert bnds[6] < bnds[12]
    assert compute_auto_system_breaks(bars) == [4, 8, 12]

    # Full-bar closed hi-hat entry gets stronger sustained-ostinato onset than partial half-2 entry
    bars_full = list(bars)
    bars_full[6] = _hhc_bar(6, partial_h2=False, crash_b1=True)
    sigs_f = [bar_rhythmic_signature(bars_full[i]) for i in vis]
    sigs_h2_f = [bar_rhythmic_signature(bars_full[i], half=2) for i in vis]
    turns_f = turnaround_scores(bars_full, vis, sigs_f, sigs_h2_f, is_empty)
    bnds_f = phrase_boundary_scores(bars_full, vis, {}, sigs_f, is_empty, turns_f)
    assert bnds_f[6] >= 6.5
    assert bnds_f[6] > bnds[6]
    assert compute_auto_system_breaks(bars_full) == [4, 8, 12]


def test_sec_cadence_five_bar_with_empty_rest_and_triplet_fill_fits_locked_extra() -> None:
    def _dense_s16_bar(bar_idx: int) -> ScoreBar:
        # 14 distinct 16th ticks + beat-1 crash => raw width = 16.5 (no fast-32nd, straight 16th)
        notes = [ScoreNote(0, 'crash'), ScoreNote(0, 'kick')]
        for slot in range(1, 16):
            if slot in (6, 13):
                continue
            notes.append(ScoreNote(slot * 120, 'snare' if slot % 2 == 0 else 'kick'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _triplet_fill_bar(bar_idx: int) -> ScoreBar:
        # 11 distinct ticks with beat-3 triplets -> raw = 15.0, f32=0, straight16=False
        notes = [ScoreNote(0, 'crash'), ScoreNote(0, 'kick')]
        for slot in (2, 4, 6):
            notes.append(ScoreNote(slot * 120, 'snare'))
        for t in (960, 1040, 1120, 1200, 1280, 1360, 1440, 1680):
            notes.append(ScoreNote(t, 'snare'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _steady_hho_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'kick'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, 'hihat_open') for t in range(240, 1920, 240))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _steady_hho_bar(0, crash_b1=True),
        _steady_hho_bar(1),
        _steady_hho_bar(2),
        _steady_hho_bar(3),
        _dense_s16_bar(4),
        _dense_s16_bar(5),
        _dense_s16_bar(6),
        ScoreBar(8, 7 * 1920, 1920, 4, 4, ()),
        _triplet_fill_bar(8),
        _steady_hho_bar(9, crash_b1=True),
        _steady_hho_bar(10),
        _steady_hho_bar(11),
        _steady_hho_bar(12),
    ]
    assert compute_auto_system_breaks(bars) == [4, 9]

    # Contrast: replacing the empty bar removes empty-bar relief (>66.0 splits)
    bars_no_empty = list(bars)
    bars_no_empty[7] = ScoreBar(
        8,
        7 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'kick'),
            ScoreNote(960, 'kick'),
        ),
    )
    assert compute_auto_system_breaks(bars_no_empty) == [4, 9]


def test_snareless_two_bar_break_keeps_five_bar_section_cadence() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _hhc_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'kick'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, 'hihat_closed') for t in range(480, 1920, 480))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _hho_bar(bar_idx: int, *, crash_b1: bool = False, fill: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
        ]
        if fill:
            notes.extend(
                [
                    ScoreNote(480, 'hihat_open'),
                    ScoreNote(480, 'snare'),
                    ScoreNote(1440, 'snare'),
                    ScoreNote(1560, 'snare'),
                    ScoreNote(1800, 'snare'),
                ]
            )
        else:
            notes.extend(
                [
                    ScoreNote(480, 'hihat_open'),
                    ScoreNote(480, 'snare'),
                    ScoreNote(960, 'hihat_open'),
                    ScoreNote(1440, 'hihat_open'),
                    ScoreNote(1440, 'snare'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _snareless_break(bar_idx: int, *, with_snare: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in (0, 360, 480, 720, 960, 1320, 1560)]
        notes.extend(ScoreNote(t, 'kick') for t in (0, 360, 720, 960, 1320, 1560))
        if with_snare:
            notes.append(ScoreNote(480, 'snare'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    stop_turn = ScoreBar(
        9,
        8 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(360, 'hihat_closed'),
            ScoreNote(360, 'kick'),
            ScoreNote(480, 'hihat_closed'),
            ScoreNote(960, 'snare'),
            ScoreNote(1440, 'tom_floor'),
        ),
    )

    bars = [
        _hhc_bar(0, crash_b1=True),
        _hhc_bar(1),
        _hhc_bar(2),
        _hhc_bar(3),
        _hho_bar(4, crash_b1=True),
        _hho_bar(5, crash_b1=True),
        _hho_bar(6, fill=True),
        _snareless_break(7),
        stop_turn,
        _hhc_bar(9),
        _hhc_bar(10),
        _hhc_bar(11),
        _hhc_bar(12),
    ]
    vis = visible_bar_indices(len(bars), {})
    sigs = [bar_rhythmic_signature(bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in vis]
    is_empty = [False] * len(vis)
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bars, vis, {}, sigs, is_empty, turns)

    assert bnds[7] < 5.0
    assert bnds[9] > 4.0
    assert compute_auto_system_breaks(bars) == [4, 9]

    # Backbeat snare keeps 5-bar section intact unless boundary becomes overwhelming
    bars_snare = list(bars)
    bars_snare[7] = _snareless_break(7, with_snare=True)
    assert compute_auto_system_breaks(bars_snare) == [4, 9]


def test_four_bar_groove_with_crash_stop_and_half2_pickup_fits_six_bar_line() -> None:
    def _sparse_hhc_bar(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'hihat_closed'),
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'hihat_closed'),
                ScoreNote(960, 'hihat_closed'),
                ScoreNote(1320, 'kick'),
                ScoreNote(1440, 'hihat_closed'),
            ),
        )

    def _chorus_bar(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'crash' if crash_b1 else 'kick'),
                ScoreNote(0, 'kick' if crash_b1 else 'snare'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(960, 'snare'),
                ScoreNote(1440, 'snare'),
            ),
        )

    crash_stop = ScoreBar(
        5,
        4 * 1920,
        1920,
        4,
        4,
        (ScoreNote(0, 'crash'), ScoreNote(0, 'kick')),
    )
    half2_pickup = ScoreBar(
        6,
        5 * 1920,
        1920,
        4,
        4,
        (ScoreNote(1440, 'tom_floor'),),
    )

    bars = [
        _sparse_hhc_bar(0),
        _sparse_hhc_bar(1),
        _sparse_hhc_bar(2),
        _sparse_hhc_bar(3),
        crash_stop,
        half2_pickup,
        _chorus_bar(6, crash_b1=True),
        _chorus_bar(7),
        _chorus_bar(8),
        _chorus_bar(9),
    ]
    assert compute_auto_system_breaks(bars) == [6]

    # Contrast: beat-1 final crash stops at end of song (b6 == total) split as 4 + 2
    bar4_turn = ScoreBar(
        4,
        3 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'hihat_closed'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'hihat_closed'),
            ScoreNote(960, 'snare'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'snare'),
        ),
    )
    bars_end_stops = [
        _sparse_hhc_bar(0),
        _sparse_hhc_bar(1),
        _sparse_hhc_bar(2),
        bar4_turn,
        ScoreBar(5, 4 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'snare'))),
        ScoreBar(6, 5 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
    ]
    assert compute_auto_system_breaks(bars_end_stops) == [4]


def test_cadence_stop_plus_single_empty_bar_keeps_following_four_bar_phrase() -> None:
    def _open_rock_bar(
        bar_idx: int, *, crash_b1: bool = False, fill_snare: bool = False
    ) -> ScoreBar:
        if fill_snare:
            notes = [ScoreNote(0, 'crash'), ScoreNote(0, 'kick')]
            notes.extend(ScoreNote(t, 'snare') for t in (240, 480, 720, 960, 1200, 1440, 1680))
            return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'crash' if crash_b1 else 'kick'),
                ScoreNote(240, 'hihat_open'),
                ScoreNote(480, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(720, 'hihat_open'),
                ScoreNote(960, 'kick'),
                ScoreNote(1200, 'hihat_open'),
                ScoreNote(1440, 'kick'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1680, 'hihat_open'),
            ),
        )

    def _sidestick_bar(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (ScoreNote(480, 'side_stick'), ScoreNote(1440, 'side_stick')),
        )

    def _kick_snare_bar(bar_idx: int, *, three_beat: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'kick'),
        ]
        if not three_beat:
            notes.extend([ScoreNote(1440, 'kick'), ScoreNote(1440, 'snare')])
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        _open_rock_bar(0, crash_b1=True),
        _open_rock_bar(1),
        _open_rock_bar(2, fill_snare=True),
        ScoreBar(4, 3 * 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        ScoreBar(5, 4 * 1920, 1920, 4, 4, ()),
        _sidestick_bar(5),
        _sidestick_bar(6),
        _kick_snare_bar(7),
        _kick_snare_bar(8, three_beat=True),
        _open_rock_bar(9, crash_b1=True),
        _open_rock_bar(10),
        _open_rock_bar(11),
        _open_rock_bar(12),
    ]
    assert compute_auto_system_breaks(bars) == [4, 9]


def test_two_bar_repeating_snare_groove_not_flagged_as_turnaround() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import bar_rhythmic_signature, turnaround_scores

    def _crash_snare_groove(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'crash'),
                ScoreNote(0, 'kick'),
                ScoreNote(240, 'hihat_open'),
                ScoreNote(480, 'kick'),
                ScoreNote(720, 'crash'),
                ScoreNote(720, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1200, 'crash'),
                ScoreNote(1200, 'snare'),
                ScoreNote(1440, 'crash'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1680, 'snare'),
                ScoreNote(1800, 'snare'),
            ),
        )

    def _steady_open(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'crash'),
                ScoreNote(0, 'kick'),
                ScoreNote(240, 'hihat_open'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ),
        )

    bars_pair = [_steady_open(0), _crash_snare_groove(1), _crash_snare_groove(2), _steady_open(3)]
    vis = visible_bar_indices(len(bars_pair), {})
    turns_pair = turnaround_scores(
        bars_pair,
        vis,
        [bar_rhythmic_signature(bars_pair[i]) for i in vis],
        [bar_rhythmic_signature(bars_pair[i], half=2) for i in vis],
        [False] * len(vis),
    )
    assert turns_pair[1] == 0.0
    assert turns_pair[2] == 0.0

    # Contrast: a single isolated bar with that pattern still counts as a turnaround
    bars_single = [_steady_open(0), _crash_snare_groove(1), _steady_open(2), _steady_open(3)]
    turns_single = turnaround_scores(
        bars_single,
        vis,
        [bar_rhythmic_signature(bars_single[i]) for i in vis],
        [bar_rhythmic_signature(bars_single[i], half=2) for i in vis],
        [False] * len(vis),
    )
    assert turns_single[1] == 2.0


def test_bounded_four_bar_two_plus_two_compound_phrase_keeps_four_bar_line() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _open_intro(bar_idx: int, *, fill_end: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if bar_idx in (0, 4, 10) else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_open'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'kick'),
        ]
        if fill_end:
            notes.extend(
                [
                    ScoreNote(1200, 'snare'),
                    ScoreNote(1440, 'tom_high_or_mid'),
                    ScoreNote(1680, 'tom_floor'),
                ]
            )
        else:
            notes.extend([ScoreNote(1440, 'hihat_open'), ScoreNote(1440, 'snare')])
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _pair_a_crash(bar_idx: int, *, second: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'kick'),
            ScoreNote(720, 'crash'),
            ScoreNote(720, 'snare'),
            ScoreNote(960, 'kick'),
            ScoreNote(1200, 'crash'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1440, 'crash'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1680, 'snare'),
            ScoreNote(1800, 'snare'),
        ]
        if not second:
            notes.append(ScoreNote(240, 'hihat_open'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _pair_b_open(bar_idx: int, *, tom_fill: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if not tom_fill else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'hihat_open'),
            ScoreNote(480, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'hihat_open'),
            ScoreNote(960, 'kick'),
            ScoreNote(1200, 'hihat_open'),
            ScoreNote(1440, 'snare'),
        ]
        if tom_fill:
            notes.extend(
                [
                    ScoreNote(1560, 'tom_high_or_mid'),
                    ScoreNote(1680, 'tom_floor'),
                ]
            )
        else:
            notes.append(ScoreNote(1680, 'hihat_open'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _coda_tag(bar_idx: int, *, half1: bool) -> ScoreBar:
        if half1:
            return ScoreBar(
                bar_idx + 1,
                bar_idx * 1920,
                1920,
                4,
                4,
                (
                    ScoreNote(0, 'crash'),
                    ScoreNote(0, 'kick'),
                    ScoreNote(480, 'snare'),
                    ScoreNote(720, 'crash'),
                    ScoreNote(720, 'kick'),
                    ScoreNote(1200, 'snare'),
                    ScoreNote(1440, 'crash'),
                    ScoreNote(1440, 'kick'),
                ),
            )
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(240, 'tom_high_or_mid'),
                ScoreNote(480, 'tom_floor'),
                ScoreNote(720, 'crash'),
                ScoreNote(720, 'kick'),
                ScoreNote(1200, 'crash'),
                ScoreNote(1200, 'kick'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1680, 'tom_floor'),
            ),
        )

    bars = [
        _open_intro(0),
        _open_intro(1),
        _open_intro(2),
        _open_intro(3, fill_end=True),
        _pair_a_crash(4, second=False),
        _pair_a_crash(5, second=True),
        _pair_b_open(6, tom_fill=False),
        _pair_b_open(7, tom_fill=True),
        _coda_tag(8, half1=True),
        _coda_tag(9, half1=False),
        _open_intro(10),
        _open_intro(11),
        _open_intro(12),
        _open_intro(13),
    ]
    vis = visible_bar_indices(len(bars), {})
    sigs = [bar_rhythmic_signature(bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in vis]
    is_empty = [False] * len(vis)
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bars, vis, {}, sigs, is_empty, turns)
    assert bnds[6] <= 3.0
    assert compute_auto_system_breaks(bars) == [4, 8, 10]


def test_lead_crash_stop_plus_multirest_and_four_bar_reentry_fits_six_cell_line() -> None:
    def _dense_bar(bar_idx: int, *, fill: bool = False) -> ScoreBar:
        # 12 distinct 16th ticks -> raw width = 14.5 (4 bars = 58.0; + stop + MR7 > 59.0)
        notes = [ScoreNote(0, 'crash'), ScoreNote(0, 'kick')]
        if fill:
            for slot in (2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15):
                notes.append(ScoreNote(slot * 120, 'snare' if slot >= 9 else 'hihat_open'))
        else:
            for slot in (2, 3, 4, 6, 7, 8, 9, 11, 12, 14, 15):
                notes.append(ScoreNote(slot * 120, 'snare' if slot % 4 == 0 else 'hihat_open'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _light_bar(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'crash'),
                ScoreNote(0, 'hihat_open'),
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ),
        )

    def _reentry_sparse(bar_idx: int, *, fill: bool = False) -> ScoreBar:
        if fill:
            return ScoreBar(
                bar_idx + 1,
                bar_idx * 1920,
                1920,
                4,
                4,
                (
                    ScoreNote(0, 'crash'),
                    ScoreNote(0, 'snare'),
                    ScoreNote(480, 'snare'),
                    ScoreNote(960, 'snare'),
                    ScoreNote(1440, 'tom_floor'),
                ),
            )
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(480, 'hihat_open'),
                ScoreNote(480, 'kick'),
                ScoreNote(960, 'snare'),
                ScoreNote(1440, 'hihat_open'),
            ),
        )

    crash_stop = ScoreBar(
        5,
        4 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
        ),
    )
    tail_mr7 = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(5, 12)]
    reentry4 = [
        _reentry_sparse(12),
        _reentry_sparse(13),
        _reentry_sparse(14),
        _reentry_sparse(15, fill=True),
    ]
    chorus4 = [_dense_bar(i) for i in range(16, 20)]

    bars_dense_pre = [
        *(_dense_bar(i) for i in range(3)),
        _dense_bar(3, fill=True),
        crash_stop,
        *tail_mr7,
        *reentry4,
        *chorus4,
    ]
    assert compute_auto_system_breaks(bars_dense_pre) == [4, 12, 16]

    # Contrast: when the preceding 4 bars are light, allow_cadence_mr6 stays 6 + 4
    bars_light_pre = [
        *(_light_bar(i) for i in range(4)),
        crash_stop,
        *tail_mr7,
        *reentry4,
        *chorus4,
    ]
    assert compute_auto_system_breaks(bars_light_pre) == [4, 12, 16]


def test_backbeat_floor_tom_ostinato_and_exit_bar_keep_four_four_lines() -> None:
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        tom_ostinato_mask,
        turnaround_scores,
    )

    def _hh_closed_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _floor_tom_backbeat_bar(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'tom_floor') for t in range(0, 1920, 240)]
        if crash:
            notes = [n for n in notes if n.bar_tick != 0]
            notes.append(ScoreNote(0, 'crash'))
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _lift_open_bar(bar_idx: int, *, crash: bool = False, fill: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash else 'hihat_open'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'hihat_open'),
            ScoreNote(480, 'snare'),
            ScoreNote(960, 'hihat_open'),
            ScoreNote(960, 'kick'),
        ]
        if fill:
            notes.extend(ScoreNote(t, 'snare') for t in range(1440, 1920, 120))
        else:
            notes.extend([ScoreNote(1440, 'hihat_open'), ScoreNote(1440, 'snare')])
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        *(_hh_closed_bar(i) for i in range(4)),
        _floor_tom_backbeat_bar(4, crash=True),
        *(_floor_tom_backbeat_bar(i) for i in range(5, 10)),
        _lift_open_bar(10, crash=True, fill=False),
        _lift_open_bar(11, crash=False, fill=True),
        _lift_open_bar(12, crash=True, fill=False),
        *(_lift_open_bar(i) for i in range(13, 16)),
    ]
    vis = list(range(len(bars)))
    is_empty = [False] * len(bars)
    tom_ost = tom_ostinato_mask(bars, vis, is_empty)
    assert tom_ost[5:10] == [True, True, True, True, True]
    sigs = [bar_rhythmic_signature(b) for b in bars]
    sigs_h2 = [bar_rhythmic_signature(b, half=2) for b in bars]
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty, tom_ostinato=tom_ost)
    assert turns[9] == 0.0
    assert compute_auto_system_breaks(bars) == [4, 8, 12]

    # Guard: cymbal-accompanied multi-tom fill bars are not absorbed into tom_ostinato_mask.
    tom_cym_bars = [
        ScoreBar(
            i + 1,
            i * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'hihat_closed'),
                ScoreNote(240, 'hihat_closed'),
                ScoreNote(480, 'snare'),
                ScoreNote(600, 'tom_high_or_mid'),
                ScoreNote(720, 'tom_high_or_mid'),
                ScoreNote(960, 'tom_floor'),
                ScoreNote(1200, 'tom_floor'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1680, 'tom_floor'),
            ),
        )
        for i in range(3)
    ]
    assert tom_ostinato_mask(tom_cym_bars, [0, 1, 2], [False, False, False]) == [
        False,
        False,
        False,
    ]


def test_repeating_half2_cymbal_drop_groove_keeps_four_four_lines() -> None:
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        structural_turnaround_score,
        turnaround_scores,
    )

    def _hh_closed_bar(bar_idx: int) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _sync_drop_bar(
        bar_idx: int,
        *,
        crash: bool = False,
        flicker_open: bool = False,
        end_fill: bool = False,
    ) -> ScoreBar:
        cym = 'hihat_open' if flicker_open else 'hihat_closed'
        notes = [
            ScoreNote(0, 'crash' if crash else cym),
            ScoreNote(0, 'kick'),
            ScoreNote(240, cym),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'hihat_closed'),
            ScoreNote(960, 'kick'),
            ScoreNote(1080, 'snare'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        if end_fill:
            notes.extend(
                [ScoreNote(1560, 'snare'), ScoreNote(1680, 'snare'), ScoreNote(1800, 'snare')]
            )
        else:
            notes.append(ScoreNote(1680, 'hihat_closed'))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _open_chorus_bar(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_open') for t in range(0, 1920, 240)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars = [
        *(_hh_closed_bar(i) for i in range(4)),
        _sync_drop_bar(4, crash=True),
        _sync_drop_bar(5),
        _sync_drop_bar(6, flicker_open=True),
        _sync_drop_bar(7),
        _sync_drop_bar(8),
        _sync_drop_bar(9),
        _sync_drop_bar(10),
        _sync_drop_bar(11, end_fill=True),
        _open_chorus_bar(12, crash=True),
        *(_open_chorus_bar(i) for i in range(13, 16)),
    ]
    vis = list(range(len(bars)))
    is_empty = [False] * len(bars)
    sigs = [bar_rhythmic_signature(b) for b in bars]
    sigs_h2 = [bar_rhythmic_signature(b, half=2) for b in bars]
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    assert all(t == 0.0 for t in turns[4:11])
    assert compute_auto_system_breaks(bars) == [4, 8, 12]

    # Contrast: an isolated cymbal-drop fill surrounded by steady 8ths still scores 2.5.
    isolated = [*(_hh_closed_bar(i) for i in range(3)), _sync_drop_bar(3), _hh_closed_bar(4)]
    iso_vis = [0, 1, 2, 3, 4]
    iso_empty = [False] * 5
    iso_sigs = [bar_rhythmic_signature(b) for b in isolated]
    iso_sigs_h2 = [bar_rhythmic_signature(b, half=2) for b in isolated]
    assert (
        structural_turnaround_score(3, isolated, iso_vis, iso_empty, iso_sigs, iso_sigs_h2) == 2.5
    )


def test_bounded_four_bar_tail_tag_caps_late_two_bar_lift_on_8_and_16_bar_spans() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _hh_closed_bar(bar_idx: int, *, crash: bool = False, fill: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        if fill:
            notes = [n for n in notes if n.bar_tick < 1200]
            notes.extend(ScoreNote(t, 'snare') for t in range(1200, 1920, 120))
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _ride_lift_bar(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'ride_or_bell') for t in range(0, 1920, 480)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        notes.extend([ScoreNote(0, 'kick'), ScoreNote(480, 'snare'), ScoreNote(1440, 'snare')])
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _open_chorus_bar(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_open') for t in range(0, 1920, 240)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))


    # 8-bar bounded played span [4..11] with fill at bar 9 (e-3) and ride lift at bar 10 (e-2).
    bars8 = [
        *(_hh_closed_bar(i) for i in range(4)),
        _hh_closed_bar(4, crash=True),
        *(_hh_closed_bar(i) for i in range(5, 9)),
        _hh_closed_bar(9, fill=True),
        _ride_lift_bar(10, crash=True),
        _ride_lift_bar(11, crash=False),
        _open_chorus_bar(12, crash=True),
        *(_open_chorus_bar(i) for i in range(13, 16)),
    ]
    vis8 = visible_bar_indices(len(bars8), {})
    is_e8 = [False] * len(vis8)
    sigs8 = [bar_rhythmic_signature(bars8[i]) for i in vis8]
    sigs8_h2 = [bar_rhythmic_signature(bars8[i], half=2) for i in vis8]
    turns8 = turnaround_scores(bars8, vis8, sigs8, sigs8_h2, is_e8)
    bnds8 = phrase_boundary_scores(bars8, vis8, {}, sigs8, is_e8, turns8)
    assert bnds8[10] > 7.0
    assert compute_auto_system_breaks(bars8) == [4, 8, 12]

    # 16-bar bounded span [4..19] with late 2-bar lift at bar 18 (e-2).
    bars16 = [
        *(_hh_closed_bar(i) for i in range(4)),
        _hh_closed_bar(4, crash=True),
        *(_hh_closed_bar(i) for i in range(5, 17)),
        _hh_closed_bar(17, fill=True),
        _ride_lift_bar(18, crash=True),
        _ride_lift_bar(19, crash=False),
        _open_chorus_bar(20, crash=True),
        *(_open_chorus_bar(i) for i in range(21, 24)),
    ]
    vis16 = visible_bar_indices(len(bars16), {})
    is_e16 = [False] * len(vis16)
    sigs16 = [bar_rhythmic_signature(bars16[i]) for i in vis16]
    sigs16_h2 = [bar_rhythmic_signature(bars16[i], half=2) for i in vis16]
    turns16 = turnaround_scores(bars16, vis16, sigs16, sigs16_h2, is_e16)
    bnds16 = phrase_boundary_scores(bars16, vis16, {}, sigs16, is_e16, turns16)
    assert bnds16[18] > 7.0
    assert compute_auto_system_breaks(bars16) == [4, 8, 12, 16, 20]

    # Contrast: sparse stop at e-3 (<= 3 notes) is NOT capped at 4.5.
    sparse_bars8 = list(bars8)
    sparse_bars8[9] = ScoreBar(
        10,
        9 * 1920,
        1920,
        4,
        4,
        (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'), ScoreNote(480, 'snare')),
    )
    sigs_s = [bar_rhythmic_signature(bars8[i] if i != 9 else sparse_bars8[9]) for i in vis8]
    sigs_s_h2 = [bar_rhythmic_signature(sparse_bars8[i], half=2) for i in vis8]
    turns_s = turnaround_scores(sparse_bars8, vis8, sigs_s, sigs_s_h2, is_e8)
    bnds_s = phrase_boundary_scores(sparse_bars8, vis8, {}, sigs_s, is_e8, turns_s)
    assert bnds_s[10] > 4.5


def test_song_ending_eight_bar_phrase_forfeits_two_bar_tail_discount_after_three_three() -> None:
    def _open_bar(bar_idx: int, *, crash: bool = False, fill: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_open') for t in range(0, 1920, 240)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        if fill:
            notes = [n for n in notes if n.bar_tick < 1200]
            notes.extend(ScoreNote(t, 'snare') for t in range(1200, 1920, 120))
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _tom_drive_bar(bar_idx: int, *, fill: bool = False) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'tom_floor'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'tom_floor'),
            ScoreNote(960, 'kick'),
            ScoreNote(1200, 'tom_floor'),
            ScoreNote(1440, 'snare'),
        ]
        if fill:
            notes.extend(
                [ScoreNote(1560, 'snare'), ScoreNote(1680, 'tom_floor'), ScoreNote(1800, 'snare')]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _ride_out_bar(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'ride_or_bell') for t in range(0, 1920, 480)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        notes.extend([ScoreNote(0, 'kick'), ScoreNote(480, 'snare'), ScoreNote(1440, 'snare')])
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # 4-bar intro + 8-bar ending [4..11] with modest +3 break (no turn at +2 -> low B[7])
    # and late 2-bar ride lift at +6 (capped to 4.5): 4+4 beats 3+3+2(last) without tail discount.
    bars_end8 = [
        *(_open_bar(i) for i in range(3)),
        _open_bar(3, fill=True),
        _open_bar(4, crash=True),
        _open_bar(5),
        _open_bar(6),
        _tom_drive_bar(7),
        _tom_drive_bar(8),
        _tom_drive_bar(9, fill=True),
        _ride_out_bar(10, crash=True),
        _ride_out_bar(11),
    ]
    assert compute_auto_system_breaks(bars_end8) == [4, 10]

    # Genuine 6-bar ending (4 + 2(last)) still uses the 2-bar last-system discount.
    bars_end6 = [
        *(_open_bar(i) for i in range(3)),
        _open_bar(3, fill=True),
        _open_bar(4, crash=True),
        _open_bar(5),
        _open_bar(6),
        _open_bar(7, fill=True),
        _ride_out_bar(8, crash=True),
        _ride_out_bar(9),
    ]
    assert compute_auto_system_breaks(bars_end6) == [4, 8]

    # Exact tie-break front-loading on a 7-bar span still yields 4 + 3 (not 3 + 4).
    bars_7 = [_open_bar(i) for i in range(7)]
    assert compute_auto_system_breaks(bars_7) == [4]


def test_sparse_pickup_five_bar_sec_cadence_with_brief_32nd_fill_keeps_one_locked_line() -> None:
    from scorecraft.layout import prepare_score_layout

    def _dense_groove_bar(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        # 12 distinct 16th ticks -> raw width = 14.5
        notes = [ScoreNote(0, 'crash' if crash else 'hihat_open'), ScoreNote(0, 'kick')]
        for slot in (2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14):
            lbl = 'snare' if slot in (4, 12) else ('kick' if slot in (7, 10) else 'hihat_open')
            notes.append(ScoreNote(slot * 120, lbl))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _dense_tom_bar(bar_idx: int, *, crash: bool = False, alt: bool = False) -> ScoreBar:
        # 12 distinct 16th ticks, dominant_ostinato=None -> raw width = 14.5
        notes = [ScoreNote(0, 'crash' if crash else 'tom_floor'), ScoreNote(0, 'kick')]
        for slot in (2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14):
            if alt:
                lbl = (
                    'snare'
                    if slot in (2, 6, 10)
                    else ('kick' if slot in (4, 8) else 'tom_high_or_mid')
                )
            else:
                lbl = 'snare' if slot in (4, 12) else ('kick' if slot in (7, 10) else 'tom_floor')
            notes.append(ScoreNote(slot * 120, lbl))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _fill_s32_bar(bar_idx: int) -> ScoreBar:
        # Straight 16ths plus two 32nd-note slots in beat 4 -> f32 = 0.70 <= 2.10
        notes = [
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(360, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(720, 'kick'),
            ScoreNote(840, 'tom_high_or_mid'),
            ScoreNote(960, 'snare'),
            ScoreNote(1080, 'tom_floor'),
            ScoreNote(1200, 'tom_floor'),
            ScoreNote(1320, 'snare'),
            ScoreNote(1440, 'snare'),
            ScoreNote(1500, 'snare'),
            ScoreNote(1620, 'tom_floor'),
            ScoreNote(1680, 'tom_floor'),
            ScoreNote(1800, 'tom_floor'),
        ]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # 3 groove bars + MR4 + sparse pickup (bar 7) + 4 dense non-cym bars (8..11) + chorus.
    bars = [
        *(_dense_groove_bar(i, crash=(i == 0)) for i in range(3)),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(3, 7)),
        ScoreBar(
            8,
            7 * 1920,
            1920,
            4,
            4,
            (ScoreNote(1320, 'hihat_closed'), ScoreNote(1440, 'hihat_open')),
        ),
        _dense_tom_bar(8, crash=True),
        _dense_tom_bar(9, alt=True),
        _dense_tom_bar(10),
        _fill_s32_bar(11),
        *(_dense_groove_bar(i, crash=(i == 12)) for i in range(12, 16)),
    ]
    # Bars 7..11: 4.5 + 14.5 + 14.5 + 14.5 + 17.7 => raw = 65.7 (non-f32 = 65.0 <= 69.0).
    assert compute_auto_system_breaks(bars) == [8, 12]
    assert prepare_score_layout(bars, auto_only=True).needs_lock is True


def test_interior_multirest_lead_pickup_packs_five_bar_and_merges_mr2() -> None:
    def _hh_bar(bar_idx: int, *, crash: bool = False, fill: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        if fill:
            notes = [n for n in notes if n.bar_tick < 1200]
            notes.extend(
                [
                    ScoreNote(1200, 'snare'),
                    ScoreNote(1440, 'tom_high_or_mid'),
                    ScoreNote(1680, 'tom_floor'),
                ]
            )
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _pickup_break_bar(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(240, 'snare'),
                ScoreNote(480, 'snare'),
                ScoreNote(720, 'tom_high_or_mid'),
                ScoreNote(960, 'tom_high_or_mid'),
                ScoreNote(1200, 'kick'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1680, 'hihat_open'),
            ),
        )

    def _tom_drive(bar_idx: int, *, fill: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'snare') for t in range(0, 1920, 240)] + [
            ScoreNote(t, 'tom_floor') for t in range(0, 1920, 240)
        ]
        if fill:
            notes = [*notes[:-2], ScoreNote(1440, 'tom_high_or_mid'), ScoreNote(1680, 'tom_floor')]
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _ride_bar(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            tuple(ScoreNote(t, 'ride_or_bell') for t in range(240, 1920, 240)),
        )

    bars = [
        _hh_bar(0),
        _hh_bar(1),
        _hh_bar(2),
        _hh_bar(3, fill=True),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(4, 11)),
        _pickup_break_bar(11),
        _hh_bar(12, crash=True),
        _hh_bar(13),
        _hh_bar(14),
        _hh_bar(15),
        _tom_drive(16),
        _tom_drive(17, fill=True),
        ScoreBar(19, 18 * 1920, 1920, 4, 4, ()),
        ScoreBar(20, 19 * 1920, 1920, 4, 4, ()),
        _ride_bar(20),
        _ride_bar(21),
        *(_hh_bar(i, crash=(i == 22)) for i in range(22, 26)),
    ]
    assert compute_auto_system_breaks(bars) == [4, 12, 16, 20, 22]

    # Prelude multirest chain: keep bar 12 on System 1 after 1-note pickup + MR7.
    prelude_chain = [
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(4)),
        ScoreBar(5, 4 * 1920, 1920, 4, 4, (ScoreNote(1440, 'kick'),)),
        *(ScoreBar(i + 1, i * 1920, 1920, 4, 4, ()) for i in range(5, 12)),
        ScoreBar(
            13,
            12 * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(960, 'snare'),
                ScoreNote(1200, 'tom_high_or_mid'),
                ScoreNote(1440, 'snare'),
                ScoreNote(1680, 'tom_floor'),
            ),
        ),
        _hh_bar(13, crash=True),
        _hh_bar(14),
        _hh_bar(15),
        _hh_bar(16),
    ]
    assert compute_auto_system_breaks(prelude_chain) == [13]


def test_light_uniform_six_bar_straight16_phrase_keeps_one_line() -> None:
    def _light_hh_bar(bar_idx: int, *, crash: bool = False, fill: bool = False) -> ScoreBar:
        # 8 distinct 16th ticks -> width = 10.5 (6 bars = 63.0 <= 68.0)
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        if fill:
            notes = [n for n in notes if n.bar_tick < 1200]
            notes.extend(
                [
                    ScoreNote(1200, 'snare'),
                    ScoreNote(1440, 'tom_high_or_mid'),
                    ScoreNote(1680, 'tom_floor'),
                ]
            )
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _dense_hh_bar(bar_idx: int, *, crash: bool = False, fill: bool = False) -> ScoreBar:
        # 12 distinct 16th ticks -> width = 14.5 (6 bars = 87.0 > 68.0)
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 120) if t % 480 != 360]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        if fill:
            notes = [n for n in notes if n.bar_tick < 1200]
            notes.extend(ScoreNote(t, 'tom_floor') for t in range(1200, 1920, 120))
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    bars_light = [
        _light_hh_bar(0),
        _light_hh_bar(1),
        _light_hh_bar(2),
        _light_hh_bar(3, fill=True),
        _light_hh_bar(4, crash=True),
        *(_light_hh_bar(i) for i in range(5, 9)),
        _light_hh_bar(9, fill=True),
        _light_hh_bar(10, crash=True),
        *(_light_hh_bar(i) for i in range(11, 14)),
    ]
    assert compute_auto_system_breaks(bars_light) == [4, 10]

    bars_dense = [
        _dense_hh_bar(0),
        _dense_hh_bar(1),
        _dense_hh_bar(2),
        _dense_hh_bar(3, fill=True),
        _dense_hh_bar(4, crash=True),
        *(_dense_hh_bar(i) for i in range(5, 9)),
        _dense_hh_bar(9, fill=True),
        _dense_hh_bar(10, crash=True),
        *(_dense_hh_bar(i) for i in range(11, 14)),
    ]
    assert compute_auto_system_breaks(bars_dense) == [4, 8, 10]


def test_five_bar_ending_and_interior_cadence_with_bar3_mid_fill_stay_together() -> None:
    def _hh_open(bar_idx: int, *, crash: bool = False, fill3: bool = False) -> ScoreBar:
        notes = [ScoreNote(0, 'crash' if crash else 'hihat_open')]
        notes.extend(ScoreNote(t, 'hihat_open') for t in range(240, 1920, 240))
        notes.extend(ScoreNote(t, 'kick') for t in (0, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        if fill3:
            notes = [
                n
                for n in notes
                if not (n.bar_tick >= 960 and n.label in ('hihat_open', 'snare'))
            ]
            notes.extend(
                [
                    ScoreNote(1200, 'tom_high_or_mid'),
                    ScoreNote(1440, 'kick'),
                    ScoreNote(1680, 'tom_floor'),
                ]
            )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _cadence_stop(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'hihat_open'),
                ScoreNote(0, 'kick'),
                ScoreNote(240, 'snare'),
                ScoreNote(240, 'tom_floor'),
                ScoreNote(480, 'snare'),
                ScoreNote(720, 'crash'),
                ScoreNote(720, 'kick'),
            ),
        )

    def _crash_launch(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (
                ScoreNote(0, 'crash'),
                ScoreNote(0, 'kick'),
                ScoreNote(1440, 'hihat_open'),
            ),
        )

    def _empty_bar(bar_idx: int) -> ScoreBar:
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, ())

    bars_end = [
        *(_hh_open(i, crash=(i == 0)) for i in range(3)),
        _hh_open(3, fill3=True),
        _hh_open(4, crash=True),
        _hh_open(5),
        _hh_open(6, fill3=True),
        _hh_open(7),
        _cadence_stop(8),
    ]
    assert compute_auto_system_breaks(bars_end) == [4]

    pickup = ScoreBar(
        11,
        10 * 1920,
        1920,
        4,
        4,
        tuple(ScoreNote(t, 'snare') for t in (1440, 1560, 1680, 1800)),
    )
    buildup = ScoreBar(
        12,
        11 * 1920,
        1920,
        4,
        4,
        (
            *(ScoreNote(t, 'snare') for t in (0, 240, 480, 720, 960, 1200, 1440, 1560)),
            *(ScoreNote(t, 'tom_floor') for t in (0, 240, 480, 720)),
            ScoreNote(960, 'crash'),
            ScoreNote(1680, 'tom_high_or_mid'),
        ),
    )

    bars_interior = [
        _hh_open(0, crash=True),
        _hh_open(1),
        _hh_open(2, fill3=True),
        _hh_open(3),
        _cadence_stop(4),
        _crash_launch(5),
        *(_empty_bar(i) for i in range(6, 11)),
        pickup,
        buildup,
        *(_hh_open(i, crash=(i == 13)) for i in range(13, 17)),
    ]
    assert compute_auto_system_breaks(bars_interior) == [6, 12]


def test_multirest_two_bar_pickup_and_snare_tom_buildup_groups_before_crash() -> None:
    def _hh_open(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        notes = [ScoreNote(0, 'crash' if crash else 'hihat_open')]
        notes.extend(ScoreNote(t, 'hihat_open') for t in range(240, 1920, 240))
        notes.extend(ScoreNote(t, 'kick') for t in (0, 960))
        notes.extend(ScoreNote(t, 'snare') for t in (480, 1440))
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _empty(bar_idx: int) -> ScoreBar:
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, ())

    crash_launch = ScoreBar(
        5,
        4 * 1920,
        1920,
        4,
        4,
        (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'), ScoreNote(1440, 'hihat_open')),
    )
    pickup_snare = ScoreBar(
        11,
        10 * 1920,
        1920,
        4,
        4,
        tuple(ScoreNote(t, 'snare') for t in (1440, 1560, 1680, 1800)),
    )
    buildup_bar = ScoreBar(
        12,
        11 * 1920,
        1920,
        4,
        4,
        (
            *(ScoreNote(t, 'snare') for t in (0, 240, 480, 720, 960, 1200, 1440, 1560)),
            *(ScoreNote(t, 'tom_floor') for t in (0, 240, 480, 720)),
            ScoreNote(960, 'crash'),
            ScoreNote(1680, 'tom_high_or_mid'),
        ),
    )

    bars = [
        *(_hh_open(i, crash=(i == 0)) for i in range(4)),
        crash_launch,
        *(_empty(i) for i in range(5, 10)),
        pickup_snare,
        buildup_bar,
        *(_hh_open(i, crash=(i == 12)) for i in range(12, 16)),
    ]
    assert compute_auto_system_breaks(bars) == [4, 11]


def test_light_six_bar_short_tail_cadence_and_closing_phrase_keep_one_line() -> None:
    def _light_hh_bar(bar_idx: int, *, crash: bool = False, fill: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        if fill:
            notes = [n for n in notes if n.bar_tick < 1200]
            notes.extend(
                [
                    ScoreNote(1200, 'snare'),
                    ScoreNote(1440, 'tom_high_or_mid'),
                    ScoreNote(1680, 'tom_floor'),
                ]
            )
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _dense_hh_bar(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 120) if t % 480 != 360]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'snare'),
                ScoreNote(960, 'kick'),
                ScoreNote(1440, 'snare'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    stop_bar = ScoreBar(
        10,
        9 * 1920,
        1920,
        4,
        4,
        (ScoreNote(0, 'snare'), ScoreNote(0, 'tom_floor')),
    )
    bars_short_cadence = [
        _light_hh_bar(0),
        _light_hh_bar(1),
        _light_hh_bar(2),
        _light_hh_bar(3, fill=True),
        _light_hh_bar(4, crash=True),
        *(_light_hh_bar(i) for i in range(5, 9)),
        stop_bar,
        _light_hh_bar(10, crash=True),
        *(_light_hh_bar(i) for i in range(11, 14)),
    ]
    assert compute_auto_system_breaks(bars_short_cadence) == [4, 10]

    bars_closing_light = [
        _light_hh_bar(0),
        _light_hh_bar(1),
        _light_hh_bar(2),
        _light_hh_bar(3, fill=True),
        _light_hh_bar(4, crash=True),
        *(_light_hh_bar(i) for i in range(5, 10)),
    ]
    assert compute_auto_system_breaks(bars_closing_light) == [4, 8]

    bars_closing_dense = [
        _light_hh_bar(0),
        _light_hh_bar(1),
        _light_hh_bar(2),
        _light_hh_bar(3, fill=True),
        _dense_hh_bar(4, crash=True),
        *(_dense_hh_bar(i) for i in range(5, 10)),
    ]
    assert compute_auto_system_breaks(bars_closing_dense) == [4, 8]

    bars_unanchored_ten = [
        _light_hh_bar(0),
        _light_hh_bar(1),
        _light_hh_bar(2),
        _light_hh_bar(3, fill=True),
        _light_hh_bar(4, crash=True),
        *(_light_hh_bar(i) for i in range(5, 14)),
    ]
    assert compute_auto_system_breaks(bars_unanchored_ten) == [4, 8]


def test_single_bar_cymbal_dropout_groove_skeleton_preserves_four_bar_phrases() -> None:
    from scorecraft.layout import multiple_rest_groups, visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        turnaround_scores,
    )

    def _sparse_ss(bar_idx: int) -> ScoreBar:
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, (ScoreNote(1440, 'side_stick'),))

    def _empty(bar_idx: int) -> ScoreBar:
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, ())

    def _hh_ss_groove(bar_idx: int, *, crash: bool = False) -> ScoreBar:
        notes = [ScoreNote(t, 'hihat_closed') for t in range(0, 1920, 240)]
        if crash:
            notes[0] = ScoreNote(0, 'crash')
        notes.extend(
            [
                ScoreNote(0, 'kick'),
                ScoreNote(480, 'side_stick'),
                ScoreNote(840, 'kick'),
                ScoreNote(1200, 'kick'),
                ScoreNote(1440, 'side_stick'),
            ]
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _dropout_skeleton(bar_idx: int) -> ScoreBar:
        notes = (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(480, 'side_stick'),
            ScoreNote(840, 'kick'),
            ScoreNote(1200, 'kick'),
            ScoreNote(1440, 'side_stick'),
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, notes)

    def _fill_bar(bar_idx: int) -> ScoreBar:
        notes = (
            ScoreNote(0, 'crash'),
            ScoreNote(0, 'kick'),
            ScoreNote(240, 'kick'),
            ScoreNote(360, 'tom_high_or_mid'),
            ScoreNote(600, 'tom_high_or_mid'),
            ScoreNote(720, 'tom_high_or_mid'),
            ScoreNote(960, 'snare'),
            ScoreNote(1440, 'tom_floor'),
            ScoreNote(1560, 'tom_high_or_mid'),
            ScoreNote(1680, 'tom_floor'),
        )
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, notes)

    bars = [
        _sparse_ss(0),
        _empty(1),
        _empty(2),
        _empty(3),
        _sparse_ss(4),
        _empty(5),
        _empty(6),
        _hh_ss_groove(7, crash=True),
        _hh_ss_groove(8),
        _hh_ss_groove(9),
        _hh_ss_groove(10),
        _dropout_skeleton(11),
        _hh_ss_groove(12),
        _hh_ss_groove(13),
        _fill_bar(14),
        _hh_ss_groove(15, crash=True),
        _hh_ss_groove(16),
        _hh_ss_groove(17),
        _hh_ss_groove(18),
    ]
    rest_groups = multiple_rest_groups(bars)
    assert rest_groups == {1: 3, 5: 2}
    vis = visible_bar_indices(len(bars), rest_groups)
    sigs = [bar_rhythmic_signature(bars[i]) for i in vis]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in vis]
    is_empty = [vis[k] in rest_groups or not bars[vis[k]].notes for k in range(len(vis))]
    turns = turnaround_scores(bars, vis, sigs, sigs_h2, is_empty)
    bnds = phrase_boundary_scores(bars, vis, rest_groups, sigs, is_empty, turns)

    assert bnds[vis.index(12)] < 6.0
    assert compute_auto_system_breaks(bars) == [7, 11, 15]


def test_multirest_standalone_pickup_and_sparse_pair_grouping() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        multirest_pickup_bars,
        resolved_bar_ostinatos,
        tom_ostinato_mask,
    )

    def _groove(
        bar_idx: int,
        *,
        cymbal: str = 'hihat_closed',
        crash_b1: bool = False,
        extra: int = 0,
    ) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, cymbal) for t in range(240, 1920, 240))
        extras = [120, 360, 600, 840, 1080, 1320, 1560, 1800][:extra]
        notes.extend(ScoreNote(t, 'kick' if t % 240 else cymbal) for t in extras)
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    def _empty(bar_idx: int) -> ScoreBar:
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, ())

    def _stop(bar_idx: int) -> ScoreBar:
        return ScoreBar(
            bar_idx + 1,
            bar_idx * 1920,
            1920,
            4,
            4,
            (ScoreNote(0, 'crash'), ScoreNote(0, 'kick')),
        )

    # 1. Standalone MR17 followed by dense repeating 4-bar groove (> 88.0 together)
    #    must stay standalone [17] rather than stealing bar 17 into MR17's system.
    def _dense32_groove(bar_idx: int, *, crash_b1: bool = False) -> ScoreBar:
        b = _groove(bar_idx, crash_b1=crash_b1, extra=8)
        return ScoreBar(
            b.bar_number,
            b.start_tick,
            b.duration_ticks,
            b.numerator,
            b.denominator,
            (*b.notes, ScoreNote(60, 'kick')),
        )

    mr17_plus_dense = [*(_empty(i) for i in range(17)), _dense32_groove(17, crash_b1=True)]
    mr17_plus_dense.extend(_dense32_groove(i) for i in range(18, 21))
    assert compute_auto_system_breaks(mr17_plus_dense) == [17]

    # Same with interior MR4 & MR17 between wide 4-bar phrases -> [4, 21] / [4, 8].
    wide_lead = [_dense32_groove(0, crash_b1=True), *(_dense32_groove(i) for i in range(1, 4))]
    tail_groove = [_groove(0, cymbal='hihat_open', crash_b1=True)]
    tail_groove.extend(_groove(i, cymbal='hihat_open') for i in range(1, 4))
    assert compute_auto_system_breaks([*wide_lead, *(_empty(i) for i in range(4, 21)), *[
        ScoreBar(i + 22, (i + 21) * 1920, 1920, 4, 4, bar.notes)
        for i, bar in enumerate(tail_groove)
    ]]) == [4, 21]
    assert compute_auto_system_breaks([*wide_lead, *(_empty(i) for i in range(4, 8)), *[
        ScoreBar(i + 9, (i + 8) * 1920, 1920, 4, 4, bar.notes)
        for i, bar in enumerate(tail_groove)
    ]]) == [4, 8]

    # 2. MR4 + non-ostinato half-2 fill pickup groups pickup onto MR4's line [5],
    #    whereas MR4 + repeating bar-1 groove leaves the 4-bar groove unbroken [].
    fill_pickup = ScoreBar(
        5,
        4 * 1920,
        1920,
        4,
        4,
        (
            ScoreNote(960, 'snare'),
            ScoreNote(1200, 'snare'),
            ScoreNote(1440, 'tom_high_or_mid'),
            ScoreNote(1680, 'tom_floor'),
        ),
    )
    mr_pickup_bars = [
        *(_empty(i) for i in range(4)),
        fill_pickup,
        _groove(5, cymbal='hihat_open', crash_b1=True),
        *(_groove(i, cymbal='hihat_open') for i in range(6, 9)),
    ]
    rg_pk = {0: 4}
    vis_pk = visible_bar_indices(len(mr_pickup_bars), rg_pk)
    sigs_pk = [bar_rhythmic_signature(mr_pickup_bars[i]) for i in vis_pk]
    is_empty_pk = [vis_pk[k] in rg_pk for k in range(len(vis_pk))]
    osts_pk = resolved_bar_ostinatos(
        mr_pickup_bars, vis_pk, is_empty_pk, tom_ostinato_mask(mr_pickup_bars, vis_pk, is_empty_pk)
    )
    pks, reentries = multirest_pickup_bars(
        mr_pickup_bars, vis_pk, rg_pk, sigs_pk, is_empty_pk, osts_pk
    )
    assert pks == {1}
    assert reentries == {2: 4.2}
    assert compute_auto_system_breaks(mr_pickup_bars) == [5]

    mr_no_pickup_bars = [
        *(_empty(i) for i in range(4)),
        _groove(4, cymbal='hihat_open', crash_b1=True),
        *(_groove(i, cymbal='hihat_open') for i in range(5, 8)),
    ]
    assert compute_auto_system_breaks(mr_no_pickup_bars) == []

    # 3. Consecutive sparse rest-blocks compact onto one line -> [10].
    mr_pair_bars = [
        *(_empty(i) for i in range(4)),
        _stop(4),
        *(_empty(i) for i in range(5, 9)),
        _stop(9),
        _groove(10, crash_b1=True),
        *(_groove(i) for i in range(11, 14)),
    ]
    assert compute_auto_system_breaks(mr_pair_bars) == [10]


def test_comfortable_five_six_bar_ties_and_phrasing_signals() -> None:
    from scorecraft.layout import visible_bar_indices
    from scorecraft.phrasing import (
        bar_rhythmic_signature,
        phrase_boundary_scores,
        structural_turnaround_score,
        turnaround_scores,
    )

    def _groove(
        bar_idx: int,
        *,
        cymbal: str = 'hihat_closed',
        crash_b1: bool = False,
        extra: int = 0,
    ) -> ScoreBar:
        notes = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, cymbal) for t in range(240, 1920, 240))
        extras = [120, 360, 600, 840, 1080, 1320, 1560, 1800][:extra]
        notes.extend(ScoreNote(t, 'kick' if t % 240 else cymbal) for t in extras)
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # 1. Comfortable 5-bar (<= 80.0) & 6-bar (<= 75.5) stay one line; wide 6-bar (> 75.5) splits.
    bars_five_fit = [
        _groove(0, crash_b1=True),
        *(_groove(i) for i in range(1, 4)),
        _groove(4, cymbal='hihat_open', crash_b1=True, extra=2),
        *(_groove(i, cymbal='hihat_open', extra=2) for i in range(5, 9)),
        _groove(9, cymbal='ride_or_bell', crash_b1=True),
        *(_groove(i, cymbal='ride_or_bell') for i in range(10, 13)),
    ]
    assert compute_auto_system_breaks(bars_five_fit) == [4, 9]

    bars_six_fit = [
        _groove(0, crash_b1=True),
        *(_groove(i) for i in range(1, 4)),
        _groove(4, cymbal='ride_or_bell', crash_b1=True),
        *(_groove(i, cymbal='ride_or_bell') for i in range(5, 10)),
        _groove(10, cymbal='hihat_open', crash_b1=True),
        *(_groove(i, cymbal='hihat_open') for i in range(11, 14)),
    ]
    assert compute_auto_system_breaks(bars_six_fit) == [4, 10]

    bars_six_wide = [
        _groove(0, crash_b1=True),
        *(_groove(i) for i in range(1, 4)),
        _groove(4, cymbal='ride_or_bell', crash_b1=True, extra=4),
        *(_groove(i, cymbal='ride_or_bell', extra=4) for i in range(5, 10)),
        _groove(10, cymbal='hihat_open', crash_b1=True),
        *(_groove(i, cymbal='hihat_open') for i in range(11, 14)),
    ]
    assert compute_auto_system_breaks(bars_six_wide) == [4, 8, 10]

    # 2. Front-loading 4-bar phrases on symmetric ties (4+3 over 3+4, 4+5 over 5+4).
    assert compute_auto_system_breaks([_groove(i, extra=3) for i in range(7)]) == [4]
    assert compute_auto_system_breaks([_groove(i, extra=3) for i in range(9)]) == [4]

    # 3. Phrasing signals: repeating 4-bar fill suppression, groove_onset/cycle4_onset,
    #    4-bar periodic crash alignment, and breakdown vs cadence stop scoring.
    repeat4_bars: list[ScoreBar] = []
    for cyc in range(2):
        b0 = cyc * 4
        for off in range(3):
            repeat4_bars.append(_groove(b0 + off))
        # Bar with extra half-2 snare (beat 4+): intact 4 bars away with no new entry -> suppressed.
        b3 = list(_groove(b0 + 3).notes) + [
            ScoreNote(1200, 'snare'),
            ScoreNote(1680, 'snare'),
        ]
        repeat4_bars.append(ScoreBar(b0 + 4, (b0 + 3) * 1920, 1920, 4, 4, tuple(b3)))
    vis_r4 = visible_bar_indices(len(repeat4_bars), {})
    sigs_r4 = [bar_rhythmic_signature(repeat4_bars[i]) for i in vis_r4]
    sigs_h2_r4 = [bar_rhythmic_signature(repeat4_bars[i], half=2) for i in vis_r4]
    turns_r4 = turnaround_scores(repeat4_bars, vis_r4, sigs_r4, sigs_h2_r4, [False] * len(vis_r4))
    assert turns_r4[3] == 0.0
    assert turns_r4[7] == 0.0

    # Sparse breakdown start (continues with matching sparse bar) scores 0.0 vs isolated stop (2.2).
    bd_bars = [
        _groove(0),
        ScoreBar(2, 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(960, 'kick'))),
        ScoreBar(3, 2 * 1920, 1920, 4, 4, (ScoreNote(0, 'kick'), ScoreNote(960, 'kick'))),
    ]
    sigs_bd = [bar_rhythmic_signature(b) for b in bd_bars]
    assert structural_turnaround_score(1, bd_bars, [0, 1, 2], [False] * 3, sigs_bd) == 0.0
    stop_bars = [
        _groove(0),
        ScoreBar(2, 1920, 1920, 4, 4, (ScoreNote(0, 'crash'), ScoreNote(0, 'kick'))),
        _groove(2),
    ]
    sigs_st = [bar_rhythmic_signature(b) for b in stop_bars]
    assert structural_turnaround_score(1, stop_bars, [0, 1, 2], [False] * 3, sigs_st) == 2.2

    # 4-bar periodic crash + cycle4_onset/groove_onset alignment keeps [4, 8].
    cyc_bars = [
        _groove(0, crash_b1=True),
        _groove(1),
        _groove(2),
        _groove(3),
        _groove(4, crash_b1=True),
        _groove(5),
        _groove(6),
        _groove(7),
        _groove(8, crash_b1=True),
        _groove(9),
        _groove(10),
        _groove(11),
    ]
    vis_c = visible_bar_indices(len(cyc_bars), {})
    sigs_c = [bar_rhythmic_signature(cyc_bars[i]) for i in vis_c]
    bnds_c = phrase_boundary_scores(cyc_bars, vis_c, {}, sigs_c, [False] * len(vis_c), [0.0] * 12)
    assert bnds_c[4] > bnds_c[2]
    assert bnds_c[8] > bnds_c[6]
    assert compute_auto_system_breaks(cyc_bars) == [4, 8]


def test_auto_breaks_soft_overwidth_crowding_and_hard_caps() -> None:
    from scorecraft import DEFAULT_LAYOUT_CONFIG, LayoutConfig
    from scorecraft.layout import prepare_score_layout

    def _bar16(
        bar_idx: int,
        *,
        crash_b1: bool = False,
        cymbal: str = 'hihat_closed',
        fast32_ticks: tuple[int, ...] = (),
        extra16_count: int = 8,
    ) -> ScoreBar:
        notes: list[ScoreNote] = [
            ScoreNote(0, 'crash' if crash_b1 else cymbal),
            ScoreNote(0, 'kick'),
            ScoreNote(960, 'kick'),
            ScoreNote(480, 'snare'),
            ScoreNote(1440, 'snare'),
        ]
        notes.extend(ScoreNote(t, cymbal) for t in range(240, 1920, 240))
        extras16 = [120, 360, 600, 840, 1080, 1320, 1560, 1800][:extra16_count]
        notes.extend(ScoreNote(t, cymbal) for t in extras16)
        notes.extend(ScoreNote(t, 'snare') for t in fast32_ticks)
        return ScoreBar(bar_idx + 1, bar_idx * 1920, 1920, 4, 4, tuple(notes))

    # 1. Cohesive dense 4-bar phrase in (80.0, 106.0] stays 4 bars locked; > 106.0 splits.
    fit4 = [_bar16(i, crash_b1=(i % 4 == 0), fast32_ticks=(60, 180)) for i in range(8)]
    l_fit4 = prepare_score_layout(fit4)
    w_fit4 = sum(l_fit4.prepared[i].width.raw for i in range(4))
    assert 80.0 < w_fit4 <= 106.0
    assert sorted(l_fit4.system_breaks) == [4]
    assert l_fit4.needs_lock is True

    over4 = [
        _bar16(i, crash_b1=(i % 4 == 0), fast32_ticks=(60, 180, 300, 420, 540, 660, 780))
        for i in range(8)
    ]
    l_over4 = prepare_score_layout(over4)
    assert sum(l_over4.prepared[i].width.raw for i in range(4)) > 106.0
    assert any(b in {1, 2, 3} for b in l_over4.system_breaks)

    # 2. 5-cell span in (80.0, 88.0] stays 1 locked system; > 88.0 splits.
    five_fit = [
        ScoreBar(1, 0, 1920, 4, 4, ()),
        _bar16(1, crash_b1=True, fast32_ticks=(60,)),
        _bar16(2),
        _bar16(3),
        _bar16(4),
        _bar16(5, crash_b1=True),
        _bar16(6),
        _bar16(7),
        _bar16(8),
    ]
    l_five_fit = prepare_score_layout(five_fit)
    w_five_fit = sum(l_five_fit.prepared[i].width.raw for i in range(5))
    assert 80.0 < w_five_fit <= 88.0
    assert sorted(l_five_fit.system_breaks) == [5]
    assert l_five_fit.needs_lock is True

    five_over = list(five_fit)
    five_over[1] = _bar16(1, crash_b1=True, fast32_ticks=(60, 180, 300, 420))
    five_over[2] = _bar16(2, fast32_ticks=(60, 180, 300, 420))
    l_five_over = prepare_score_layout(five_over)
    assert sum(l_five_over.prepared[i].width.raw for i in range(5)) > 88.0
    assert 5 not in l_five_over.system_breaks

    # 3. Custom locked_overwidth_penalty smoothly governs over-80 trade-off vs interior split.
    contrast4 = [
        _bar16(0, crash_b1=True, fast32_ticks=(60, 180, 300)),
        _bar16(1, fast32_ticks=(60, 180, 300)),
        _bar16(2, crash_b1=True, fast32_ticks=(60, 180, 300)),
        _bar16(3, fast32_ticks=(60, 180, 300)),
    ]
    assert compute_auto_system_breaks(contrast4) == []
    assert compute_auto_system_breaks(
        contrast4, layout_config=LayoutConfig(locked_overwidth_penalty=1.0)
    ) == [2]

    # 4. 6-bar (75.5) and 7-bar (72.0) hard caps remain unchanged.
    assert (
        DEFAULT_LAYOUT_CONFIG.max_system_width + DEFAULT_LAYOUT_CONFIG.locked_six_bar_extra
        == pytest.approx(75.5)
    )
    assert (
        DEFAULT_LAYOUT_CONFIG.max_system_width + DEFAULT_LAYOUT_CONFIG.locked_seven_bar_extra
        == pytest.approx(72.0)
    )
    six_over = [_bar16(i, crash_b1=(i == 0), extra16_count=2) for i in range(6)]
    l_six = prepare_score_layout(six_over)
    assert 75.5 < sum(item.width.raw for item in l_six.prepared) <= 80.0
    assert l_six.system_breaks != set()


def test_build_voice_slots_and_musicxml_dedup_same_staff_position(tmp_path: Path) -> None:
    from scorecraft.notation import build_voice_slots

    bar = ScoreBar(
        1,
        0,
        1920,
        4,
        4,
        (
            # Distinct positions at tick 0 -> keep all (crash A5 + hh_open G5 + snare C5 + kick F4)
            ScoreNote(0, 'crash', confidence=0.9),
            ScoreNote(0, 'hihat_open', confidence=0.9),
            ScoreNote(0, 'snare', confidence=0.9),
            ScoreNote(0, 'kick', confidence=0.9),
            # Same-position collision on G5 (hihat_closed + hihat_open, tie -> hihat_open wins)
            ScoreNote(480, 'hihat_closed', confidence=1.0),
            ScoreNote(480, 'hihat_open', confidence=1.0),
            # Same-position collision on C5 (side_stick + snare, tie -> snare normal notehead wins)
            ScoreNote(960, 'side_stick', confidence=1.0),
            ScoreNote(960, 'snare', confidence=1.0),
            # Identical duplicate label on same tick -> single note retained
            ScoreNote(1440, 'hihat_closed', confidence=0.7),
            ScoreNote(1440, 'hihat_closed', confidence=0.95),
        ),
    )

    slots_v1 = build_voice_slots(bar, 1, STANDARD_PERCUSSION_KIT.instruments, 480)
    by_tick = {slot.tick: [n.label for n in slot.notes] for slot in slots_v1 if not slot.is_rest}
    assert by_tick[0] == ['crash', 'hihat_open', 'snare']
    assert by_tick[480] == ['hihat_open']
    assert by_tick[960] == ['snare']
    assert by_tick[1440] == ['hihat_closed']
    conf_1440 = next(s.notes[0].confidence for s in slots_v1 if s.tick == 1440)
    assert conf_1440 == pytest.approx(0.95)

    xml_path = tmp_path / 'dedup.musicxml'
    build_musicxml(xml_path, [bar], ScoreMetadata(title='Dedup Test', bpm=120.0))
    root = ET.parse(xml_path).getroot()
    meas = root.find('.//measure')
    assert meas is not None
    # Verify no chord group in MusicXML contains duplicate (display-step, display-octave)
    cur_positions: list[tuple[str, str]] = []
    for el in meas:
        if el.tag == 'note':
            is_chord = el.find('chord') is not None
            unp = el.find('unpitched')
            pos = (
                (unp.findtext('display-step') or '', unp.findtext('display-octave') or '')
                if unp is not None
                else ('', '')
            )
            if is_chord:
                assert pos not in cur_positions
                cur_positions.append(pos)
            else:
                cur_positions = [pos] if unp is not None else []
        else:
            cur_positions = []


def test_cjk_credit_font_fallback_and_xsd(tmp_path: Path) -> None:
    expected_fallback = 'Edwin, Songti SC, SimSun, Noto Serif CJK SC, Noto Serif SC, serif'
    bars = [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'kick'),))]

    latin_xml = tmp_path / 'latin.musicxml'
    build_musicxml(latin_xml, bars, ScoreMetadata(title='Stay With Me', artist='AutoDrum v0.1.0'))
    r_latin = ET.parse(latin_xml).getroot()
    wf_latin = r_latin.find('./defaults/word-font')
    assert wf_latin is not None and wf_latin.attrib.get('font-family') == 'Edwin'
    assert r_latin.findall('./credit')[0].find('credit-words').attrib.get('font-family') == 'Edwin'
    assert r_latin.findall('./credit')[1].find('credit-words').attrib.get('font-family') == 'Edwin'

    for idx, title in enumerate(
        ('宋冬野 - 谢谢你', '五月天 溫柔', '氷熱の界 (ハイスイノナサ)')
    ):
        cjk_xml = tmp_path / f'cjk_{idx}.musicxml'
        build_musicxml(cjk_xml, bars, ScoreMetadata(title=title, artist='AutoDrum v0.1.0'))
        rep = validate_musicxml(cjk_xml, strict_xsd=True)
        assert rep.valid is True, rep.errors
        r_cjk = ET.parse(cjk_xml).getroot()
        wf_cjk = r_cjk.find('./defaults/word-font')
        assert wf_cjk is not None and wf_cjk.attrib.get('font-family') == 'Edwin'
        assert (
            r_cjk.findall('./credit')[0].find('credit-words').attrib.get('font-family')
            == expected_fallback
        )
        assert (
            r_cjk.findall('./credit')[1].find('credit-words').attrib.get('font-family') == 'Edwin'
        )

    cjk_artist_xml = tmp_path / 'cjk_artist.musicxml'
    build_musicxml(
        cjk_artist_xml,
        bars,
        ScoreMetadata(title='Stay With Me', artist='AutoDrum v0.1.0 / 宋冬野'),
    )
    r_artist = ET.parse(cjk_artist_xml).getroot()
    assert r_artist.findall('./credit')[0].find('credit-words').attrib.get('font-family') == 'Edwin'
    assert (
        r_artist.findall('./credit')[1].find('credit-words').attrib.get('font-family')
        == expected_fallback
    )

    disabled_xml = tmp_path / 'disabled.musicxml'
    build_musicxml(
        disabled_xml,
        bars,
        ScoreMetadata(title='宋冬野 - 谢谢你', artist='宋冬野'),
        config=EngraveConfig(cjk_font_family=''),
    )
    r_disabled = ET.parse(disabled_xml).getroot()
    assert (
        r_disabled.findall('./credit')[0].find('credit-words').attrib.get('font-family') == 'Edwin'
    )
    assert (
        r_disabled.findall('./credit')[1].find('credit-words').attrib.get('font-family') == 'Edwin'
    )

    dedup_xml = tmp_path / 'dedup_font.musicxml'
    build_musicxml(
        dedup_xml,
        bars,
        ScoreMetadata(title='宋冬野 - 谢谢你'),
        config=EngraveConfig(title_font_family='Edwin, Songti SC'),
    )
    r_dedup = ET.parse(dedup_xml).getroot()
    assert (
        r_dedup.findall('./credit')[0].find('credit-words').attrib.get('font-family')
        == expected_fallback
    )


def test_extract_title_credit_guard_and_mscx_title_repair(tmp_path: Path) -> None:
    from scorecraft.render import (
        _extract_musicxml_title_credit,
        _rewrite_mscz_systems,
        _title_needs_credit_guard,
    )

    bars = [ScoreBar(1, 0, 1920, 4, 4, (ScoreNote(0, 'kick'),))]
    guarded_xml = tmp_path / 'by_title.musicxml'
    build_musicxml(
        guarded_xml,
        bars,
        ScoreMetadata(title='Radiohead - 15 Step - by Kota Totori', artist='AutoDrum v0.1.0'),
    )
    extracted = _extract_musicxml_title_credit(guarded_xml)
    assert extracted is not None
    assert extracted[0] == 'Radiohead - 15 Step - by Kota Totori'
    assert extracted[1] == '22'
    assert extracted[2] == 'Edwin'
    assert _title_needs_credit_guard(extracted) is True

    for phrase in (
        'Song (Drum Cover by John Doe)',
        'Theme - Music by Joe Hisaishi',
        'Song - Lyrics by Someone Else',
        '鼓谱 by Kota Totori',
    ):
        assert _title_needs_credit_guard((phrase, '22', 'Edwin', False)) is True

    for safe_phrase in (
        '宋冬野 - 谢谢你',
        'Flim',
        "Here's Where The Story Ends",
    ):
        assert _title_needs_credit_guard((safe_phrase, '22', 'Edwin', False)) is False
    assert _title_needs_credit_guard(None) is False

    bold_xml = tmp_path / 'bold_title.musicxml'
    bold_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <credit page="1">
    <credit-type>title</credit-type>
    <credit-words
      font-family="Edwin" font-size="24" font-weight="bold"
    >Theme by Artist Name</credit-words>
  </credit>
  <part-list><score-part id="P1"><part-name>Drums</part-name></score-part></part-list>
</score-partwise>""",
        encoding='utf-8',
    )
    assert _extract_musicxml_title_credit(bold_xml) == (
        'Theme by Artist Name',
        '24',
        'Edwin',
        True,
    )

    mscz_misclassified = tmp_path / 'misclassified.mscz'
    mscx_misclassified = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.70">
  <Score>
    <Staff>
      <VBox>
        <height>10</height>
        <eid>VB_1</eid>
        <Text>
          <eid>T_COMP</eid>
          <style>composer</style>
          <text><font size="11"/><font face="Edwin"/>AutoDrum v0.1.0</text>
        </Text>
        <Text>
          <eid>T_TITLE</eid>
          <style>composer</style>
          <text>Radiohead - 15 Step - by Kota Totori</text>
        </Text>
      </VBox>
      <Measure><eid>M1</eid><voice/></Measure>
    </Staff>
  </Score>
</museScore>"""
    with zipfile.ZipFile(mscz_misclassified, 'w') as zf:
        zf.writestr('score.mscx', mscx_misclassified.encode('utf-8'))

    assert (
        _rewrite_mscz_systems(
            mscz_misclassified,
            lock_all=False,
            balance_sparse_mmr=False,
            expected_title=('Radiohead - 15 Step - by Kota Totori', '22', 'Edwin', False),
        )
        is True
    )
    with zipfile.ZipFile(mscz_misclassified, 'r') as zf:
        repaired_bytes = zf.read('score.mscx')
    repaired_root = ET.fromstring(repaired_bytes)
    vbox_texts = repaired_root.findall('.//Staff/VBox/Text')
    assert [
        (tb.findtext('style'), ''.join(tb.find('text').itertext()).strip())
        for tb in vbox_texts
        if tb.find('text') is not None
    ] == [
        ('title', 'Radiohead - 15 Step - by Kota Totori'),
        ('composer', 'AutoDrum v0.1.0'),
    ]
    title_text_el = vbox_texts[0].find('text')
    assert title_text_el is not None
    fonts = title_text_el.findall('font')
    assert [(f.get('size'), f.get('face')) for f in fonts] == [('22', None), (None, 'Edwin')]

    # Already-valid title remains a clean no-op without modifying XML bytes.
    assert (
        _rewrite_mscz_systems(
            mscz_misclassified,
            lock_all=False,
            balance_sparse_mmr=False,
            expected_title=('Radiohead - 15 Step - by Kota Totori', '22', 'Edwin', False),
        )
        is True
    )
    with zipfile.ZipFile(mscz_misclassified, 'r') as zf:
        assert zf.read('score.mscx') == repaired_bytes

    mscz_bold = tmp_path / 'misclassified_bold.mscz'
    mscx_bold = mscx_misclassified.replace(
        'Radiohead - 15 Step - by Kota Totori', 'Bold Title - by Jane Doe'
    )
    with zipfile.ZipFile(mscz_bold, 'w') as zf:
        zf.writestr('score.mscx', mscx_bold.encode('utf-8'))
    assert (
        _rewrite_mscz_systems(
            mscz_bold,
            lock_all=False,
            balance_sparse_mmr=False,
            expected_title=('Bold Title - by Jane Doe', '20', 'Edwin', True),
        )
        is True
    )
    with zipfile.ZipFile(mscz_bold, 'r') as zf:
        bold_root = ET.fromstring(zf.read('score.mscx'))
    bold_text_el = bold_root.findall('.//Staff/VBox/Text')[0].find('text')
    assert bold_text_el is not None
    assert [(f.get('size'), f.get('face')) for f in bold_text_el.findall('font')] == [
        ('20', None),
        (None, 'Edwin'),
    ]
    bold_tag = bold_text_el.find('b')
    assert bold_tag is not None and bold_tag.text == 'Bold Title - by Jane Doe'


def test_render_with_musescore_preserves_by_title_and_composer_credits(tmp_path: Path) -> None:
    if find_musescore() is None:
        pytest.skip('MuseScore 4 binary not available')

    notes = (
        ScoreNote(0, 'kick'),
        ScoreNote(480, 'snare'),
        ScoreNote(960, 'kick'),
        ScoreNote(1440, 'snare'),
    )
    bars = [ScoreBar(i + 1, i * 1920, 1920, 4, 4, notes) for i in range(4)]
    xml_path = tmp_path / 'radiohead_15_step.musicxml'
    build_musicxml(
        xml_path,
        bars,
        metadata=ScoreMetadata(
            title='Radiohead - 15 Step - by Kota Totori',
            artist='AutoDrum v0.1.0',
            bpm=120.0,
        ),
        profile=EXTENDED_PERCUSSION_KIT,
    )

    rep = render_with_musescore(
        xml_path,
        tmp_path / 'out_unlocked',
        formats=('mscz', 'svg'),
        export_thumbnail=False,
        allow_download=False,
        lock_system_breaks=False,
    )
    assert rep.available and 'mscz' in rep.outputs and 'svg' in rep.outputs
    with zipfile.ZipFile(rep.outputs['mscz'], 'r') as zf:
        mscx_name = next(n for n in zf.namelist() if n.endswith('.mscx'))
        root = ET.fromstring(zf.read(mscx_name))
    credits = [
        (
            tb.findtext('style'),
            ''.join(tb.find('text').itertext()).strip(),
        )
        for tb in root.findall('.//Staff/VBox/Text')
        if tb.find('text') is not None
    ]
    assert credits == [
        ('title', 'Radiohead - 15 Step - by Kota Totori'),
        ('composer', 'AutoDrum v0.1.0'),
    ]
    svg_root = ET.parse(rep.outputs['svg']).getroot()
    assert svg_root.tag.endswith('svg')



