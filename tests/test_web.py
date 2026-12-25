"""Tests for the `autodrum-web` server and the shared five-stage pipeline it drives."""
from __future__ import annotations

import gzip
import http.client
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import numpy as np
import pytest

import autodrum.web.fetch as fetch_mod
import autodrum.web.server as server_mod
from audioprep import PreparedTrack, RawBeatEvidence
from autodrum.pipeline import STAGES, WARMUP_STEPS, Pipeline, RunOptions, RunResult
from autodrum.web.fetch import FetchError, check_public_host, extract_url
from autodrum.web.revise import (
    build_contrib_zip,
    re_engrave_revision,
    redact_local_paths,
    scrub_score_doc_paths,
)
from autodrum.web.server import PURPOSES, App, make_server, pick_folder, reveal
from tests.test_drumunet import _save_dummy_drumunet_ckpt, _tiny_cfg


class FakePipeline:
    """Runs the five stages instantly and writes placeholder results."""

    def __init__(self, gate: threading.Event | None = None) -> None:
        self.gate = gate
        self.ran: list[str] = []
        self.options: list[RunOptions] = []
        self.transcriber = SimpleNamespace(device=SimpleNamespace(type='cpu'))

    def warmup(self, report: Callable[[str, str], None]) -> None:
        for step in WARMUP_STEPS:
            report(step, 'running')
            report(step, 'done')

    def run(self, source: Path, out_dir: Path, options: RunOptions, *, name: str,
            report: Callable[[str, str, dict[str, Any]], None]) -> RunResult:
        if self.gate is not None:
            self.gate.wait(10)
        self.ran.append(name)
        self.options.append(options)
        for stage in STAGES:
            report(stage, 'running', {})
            report(stage, 'done', {'seconds': 0.01})
        files = [out_dir / f'{name}.json', out_dir / f'{name}.musicxml']
        for path in files:
            path.write_text('placeholder', encoding='utf-8')
        return RunResult(result={}, files=files, meter_bpm=None, warning=None)


@pytest.fixture
def serve(tmp_path: Path) -> Iterator[Callable[..., tuple[App, int]]]:
    running: list[tuple[Any, App]] = []

    def start(
        make_pipeline: Callable[[], Any], *, offline: bool = False, **app_kwargs: Any
    ) -> tuple[App, int]:
        app = App(make_pipeline, tmp_path / 'default-out', offline=offline, **app_kwargs)
        server = make_server(app, '127.0.0.1', 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        app.start()
        running.append((server, app))
        return app, server.server_port

    yield start
    for server, app in running:
        server.shutdown()
        server.server_close()
        app.close()


def call(port: int, method: str, path: str, body: bytes | None = None,
         headers: dict[str, str] | None = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    if response.getheader('Content-Type', '').startswith('application/json'):
        return response.status, json.loads(data)
    return response.status, data


def upload(port: int, token: str, filename: str, out_dir: Path | str, kind: str = 'song',
           purposes: str = 'read', data: bytes = b'audio', title: str | None = None,
           byline: str | None = None) -> tuple[int, Any]:
    headers = {
        'X-Token': token,
        'X-File-Name': quote(filename),
        'X-Kind': kind,
        'X-Purposes': purposes,
        'X-Out-Dir': quote(str(out_dir)),
        'Content-Type': 'application/octet-stream',
    }
    if title is not None:
        headers['X-Title'] = quote(title)
    if byline is not None:
        headers['X-Byline'] = quote(byline)
    return call(port, 'POST', '/api/jobs', data, headers)


def wait_for(port: int, check: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    deadline = time.time() + 10
    while time.time() < deadline:
        _status, state = call(port, 'GET', '/api/state')
        if check(state):
            return state
        time.sleep(0.05)
    raise AssertionError(f'timed out, last state: {state}')


def test_page_upload_and_results_named_after_songs(serve, tmp_path: Path) -> None:
    app, port = serve(FakePipeline)
    status, page = call(port, 'GET', '/')
    assert status == 200 and app.token.encode() in page and b'{{TOKEN}}' not in page
    assert call(port, 'GET', '/app.js')[0] == 200 and call(port, 'GET', '/app.css')[0] == 200
    state = wait_for(port, lambda s: s['warmup']['state'] == 'ready')
    assert state['warmup']['device'] == 'cpu' and state['warmup']['done'] == len(WARMUP_STEPS)

    out = tmp_path / 'chosen'
    status, first = upload(port, app.token, 'set/one.mp3', out)
    assert status == 201 and first['name'] == 'one'
    status, second = upload(port, app.token, 'other/one.mp3', out)
    assert status == 201 and second['name'] == 'other_one'

    state = wait_for(
        port, lambda s: len(s['jobs']) == 2 and all(j['status'] == 'done' for j in s['jobs'])
    )
    for job in state['jobs']:
        assert {stage['state'] for stage in job['stages'].values()} == {'done'}
        assert all(Path(p).is_file() for p in job['files'])
    assert (out / 'one.musicxml').is_file() and (out / 'other_one.json').is_file()


def test_page_accepts_the_same_file_types_as_the_server() -> None:
    script = (server_mod.STATIC_DIR / 'app.js').read_text(encoding='utf-8')
    listed = re.search(r'const EXTENSIONS = \[(.*?)\];', script, re.S)
    assert listed is not None
    page = {f'.{ext}' for ext in re.findall(r"'(\w+)'", listed.group(1))}
    assert page == set(server_mod.AUDIO_EXTENSIONS)


def test_rejects_foreign_hosts_missing_tokens_and_bad_uploads(serve, tmp_path: Path) -> None:
    app, port = serve(FakePipeline)
    assert call(port, 'GET', '/', headers={'Host': 'evil.example:80'})[0] == 403
    assert call(port, 'POST', '/api/jobs', b'x', {'X-File-Name': 'a.mp3'})[0] == 403

    status, reply = upload(port, app.token, 'notes.txt', tmp_path)
    assert status == 400 and 'not an audio file' in reply['error']
    status, reply = upload(port, app.token, 'a.mp3', 'relative/folder')
    assert status == 400 and 'absolute' in reply['error']
    status, reply = upload(port, app.token, 'a.mp3', tmp_path, kind='video')
    assert status == 400 and 'kind' in reply['error']
    # Videos are accepted for their audio track, whatever the case of the extension.
    assert upload(port, app.token, 'live/take.MOV', tmp_path / 'out')[0] == 201

    assert call(port, 'DELETE', '/api/jobs/missing', headers={'X-Token': app.token})[0] == 409
    secret = json.dumps({'path': str(Path.home() / '.ssh' / 'id_rsa')}).encode()
    assert call(port, 'POST', '/api/reveal', secret, {'X-Token': app.token})[0] == 403


def test_purposes_pick_the_files_each_song_keeps(serve, tmp_path: Path) -> None:
    fake = FakePipeline()
    app, port = serve(lambda: fake)
    out = tmp_path / 'out'
    status, reply = upload(port, app.token, 'a.mp3', out, purposes='')
    assert status == 400 and reply['error'] == 'choose at least one purpose'
    status, reply = upload(port, app.token, 'a.mp3', out, purposes='read,print')
    assert status == 400 and reply['error'] == 'unknown purpose: print'

    assert upload(port, app.token, 'a.mp3', out, purposes='daw,dev')[0] == 201
    assert upload(port, app.token, 'b.mp3', out, kind='drums', purposes='read,edit')[0] == 201
    wait_for(port, lambda s: len(s['jobs']) == 2 and all(j['status'] == 'done' for j in s['jobs']))
    assert [(options.kind, sorted(options.formats)) for options in fake.options] == [
        ('song', ['json', 'mid']),
        ('drums', ['mscz', 'musicxml', 'pdf', 'png', 'thumbnail']),
    ]


def test_titles_and_bylines_reach_the_score(serve, tmp_path: Path) -> None:
    fake = FakePipeline()
    app, port = serve(lambda: fake)
    out = tmp_path / 'out'
    first = upload(port, app.token, 'live/audio.mp3', out, title='Sugar: Live\nTake 2',
                   byline='扒谱  张三')[1]
    second = upload(port, app.token, 'demo/audio.mp3', out, title='Sugar: Live\nTake 2')[1]
    third = upload(port, app.token, 'demo/plain.mp3', out, title='  ', byline='')[1]
    # File names drop characters that are not allowed in them; repeats get the folder name.
    assert [first['name'], second['name'], third['name']] == [
        'Sugar_ Live Take 2', 'demo_Sugar_ Live Take 2', 'plain',
    ]
    wait_for(port, lambda s: len(s['jobs']) == 3 and all(j['status'] == 'done' for j in s['jobs']))
    assert [(o.title, o.byline) for o in fake.options] == [
        ('Sugar: Live Take 2', '扒谱 张三'), ('Sugar: Live Take 2', None), (None, None),
    ]


def test_waiting_song_can_be_removed_and_reveal_is_limited_to_results(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = threading.Event()
    fake = FakePipeline(gate)
    app, port = serve(lambda: fake)
    out = tmp_path / 'out'
    first = upload(port, app.token, 'a.mp3', out)[1]['id']
    second = upload(port, app.token, 'b.mp3', out)[1]['id']
    wait_for(port, lambda s: s['jobs'][0]['status'] == 'running')

    token = {'X-Token': app.token}
    assert call(port, 'DELETE', f'/api/jobs/{first}', headers=token)[0] == 409
    assert call(port, 'DELETE', f'/api/jobs/{second}', headers=token)[0] == 200
    gate.set()
    state = wait_for(port, lambda s: s['jobs'][0]['status'] == 'done')
    assert [job['id'] for job in state['jobs']] == [first] and fake.ran == ['a']

    revealed: list[Path] = []
    monkeypatch.setattr(server_mod, 'reveal', revealed.append)
    body = json.dumps({'path': str(out / 'a.musicxml')}).encode()
    assert call(port, 'POST', '/api/reveal', body, token)[0] == 200
    assert revealed == [(out / 'a.musicxml').resolve()]


def test_event_stream_pushes_stage_progress(serve, tmp_path: Path) -> None:
    app, port = serve(FakePipeline)
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn.request('GET', '/api/events')
    stream = conn.getresponse()
    assert stream.getheader('Content-Type', '').startswith('text/event-stream')

    def next_event() -> dict[str, Any]:
        while True:
            line = stream.fp.readline()
            assert line, 'stream closed'
            if line.startswith(b'data: '):
                return json.loads(line[6:])

    assert next_event()['type'] == 'state'
    upload(port, app.token, 'song.flac', tmp_path / 'out')
    seen: list[tuple[str, str]] = []
    while True:
        event = next_event()
        if event['type'] != 'job':
            continue
        job = event['job']
        seen += [(name, stage['state']) for name, stage in job['stages'].items()
                 if stage['state'] != 'waiting']
        if job['status'] == 'done':
            break
    conn.close()
    assert ('AudioPrep', 'running') in seen and ('ScoreCraft', 'done') in seen


def test_model_load_failure_is_shown_and_fails_songs(serve, tmp_path: Path) -> None:
    def broken() -> Any:
        raise RuntimeError('weights missing')

    app, port = serve(broken)
    state = wait_for(port, lambda s: s['warmup']['state'] == 'error')
    assert state['warmup']['error'] == 'weights missing'
    upload(port, app.token, 'song.wav', tmp_path / 'out')
    state = wait_for(port, lambda s: s['jobs'] and s['jobs'][0]['status'] == 'error')
    assert 'models failed to load: weights missing' in state['jobs'][0]['error']


def test_pick_folder_uses_the_system_dialog_of_each_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    replies = iter([(0, '/Users/me/Scores/\n'), (0, 'C:\\Scores\n'), (0, '/home/me/scores\n'),
                    (1, '')])

    def fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        calls.append(cmd)
        code, out = next(replies)
        return SimpleNamespace(returncode=code, stdout=out)

    monkeypatch.setattr(server_mod.subprocess, 'run', fake_run)
    monkeypatch.setattr(server_mod.sys, 'platform', 'darwin')
    assert pick_folder(str(tmp_path)) == ('ok', '/Users/me/Scores')
    assert calls[-1][0] == 'osascript' and str(tmp_path) in calls[-1][2]

    monkeypatch.setattr(server_mod.sys, 'platform', 'win32')
    assert pick_folder() == ('ok', 'C:\\Scores') and calls[-1][0] == 'powershell'

    monkeypatch.setattr(server_mod.sys, 'platform', 'linux')
    monkeypatch.setattr(
        server_mod.shutil, 'which', lambda name: '/usr/bin/zenity' if name == 'zenity' else None
    )
    assert pick_folder() == ('ok', '/home/me/scores') and calls[-1][0] == 'zenity'
    assert pick_folder() == ('cancelled', None)

    monkeypatch.setattr(server_mod.shutil, 'which', lambda _name: None)
    assert pick_folder() == ('unsupported', None)


class _StubFrontend:
    """Stands in for BS-RoFormer-SW + Beat This!: 2 s bars, 0.5 s beats, noise as audio."""

    def __init__(self, **_kwargs: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self.separator = SimpleNamespace(warmup=lambda: None)
        self.beat_this = SimpleNamespace(warmup=lambda: None)

    def prepare_file(self, _path: Path, *, run_separation: bool = True,
                     run_beat_tracking: bool = True) -> PreparedTrack:
        audio = np.random.default_rng(5).normal(0.0, 0.08, size=(2, 44100 * 6)).astype(np.float32)
        downbeats = np.array([0.0, 2.0, 4.0])
        logits = np.full(350, -4.0, dtype=np.float32)
        logits[[0, 100, 200]] = 4.0
        return PreparedTrack(
            mix_stereo=audio,
            mix_mono=audio.mean(axis=0),
            drums_stereo=audio if run_separation else None,
            beat_evidence=RawBeatEvidence(
                raw_beats=np.arange(0.0, 5.6, 0.5), raw_downbeats=downbeats,
                beat_logits=logits, downbeat_logits=logits, frame_rate_hz=50.0,
            ) if run_beat_tracking else None,
            sample_rate=44100,
            duration_seconds=6.0,
            separation_ms=1200.0 if run_separation else 0.0,
            beat_this_ms=300.0,
        )


def _tiny_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Pipeline:
    import audioprep

    monkeypatch.setattr(audioprep, 'AudioFrontend', _StubFrontend)
    ckpt = tmp_path / 'tiny.pt'
    _save_dummy_drumunet_ckpt(ckpt, _tiny_cfg(), seed=21, threshold=0.58)
    return Pipeline(ckpt, device='cpu', precision='fp32', offline=True)


@pytest.mark.parametrize('kind', ['song', 'drums'])
def test_pipeline_reports_five_stages_with_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    events: list[tuple[str, str, dict[str, Any]]] = []
    run = _tiny_pipeline(tmp_path, monkeypatch).run(
        tmp_path / 'input.wav', tmp_path / 'out', RunOptions(kind=kind), name='take one',
        report=lambda stage, state, info: events.append((stage, state, info)),
    )
    assert [(stage, state) for stage, state, _ in events] == [
        (stage, state) for stage in STAGES for state in ('running', 'done')
    ]
    info = {stage: data for stage, state, data in events if state == 'done'}
    assert info['AudioPrep']['duration'] == 6.0
    assert (info['AudioPrep']['separation'] is None) == (kind == 'drums')
    assert info['BarDecoder']['meter'] == [4, 4] and info['BarDecoder']['bars'] == 3
    assert info['DrumUNet']['hits'] == len(run.result['events'])
    assert sum(info['DrumUNet']['instruments'].values()) >= info['DrumUNet']['hits']
    assert info['RhythmQuant']['notes'] >= 0
    assert info['RhythmQuant']['swing'] in ('NONE', 'SW16', 'SW8')
    names = ['take one.json', 'take one.musicxml', 'take one.mid']
    assert info['ScoreCraft']['files'] == names and info['ScoreCraft']['valid'] is True
    assert [p.name for p in run.files] == names
    assert all(p.is_file() for p in run.files)


def test_pipeline_prints_the_title_and_byline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / 'out'
    _tiny_pipeline(tmp_path, monkeypatch).run(
        tmp_path / 'input.wav', out, RunOptions(title='Sugar (Live)', byline='扒谱 张三'),
        name='take one',
    )
    score = (out / 'take one.musicxml').read_text(encoding='utf-8')
    assert '<work-title>Sugar (Live)</work-title>' in score and '扒谱 张三' in score


def test_pipeline_keeps_only_the_chosen_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / 'out'
    run = _tiny_pipeline(tmp_path, monkeypatch).run(
        tmp_path / 'input.wav', out, RunOptions(formats=frozenset(PURPOSES['daw'])),
        name='take one',
    )
    assert [p.name for p in run.files] == ['take one.mid'] and run.warning is None
    assert sorted(p.name for p in out.iterdir()) == ['take one.mid']
    assert 'musicxml' not in run.result['score'] and 'midi' in run.result['score']


def test_pipeline_renders_reading_files_and_keeps_musicxml_when_musescore_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.engraver as engraver
    from scorecraft.types import RenderReport

    def fake_render(musicxml: Path, output_dir: Path, *, export_thumbnail: bool,
                    **_kwargs: Any) -> RenderReport:
        stem = Path(musicxml).stem
        pages = tuple(str(Path(output_dir) / f'{stem}-{n}.png') for n in (1, 2))
        outputs = {'pdf': str(Path(output_dir) / f'{stem}.pdf'), 'png': pages[0]}
        if export_thumbnail:
            outputs['thumbnail'] = str(Path(output_dir) / f'{stem}-thumbnail.png')
        for path in {*outputs.values(), *pages}:
            Path(path).write_bytes(b'render')
        return RenderReport(available=True, outputs=outputs, pages={'png': pages})

    pipeline = _tiny_pipeline(tmp_path, monkeypatch)
    reading = RunOptions(formats=frozenset(PURPOSES['read']))
    monkeypatch.setattr(engraver, 'render_with_musescore', fake_render)
    out = tmp_path / 'read'
    run = pipeline.run(tmp_path / 'input.wav', out, reading, name='take one')
    names = ['take one.pdf', 'take one-thumbnail.png', 'take one-1.png', 'take one-2.png']
    assert [p.name for p in run.files] == names and run.warning is None
    assert sorted(p.name for p in out.iterdir()) == sorted(names)

    monkeypatch.setattr(
        engraver, 'render_with_musescore',
        lambda *_args, **_kwargs: RenderReport(available=False, error='MuseScore not installed'),
    )
    out = tmp_path / 'fallback'
    run = pipeline.run(tmp_path / 'input.wav', out, reading, name='take one')
    assert [p.name for p in run.files] == ['take one.musicxml']
    assert sorted(p.name for p in out.iterdir()) == ['take one.musicxml']
    assert run.warning == (
        'MuseScore rendering failed: MuseScore not installed; the MusicXML was kept instead'
    )


def post_json(port: int, token: str, path: str, payload: dict[str, Any]) -> tuple[int, Any]:
    return call(
        port,
        'POST',
        path,
        json.dumps(payload).encode('utf-8'),
        {'X-Token': token, 'Content-Type': 'application/json'},
    )


def test_extract_url_and_public_host_checks() -> None:
    assert (
        extract_url('https://www.youtube.com/watch?v=dQw4w9WgXcQ')
        == 'https://www.youtube.com/watch?v=dQw4w9WgXcQ'
    )
    assert (
        extract_url('【架子鼓翻奏】 https://b23.tv/abc123）】')
        == 'https://b23.tv/abc123'
    )
    assert (
        extract_url('  https://cdn.example.com/music/beat.mp3。 ')
        == 'https://cdn.example.com/music/beat.mp3'
    )

    for bad in ('', '   ', 'not a link', 'file:///etc/passwd', 'ftp://example.com/a.mp3'):
        with pytest.raises(FetchError):
            extract_url(bad)

    for local_url in (
        'http://127.0.0.1/a.mp3',
        'http://localhost/a.mp3',
        'http://192.168.1.1/a.mp3',
        'http://169.254.169.254/latest',
        'http://198.18.0.1/a.mp3',
    ):
        with pytest.raises(FetchError, match='local or private'):
            check_public_host(local_url)


def test_fake_ip_proxy_domain_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    monkeypatch.setattr(
        socket,
        'getaddrinfo',
        lambda *_args, **_kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('198.18.0.144', 0))
        ],
    )
    check_public_host('https://www.youtube.com/watch?v=dQw4w9WgXcQ')


def test_direct_audio_url_resolve_download_and_limits(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _AudioHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_HEAD(self) -> None:
            if self.path == '/go':
                self.send_response(302)
                self.send_header('Location', '/redirected.mp3')
                self.end_headers()
            elif self.path == '/ssrf':
                self.send_response(302)
                self.send_header('Location', 'http://192.168.1.1/evil.mp3')
                self.end_headers()
            elif self.path in ('/track.mp3', '/redirected.mp3'):
                self.send_response(200)
                self.send_header('Content-Type', 'audio/mpeg')
                self.send_header('Content-Length', '9')
                self.end_headers()
            elif self.path == '/huge.mp3':
                self.send_response(200)
                self.send_header('Content-Type', 'audio/mpeg')
                self.send_header('Content-Length', str(fetch_mod.MAX_DOWNLOAD_BYTES + 1))
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_GET(self) -> None:
            if self.path == '/go':
                self.send_response(302)
                self.send_header('Location', '/redirected.mp3')
                self.end_headers()
            elif self.path in ('/track.mp3', '/redirected.mp3'):
                self.send_response(200)
                self.send_header('Content-Type', 'audio/mpeg')
                self.send_header('Content-Length', '9')
                self.end_headers()
                self.wfile.write(b'ID3-audio')
            else:
                self.send_response(404)
                self.end_headers()

    real_check = fetch_mod.check_public_host
    monkeypatch.setattr(
        fetch_mod,
        'check_public_host',
        lambda u: None if '127.0.0.1' in u else real_check(u),
    )

    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _AudioHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f'http://127.0.0.1:{httpd.server_port}'
        fake = FakePipeline()
        app, port = serve(lambda: fake)

        status, resolved = post_json(port, app.token, '/api/resolve', {'url': f'{base}/track.mp3'})
        assert status == 200 and resolved['direct'] is True and resolved['source'] == 'direct'
        assert resolved['title'] == 'track'

        status, redirected = post_json(port, app.token, '/api/resolve', {'url': f'{base}/go'})
        assert status == 200 and redirected['title'] == 'redirected'

        status, ssrf = post_json(port, app.token, '/api/resolve', {'url': f'{base}/ssrf'})
        assert status == 400 and 'local or private' in ssrf['error']

        status, huge = post_json(port, app.token, '/api/resolve', {'url': f'{base}/huge.mp3'})
        assert status == 400 and 'too large' in huge['error']

        out = tmp_path / 'out'
        status, queued = post_json(
            port,
            app.token,
            '/api/jobs/url',
            {
                'url': f'{base}/go',
                'kind': 'song',
                'purposes': ['edit'],
                'title': 'Direct Track',
                'out_dir': str(out),
            },
        )
        assert status == 201 and queued['name'] == 'Direct Track'
        state = wait_for(port, lambda s: s['jobs'] and s['jobs'][0]['status'] == 'done')
        assert state['jobs'][0]['source_url'] == f'{base}/go'
        assert (out / 'Direct Track.musicxml').is_file()
        assert list(app.upload_dir.iterdir()) == []
    finally:
        httpd.shutdown()
        httpd.server_close()


def _install_fake_ytdlp(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[dict[str, Any], str, bool], dict[str, Any]]
) -> None:
    class _FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> _FakeYDL:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def prepare_filename(self, info: dict[str, Any]) -> str:
            ext = info.get('ext') or 'm4a'
            return str(self.opts['outtmpl']).replace('%(ext)s', ext)

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            return handler(self.opts, url, download)

    monkeypatch.setitem(sys.modules, 'yt_dlp', SimpleNamespace(YoutubeDL=_FakeYDL))


def test_ytdlp_resolve_validation_and_error_translation(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_handler(_opts: dict[str, Any], url: str, _download: bool) -> dict[str, Any]:
        if 'bilibili' in url or 'b23.tv' in url:
            return {
                'title': '架子鼓演示',
                'duration': 185,
                'extractor_key': 'BiliBili',
                'ext': 'm4a',
            }
        if 'playlist' in url:
            return {'_type': 'playlist', 'entries': [{'title': 'A'}, {'title': 'B'}]}
        if 'live' in url:
            return {'title': 'Live Jam', 'is_live': True, 'duration': None}
        if 'toolong' in url:
            return {'title': '2 Hour Set', 'duration': 1500, 'extractor_key': 'Youtube'}
        if 'bot' in url:
            raise RuntimeError("ERROR: Sign in to confirm you're not a bot")
        return {'title': 'Drum Solo', 'duration': 95, 'extractor_key': 'Youtube', 'ext': 'webm'}

    _install_fake_ytdlp(monkeypatch, fake_handler)
    monkeypatch.setattr(fetch_mod, 'check_public_host', lambda _url: None)
    app, port = serve(FakePipeline)

    status, bili = post_json(
        port, app.token, '/api/resolve', {'url': '【推荐】 https://b23.tv/BV1xx411c7mD'}
    )
    assert status == 200
    assert bili == {
        'url': 'https://b23.tv/BV1xx411c7mD',
        'title': '架子鼓演示',
        'duration': 185.0,
        'source': 'bilibili',
        'direct': False,
    }

    status, yt = post_json(
        port, app.token, '/api/resolve', {'url': 'https://www.youtube.com/watch?v=abc'}
    )
    assert status == 200 and yt['source'] == 'youtube' and yt['title'] == 'Drum Solo'

    for bad_url, expected in (
        ('https://www.youtube.com/playlist?list=PL123', 'playlist'),
        ('https://www.youtube.com/watch?v=live', 'live streams'),
        ('https://www.youtube.com/watch?v=toolong', 'too long'),
        ('https://www.youtube.com/watch?v=bot', 'Bilibili'),
    ):
        status, reply = post_json(port, app.token, '/api/resolve', {'url': bad_url})
        assert status in (400, 502) and expected in reply['error']


def test_ytdlp_download_failure_and_queue_removal(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    download_gate = threading.Event()
    calls: list[str] = []

    def fake_handler(opts: dict[str, Any], url: str, download: bool) -> dict[str, Any]:
        calls.append(url)
        if 'fail' in url:
            raise RuntimeError("ERROR: Sign in to confirm you're not a bot")
        if download:
            if 'hold' in url:
                download_gate.wait(10)
            target = Path(str(opts['outtmpl']).replace('%(ext)s', 'm4a'))
            target.write_bytes(b'm4a-bytes')
            return {
                'title': 'Resolved Title',
                'duration': 120,
                'extractor_key': 'BiliBili',
                'ext': 'm4a',
                'requested_downloads': [{'filepath': str(target)}],
            }
        return {
            'title': 'Resolved Title',
            'duration': 120,
            'extractor_key': 'BiliBili',
            'ext': 'm4a',
        }

    _install_fake_ytdlp(monkeypatch, fake_handler)
    monkeypatch.setattr(fetch_mod, 'check_public_host', lambda _url: None)

    fake = FakePipeline()
    app, port = serve(lambda: fake)
    out = tmp_path / 'out'

    # Queue first job (held in downloader) and second job (removed before download starts).
    s1, first = post_json(
        port,
        app.token,
        '/api/jobs/url',
        {'url': 'https://www.bilibili.com/video/BVhold', 'purposes': ['edit'], 'out_dir': str(out)},
    )
    s2, second = post_json(
        port,
        app.token,
        '/api/jobs/url',
        {'url': 'https://www.bilibili.com/video/BVskip', 'purposes': ['edit'], 'out_dir': str(out)},
    )
    assert s1 == 201 and s2 == 201
    wait_for(port, lambda s: s['jobs'][0]['status'] == 'downloading')
    del_second = call(port, 'DELETE', f"/api/jobs/{second['id']}", headers={'X-Token': app.token})
    del_first = call(port, 'DELETE', f"/api/jobs/{first['id']}", headers={'X-Token': app.token})
    assert del_second[0] == 200 and del_first[0] == 409
    download_gate.set()

    # Third job simulates a download error.
    s3, third = post_json(
        port,
        app.token,
        '/api/jobs/url',
        {'url': 'https://www.youtube.com/watch?v=fail', 'purposes': ['edit'], 'out_dir': str(out)},
    )
    assert s3 == 201
    state = wait_for(
        port,
        lambda s: len(s['jobs']) == 2
        and s['jobs'][0]['status'] == 'done'
        and s['jobs'][1]['status'] == 'error',
    )
    assert state['jobs'][0]['name'] == 'Resolved Title'
    assert (out / 'Resolved Title.musicxml').is_file()
    assert state['jobs'][1]['id'] == third['id'] and 'not a bot' in state['jobs'][1]['error']
    assert 'https://www.bilibili.com/video/BVskip' not in calls
    assert list(app.upload_dir.iterdir()) == []


def test_offline_mode_disables_url_endpoints_and_trims_long_utf8_names(
    serve, tmp_path: Path
) -> None:
    app, port = serve(FakePipeline, offline=True)
    _status, state = call(port, 'GET', '/api/state')
    assert state['offline'] is True

    status, reply = post_json(
        port, app.token, '/api/resolve', {'url': 'https://www.youtube.com/watch?v=abc'}
    )
    assert status == 400 and 'offline' in reply['error']

    status, reply = post_json(
        port,
        app.token,
        '/api/jobs/url',
        {
            'url': 'https://www.youtube.com/watch?v=abc',
            'purposes': ['edit'],
            'out_dir': str(tmp_path / 'out'),
        },
    )
    assert status == 400 and 'offline' in reply['error']

    long_title = '架子鼓教学测试超长标题' * 15
    out = tmp_path / 'names'
    first = app.add_url_job(
        'id1', 'https://b23.tv/one', kind='song', purposes=('edit',), out_dir=out, title=long_title
    )
    second = app.add_url_job(
        'id2', 'https://b23.tv/two', kind='song', purposes=('edit',), out_dir=out, title=long_title
    )
    assert len(first.name.encode('utf-8')) <= 160
    assert len(second.name.encode('utf-8')) <= 160
    assert first.name != second.name and second.name.endswith('-2')


def test_pipeline_captures_revision_assets_and_mp3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wave

    wav_path = tmp_path / 'input.wav'
    with wave.open(str(wav_path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b'\x00\x00' * 44100)

    cache_dir = tmp_path / 'cache'
    _tiny_pipeline(tmp_path, monkeypatch).run(
        wav_path,
        tmp_path / 'out',
        RunOptions(title='Cache Demo', byline='Drummer', cache_dir=cache_dir),
        name='cache_demo',
    )
    assert (cache_dir / 'raw_prediction.json').is_file()
    assert (cache_dir / 'drum_logmel.npz').is_file()
    assert (cache_dir / 'drums.flac').is_file() and (cache_dir / 'drums.flac').stat().st_size > 100
    assert (cache_dir / 'drums.mp3').is_file() and (cache_dir / 'drums.mp3').stat().st_size > 100
    assert (cache_dir / 'mix.mp3').is_file() and (cache_dir / 'mix.mp3').stat().st_size > 100
    assert (cache_dir / 'beat_evidence.npz').is_file()

    npz = np.load(cache_dir / 'drum_logmel.npz')
    assert npz['mel'].dtype == np.float16 and npz['mel'].shape[0] == 128
    raw = json.loads((cache_dir / 'raw_prediction.json').read_text(encoding='utf-8'))
    assert raw['revision_meta']['title'] == 'Cache Demo'
    assert raw['revision_meta']['audio_sha256'] and len(raw['revision_meta']['audio_sha256']) == 64
    assert raw['revision_meta']['has_drums_flac'] is True
    assert raw['revision_meta']['has_beat_evidence'] is True
    assert raw['revision_meta']['drums_peak_scale'] == 1.0


def test_revise_workflow_range_concurrent_engrave_and_contrib_zip(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import io
    import zipfile
    from urllib.parse import unquote

    import scorecraft.engraver as engraver
    import scorecraft.render as render_mod
    from scorecraft.types import RenderReport

    def fake_render(musicxml: Path, output_dir: Path, **kwargs: Any) -> RenderReport:
        out_dir = Path(output_dir)
        stem = Path(musicxml).stem
        formats = tuple(kwargs.get('formats') or ())
        outputs: dict[str, str] = {}
        pages: dict[str, tuple[str, ...]] = {}
        if 'mscz' in formats:
            mscz = out_dir / f'{stem}.mscz'
            mscz.write_bytes(b'fake-mscz')
            outputs['mscz'] = str(mscz)
        if 'svg' in formats:
            svg1 = out_dir / f'{stem}-1.svg'
            svg1.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" '
                'viewBox="0 0 9921.26 14031.5"><g id="score"/></svg>',
                encoding='utf-8',
            )
            mpos = out_dir / f'{stem}.mpos'
            mpos.write_text(
                '<score><elements>'
                '<element id="0" x="13000" y="25000" sx="30000" sy="3600" page="0"/>'
                '<element id="1" x="43000" y="25000" sx="30000" sy="3600" page="0"/>'
                '<element id="2" x="73000" y="25000" sx="30000" sy="3600" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/>'
                '<event elid="1" position="2000"/>'
                '<event elid="2" position="4000"/>'
                '</events></score>',
                encoding='utf-8',
            )
            spos = out_dir / f'{stem}.spos'
            spos.write_text(
                '<score><elements>'
                '<element id="0" x="18000" y="25000" sx="0" sy="3600" page="0"/>'
                '<element id="1" x="28000" y="25000" sx="0" sy="3600" page="0"/>'
                '<element id="2" x="45000" y="25000" sx="0" sy="3600" page="0"/>'
                '<element id="3" x="75000" y="25000" sx="0" sy="3600" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/>'
                '<event elid="1" position="500"/>'
                '<event elid="2" position="2000"/>'
                '<event elid="3" position="4000"/>'
                '</events></score>',
                encoding='utf-8',
            )
            outputs['mpos'] = str(mpos)
            outputs['spos'] = str(spos)
            pages['svg'] = (str(svg1),)
        return RenderReport(available=True, outputs=outputs, pages=pages)

    monkeypatch.setattr(engraver, 'render_with_musescore', fake_render)
    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_render)

    app, port = serve(lambda: _tiny_pipeline(tmp_path, monkeypatch))
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    out = tmp_path / 'scores'
    s1, j1 = upload(port, app.token, 'alpha.wav', out, purposes='edit,daw', data=b'alpha-wav')
    s2, j2 = upload(port, app.token, 'beta.wav', out, purposes='edit', data=b'beta-wav')
    assert s1 == 201 and s2 == 201
    state = wait_for(
        port, lambda s: len(s['jobs']) == 2 and all(j['status'] == 'done' for j in s['jobs'])
    )
    assert all(j['revision']['revisable'] is True for j in state['jobs'])

    # Dedicated revise page and static assets
    rev_status, rev_page = call(port, 'GET', f"/revise/{j1['id']}")
    assert rev_status == 200
    assert b'id="marquee-box"' in rev_page
    assert b'id="follow-btn"' in rev_page
    assert (
        rev_page.index(b'id="contrib-all-verified-cb"')
        < rev_page.index(b'id="contrib-user"')
    )
    rev_css_st, rev_css = call(port, 'GET', '/revise.css')
    rev_js_st, rev_js = call(port, 'GET', '/revise.js')
    assert rev_css_st == 200 and rev_js_st == 200
    assert b'.text-seg button.is-paused' in rev_css
    assert b'scrollToPlayhead' in rev_js
    assert b'toggleAutoFollow' in rev_js
    assert b'verticalScrollContext' in rev_js
    status_r1, rev1 = call(port, 'GET', f"/api/revise/{j1['id']}")
    status_r2, rev2 = call(port, 'GET', f"/api/revise/{j2['id']}")
    assert status_r1 == 200 and status_r2 == 200
    assert len(rev1['bars']) == 3 and rev1['audio'] == {'mix': True, 'drums': True}
    assert rev1['purposes'] == ['edit', 'daw'] and rev1['out_dir'] == str(out.resolve())
    assert rev1['render']['layout']['pages'][0]['page'] == 1
    assert len(rev1['render']['layout']['measures']) == 3

    conn_svg = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_svg.request(
        'GET', f"/api/revise/{j1['id']}/page/1.svg?v={rev1['render']['version']}"
    )
    svg_resp = conn_svg.getresponse()
    svg_body = svg_resp.read()
    conn_svg.close()
    assert svg_resp.status == 200
    assert 'image/svg+xml' in svg_resp.getheader('Content-Type', '')
    assert b'<svg' in svg_body

    # Range audio streaming (206 Partial Content + 416 Out of Range)
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn.request('GET', f"/api/revise/{j1['id']}/audio/drums", headers={'Range': 'bytes=0-127'})
    r_part = conn.getresponse()
    body_part = r_part.read()
    conn.close()
    assert r_part.status == 206 and len(body_part) == 128
    assert r_part.getheader('Accept-Ranges') == 'bytes'
    assert r_part.getheader('Content-Range', '').startswith('bytes 0-127/')

    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn.request('GET', f"/api/revise/{j1['id']}/audio/mix", headers={'Range': 'bytes=999999999-'})
    r_oob = conn.getresponse()
    r_oob.read()
    conn.close()
    assert r_oob.status == 416

    # Concurrent draft edits on both songs + split-tom drums + per-row breaks
    bars1 = rev1['bars']
    used1 = {e['bar_tick'] for e in bars1[0]['events']}
    free_tick1 = next(tk for tk in range(0, 1920, 120) if tk not in used1)
    bars1[0]['events'].append({
        'id': f'h-0-{free_tick1}',
        'bar_tick': free_tick1,
        'labels': ['kick', 'tom_high'],
        'flam': False,
        'velocity': 100,
    })

    def _bars_payload(bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                'bar_index': b['bar_index'],
                'subdivision': b['subdivision'],
                'events': b['events'],
            }
            for b in bars
        ]

    custom_breaks = [1] if rev1['auto_system_breaks'] == [1, 2] else [1, 2]
    d1_status, d1 = post_json(
        port,
        app.token,
        f"/api/revise/{j1['id']}/draft",
        {
            'title': 'Alpha Edited',
            'byline': 'Edited Artist',
            'system_breaks': custom_breaks,
            'bars': _bars_payload(bars1),
        },
    )
    assert (
        d1_status == 200
        and d1['diff']['added'] == 1
        and d1['diff']['layout_changed'] is True
        and d1['diff']['meta_changed'] is True
    )
    assert d1['title'] == 'Alpha Edited' and d1['byline'] == 'Edited Artist'
    assert d1['render']['version'] != rev1['render']['version']
    assert d1['render']['layout']['pages'][0]['page'] == 1

    bars2 = rev2['bars']
    used2 = {e['bar_tick'] for e in bars2[1]['events']}
    free_tick2 = next(tk for tk in range(0, 1920, 120) if tk not in used2)
    bars2[1]['events'].append({
        'id': f'h-1-{free_tick2}',
        'bar_tick': free_tick2,
        'labels': ['tom_mid'],
        'flam': True,
        'velocity': 100,
    })
    d2_status, d2 = post_json(
        port,
        app.token,
        f"/api/revise/{j2['id']}/draft",
        {'system_breaks': None, 'bars': _bars_payload(bars2)},
    )
    assert d2_status == 200 and d2['diff']['added'] == 1 and d2['diff']['layout_changed'] is False

    # Re-engrave song 1 with custom purposes and verify outputs + error on invalid purpose
    bad_p_status, _bad_p = post_json(
        port, app.token, f"/api/revise/{j1['id']}/engrave", {'purposes': ['unknown']}
    )
    assert bad_p_status == 400
    eng_status, eng = post_json(
        port, app.token, f"/api/revise/{j1['id']}/engrave", {'purposes': ['edit', 'daw']}
    )
    assert eng_status == 200 and eng['revision']['exported_score'] is True
    assert eng['purposes'] == ['edit', 'daw']
    assert (out / 'alpha.mid').is_file()
    xml_text = (out / 'alpha.musicxml').read_text(encoding='utf-8')
    assert (
        'Cowbell' in xml_text
        and '<print new-system="yes"/>' in xml_text
        and 'Alpha Edited' in xml_text
        and 'Edited Artist' in xml_text
    )

    # Stream contribution ZIP to mocked Cloudflare endpoint (no local ZIP fallback)
    received: list[tuple[dict[str, str], bytes]] = []
    fail_status: list[int | None] = [None]

    class _ContribHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            length = int(self.headers.get('Content-Length') or '0')
            body = self.rfile.read(length)
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            if fail_status[0] is not None:
                code = fail_status[0]
                msg = json.dumps({'error': 'Too many uploads; please try again shortly.'}).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            assert self.path == '/v1/contrib'
            assert hdrs.get('content-type') == 'application/zip'
            assert length == len(body) and body[:4] == b'PK\x03\x04'
            assert hdrs.get('x-content-sha256') == hashlib.sha256(body).hexdigest()
            received.append((hdrs, body))
            ok_body = json.dumps({
                'ok': True,
                'id': '11111111-2222-3333-4444-555555555555',
                'received_at': '2026-12-03T06:00:00Z',
                'bytes': len(body),
            }).encode()
            self.send_response(201)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(ok_body)))
            self.end_headers()
            self.wfile.write(ok_body)

    contrib_httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _ContribHandler)
    threading.Thread(target=contrib_httpd.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv('NO_PROXY', '127.0.0.1,localhost')
        monkeypatch.setenv('no_proxy', '127.0.0.1,localhost')
        monkeypatch.setenv(
            'AUTODRUM_CONTRIB_ENDPOINT',
            f'http://127.0.0.1:{contrib_httpd.server_port}/v1/contrib',
        )

        zip_status, zres = post_json(
            port,
            app.token,
            f"/api/revise/{j1['id']}/contrib",
            {'contributor': 'yusiwei77-star'},
        )
        assert (
            zip_status == 200
            and zres['id'] == '11111111-2222-3333-4444-555555555555'
            and zres['received_at'] == '2026-12-03T06:00:00Z'
            and zres['all_bars_verified'] is False
            and 'email' not in zres
            and 'path' not in zres
            and len(received) == 1
        )
        uploaded_headers, uploaded_bytes = received[0]
        assert zres['size_bytes'] == len(uploaded_bytes)
        assert not list(out.glob('*contrib*.zip'))
        assert unquote(uploaded_headers.get('x-autodrum-title', '')) == 'Alpha Edited'
        assert unquote(uploaded_headers.get('x-autodrum-contributor', '')) == 'yusiwei77-star'
        assert uploaded_headers.get('x-autodrum-all-bars-verified') == 'false'

        with zipfile.ZipFile(io.BytesIO(uploaded_bytes), 'r') as zf:
            names = set(zf.namelist())
            assert names == {
                'meta.json',
                'revised_labels.json',
                'model_prediction.json',
                'beat_evidence.npz',
                'drums.flac',
            }
            assert 'drum_logmel.npz' not in names
            assert 'drums.mp3' not in names
            assert 'raw_prediction.json' not in names
            assert 'revised_score.musicxml' not in names
            meta = json.loads(zf.read('meta.json'))
            assert (
                meta['schema_version'] == 1
                and meta['contributor'] == 'yusiwei77-star'
                and meta['all_bars_verified'] is False
                and meta['drums_audio'] == 'drums.flac'
                and meta['has_beat_evidence'] is True
                and meta['swing']['mode'] in ('NONE', 'SW8', 'SW16')
                and 'onset_timing_summary' not in meta
                and meta['system_breaks'] == custom_breaks
                and meta['title'] == 'Alpha Edited'
                and meta['byline'] == 'Edited Artist'
                and meta['diff']['meta_changed'] is True
                and meta['privacy_notice'] == 'Only for improving AutoDrum; never redistributed.'
            )
            labels_doc = json.loads(zf.read('revised_labels.json'))
            assert labels_doc['schema_version'] == 1
            assert 'canonical_vocabulary' not in labels_doc
            assert all('events' not in bar for bar in labels_doc['bars'])
            human_evs = [e for e in labels_doc['events'] if e['origin'] == 'human']
            assert len(human_evs) == 1
            assert human_evs[0]['labels'] == ['tom_high', 'kick']
            assert 'canonical_labels' not in human_evs[0]
            assert 'onset_time_seconds' not in human_evs[0]
            assert 'onset_source' not in human_evs[0]
            assert human_evs[0]['source_time_seconds'] is None
            assert human_evs[0]['grid_time_seconds'] is not None
            pred_doc = json.loads(zf.read('model_prediction.json'))
            assert 'events' in pred_doc
            assert 'quantized' not in pred_doc and 'score' not in pred_doc

        # Clearing byline alone preserves title/bars draft overrides
        clr_status, clr = post_json(
            port, app.token, f"/api/revise/{j1['id']}/draft", {'byline': ''}
        )
        assert clr_status == 200 and clr['title'] == 'Alpha Edited' and clr['byline'] == ''
        assert clr['diff']['meta_changed'] is True and clr['diff']['added'] == 1

        # Main state reflects full history without cross-song contamination
        _s, final_state = call(port, 'GET', '/api/state')
        final_j1 = next(j for j in final_state['jobs'] if j['id'] == j1['id'])
        final_j2 = next(j for j in final_state['jobs'] if j['id'] == j2['id'])
        assert [h['action'] for h in final_j1['revision']['history']] == ['engrave', 'contrib']
        assert final_j1['revision']['history'][1]['all_bars_verified'] is False
        assert final_j1['revision']['exported_contrib'] is True
        assert (
            final_j1['revision']['latest_contrib_id'] == '11111111-2222-3333-4444-555555555555'
        )
        assert final_j1['revision']['meta_changed'] is True
        assert final_j2['revision']['history'] == [] and final_j2['revision']['added'] == 1

        # Explicit all_bars_verified=True propagates to ZIP meta, upload header, and history
        v_status, vres = post_json(
            port,
            app.token,
            f"/api/revise/{j1['id']}/contrib",
            {'contributor': 'yusiwei77-star', 'all_bars_verified': True},
        )
        assert v_status == 200 and vres['all_bars_verified'] is True and len(received) == 2
        v_headers, v_bytes = received[1]
        assert v_headers.get('x-autodrum-all-bars-verified') == 'true'
        with zipfile.ZipFile(io.BytesIO(v_bytes), 'r') as zf:
            assert json.loads(zf.read('meta.json'))['all_bars_verified'] is True
        assert vres['revision']['history'][-1]['all_bars_verified'] is True

        # Remote error surfaces HTTP status cleanly without local fallback zip
        fail_status[0] = 429
        err_status, err_res = post_json(
            port,
            app.token,
            f"/api/revise/{j1['id']}/contrib",
            {'contributor': 'yusiwei77-star'},
        )
        assert err_status == 429 and 'Too many uploads' in err_res['error']
        assert not list(out.glob('*contrib*.zip'))

        # Streaming SSE mode (Accept: text/event-stream) emits packing, uploading, finalizing, done
        import urllib.request

        def _post_contrib_sse(payload_obj: dict[str, Any]) -> tuple[int, str, list[dict[str, Any]]]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/revise/{j1['id']}/contrib",
                data=json.dumps(payload_obj).encode('utf-8'),
                method='POST',
                headers={
                    'X-Token': app.token,
                    'Content-Type': 'application/json',
                    'Accept': 'text/event-stream',
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_sse = resp.read().decode('utf-8')
                ctype = str(resp.headers.get('Content-Type') or '')
                st_code = int(resp.status)
            evs: list[dict[str, Any]] = []
            for block in raw_sse.strip().split('\n\n'):
                for line in block.splitlines():
                    if line.startswith('data:'):
                        evs.append(json.loads(line[5:].strip()))
            return st_code, ctype, evs

        fail_status[0] = None
        sse_code, sse_ctype, sse_evs = _post_contrib_sse({'contributor': 'yusiwei77-star'})
        assert sse_code == 200 and 'text/event-stream' in sse_ctype.lower()
        sse_phases = [e.get('phase') for e in sse_evs if e.get('type') == 'progress']
        assert sse_phases[0] == 'packing'
        assert 'uploading' in sse_phases and sse_phases[-1] == 'finalizing'
        assert sse_evs[-1]['type'] == 'done'
        assert sse_evs[-1]['result']['id'] == '11111111-2222-3333-4444-555555555555'
        fin_ev = next(
            e
            for e in reversed(sse_evs)
            if e.get('type') == 'progress' and e.get('phase') == 'finalizing'
        )
        assert fin_ev['total_bytes'] > 0 and fin_ev['sent_bytes'] == fin_ev['total_bytes']

        fail_status[0] = 429
        err_sse_code, _err_ctype, err_sse_evs = _post_contrib_sse({'contributor': 'yusiwei77-star'})
        assert err_sse_code == 200
        assert err_sse_evs[-1]['type'] == 'error'
        assert err_sse_evs[-1]['status'] == 429
        assert 'Too many uploads' in err_sse_evs[-1]['error']
        fail_status[0] = None

        # Offline mode rejects contribution uploads with HTTP 400
        app.offline = True
        try:
            off_status, off_res = post_json(
                port,
                app.token,
                f"/api/revise/{j1['id']}/contrib",
                {'contributor': 'yusiwei77-star'},
            )
            assert off_status == 400 and 'offline' in off_res['error'].lower()
        finally:
            app.offline = False
    finally:
        contrib_httpd.shutdown()
        contrib_httpd.server_close()


def test_revise_renders_real_musescore_svg_and_fails_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.render as render_mod
    from scorecraft.render import find_musescore
    from scorecraft.types import RenderReport

    if find_musescore() is None:
        pytest.skip('MuseScore 4 executable not installed')

    from autodrum.web.revise import (
        initial_bars_from_prediction,
        load_revision_state,
        save_revision_draft,
    )

    cache_dir = tmp_path / 'real_cache'
    cache_dir.mkdir()
    raw_doc = {
        'title': 'Multirest Real',
        'byline': 'Test',
        'bpm': 120.0,
        'numerator': 4,
        'denominator': 4,
        'quantized': {
            'score_bars': [
                {
                    'bar_index': 0,
                    'start_tick': 0,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 0.0,
                    'end_seconds': 2.0,
                    'events': [],
                },
                {
                    'bar_index': 1,
                    'start_tick': 1920,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 2.0,
                    'end_seconds': 4.0,
                    'events': [],
                },
                {
                    'bar_index': 2,
                    'start_tick': 3840,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 4.0,
                    'end_seconds': 6.0,
                    'events': [
                        {'bar_tick': 0, 'label': 'kick', 'velocity': 100},
                        {'bar_tick': 480, 'label': 'tom_high', 'velocity': 100},
                    ],
                },
                {
                    'bar_index': 3,
                    'start_tick': 5760,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 6.0,
                    'end_seconds': 8.0,
                    'events': [{'bar_tick': 0, 'label': 'snare', 'velocity': 100}],
                },
            ]
        },
        'revision_meta': {
            'title': 'Multirest Real',
            'byline': 'Test',
            'bpm': 120.0,
            'numerator': 4,
            'denominator': 4,
            'duration_seconds': 8.0,
            'auto_system_breaks': [],
        },
    }
    (cache_dir / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')
    state = load_revision_state(cache_dir, {'id': 'r1', 'name': 'real', 'title': 'Multirest Real'})
    layout = state['render']['layout']
    assert len(layout['pages']) >= 1
    svg_file = cache_dir / 'preview' / state['render']['version'] / layout['pages'][0]['file']
    assert svg_file.is_file() and '<svg' in svg_file.read_text(encoding='utf-8', errors='replace')
    assert len(layout['measures']) == 3
    assert layout['measures'][0]['is_multirest'] is True
    assert layout['measures'][0]['bar_start'] == 0 and layout['measures'][0]['bar_end'] == 2
    bar3_segs = layout['measures'][1]['segments']
    assert any(seg['bar_tick'] == 480 for seg in bar3_segs)
    assert all('w' in seg and seg['w'] >= 0 for seg in bar3_segs)
    assert any(seg['w'] > 0 for seg in bar3_segs)

    # Custom system_breaks must keep empty runs folded in MuseScore SVG & row cell counts
    save_revision_draft(cache_dir, {'system_breaks': [3], 'bars': state['bars']})
    broken_state = load_revision_state(
        cache_dir, {'id': 'r1', 'name': 'real', 'title': 'Multirest Real'}
    )
    b_layout = broken_state['render']['layout']
    assert b_layout['measures'][0]['is_multirest'] is True
    assert b_layout['measures'][0]['bar_start'] == 0 and b_layout['measures'][0]['bar_end'] == 2
    assert len(b_layout['rows']) == 2
    assert b_layout['rows'][0]['count'] == 2
    assert b_layout['rows'][1]['bar_start'] == 3 and b_layout['rows'][1]['count'] == 1

    hdr = b_layout['header']
    assert hdr and hdr['page'] == 1
    assert hdr['title']['w'] > 0 and hdr['byline']['w'] > 0
    assert hdr['title']['y'] < hdr['byline']['y'] < b_layout['rows'][0]['y']

    save_revision_draft(cache_dir, {'title': 'Renamed Score', 'byline': ''})
    renamed = load_revision_state(
        cache_dir, {'id': 'r1', 'name': 'real', 'title': 'Multirest Real', 'byline': 'Test'}
    )
    assert renamed['title'] == 'Renamed Score' and renamed['byline'] == ''
    assert renamed['diff']['meta_changed'] is True
    assert renamed['render']['version'] != broken_state['render']['version']

    # Dense 10-bar draft with custom 5-bar first row keeps [5, 5] via MuseScore SystemLocks
    dense_events: list[dict[str, Any]] = []
    for step in range(16):
        tk = step * 120
        dense_events.append({'bar_tick': tk, 'label': 'hihat_closed', 'velocity': 90})
        if step % 4 == 0:
            dense_events.append({'bar_tick': tk, 'label': 'kick', 'velocity': 100})
        if step in (4, 12):
            dense_events.append({'bar_tick': tk, 'label': 'snare', 'velocity': 100})
    dense_cache = tmp_path / 'revise-dense'
    dense_cache.mkdir()
    dense_raw = {
        'title': 'Dense Five',
        'byline': '',
        'bpm': 106.0,
        'numerator': 4,
        'denominator': 4,
        'quantized': {
            'score_bars': [
                {
                    'bar_index': i,
                    'start_tick': i * 1920,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': i * 2.0,
                    'end_seconds': (i + 1) * 2.0,
                    'events': dense_events,
                }
                for i in range(10)
            ]
        },
        'revision_meta': {
            'title': 'Dense Five',
            'byline': '',
            'bpm': 106.0,
            'numerator': 4,
            'denominator': 4,
            'duration_seconds': 20.0,
            'auto_system_breaks': [4, 8],
        },
    }
    (dense_cache / 'raw_prediction.json').write_text(json.dumps(dense_raw), encoding='utf-8')
    save_revision_draft(
        dense_cache,
        {'system_breaks': [5], 'bars': initial_bars_from_prediction(dense_raw)},
    )
    dense_state = load_revision_state(
        dense_cache, {'id': 'r2', 'name': 'dense', 'title': 'Dense Five'}
    )
    assert [r['count'] for r in dense_state['render']['layout']['rows']] == [5, 5]

    # Strict 503 with zero fallback when MuseScore fails
    def fail_render(*_args: Any, **_kwargs: Any) -> RenderReport:
        return RenderReport(available=False, error='forced test failure')

    monkeypatch.setattr(render_mod, 'render_with_musescore', fail_render)
    save_revision_draft(cache_dir, {'title': 'Trigger Cache Miss'})
    with pytest.raises(RuntimeError, match='forced test failure'):
        load_revision_state(
            cache_dir, {'id': 'r1', 'name': 'real', 'title': 'Multirest Real', 'byline': 'Test'}
        )


def test_fetch_honors_ssl_cert_file_for_ytdlp_and_reports_cert_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import autodrum.web.fetch as fetch

    seen_opts: list[dict[str, Any]] = []
    dest_dir = tmp_path / 'dl'
    dest_dir.mkdir()

    class FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            seen_opts.append(dict(opts))

        def __enter__(self) -> FakeYDL:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def extract_info(self, _url: str, *, download: bool = False) -> dict[str, Any]:
            if download:
                out_file = dest_dir / 'track.m4a'
                out_file.write_bytes(b'audio')
                return {
                    'title': 'Demo',
                    'duration': 12.0,
                    'extractor_key': 'BiliBili',
                    'requested_downloads': [{'filepath': str(out_file)}],
                }
            return {'title': 'Demo', 'duration': 12.0, 'extractor_key': 'BiliBili', 'ext': 'm4a'}

    monkeypatch.setattr(fetch, '_import_ytdlp', lambda: SimpleNamespace(YoutubeDL=FakeYDL))

    monkeypatch.delenv('SSL_CERT_FILE', raising=False)
    monkeypatch.delenv('SSL_CERT_DIR', raising=False)
    assert fetch._use_system_ssl_certs() is False
    fetch._ytdlp_resolve('https://www.bilibili.com/video/BV1test')
    assert 'no-certifi' not in seen_opts[-1].get('compat_opts', ())

    pem = tmp_path / 'corp-ca.pem'
    pem.write_text('dummy', encoding='utf-8')
    monkeypatch.setenv('SSL_CERT_FILE', str(pem))
    assert fetch._use_system_ssl_certs() is True
    fetch._ytdlp_resolve('https://www.bilibili.com/video/BV1test')
    assert 'no-certifi' in seen_opts[-1].get('compat_opts', ())
    fetch._ytdlp_download('https://www.bilibili.com/video/BV1test', dest_dir, 'track')
    assert 'no-certifi' in seen_opts[-1].get('compat_opts', ())

    err_msg = fetch._friendly_ytdlp_error(
        'ERROR: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed',
        'https://www.bilibili.com/video/BV1test',
    )
    assert 'TLS certificate verification failed' in err_msg and 'SSL_CERT_FILE' in err_msg


def test_render_revision_preview_uses_on_demand_locking_and_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.render as render_mod
    from autodrum.web.revise import load_revision_state, save_revision_draft
    from scorecraft.types import RenderReport

    cache_dir = tmp_path / 'hint_cache'
    cache_dir.mkdir()
    bars_raw = [
        {
            'bar_index': i,
            'start_tick': i * 1920,
            'duration_ticks': 1920,
            'numerator': 4,
            'denominator': 4,
            'start_seconds': i * 2.0,
            'end_seconds': (i + 1) * 2.0,
            'events': [{'bar_tick': 0, 'label': 'kick', 'velocity': 100}],
        }
        for i in range(8)
    ]
    raw_doc = {
        'title': 'On Demand',
        'byline': '',
        'bpm': 120.0,
        'numerator': 4,
        'denominator': 4,
        'quantized': {'score_bars': bars_raw},
        'revision_meta': {
            'title': 'On Demand',
            'byline': '',
            'bpm': 120.0,
            'numerator': 4,
            'denominator': 4,
            'duration_seconds': 16.0,
            'auto_system_breaks': [4],
        },
    }
    (cache_dir / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')

    lock_calls: list[bool] = []
    overflow_unlocked = {'enabled': False}

    def fake_render(musicxml: Path, output_dir: Path, **kwargs: Any) -> RenderReport:
        locked = bool(kwargs.get('lock_system_breaks', False))
        lock_calls.append(locked)
        out_dir = Path(output_dir)
        stem = Path(musicxml).stem
        svg1 = out_dir / f'{stem}-1.svg'
        svg1.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" '
            'viewBox="0 0 9921.26 14031.5"><g id="score"/></svg>',
            encoding='utf-8',
        )
        mpos = out_dir / f'{stem}.mpos'
        xml_text = Path(musicxml).read_text(encoding='utf-8')
        break_at_3 = 'number="4">\n      <print new-system="yes"/>' in xml_text
        if overflow_unlocked['enabled'] and not locked:
            ys = [20000, 20000, 20000, 40000, 60000, 60000, 60000, 60000]
        elif break_at_3:
            ys = [20000, 20000, 20000, 40000, 40000, 40000, 40000, 40000]
        else:
            ys = [20000, 20000, 20000, 20000, 40000, 40000, 40000, 40000]
        els = ''.join(
            f'<element id="{i}" x="{10000 + sum(1 for y0 in ys[:i] if y0 == ys[i]) * 15000}" '
            f'y="{ys[i]}" sx="14000" sy="3600" page="0"/>'
            for i in range(8)
        )
        evs = ''.join(f'<event elid="{i}" position="{i * 2000}"/>' for i in range(8))
        mpos.write_text(f'<score><elements>{els}</elements><events>{evs}</events></score>')
        spos = out_dir / f'{stem}.spos'
        spos.write_text(
            '<score><elements>'
            '<element id="0" x="12000" y="20000" sx="300" sy="3600" page="0"/>'
            '</elements><events><event elid="0" position="0"/></events></score>'
        )
        return RenderReport(
            available=True,
            outputs={'svg': str(svg1), 'mpos': str(mpos), 'spos': str(spos)},
            pages={'svg': (str(svg1),)},
        )

    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_render)

    # 1. Matching pass 1 layout stays single-pass unlocked and writes no lock hint
    state = load_revision_state(cache_dir, {'id': 'h1', 'name': 'hint'})
    save_revision_draft(cache_dir, {'system_breaks': [3], 'bars': state['bars']})
    st1 = load_revision_state(cache_dir, {'id': 'h1', 'name': 'hint'})
    assert lock_calls == [False, False]
    assert [r['count'] for r in st1['render']['layout']['rows']] == [3, 5]
    assert not (cache_dir / 'preview' / 'lock_hint.txt').exists()

    # 2. Overflow on pass 1 retries with locking and writes lock_hint.txt
    lock_calls.clear()
    overflow_unlocked['enabled'] = True
    edited_bars = json.loads(json.dumps(st1['bars']))
    edited_bars[0]['events'].append({'bar_tick': 480, 'labels': ['snare'], 'flam': False})
    save_revision_draft(cache_dir, {'system_breaks': [4], 'bars': edited_bars})
    st2 = load_revision_state(cache_dir, {'id': 'h1', 'name': 'hint'})
    assert lock_calls == [False, True]
    assert [r['count'] for r in st2['render']['layout']['rows']] == [4, 4]
    assert (cache_dir / 'preview' / 'lock_hint.txt').read_text(encoding='utf-8').strip() == '4'

    # 3. Subsequent note edit with same breaks hits lock_hint.txt and runs ONCE directly locked
    lock_calls.clear()
    edited_bars[1]['events'].append({'bar_tick': 960, 'labels': ['snare'], 'flam': False})
    save_revision_draft(cache_dir, {'system_breaks': [4], 'bars': edited_bars})
    st3 = load_revision_state(cache_dir, {'id': 'h1', 'name': 'hint'})
    assert lock_calls == [True]
    assert [r['count'] for r in st3['render']['layout']['rows']] == [4, 4]


def test_revise_kit_splits_toms_into_10_core_and_aliases_legacy_tom() -> None:
    from autodrum.web.revise import (
        KIT_META,
        MUTEX_GROUPS,
        compute_revision_diff,
        initial_bars_from_prediction,
        project_canonical_9,
        validate_and_normalize_bars,
    )

    expected_core_order = [
        'crash',
        'hihat_open',
        'hihat_closed',
        'ride_or_bell',
        'snare',
        'side_stick',
        'tom_high',
        'tom_mid',
        'tom_floor',
        'kick',
    ]
    expected_ext_order = [
        'splash',
        'china',
        'ride',
        'ride_bell',
        'rimshot',
        'cowbell',
        'tambourine',
        'shaker',
        'hihat_pedal',
    ]
    assert [item['id'] for item in KIT_META] == [*expected_core_order, *expected_ext_order]
    assert [item['group'] for item in KIT_META] == ['core'] * 10 + ['extended'] * 9
    assert MUTEX_GROUPS == (
        ('hihat_closed', 'hihat_open'),
        ('snare', 'side_stick', 'rimshot'),
        ('ride_or_bell', 'ride', 'ride_bell'),
    )

    raw_doc = {
        'quantized': {
            'score_bars': [
                {
                    'bar_index': 0,
                    'start_tick': 0,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 0.0,
                    'end_seconds': 2.0,
                    'events': [{'bar_tick': 480, 'label': 'tom_high_or_mid'}],
                }
            ]
        }
    }
    orig_bars = initial_bars_from_prediction(raw_doc)
    assert orig_bars[0]['events'][0]['labels'] == ['tom_mid']

    legacy_draft = json.loads(json.dumps(orig_bars))
    legacy_draft[0]['events'][0]['labels'] = ['tom_high_or_mid']
    normalized = validate_and_normalize_bars(legacy_draft, orig_bars)
    assert normalized[0]['events'][0]['labels'] == ['tom_mid']

    diff = compute_revision_diff(orig_bars, normalized, [], None)
    assert diff['modified'] == 0 and diff['added'] == 0 and diff['deleted'] == 0

    mixed_draft = json.loads(json.dumps(orig_bars))
    mixed_draft[0]['events'] = [
        {'bar_tick': 480, 'labels': ['kick', 'cowbell', 'rimshot', 'banana_drum']},
        {'bar_tick': 960, 'labels': ['cowbell']},
    ]
    cleaned = validate_and_normalize_bars(mixed_draft, orig_bars)
    assert [ev['labels'] for ev in cleaned[0]['events']] == [
        ['kick', 'rimshot', 'cowbell'],
        ['cowbell'],
    ]

    assert project_canonical_9(['tom_mid']) == ['tom_high_or_mid']
    assert project_canonical_9(['tom_high']) == ['tom_high_or_mid']
    assert project_canonical_9(['rimshot']) == ['snare']
    assert project_canonical_9(['cowbell']) == []


def _open_hosted_session(
    port: int, *, host: str | None = None
) -> tuple[str, str, bytes, str]:
    headers = {'Host': host} if host else {}
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn.request('GET', '/', headers=headers)
    resp = conn.getresponse()
    body = resp.read()
    set_cookie = resp.getheader('Set-Cookie', '')
    conn.close()
    assert resp.status == 200
    tok = re.search(r'<meta name="token" content="([^"]+)"', body.decode('utf-8'))
    sid = re.search(r'<meta name="session" content="([^"]+)"', body.decode('utf-8'))
    assert tok is not None and sid is not None
    assert b'{{TOKEN}}' not in body and b'{{SESSION}}' not in body
    return sid.group(1), tok.group(1), body, set_cookie


def _hosted_upload(
    port: int,
    sid: str,
    token: str,
    filename: str,
    data: bytes = b'audio',
    *,
    purposes: str = 'edit',
    forwarded_for: str | None = None,
    cf_ip: str | None = None,
) -> tuple[int, Any]:
    headers = {
        'X-Session': sid,
        'X-Token': token,
        'X-File-Name': quote(filename),
        'X-Kind': 'song',
        'X-Purposes': purposes,
        'Content-Type': 'application/octet-stream',
    }
    if forwarded_for:
        headers['X-Forwarded-For'] = forwarded_for
    if cf_ip:
        headers['CF-Connecting-IP'] = cf_ip
    return call(port, 'POST', '/api/jobs', data, headers)


def test_hosted_health_hosts_blocked_local_and_limits(
    serve, tmp_path: Path
) -> None:
    import io
    import wave

    app, port = serve(
        FakePipeline,
        hosted=True,
        max_upload_bytes=1024,
        max_duration_seconds=0.5,
        allowed_hosts=['custom.example.com'],
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    # /health succeeds even with a pod/load-balancer Host header
    st_h, health = call(port, 'GET', '/health', headers={'Host': '10.0.0.9:7860'})
    assert st_h == 200 and health['ok'] is True and health['hosted'] is True
    assert health['ready'] is True

    # Host allowlist permits HF Space, ModelScope Studio & configured hosts; rejects foreign hosts
    assert call(port, 'GET', '/', headers={'Host': 'user-autodrum.hf.space'})[0] == 200
    assert call(port, 'GET', '/', headers={'Host': 'user-autodrum.ms.show'})[0] == 200
    assert call(port, 'GET', '/', headers={'Host': 'www.modelscope.cn'})[0] == 200
    assert call(port, 'GET', '/', headers={'Host': 'custom.example.com:8443'})[0] == 200
    assert call(port, 'GET', '/', headers={'Host': 'evil.example:80'})[0] == 403

    sid, token, _body, cookie = _open_hosted_session(port)
    assert f'{server_mod.SESSION_COOKIE}={sid}' in cookie
    auth = {'X-Session': sid, 'X-Token': token, 'Content-Type': 'application/json'}

    # Local-machine routes and URL downloads (off by default) are blocked
    assert call(port, 'POST', '/api/pick-folder', b'{}', auth)[0] == 403
    reveal_payload = json.dumps({'path': '/etc/passwd'}).encode()
    assert call(port, 'POST', '/api/reveal', reveal_payload, auth)[0] == 403
    resolve_payload = json.dumps({'url': 'https://example.com/a.mp3'}).encode()
    st_res, res_err = call(port, 'POST', '/api/resolve', resolve_payload, auth)
    assert st_res == 400 and 'hosted' in res_err['error']

    # Upload byte limit -> 413
    st_big, big_err = _hosted_upload(port, sid, token, 'big.mp3', data=b'x' * 1200)
    assert st_big == 413 and 'too large' in big_err['error']

    # Real WAV duration > 0.5s limit -> 400 and cleans upload
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b'\x00\x00' * 8000)
    wav_bytes = wav_buf.getvalue()
    assert len(wav_bytes) > 1024  # verify bump not needed unless under byte limit:
    # Rebuild under 1024 bytes using 800 Hz? Wait: set max_upload_bytes via property for wav check.
    app.max_upload_bytes = 64 * 1024
    st_long, long_err = _hosted_upload(port, sid, token, 'long.wav', data=wav_bytes)
    assert st_long == 400 and 'too long' in long_err['error']
    assert list(app.upload_dir.iterdir()) == []


def test_hosted_session_isolation_downloads_and_ttl(serve) -> None:
    import io
    import zipfile

    gate = threading.Event()
    app, port = serve(
        lambda: FakePipeline(gate),
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    sid_a, tok_a, _, _ = _open_hosted_session(port)
    sid_b, tok_b, _, _ = _open_hosted_session(port)

    # Connect SSE stream for session B before uploading so we test scoped live events
    sse_conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    sse_conn.request('GET', f'/api/events?sid={quote(sid_b)}')
    sse_resp = sse_conn.getresponse()
    assert sse_resp.status == 200

    st_a, job_a = _hosted_upload(port, sid_a, tok_a, 'alice.mp3', forwarded_for='198.51.100.1')
    st_b, job_b = _hosted_upload(port, sid_b, tok_b, 'bob.mp3', forwarded_for='198.51.100.2')
    assert st_a == 201 and st_b == 201
    assert len(job_a['id']) >= 20  # 144-bit token_urlsafe(18)

    # Session state isolation
    _, state_anon = call(port, 'GET', '/api/state')
    _, state_unknown = call(port, 'GET', '/api/state?sid=unknown-sid')
    _, state_a = call(port, 'GET', '/api/state', headers={'X-Session': sid_a})
    _, state_b = call(port, 'GET', '/api/state', headers={'X-Session': sid_b})
    assert state_anon['jobs'] == [] and state_anon['session_ok'] is False
    assert state_unknown['jobs'] == [] and state_unknown['session_ok'] is False
    assert state_a['session_ok'] is True
    assert [j['id'] for j in state_a['jobs']] == [job_a['id']]
    assert [j['id'] for j in state_b['jobs']] == [job_b['id']]

    # Session B cannot cancel Session A's queued job
    st_del, _ = call(
        port,
        'DELETE',
        f"/api/jobs/{quote(job_a['id'])}",
        headers={'X-Session': sid_b, 'X-Token': tok_b},
    )
    assert st_del in (403, 409)

    # Session B active job limit caps at HOSTED_MAX_ACTIVE_JOBS (3) while gate holds queue
    assert _hosted_upload(port, sid_b, tok_b, 'b2.mp3', forwarded_for='198.51.100.2')[0] == 201
    assert _hosted_upload(port, sid_b, tok_b, 'b3.mp3', forwarded_for='198.51.100.2')[0] == 201
    st_cap, cap_err = _hosted_upload(port, sid_b, tok_b, 'b4.mp3', forwarded_for='198.51.100.2')
    assert st_cap == 429 and 'too many active jobs' in cap_err['error']
    assert cap_err['code'] == 'session_active_limit' and cap_err['retry_after'] >= 1

    # Release worker and wait for Session A's job
    gate.set()
    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap_a = call(port, 'GET', '/api/state', headers={'X-Session': sid_a})
        if snap_a['jobs'] and snap_a['jobs'][0]['status'] == 'done':
            break
        time.sleep(0.05)
    else:
        raise AssertionError('hosted job did not finish')

    done_a = snap_a['jobs'][0]
    assert done_a['out_dir'] == ''
    assert done_a['files'] == ['alice.json', 'alice.musicxml']
    assert done_a['download_url'] == f"/api/jobs/{quote(job_a['id'])}/download"

    # Download requires owner session; anonymous or other sessions are rejected (403)
    assert call(port, 'GET', done_a['download_url'])[0] == 403
    assert (
        call(
            port,
            'GET',
            done_a['download_url'],
            headers={
                'Cookie': f'{server_mod.SESSION_COOKIE}={sid_b}',
                'X-Session': sid_b,
            },
        )[0]
        == 403
    )

    # ZIP download works for owner via Cookie; ?file= works via X-Session; traversal -> 404
    alice_cookie = {'Cookie': f'{server_mod.SESSION_COOKIE}={sid_a}'}
    st_zip, zip_bytes = call(port, 'GET', done_a['download_url'], headers=alice_cookie)
    assert st_zip == 200
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        assert sorted(zf.namelist()) == ['alice.json', 'alice.musicxml']
        assert zf.read('alice.musicxml') == b'placeholder'

    st_one, one_bytes = call(
        port,
        'GET',
        f"{done_a['download_url']}?file=alice.musicxml",
        headers={'X-Session': sid_a},
    )
    assert st_one == 200 and one_bytes == b'placeholder'
    assert (
        call(port, 'GET', f"{done_a['download_url']}?file=../secret", headers=alice_cookie)[0]
        == 404
    )

    # Drain initial SSE frames and ensure Alice's job never appeared on Bob's stream
    sse_lines = []
    for _ in range(8):
        line = sse_resp.fp.readline().decode('utf-8', errors='replace')
        if not line:
            break
        sse_lines.append(line)
        if job_b['id'] in line and '"done"' in line:
            break
    sse_conn.close()
    assert not any(job_a['id'] in ln for ln in sse_lines)

    # TTL expiration cleans job, files, and download endpoint
    with app._lock:
        app.jobs[job_a['id']].expires_at = time.time() - 1
    _, expired_state_a = call(port, 'GET', '/api/state', headers={'X-Session': sid_a})
    assert expired_state_a['jobs'] == []
    assert call(port, 'GET', done_a['download_url'], headers=alice_cookie)[0] == 404


def test_hosted_rate_limit_revise_and_cli_parser(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autodrum.web as web_mod
    import scorecraft.render as render_mod

    # CLI flag defaults and overrides
    parsed = web_mod.build_parser().parse_args(
        [
            '--hosted',
            '--max-upload-mb',
            '12.5',
            '--max-duration-seconds',
            '180',
            '--allowed-hosts',
            'a.example,b.example',
        ]
    )
    assert parsed.hosted is True
    assert parsed.max_upload_mb == 12.5
    assert parsed.max_duration_seconds == 180.0
    assert parsed.allowed_hosts == 'a.example,b.example'

    # Rate limit + hosted /revise path scrubbing + download_url
    def fake_render(xml_path: Path, out_dir: Path, **kw: Any):
        formats = kw.get('formats') or ()
        outputs: dict[str, str] = {}
        pages: dict[str, tuple[str, ...]] = {}
        stem = xml_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            if fmt not in ('svg', 'mpos', 'spos'):
                f = out_dir / f'{stem}.{fmt}'
                f.write_bytes(b'data')
                outputs[fmt] = str(f)
        if 'svg' in formats:
            svg1 = out_dir / f'{stem}-1.svg'
            svg1.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 1000"></svg>',
                encoding='utf-8',
            )
            mpos = out_dir / f'{stem}.mpos'
            spos = out_dir / f'{stem}.spos'
            mpos.write_text(
                '<score><elements>'
                '<element id="0" x="50" y="100" sx="100" sy="20" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/>'
                '</events></score>',
                encoding='utf-8',
            )
            spos.write_text(
                '<score><elements>'
                '<element id="0" x="60" y="100" sx="20" sy="20" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/>'
                '</events></score>',
                encoding='utf-8',
            )
            outputs['mpos'] = str(mpos)
            outputs['spos'] = str(spos)
            pages['svg'] = (str(svg1),)
        return render_mod.RenderReport(available=True, outputs=outputs, pages=pages)

    import scorecraft.engraver as engraver

    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_render)
    monkeypatch.setattr(engraver, 'render_with_musescore', fake_render)
    app, port = serve(
        FakePipeline,
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
        rate_max_uploads=2,
        rate_window_seconds=60.0,
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    sid, tok, _, _ = _open_hosted_session(port)
    assert _hosted_upload(port, sid, tok, '1.mp3', forwarded_for='203.0.113.10')[0] == 201
    assert _hosted_upload(port, sid, tok, '2.mp3', forwarded_for='203.0.113.10')[0] == 201
    st_rl, rl_err = _hosted_upload(port, sid, tok, '3.mp3', forwarded_for='203.0.113.10')
    assert st_rl == 429 and 'rate limit' in rl_err['error']
    st_cf, _ = _hosted_upload(
        port, sid, tok, 'spoof.mp3', forwarded_for='198.51.100.99', cf_ip='203.0.113.10'
    )
    assert st_cf == 429

    # Different client IP succeeds and honors max active jobs check when queued
    assert _hosted_upload(port, sid, tok, '4.mp3', forwarded_for='203.0.113.11')[0] == 201

    # Seed a minimal revision job to verify /revise/<id> injects SESSION and download_url
    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap = call(port, 'GET', '/api/state', headers={'X-Session': sid})
        if len(snap['jobs']) == 3 and all(j['status'] == 'done' for j in snap['jobs']):
            break
        time.sleep(0.05)
    job_id = snap['jobs'][0]['id']
    cache_dir = app.revise_dir / job_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_doc = {
        'title': 'Hosted Song',
        'bpm': 120.0,
        'meter': [4, 4],
        'revision_meta': {
            'title': 'Hosted Song',
            'byline': '',
            'kind': 'song',
            'bpm': 120.0,
            'numerator': 4,
            'denominator': 4,
            'duration_seconds': 2.0,
            'auto_system_breaks': [],
        },
        'quantized': {
            'score_bars': [
                {
                    'bar_index': 0,
                    'start_tick': 0,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 0.0,
                    'end_seconds': 2.0,
                    'events': [{'bar_tick': 0, 'label': 'kick'}],
                }
            ]
        },
    }
    (cache_dir / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')
    (cache_dir / 'mix.mp3').write_bytes(b'ID3')
    with app._lock:
        app.jobs[job_id].cache_dir = cache_dir
        app.jobs[job_id].revision['revisable'] = True

    sid_other, _tok_other, _, _ = _open_hosted_session(port)
    other_headers = {
        'Cookie': f'{server_mod.SESSION_COOKIE}={sid_other}',
        'X-Session': sid_other,
    }
    for caller_headers in ({}, other_headers):
        st_anon_rev, anon_body = call(
            port, 'GET', f'/revise/{quote(job_id)}', headers=caller_headers
        )
        assert st_anon_rev == 403
        assert sid.encode() not in anon_body and tok.encode() not in anon_body
        assert call(port, 'GET', f'/api/revise/{quote(job_id)}', headers=caller_headers)[0] == 403
        assert (
            call(
                port, 'GET', f'/api/revise/{quote(job_id)}/page/1.svg', headers=caller_headers
            )[0]
            == 403
        )
        assert (
            call(
                port, 'GET', f'/api/revise/{quote(job_id)}/audio/mix', headers=caller_headers
            )[0]
            == 403
        )
        conn_head = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn_head.request(
            'HEAD', f'/api/revise/{quote(job_id)}/audio/mix', headers=caller_headers
        )
        head_resp = conn_head.getresponse()
        head_resp.read()
        conn_head.close()
        assert head_resp.status == 403

    owner_cookie = {'Cookie': f'{server_mod.SESSION_COOKIE}={sid}'}
    st_rev, rev_page = call(port, 'GET', f'/revise/{quote(job_id)}', headers=owner_cookie)
    assert st_rev == 200
    assert f'<meta name="session" content="{sid}"'.encode() in rev_page
    assert f'<meta name="token" content="{tok}"'.encode() in rev_page

    st_rstate, rev_state = call(
        port, 'GET', f'/api/revise/{quote(job_id)}', headers={'X-Session': sid}
    )
    assert st_rstate == 200 and rev_state['hosted'] is True and rev_state['out_dir'] == ''

    st_eng, eng_res = call(
        port,
        'POST',
        f'/api/revise/{quote(job_id)}/engrave',
        json.dumps({'purposes': ['daw']}).encode(),
        headers={'X-Session': sid, 'X-Token': tok, 'Content-Type': 'application/json'},
    )
    assert st_eng == 200
    assert eng_res['download_url'] == f'/api/jobs/{quote(job_id)}/download'
    assert eng_res['download_files'] and all(
        '/' not in f['name'] and f['url'].startswith(f'/api/jobs/{quote(job_id)}/download?file=')
        for f in eng_res['download_files']
    )
    assert all('/' not in f and '\\' not in f for f in eng_res['files'])
    assert '/' not in (eng_res['path'] or '')
    _, state_after = call(port, 'GET', '/api/state', headers={'X-Session': sid})
    hist = next(j for j in state_after['jobs'] if j['id'] == job_id)['revision']['history']
    assert hist and 'path' not in hist[-1] and hist[-1]['download_url']


def test_reveal_handles_windows_shell_api_and_quoting_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spaced = tmp_path / '「电台司令」Reckoner - Radiohead.pdf'
    comma = tmp_path / 'a, b.pdf'
    spaced.write_bytes(b'pdf')
    comma.write_bytes(b'pdf')
    popen_calls: list[Any] = []
    startfile_calls: list[str] = []

    monkeypatch.setattr(server_mod.subprocess, 'Popen', lambda cmd, **_kw: popen_calls.append(cmd))
    monkeypatch.setattr(
        server_mod.os, 'startfile', lambda target: startfile_calls.append(target), raising=False
    )

    # 1. Windows Shell API success short-circuits without spawning explorer.exe
    monkeypatch.setattr(server_mod.sys, 'platform', 'win32')
    monkeypatch.setattr(server_mod, '_is_windows_interactive_desktop', lambda: True)
    monkeypatch.setattr(server_mod, '_reveal_windows', lambda _p: True)
    assert reveal(spaced) == 'ok'
    assert popen_calls == [] and startfile_calls == []

    # 2. Windows fallback with spaces quotes only the path (never `/select,`)
    monkeypatch.setattr(server_mod, '_reveal_windows', lambda _p: False)
    assert reveal(spaced) == 'ok'
    assert len(popen_calls) == 1
    assert isinstance(popen_calls[0], str)
    assert popen_calls[0] == f'explorer.exe /select,"{os.path.normpath(str(spaced))}"'

    # 3. Windows fallback with comma falls back to os.startfile on the parent directory
    popen_calls.clear()
    assert reveal(comma) == 'ok'
    assert popen_calls == []
    assert startfile_calls == [os.path.normpath(str(tmp_path))]

    # 4. _reveal_windows invokes Win32 Shell API properly and cleans up PIDL + COM
    monkeypatch.undo()
    events: list[tuple[str, Any]] = []
    next_pidl = {'val': 0x1234}

    def co_init(reserved: Any, flags: int) -> int:
        events.append(('CoInitializeEx', (reserved, flags)))
        return 0

    def co_uninit() -> None:
        events.append(('CoUninitialize', None))

    def il_create(path_str: str) -> int:
        events.append(('ILCreateFromPathW', path_str))
        return next_pidl['val']

    def sh_open(pidl: Any, cidl: int, apidl: Any, flags: int) -> int:
        events.append(('SHOpenFolderAndSelectItems', (pidl.value, cidl, apidl, flags)))
        return 0

    def il_free(pidl: Any) -> None:
        events.append(('ILFree', pidl.value))

    fake_windll = SimpleNamespace(
        ole32=SimpleNamespace(CoInitializeEx=co_init, CoUninitialize=co_uninit),
        shell32=SimpleNamespace(
            ILCreateFromPathW=il_create,
            SHOpenFolderAndSelectItems=sh_open,
            ILFree=il_free,
        ),
    )
    monkeypatch.setattr(server_mod.ctypes, 'windll', fake_windll, raising=False)
    assert server_mod._reveal_windows(spaced) is True
    assert events == [
        ('CoInitializeEx', (None, 2)),
        ('ILCreateFromPathW', os.path.normpath(str(spaced))),
        ('SHOpenFolderAndSelectItems', (0x1234, 0, None, 0)),
        ('ILFree', 0x1234),
        ('CoUninitialize', None),
    ]

    events.clear()
    next_pidl['val'] = 0
    assert server_mod._reveal_windows(spaced) is False
    assert events == [
        ('CoInitializeEx', (None, 2)),
        ('ILCreateFromPathW', os.path.normpath(str(spaced))),
        ('CoUninitialize', None),
    ]

    # 5. macOS reveals synchronously then activates Finder; Linux path remains unchanged
    run_calls: list[Any] = []
    monkeypatch.setattr(
        server_mod.subprocess,
        'run',
        lambda cmd, **_kw: run_calls.append(cmd) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(server_mod.subprocess, 'Popen', lambda cmd, **_kw: popen_calls.append(cmd))
    monkeypatch.setattr(server_mod.shutil, 'which', lambda name: f'/usr/bin/{name}')
    monkeypatch.setenv('DISPLAY', ':0')
    monkeypatch.setattr(server_mod, '_is_wsl', lambda: False)
    popen_calls.clear()
    monkeypatch.setattr(server_mod.sys, 'platform', 'darwin')
    assert reveal(spaced) == 'ok'
    assert run_calls == [['open', '-R', str(spaced)]]
    monkeypatch.setattr(server_mod.sys, 'platform', 'linux')
    assert reveal(spaced) == 'ok'
    assert run_calls == [['open', '-R', str(spaced)]]
    assert popen_calls == [['open', '-a', 'Finder'], ['xdg-open', str(tmp_path)]]

    # 6. Windows extended prefixes, COM errors, foreground grant, dir reveal & SystemRoot fallback
    monkeypatch.undo()
    assert server_mod._win_shell_path(r'\\?\E:\Music\song.pdf') == r'E:\Music\song.pdf'
    assert server_mod._win_shell_path(r'\\?\UNC\srv\share\song.pdf') == r'\\srv\share\song.pdf'

    fg_calls: list[int] = []
    monkeypatch.setattr(
        server_mod.ctypes,
        'windll',
        SimpleNamespace(
            ole32=SimpleNamespace(
                CoInitializeEx=lambda *_a: -2147417850,
                CoUninitialize=lambda: None,
            ),
            shell32=SimpleNamespace(
                ILCreateFromPathW=lambda _p: 1,
                SHOpenFolderAndSelectItems=lambda *_a: 0,
                ILFree=lambda _p: None,
            ),
            user32=SimpleNamespace(
                AllowSetForegroundWindow=lambda pid: fg_calls.append(pid) or True,
            ),
        ),
        raising=False,
    )
    assert server_mod._reveal_windows(spaced) is False

    # Passing a directory skips _reveal_windows, grants foreground, and falls back
    # from broken startfile to SystemRoot explorer.exe.
    monkeypatch.setattr(server_mod.sys, 'platform', 'win32')
    monkeypatch.setattr(server_mod, '_is_windows_interactive_desktop', lambda: True)
    monkeypatch.setenv('SystemRoot', r'C:\Windows')
    win_popen_cmds: list[Any] = []

    def fake_popen(cmd: Any, **_kw: Any) -> Any:
        win_popen_cmds.append(cmd)
        if cmd == 'explorer.exe' or (isinstance(cmd, list) and cmd[0] == 'explorer.exe') or (
            isinstance(cmd, str) and cmd.startswith('explorer.exe ')
        ):
            raise FileNotFoundError('explorer.exe not in PATH')
        return SimpleNamespace()

    def broken_startfile(_target: str) -> None:
        raise OSError('No application associated with folder')

    monkeypatch.setattr(server_mod.subprocess, 'Popen', fake_popen)
    monkeypatch.setattr(server_mod.os, 'startfile', broken_startfile, raising=False)
    shell_calls_dir: list[Path] = []
    monkeypatch.setattr(server_mod, '_reveal_windows', lambda p: shell_calls_dir.append(p) or True)
    assert reveal(tmp_path) == 'ok'
    assert shell_calls_dir == []
    assert fg_calls[-1] == 0xFFFFFFFF
    assert win_popen_cmds[-1] == [r'C:\Windows\explorer.exe', os.path.normpath(str(tmp_path))]

    # Selecting a file falls back through SystemRoot\explorer.exe when Shell API returns False
    monkeypatch.setattr(server_mod, '_reveal_windows', lambda _p: False)
    win_popen_cmds.clear()
    assert reveal(spaced) == 'ok'
    expected_arg = f'/select,"{os.path.normpath(str(spaced))}"'
    assert win_popen_cmds[-1] == f'C:\\Windows\\explorer.exe {expected_arg}'


def test_reveal_handles_non_interactive_missing_file_wsl_and_api_status(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    popen_calls: list[Any] = []
    startfile_calls: list[str] = []
    shell_calls: list[Path] = []
    monkeypatch.setattr(server_mod.subprocess, 'Popen', lambda cmd, **_kw: popen_calls.append(cmd))
    monkeypatch.setattr(
        server_mod.os, 'startfile', lambda target: startfile_calls.append(target), raising=False
    )
    monkeypatch.setattr(server_mod, '_reveal_windows', lambda p: shell_calls.append(p) or True)

    # 1. Windows non-interactive / sandboxed desktop returns unsupported without spawning
    monkeypatch.setattr(server_mod.sys, 'platform', 'win32')
    monkeypatch.setattr(server_mod, '_is_windows_interactive_desktop', lambda: False)
    existing = tmp_path / 'existing.pdf'
    existing.write_bytes(b'pdf')
    assert reveal(existing) == 'unsupported'
    assert shell_calls == [] and popen_calls == [] and startfile_calls == []

    # 2. Windows missing result file falls back to opening the existing parent folder
    missing = tmp_path / 'moved.pdf'
    monkeypatch.setattr(server_mod, '_is_windows_interactive_desktop', lambda: True)
    assert reveal(missing) == 'ok'
    assert shell_calls == [] and popen_calls == []
    assert startfile_calls == [os.path.normpath(str(tmp_path))]

    # 3. macOS missing result file opens parent folder then activates Finder
    run_calls: list[Any] = []
    monkeypatch.setattr(
        server_mod.subprocess,
        'run',
        lambda cmd, **_kw: run_calls.append(cmd) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(server_mod.sys, 'platform', 'darwin')
    monkeypatch.setattr(
        server_mod.shutil, 'which', lambda name: '/usr/bin/open' if name == 'open' else None
    )
    assert reveal(missing) == 'ok'
    assert run_calls == [['open', str(tmp_path)]]
    assert popen_calls[-1] == ['open', '-a', 'Finder']

    def _raise_oserror(*_a: Any, **_kw: Any) -> Any:
        raise OSError('open failed')

    popen_calls.clear()
    monkeypatch.setattr(server_mod.subprocess, 'run', _raise_oserror)
    assert reveal(missing) == 'unsupported'
    assert popen_calls == []

    # 4. Linux headless (no DISPLAY / WAYLAND_DISPLAY, not WSL) -> unsupported
    popen_calls.clear()
    monkeypatch.setattr(server_mod.sys, 'platform', 'linux')
    monkeypatch.setattr(server_mod, '_is_wsl', lambda: False)
    monkeypatch.delenv('DISPLAY', raising=False)
    monkeypatch.delenv('WAYLAND_DISPLAY', raising=False)
    monkeypatch.setattr(
        server_mod.shutil, 'which', lambda name: '/usr/bin/xdg-open' if name == 'xdg-open' else None
    )
    assert reveal(existing) == 'unsupported'
    assert popen_calls == []

    # 5. Linux with DISPLAY but missing xdg-open -> unsupported
    monkeypatch.setenv('DISPLAY', ':0')
    monkeypatch.setattr(server_mod.shutil, 'which', lambda _name: None)
    assert reveal(existing) == 'unsupported'
    assert popen_calls == []

    # 6. WSL translates Linux path with wslpath -w and opens Windows Explorer
    monkeypatch.setattr(server_mod, '_is_wsl', lambda: True)
    monkeypatch.setattr(
        server_mod.shutil,
        'which',
        lambda name: f'/mnt/c/Windows/{name}' if name in ('explorer.exe', 'wslpath') else None,
    )

    def fake_wslpath(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        assert cmd[0].endswith('wslpath') and cmd[1] == '-w'
        return SimpleNamespace(returncode=0, stdout=f'E:\\{Path(cmd[2]).name}\n')

    monkeypatch.setattr(server_mod.subprocess, 'run', fake_wslpath)
    assert reveal(existing) == 'ok'
    assert popen_calls[-1] == ['/mnt/c/Windows/explorer.exe', f'/select,E:\\{existing.name}']

    spaced = tmp_path / 'song with spaces.pdf'
    spaced.write_bytes(b'pdf')
    assert reveal(spaced) == 'ok'
    assert popen_calls[-1] == ['/mnt/c/Windows/explorer.exe', f'E:\\{tmp_path.name}']

    # 7. End-to-end /api/reveal returns status + parent/dir path, rejects empty/foreign paths
    app, port = serve(FakePipeline)
    out = tmp_path / 'out'
    assert upload(port, app.token, 'a.mp3', out)[0] == 201
    wait_for(port, lambda s: s['jobs'][0]['status'] == 'done')
    monkeypatch.setattr(server_mod, 'reveal', lambda _p: 'unsupported')
    body = json.dumps({'path': str(out / 'a.musicxml')}).encode()
    st, data = call(port, 'POST', '/api/reveal', body, {'X-Token': app.token})
    assert st == 200 and data == {'status': 'unsupported', 'path': str(out.resolve())}

    # Output directory itself is revealable; deleted job file in job.files stays revealable
    st_dir, data_dir = call(
        port, 'POST', '/api/reveal', json.dumps({'path': str(out)}).encode(), {'X-Token': app.token}
    )
    assert st_dir == 200 and data_dir == {'status': 'unsupported', 'path': str(out.resolve())}
    (out / 'a.musicxml').unlink(missing_ok=True)
    app.written.discard((out / 'a.musicxml').resolve())
    st_moved, data_moved = call(
        port, 'POST', '/api/reveal', body, {'X-Token': app.token}
    )
    assert st_moved == 200 and data_moved == {'status': 'unsupported', 'path': str(out.resolve())}

    # Empty and unrelated paths remain blocked (403)
    tok_hdr = {'X-Token': app.token}
    assert call(port, 'POST', '/api/reveal', json.dumps({'path': ''}).encode(), tok_hdr)[0] == 403
    other_body = json.dumps({'path': str(tmp_path / 'other')}).encode()
    assert call(port, 'POST', '/api/reveal', other_body, tok_hdr)[0] == 403


def test_cli_setup_downloads_models_and_musescore_with_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import audioprep.resources as audio_res
    import drumunet.resources as drum_res
    import scorecraft
    from autodrum.cli import main as cli_main

    seen_calls: list[str] = []

    def fake_bs_roformer(
        model_cache: Path | None = None,
        *,
        progress: Callable[[int, int | None], None] | None = None,
        **_kw: Any,
    ) -> tuple[Path, Path]:
        seen_calls.append(f'bs_roformer_sw:{model_cache}')
        if progress is not None:
            progress(0, 512)
            progress(512, 512)
        return tmp_path / 'BS-Roformer-SW.yaml', tmp_path / 'BS-Roformer-SW.ckpt'

    def fake_beat_this(
        model_cache: Path | None = None,
        *,
        progress: Callable[[int, int | None], None] | None = None,
        **_kw: Any,
    ) -> Path:
        seen_calls.append(f'beat_this:{model_cache}')
        if progress is not None:
            progress(0, 1024)
            progress(1024, 1024)
        return tmp_path / 'beat_this.ckpt'

    def fake_drumunet(
        weights: Path | None = None,
        *,
        model_cache: Path | None = None,
        progress: Callable[[int, int | None], None] | None = None,
        **_kw: Any,
    ) -> Path:
        seen_calls.append(f'drumunet:{weights}:{model_cache}')
        if progress is not None:
            progress(0, 2048)
            progress(2048, 2048)
        return tmp_path / 'drumunet.pt'

    def fake_ensure_ms(
        *,
        progress: Callable[[int, int | None], None] | None = None,
        on_stage: Callable[[str], None] | None = None,
        **_kw: Any,
    ) -> str:
        seen_calls.append('musescore')
        if on_stage is not None:
            on_stage('downloading')
        if progress is not None:
            progress(0, 4096)
            progress(4096, 4096)
        if on_stage is not None:
            on_stage('extracting')
        return str(tmp_path / 'MuseScore4.exe')

    monkeypatch.setattr(audio_res, 'require_bs_roformer_model', fake_bs_roformer)
    monkeypatch.setattr(audio_res, 'require_beat_this_checkpoint', fake_beat_this)
    monkeypatch.setattr(drum_res, 'require_drumunet_checkpoint', fake_drumunet)
    monkeypatch.setattr(scorecraft, 'find_musescore', lambda: None)
    monkeypatch.setattr(scorecraft, 'ensure_musescore', fake_ensure_ms)

    assert cli_main(['--setup', '--model-cache', str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert seen_calls == [
        f'bs_roformer_sw:{tmp_path}',
        f'beat_this:{tmp_path}',
        f'drumunet:None:{tmp_path}',
        'musescore',
    ]
    for marker in (
        '[1/4] BS-RoFormer-SW',
        '[2/4] Beat This!',
        '[3/4] DrumUNet',
        '[4/4] MuseScore 4',
        'extracting MuseScore...',
        'Setup complete.',
    ):
        assert marker in captured.out
    assert 'BS-RoFormer-SW' in captured.err
    assert 'Beat This!' in captured.err
    assert 'DrumUNet' in captured.err
    assert 'MuseScore 4' in captured.err

    with pytest.raises(SystemExit):
        cli_main(['--setup', '--offline'])
    with pytest.raises(SystemExit):
        cli_main(['--setup', 'song.mp3'])


def test_scorecraft_running_substep_preserves_started_and_publishes_musescore_download(
    serve, tmp_path: Path
) -> None:
    class SubstepPipeline:
        def __init__(self) -> None:
            self.transcriber = SimpleNamespace(device=SimpleNamespace(type='cpu'))

        def warmup(self, report: Callable[[str, str], None]) -> None:
            for step in WARMUP_STEPS:
                report(step, 'running')
                report(step, 'done')

        def run(
            self,
            _source: Path,
            out_dir: Path,
            _options: RunOptions,
            *,
            name: str | None = None,
            report: Callable[[str, str, dict[str, Any]], None],
        ) -> RunResult:
            out_dir.mkdir(parents=True, exist_ok=True)
            pdf = out_dir / f'{name or "song"}.pdf'
            pdf.write_bytes(b'%PDF-1.4\n')
            for stage in STAGES[:-1]:
                report(stage, 'running', {})
                report(stage, 'done', {})
            report('ScoreCraft', 'running', {})
            time.sleep(0.02)
            report('ScoreCraft', 'running', {'substep': 'downloading_musescore'})
            time.sleep(0.02)
            report('ScoreCraft', 'running', {})
            report('ScoreCraft', 'done', {'files': [pdf.name]})
            return RunResult(
                result={'bars': [], 'events': []},
                files=[pdf],
                meter_bpm=None,
                warning=None,
            )

    app, port = serve(SubstepPipeline)
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn.request('GET', '/api/events')
    stream = conn.getresponse()

    def next_event() -> dict[str, Any]:
        while True:
            line = stream.fp.readline()
            assert line, 'stream closed'
            if line.startswith(b'data: '):
                return json.loads(line[6:])

    assert next_event()['type'] == 'state'
    assert upload(port, app.token, 'song.mp3', tmp_path / 'out')[0] == 201
    running_stages: list[dict[str, Any]] = []
    while True:
        event = next_event()
        if event['type'] != 'job':
            continue
        job = event['job']
        sc = job['stages']['ScoreCraft']
        if sc['state'] == 'running':
            running_stages.append(sc)
        assert job['status'] != 'error', job.get('error')
        if job['status'] == 'done':
            break
    conn.close()

    assert len(running_stages) >= 3
    assert len({entry['started'] for entry in running_stages}) == 1
    assert any(
        entry.get('info') == {'substep': 'downloading_musescore'} for entry in running_stages
    )
    assert 'info' not in running_stages[-1]


def test_hosted_path_scrubbing_in_json_errors_and_contrib_zip(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    import scorecraft.engraver as engraver
    import scorecraft.render as render_mod

    # 1. Unit checks for redact_local_paths (Windows, POSIX, extra_roots, preserving URLs)
    extra = tmp_path / 'autodrum-hosted-out-custom'
    sample = (
        f"cannot open 'C:\\Users\\Alice\\AppData\\Local\\Temp\\autodrum-out\\song.mp3' "
        f'or /home/alice/tmp/x.wav or /tmp/autodrum-123/a.mp3 or {extra / "demo.mid"}; '
        f'see https://contrib.siweiyu.com/v1/contrib (/api/state)'
    )
    redacted = redact_local_paths(sample, extra_roots=[extra])
    assert 'C:\\Users' not in redacted and 'Alice' not in redacted
    assert '/home/alice' not in redacted and '/tmp/autodrum-123' not in redacted
    assert str(extra) not in redacted
    assert '<path>' in redacted
    assert 'https://contrib.siweiyu.com/v1/contrib' in redacted
    assert '/api/state' in redacted
    assert redact_local_paths('audio too long (500s; max 420s)') == (
        'audio too long (500s; max 420s)'
    )

    # 2. Unit check for scrub_score_doc_paths
    dirty_score = {
        'musicxml': r'C:\Users\Alice\AppData\Local\Temp\out\song.musicxml',
        'midi': '/home/alice/out/song.mid',
        'mxl': '/tmp/autodrum-1/song.mxl',
        'validation': {'valid': False, 'errors': ['bad /home/alice/out/song.musicxml']},
        'musescore': {
            'available': False,
            'outputs': {'pdf': r'C:\Users\Alice\out\song.pdf'},
            'pages': {'png': ['/tmp/out/song-1.png', '/tmp/out/song-2.png']},
            'warnings': [r'failed at C:\Users\Alice\out\song.pdf'],
            'error': 'exec /opt/musescore/mscore failed',
            'roundtrip': {'valid': False, 'errors': ['missing /tmp/rt/roundtrip.musicxml']},
        },
    }
    clean_score = scrub_score_doc_paths(dirty_score)
    assert clean_score['musicxml'] == 'song.musicxml'
    assert clean_score['midi'] == 'song.mid'
    assert clean_score['mxl'] == 'song.mxl'
    assert clean_score['musescore']['outputs'] == {'pdf': 'song.pdf'}
    assert clean_score['musescore']['pages'] == {'png': ['song-1.png', 'song-2.png']}
    clean_dump = json.dumps(clean_score)
    assert 'Alice' not in clean_dump
    assert '/home/alice' not in clean_dump and '/opt/' not in clean_dump

    # 3. Unit check: build_contrib_zip scrubs `score` paths in archived `raw_prediction.json`
    c_dir = tmp_path / 'contrib-cache'
    c_dir.mkdir(parents=True, exist_ok=True)
    raw_doc = {
        'title': 'Scrub Check',
        'bpm': 120.0,
        'meter': [4, 4],
        'revision_meta': {
            'title': 'Scrub Check',
            'byline': '',
            'kind': 'song',
            'bpm': 120.0,
            'numerator': 4,
            'denominator': 4,
            'duration_seconds': 2.0,
            'auto_system_breaks': [],
        },
        'quantized': {
            'score_bars': [
                {
                    'bar_index': 0,
                    'start_tick': 0,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 0.0,
                    'end_seconds': 2.0,
                    'events': [{'bar_tick': 0, 'label': 'kick'}],
                }
            ]
        },
        'score': {
            'musicxml': r'C:\Users\Alice\out\song.musicxml',
            'midi': r'C:\Users\Alice\out\song.mid',
        },
    }
    (c_dir / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')
    zip_out = tmp_path / 'contrib.zip'
    build_contrib_zip(c_dir, zip_out, name='song', title='Scrub Check', byline=None,
                      source_url=None, contributor=None)
    with zipfile.ZipFile(zip_out, 'r') as zf:
        raw_zip_dump = b'\n'.join(zf.read(n) for n in zf.namelist()).decode(
            'utf-8', errors='replace'
        )
        archived_pred = json.loads(zf.read('model_prediction.json'))
    assert 'score' not in archived_pred and 'quantized' not in archived_pred
    assert 'Alice' not in raw_zip_dump and r'C:\Users' not in raw_zip_dump

    # Scrubbed re_engrave_revision strips disk paths in outputted JSON + warnings
    out_eng = tmp_path / 'eng-out'
    out_eng.mkdir()
    monkeypatch.setattr(
        render_mod,
        'render_with_musescore',
        lambda xml_path, *_a, **_kw: render_mod.RenderReport(
            available=False, error=f'missing binary near {xml_path}'
        ),
    )
    monkeypatch.setattr(engraver, 'render_with_musescore', render_mod.render_with_musescore)
    eng_files, eng_warn, _ = re_engrave_revision(
        c_dir,
        out_eng,
        name='song',
        purposes=('dev', 'read'),
        title='Scrub Check',
        byline=None,
        offline=True,
        purpose_formats=PURPOSES,
        musescore_formats=('pdf',),
        scrub_paths=True,
    )
    assert eng_warn is not None and str(out_eng) not in eng_warn and '<path>' in eng_warn
    eng_json = json.loads((out_eng / 'song.json').read_text(encoding='utf-8'))
    assert str(out_eng) not in json.dumps(eng_json)
    assert eng_json['score']['musicxml'] == 'song.musicxml' and eng_files

    # 4. Integration check: hosted OSError redaction and scrubbed RunOptions JSON download
    class FailingAndCleanPipeline:
        def __init__(self) -> None:
            self.transcriber = SimpleNamespace(device=SimpleNamespace(type='cpu'))
            self.seen_scrub_flags: list[bool] = []

        def warmup(self, report: Callable[[str, str], None]) -> None:
            for step in WARMUP_STEPS:
                report(step, 'running')
                report(step, 'done')

        def run(
            self,
            source: Path,
            out_dir: Path,
            options: RunOptions,
            *,
            name: str,
            report: Callable[[str, str, dict[str, Any]], None],
        ) -> RunResult:
            self.seen_scrub_flags.append(options.scrub_paths)
            if 'fail' in name:
                raise OSError(f'cannot read {source}')
            out_dir.mkdir(parents=True, exist_ok=True)
            score_doc = {
                'musicxml': str(out_dir / f'{name}.musicxml'),
                'midi': str(out_dir / f'{name}.mid'),
                'musescore': {'available': True, 'outputs': {'pdf': str(out_dir / f'{name}.pdf')}},
            }
            if options.scrub_paths:
                score_doc = scrub_score_doc_paths(score_doc)
            doc = {'score': score_doc}
            json_path = out_dir / f'{name}.json'
            json_path.write_text(json.dumps(doc), encoding='utf-8')
            report(
                'ScoreCraft',
                'done',
                {'files': [json_path.name], 'warning': f'warn at {source}'},
            )
            return RunResult(
                result=doc,
                files=[json_path],
                meter_bpm=None,
                warning=f'rendered near {out_dir / f"{name}.pdf"}',
            )

    app, port = serve(
        FailingAndCleanPipeline,
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')
    sid, tok, _, _ = _open_hosted_session(port)

    assert _hosted_upload(port, sid, tok, 'fail.mp3', purposes='dev')[0] == 201
    assert _hosted_upload(port, sid, tok, 'clean.mp3', purposes='dev')[0] == 201

    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap = call(port, 'GET', '/api/state', headers={'X-Session': sid})
        if len(snap['jobs']) == 2 and all(j['status'] in ('done', 'error') for j in snap['jobs']):
            break
        time.sleep(0.05)
    else:
        raise AssertionError('hosted scrub test timed out')

    by_name = {j['filename']: j for j in snap['jobs']}
    fail_err = by_name['fail.mp3']['error'] or ''
    assert '<path>' in fail_err
    assert str(app.upload_dir) not in fail_err
    if Path.home().name:
        assert Path.home().name not in fail_err

    clean_job = by_name['clean.mp3']
    assert str(app._hosted_out_root) not in (clean_job['warning'] or '')
    sc_info = clean_job['stages']['ScoreCraft']['info']
    assert str(app.upload_dir) not in sc_info['warning'] and '<path>' in sc_info['warning']

    st_dl, downloaded_doc = call(
        port, 'GET', clean_job['download_url'], headers={'X-Session': sid}
    )
    assert st_dl == 200
    assert downloaded_doc['score'] == {
        'musicxml': 'clean.musicxml',
        'midi': 'clean.mid',
        'musescore': {'available': True, 'outputs': {'pdf': 'clean.pdf'}},
    }
    assert str(app._hosted_out_root) not in json.dumps(downloaded_doc)


def test_hosted_event_logging_and_log_file(
    serve, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import autodrum.web as web_mod

    # 1. CLI parser parses --log-file
    log_path = tmp_path / 'logs' / 'hosted.log'
    parsed = web_mod.build_parser().parse_args(['--hosted', '--log-file', str(log_path)])
    assert parsed.hosted is True and parsed.log_file == log_path

    # 2. Local (non-hosted) server without log_file emits zero event log lines
    capsys.readouterr()
    local_app, local_port = serve(FakePipeline, hosted=False)
    wait_for(local_port, lambda s: s['warmup']['state'] == 'ready')
    assert upload(local_port, local_app.token, 'quiet.mp3', tmp_path / 'local-out')[0] == 201
    wait_for(local_port, lambda s: len(s['jobs']) == 1 and s['jobs'][0]['status'] == 'done')
    assert capsys.readouterr().out == ''

    # 3. Hosted server logs structured key=value lines to both event_log callback and --log-file
    events: list[str] = []
    app, port = serve(
        FakePipeline,
        hosted=True,
        max_upload_bytes=128,
        max_duration_seconds=None,
        log_file=log_path,
        event_log=events.append,
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    assert call(port, 'GET', '/', headers={'Host': 'evil.example'})[0] == 403

    sid, tok, _, _ = _open_hosted_session(port)
    assert _hosted_upload(port, sid, tok, 'secret_song_name.mp3', data=b'x' * 256)[0] == 413
    st_ok, created = _hosted_upload(
        port, sid, tok, 'secret_song_name.mp3', data=b'audio', forwarded_for='198.51.100.7'
    )
    assert st_ok == 201
    job_id = created['id']

    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap = call(port, 'GET', '/api/state', headers={'X-Session': sid})
        if snap['jobs'] and snap['jobs'][0]['status'] == 'done':
            break
        time.sleep(0.05)
    else:
        raise AssertionError('hosted logging test timed out')

    dl_url = snap['jobs'][0]['download_url']
    assert call(port, 'GET', dl_url)[0] == 403
    assert call(port, 'GET', dl_url, headers={'X-Session': sid})[0] == 200

    with app._lock:
        app.jobs[job_id].expires_at = time.time() - 1
    _, expired_snap = call(port, 'GET', '/api/state', headers={'X-Session': sid})
    assert expired_snap['jobs'] == []

    file_lines = log_path.read_text(encoding='utf-8').splitlines()
    assert file_lines == events
    joined = '\n'.join(file_lines)

    for marker in (
        '[hosted] warmup.ready',
        '[hosted] reject.host',
        f'[hosted] session.new sid={sid[:8]}',
        '[hosted] reject.upload',
        'status=413',
        f'[hosted] job.queued job={job_id[:8]}',
        'queue=1',
        f'[hosted] job.start job={job_id[:8]}',
        f'[hosted] job.done job={job_id[:8]}',
        'elapsed=',
        'files=2',
        '[hosted] reject.auth',
        'reason=session',
        f'[hosted] job.download job={job_id[:8]}',
        '[hosted] job.expired count=1 remaining=0',
    ):
        assert marker in joined, f'missing log marker: {marker}\n{joined}'

    # Privacy checks: no full session/job/CSRF tokens and no raw user filename
    assert sid not in joined
    assert tok not in joined
    assert job_id not in joined
    assert 'secret_song_name' not in joined


def test_hosted_gpu_abuse_guards_duration_fake_audio_global_queue_and_revise_limit(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import subprocess
    import wave

    import autodrum.web as web_mod
    import scorecraft.render as render_mod
    from audioprep.decode import decode_audio_stereo_44k, find_ffmpeg

    # 1. CLI flag --max-queue-jobs and App omitted defaults
    parsed = web_mod.build_parser().parse_args(['--hosted', '--max-queue-jobs', '8'])
    assert parsed.hosted is True and parsed.max_queue_jobs == 8
    default_hosted = App(FakePipeline, tmp_path / 'def-out', hosted=True)
    try:
        assert default_hosted.max_upload_bytes == server_mod.DEFAULT_HOSTED_MAX_UPLOAD_BYTES
        assert default_hosted.max_duration_seconds == server_mod.DEFAULT_HOSTED_MAX_DURATION_SECONDS
    finally:
        default_hosted.close()

    # 2. Generate real .m4a and .wav test fixtures via ffmpeg
    ffmpeg = find_ffmpeg()
    assert ffmpeg is not None, 'ffmpeg binary required for hosted media tests'
    long_m4a = tmp_path / 'long.m4a'
    short_m4a = tmp_path / 'short.m4a'
    for dst, dur_arg in ((long_m4a, '1.0'), (short_m4a, '0.2')):
        subprocess.run(
            [
                ffmpeg, '-y', '-v', 'error',
                '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=stereo',
                '-t', dur_arg, '-c:a', 'aac', '-b:a', '64k',
                str(dst),
            ],
            check=True,
            capture_output=True,
        )
    long_wav = tmp_path / 'long.wav'
    with wave.open(str(long_wav), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b'\x00\x00\x00\x00' * 44100)
    fake_m4a = tmp_path / 'fake.m4a'
    fake_m4a.write_bytes(b'definitely not valid audio bytes')

    # 3. Simulate missing ffprobe: ffmpeg fallback probes .m4a and rejects corrupt bytes
    real_which = shutil.which
    monkeypatch.setattr(
        server_mod.shutil,
        'which',
        lambda name, *a, **kw: None if name == 'ffprobe' else real_which(name, *a, **kw),
    )
    probed = server_mod._probe_audio_duration(long_m4a, max_probe_seconds=0.5)
    assert probed is not None and 0.8 <= probed <= 1.2
    assert server_mod._probe_audio_duration(fake_m4a, max_probe_seconds=0.5) is None

    # 4. Decode-time duration guard rejects overlong WAV/M4A even without HTTP pre-check
    with pytest.raises(ValueError, match='too long'):
        decode_audio_stereo_44k(long_wav, max_duration_seconds=0.5)
    with pytest.raises(ValueError, match='too long'):
        decode_audio_stereo_44k(long_m4a, max_duration_seconds=0.5)
    decoded_short = decode_audio_stereo_44k(short_m4a, max_duration_seconds=0.5)
    assert decoded_short.shape[0] == 2 and decoded_short.shape[1] > 0

    # 5. Live server: fail-closed on corrupt/overlong .m4a & rejected uploads consume rate limit
    app1, port1 = serve(
        FakePipeline,
        hosted=True,
        max_upload_bytes=5 * 1024 * 1024,
        max_duration_seconds=0.5,
        rate_max_uploads=3,
        rate_window_seconds=60.0,
    )
    wait_for(port1, lambda s: s['warmup']['state'] == 'ready')
    sid1, tok1, _, _ = _open_hosted_session(port1)

    st_fake, fake_err = _hosted_upload(
        port1, sid1, tok1, 'fake.m4a', data=fake_m4a.read_bytes(), forwarded_for='198.51.100.50'
    )
    assert st_fake == 400 and 'valid audio file' in fake_err['error']
    st_long_m4a, m4a_err = _hosted_upload(
        port1, sid1, tok1, 'long.m4a', data=long_m4a.read_bytes(), forwarded_for='198.51.100.50'
    )
    assert st_long_m4a == 400 and 'too long' in m4a_err['error']
    assert list(app1.upload_dir.iterdir()) == []

    st_short, _ = _hosted_upload(
        port1, sid1, tok1, 'short.m4a', data=short_m4a.read_bytes(), forwarded_for='198.51.100.50'
    )
    assert st_short == 201
    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap1 = call(port1, 'GET', '/api/state', headers={'X-Session': sid1})
        if snap1['jobs'] and snap1['jobs'][0]['status'] == 'done':
            break
        time.sleep(0.05)
    else:
        raise AssertionError('short.m4a job did not finish')

    st_rl, rl_err = _hosted_upload(
        port1, sid1, tok1, 'short2.m4a', data=short_m4a.read_bytes(), forwarded_for='198.51.100.50'
    )
    assert st_rl == 429 and 'rate limit' in rl_err['error']

    # 6. Global queue cap (503 across different IPs) & revise render rate limit (429)
    gate = threading.Event()
    logs2: list[str] = []
    app2, port2 = serve(
        lambda: FakePipeline(gate),
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
        max_queue_jobs=2,
        revise_max_renders=2,
        revise_window_seconds=60.0,
        event_log=logs2.append,
    )
    wait_for(port2, lambda s: s['warmup']['state'] == 'ready')
    sid_a, tok_a, _, _ = _open_hosted_session(port2)
    sid_b, tok_b, _, _ = _open_hosted_session(port2)
    sid_c, tok_c, _, _ = _open_hosted_session(port2)

    st_a, job_a = _hosted_upload(port2, sid_a, tok_a, 'a.mp3', forwarded_for='203.0.113.1')
    st_b, _job_b = _hosted_upload(port2, sid_b, tok_b, 'b.mp3', forwarded_for='203.0.113.2')
    st_c, err_c = _hosted_upload(port2, sid_c, tok_c, 'c.mp3', forwarded_for='203.0.113.3')
    assert st_a == 201 and st_b == 201
    assert st_c == 503 and 'busy' in err_c['error']
    assert any('[hosted] reject.quota' in line and 'status=503' in line for line in logs2)

    gate.set()
    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap_a = call(port2, 'GET', '/api/state', headers={'X-Session': sid_a})
        if snap_a['jobs'] and snap_a['jobs'][0]['status'] == 'done':
            break
        time.sleep(0.05)
    else:
        raise AssertionError('session A job did not finish')

    def fake_svg_render(xml_path: Path, out_dir: Path, **kw: Any):
        formats = kw.get('formats') or ()
        outputs: dict[str, str] = {}
        pages: dict[str, tuple[str, ...]] = {}
        out_dir.mkdir(parents=True, exist_ok=True)
        if 'svg' in formats:
            svg1 = out_dir / 's-1.svg'
            svg1.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 1000"></svg>',
                encoding='utf-8',
            )
            mpos = out_dir / 's.mpos'
            spos = out_dir / 's.spos'
            mpos.write_text(
                '<score><elements>'
                '<element id="0" x="50" y="100" sx="100" sy="20" page="0"/>'
                '</elements><events><event elid="0" position="0"/></events></score>',
                encoding='utf-8',
            )
            spos.write_text(
                '<score><elements>'
                '<element id="0" x="60" y="100" sx="20" sy="20" page="0"/>'
                '</elements><events><event elid="0" position="0"/></events></score>',
                encoding='utf-8',
            )
            outputs['mpos'] = str(mpos)
            outputs['spos'] = str(spos)
            pages['svg'] = (str(svg1),)
        return render_mod.RenderReport(available=True, outputs=outputs, pages=pages)

    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_svg_render)
    cache_a = app2.revise_dir / job_a['id']
    cache_a.mkdir(parents=True, exist_ok=True)
    raw_doc = {
        'title': 'Revise Rate Limit',
        'bpm': 120.0,
        'meter': [4, 4],
        'revision_meta': {
            'title': 'Revise Rate Limit',
            'byline': '',
            'kind': 'song',
            'bpm': 120.0,
            'numerator': 4,
            'denominator': 4,
            'duration_seconds': 2.0,
            'auto_system_breaks': [],
        },
        'quantized': {
            'score_bars': [
                {
                    'bar_index': 0,
                    'start_tick': 0,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 0.0,
                    'end_seconds': 2.0,
                    'events': [{'bar_tick': 0, 'label': 'kick'}],
                }
            ]
        },
    }
    (cache_a / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')
    with app2._lock:
        app2.jobs[job_a['id']].cache_dir = cache_a
        app2.jobs[job_a['id']].revision['revisable'] = True

    rev_headers = {'X-Session': sid_a, 'X-Token': tok_a, 'Content-Type': 'application/json'}
    draft_body = json.dumps({
        'title': 'Edit',
        'bars': [
            {'bar_index': 0, 'subdivision': 16, 'events': [{'bar_tick': 0, 'labels': ['kick']}]}
        ],
    }).encode()
    assert (
        call(port2, 'POST', f"/api/revise/{quote(job_a['id'])}/draft", draft_body, rev_headers)[0]
        == 200
    )
    assert (
        call(port2, 'POST', f"/api/revise/{quote(job_a['id'])}/draft", draft_body, rev_headers)[0]
        == 200
    )
    st_r3, r3_err = call(
        port2, 'POST', f"/api/revise/{quote(job_a['id'])}/draft", draft_body, rev_headers
    )
    assert st_r3 == 429 and 'too many score renders' in r3_err['error']


def test_revise_batch_mount_draft_sync_and_approval(
    tmp_path: Path, serve: Callable[..., tuple[App, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.render as render_mod
    from autodrum.web.revise import load_revision_state, save_revision_draft
    from scorecraft import RenderReport

    def fake_render(
        xml_path: Path, out_dir: Path, *, formats: Any = (), **_kwargs: Any
    ) -> RenderReport:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = xml_path.stem
        outputs: dict[str, str] = {}
        pages: dict[str, tuple[str, ...]] = {}
        if 'svg' in formats:
            svg1 = out_dir / f'{stem}-1.svg'
            svg1.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding='utf-8')
            mpos = out_dir / f'{stem}.mpos'
            mpos.write_text(
                '<score><elements>'
                '<element id="0" x="13000" y="25000" sx="30000" sy="3600" page="0"/>'
                '<element id="1" x="43000" y="25000" sx="30000" sy="3600" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/><event elid="1" position="2000"/>'
                '</events></score>',
                encoding='utf-8',
            )
            spos = out_dir / f'{stem}.spos'
            spos.write_text(
                '<score><elements>'
                '<element id="0" x="18000" y="25000" sx="0" sy="3600" page="0"/>'
                '<element id="1" x="45000" y="25000" sx="0" sy="3600" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/><event elid="1" position="2000"/>'
                '</events></score>',
                encoding='utf-8',
            )
            outputs['mpos'] = str(mpos)
            outputs['spos'] = str(spos)
            pages['svg'] = (str(svg1),)
        return RenderReport(available=True, outputs=outputs, pages=pages)

    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_render)

    root = tmp_path / 'batch_root'
    for slug, title in (('alpha_song', 'Alpha'), ('beta_song', 'Beta')):
        ws = root / f'{slug}.revision'
        ws.mkdir(parents=True)
        raw_doc = {
            'revision_meta': {
                'title': title,
                'byline': 'Tester',
                'bpm': 120.0,
                'numerator': 4,
                'denominator': 4,
                'duration_seconds': 4.0,
                'auto_system_breaks': [],
            },
            'quantized': {
                'score_bars': [
                    {
                        'bar_index': idx,
                        'start_tick': idx * 1920,
                        'duration_ticks': 1920,
                        'numerator': 4,
                        'denominator': 4,
                        'start_seconds': idx * 2.0,
                        'end_seconds': (idx + 1) * 2.0,
                        'events': [{'bar_tick': 0, 'label': 'kick'}],
                    }
                    for idx in range(2)
                ]
            },
        }
        (ws / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')

    # Direct save_revision_draft with layout_approved before any draft.json exists
    alpha_ws = root / 'alpha_song.revision'
    save_revision_draft(alpha_ws, {'layout_approved': True})
    alpha_state = load_revision_state(
        alpha_ws, {'id': 'alpha_song', 'name': 'Alpha', 'title': 'Alpha'}
    )
    assert alpha_state['layout_approved'] is True
    # Subsequent draft edit without layout_approved preserves approval flag
    save_revision_draft(alpha_ws, {'system_breaks': [1], 'bars': alpha_state['bars']})
    alpha_state2 = load_revision_state(
        alpha_ws, {'id': 'alpha_song', 'name': 'Alpha', 'title': 'Alpha'}
    )
    assert alpha_state2['layout_approved'] is True
    assert alpha_state2['system_breaks'] == [1]
    (alpha_ws / 'draft.json').unlink()

    app, port = serve(lambda: _tiny_pipeline(tmp_path, monkeypatch), offline=True)
    app.mount_revision(root / 'alpha_song.revision', job_id='alpha_song', batch=True)
    app.mount_revision(root / 'beta_song.revision', job_id='beta_song', batch=True)
    app.batch_manifest_path = root / 'layout_ground_truth.json'
    app.sync_batch_manifest()

    st_b, batch = call(port, 'GET', '/api/revise/batch')
    assert st_b == 200
    assert batch['total_count'] == 2 and batch['approved_count'] == 0
    assert [it['id'] for it in batch['items']] == ['alpha_song', 'beta_song']

    st_p, page_html = call(port, 'GET', '/revise/alpha_song')
    assert st_p == 200 and b'id="batch-bar"' in page_html

    # Draft edit syncs manifest automatically
    st_d, _draft_res = post_json(
        port, app.token, '/api/revise/alpha_song/draft', {'system_breaks': [1]}
    )
    assert st_d == 200
    manifest = json.loads((root / 'layout_ground_truth.json').read_text(encoding='utf-8'))
    assert manifest['songs']['alpha_song']['effective_system_breaks'] == [1]
    assert manifest['songs']['alpha_song']['layout_changed'] is True
    assert manifest['approved_count'] == 0

    # Approving alpha advances to beta; approving beta leaves no unapproved song
    st_a1, res1 = post_json(
        port, app.token, '/api/revise/alpha_song/approve', {'approved': True}
    )
    assert st_a1 == 200
    assert res1['layout_approved'] is True
    assert res1['approved_count'] == 1
    assert res1['next_unapproved_id'] == 'beta_song'

    st_a2, res2 = post_json(
        port, app.token, '/api/revise/beta_song/approve', {'approved': True}
    )
    assert st_a2 == 200
    assert res2['approved_count'] == 2
    assert res2['next_unapproved_id'] is None

    manifest2 = json.loads((root / 'layout_ground_truth.json').read_text(encoding='utf-8'))
    assert manifest2['approved_count'] == 2
    assert manifest2['songs']['alpha_song']['layout_approved'] is True
    assert manifest2['songs']['beta_song']['layout_approved'] is True


def test_web_and_cli_separator_flags_and_pipeline_routing() -> None:
    from autodrum.cli import build_parser as cli_parser
    from autodrum.web import build_parser as web_parser

    web_args = web_parser().parse_args(['--separator-overlap', '0.25', '--no-browser'])
    assert web_args.separator_overlap == 0.25

    cli_args = cli_parser().parse_args(['song.mp3', '--separator-overlap', '0.5'])
    assert cli_args.separator_overlap == 0.5

    default_pipe = Pipeline(device='cpu')
    assert default_pipe.frontend.separator_overlap == 0.15
    pipe = Pipeline(separator_overlap=0.25, device='cpu')
    assert pipe.frontend.separator_overlap == 0.25
    with pytest.raises(ValueError, match='separator_overlap'):
        Pipeline(separator_overlap=1.2)


def test_render_revision_preview_locks_auto_layout_when_needs_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.render as render_mod
    from autodrum.web.revise import load_revision_state
    from scorecraft.types import RenderReport

    cache_dir = tmp_path / 'auto_lock_cache'
    cache_dir.mkdir()
    dense_events = [
        {
            'bar_tick': tick,
            'label': (
                'kick'
                if tick in (0, 960)
                else ('snare' if tick in (480, 1440) else 'hihat_closed')
            ),
            'velocity': 100,
        }
        for tick in range(0, 1800, 120)
    ] + [
        {'bar_tick': 480, 'label': 'hihat_closed', 'velocity': 90},
        {'bar_tick': 1440, 'label': 'hihat_closed', 'velocity': 90},
    ]
    bars_raw = [
        {
            'bar_index': i,
            'start_tick': i * 1920,
            'duration_ticks': 1920,
            'numerator': 4,
            'denominator': 4,
            'start_seconds': i * 2.0,
            'end_seconds': (i + 1) * 2.0,
            'events': [] if i == 0 else dense_events,
        }
        for i in range(9)
    ]
    raw_doc = {
        'title': 'Dense Auto',
        'byline': '',
        'bpm': 85.0,
        'numerator': 4,
        'denominator': 4,
        'quantized': {'score_bars': bars_raw},
        'revision_meta': {
            'title': 'Dense Auto',
            'byline': '',
            'bpm': 85.0,
            'numerator': 4,
            'denominator': 4,
            'duration_seconds': 18.0,
        },
    }
    (cache_dir / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')

    lock_calls: list[bool] = []

    def fake_render(musicxml: Path, output_dir: Path, **kwargs: Any) -> RenderReport:
        lock_calls.append(bool(kwargs.get('lock_system_breaks', False)))
        out_dir = Path(output_dir)
        stem = Path(musicxml).stem
        svg1 = out_dir / f'{stem}-1.svg'
        svg1.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" '
            'viewBox="0 0 9921.26 14031.5"><g id="score"/></svg>',
            encoding='utf-8',
        )
        mpos = out_dir / f'{stem}.mpos'
        ys = [20000] * 5 + [40000] * 4
        els = ''.join(
            f'<element id="{i}" x="{10000 + (i if i < 5 else i - 5) * 15000}" '
            f'y="{ys[i]}" sx="14000" sy="3600" page="0"/>'
            for i in range(9)
        )
        evs = ''.join(f'<event elid="{i}" position="{i * 2000}"/>' for i in range(9))
        mpos.write_text(f'<score><elements>{els}</elements><events>{evs}</events></score>')
        spos = out_dir / f'{stem}.spos'
        spos.write_text(
            '<score><elements>'
            '<element id="0" x="12000" y="20000" sx="300" sy="3600" page="0"/>'
            '</elements><events><event elid="0" position="0"/></events></score>'
        )
        return RenderReport(
            available=True,
            outputs={'svg': str(svg1), 'mpos': str(mpos), 'spos': str(spos)},
            pages={'svg': (str(svg1),)},
        )

    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_render)
    st = load_revision_state(cache_dir, {'id': 'dense1', 'name': 'Dense Auto'})
    assert lock_calls == [True]
    assert [r['count'] for r in st['render']['layout']['rows']] == [5, 4]


def test_render_revision_preview_auto_overflow_locks_and_avoids_cache_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.render as render_mod
    from autodrum.web.revise import load_revision_state, save_revision_draft
    from scorecraft.types import RenderReport

    bars_raw = [
        {
            'bar_index': i,
            'start_tick': i * 1920,
            'duration_ticks': 1920,
            'numerator': 4,
            'denominator': 4,
            'start_seconds': i * 2.0,
            'end_seconds': (i + 1) * 2.0,
            'events': [{'bar_tick': 0, 'label': 'kick', 'velocity': 100}],
        }
        for i in range(9)
    ]

    def _init_ws(name: str) -> Path:
        ws = tmp_path / name
        ws.mkdir()
        raw_doc = {
            'title': 'Auto Overflow',
            'byline': '',
            'bpm': 120.0,
            'numerator': 4,
            'denominator': 4,
            'quantized': {'score_bars': bars_raw},
            'revision_meta': {
                'title': 'Auto Overflow',
                'byline': '',
                'bpm': 120.0,
                'numerator': 4,
                'denominator': 4,
                'duration_seconds': 18.0,
                'auto_system_breaks': [4],
            },
        }
        (ws / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')
        return ws

    ws_auto = _init_ws('ws_auto')
    ws_clean = _init_ws('ws_clean')
    overflow_unlocked = {'enabled': True}
    lock_calls: list[bool] = []

    def fake_render(musicxml: Path, output_dir: Path, **kwargs: Any) -> RenderReport:
        locked = bool(kwargs.get('lock_system_breaks', False))
        lock_calls.append(locked)
        out_dir = Path(output_dir)
        stem = Path(musicxml).stem
        svg1 = out_dir / f'{stem}-1.svg'
        svg1.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" '
            'viewBox="0 0 9921.26 14031.5"><g id="score"/></svg>',
            encoding='utf-8',
        )
        mpos = out_dir / f'{stem}.mpos'
        ys = (
            [20000] * 4 + [40000] * 4 + [60000]
            if (overflow_unlocked['enabled'] and not locked)
            else [20000] * 4 + [40000] * 5
        )
        els = ''.join(
            f'<element id="{i}" x="{10000 + sum(1 for y0 in ys[:i] if y0 == ys[i]) * 15000}" '
            f'y="{ys[i]}" sx="14000" sy="3600" page="0"/>'
            for i in range(9)
        )
        evs = ''.join(f'<event elid="{i}" position="{i * 2000}"/>' for i in range(9))
        mpos.write_text(f'<score><elements>{els}</elements><events>{evs}</events></score>')
        spos = out_dir / f'{stem}.spos'
        spos.write_text(
            '<score><elements>'
            '<element id="0" x="12000" y="20000" sx="300" sy="3600" page="0"/>'
            '</elements><events><event elid="0" position="0"/></events></score>'
        )
        return RenderReport(
            available=True,
            outputs={'svg': str(svg1), 'mpos': str(mpos), 'spos': str(spos)},
            pages={'svg': (str(svg1),)},
        )

    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_render)

    # 1. Auto layout (system_breaks=None, auto_needs_lock=False) retries locked on overflow
    st_auto = load_revision_state(ws_auto, {'id': 'auto_ovf', 'name': 'Auto Overflow'})
    assert lock_calls == [False, True]
    assert [r['count'] for r in st_auto['render']['layout']['rows']] == [4, 5]

    # 2. Explicit [4] hits locked cache from identical XML bytes; unlocked clean uses new version
    lock_calls.clear()
    save_revision_draft(ws_auto, {'system_breaks': [4], 'bars': st_auto['bars']})
    st_explicit = load_revision_state(ws_auto, {'id': 'auto_ovf', 'name': 'Auto Overflow'})
    assert lock_calls == []
    assert st_explicit['render']['version'] == st_auto['render']['version']

    overflow_unlocked['enabled'] = False
    st_clean = load_revision_state(ws_clean, {'id': 'clean_ovf', 'name': 'Clean'})
    assert lock_calls == [False]
    assert st_clean['render']['version'] != st_auto['render']['version']


def test_hosted_donate_qr_footer_and_isolation(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autodrum.web import build_parser as web_parser

    donate_dir = tmp_path / 'donate_qrs'
    donate_dir.mkdir()
    wechat_bytes = b'\xff\xd8\xff\xe0wechat-qr'
    alipay_bytes = b'\x89PNG\r\n\x1a\nalipay-qr'
    (donate_dir / 'wechat.jpg').write_bytes(wechat_bytes)
    (donate_dir / 'alipay.png').write_bytes(alipay_bytes)
    (donate_dir / 'secret.jpg').write_bytes(b'ignore-me')

    parsed = web_parser().parse_args(['--donate-dir', str(donate_dir)])
    assert parsed.donate_dir == donate_dir

    # Local mode ignores donate_dir and keeps both state and API disabled.
    _local_app, local_port = serve(FakePipeline, hosted=False, donate_dir=donate_dir)
    status, local_state = call(local_port, 'GET', '/api/state')
    assert status == 200 and local_state['donate'] == []
    assert call(local_port, 'GET', '/api/donate/wechat')[0] == 404

    # Hosted mode without donate_dir or with nonexistent path serves no donate assets.
    _empty_app, empty_port = serve(FakePipeline, hosted=True, donate_dir=tmp_path / 'missing')
    status, empty_state = call(empty_port, 'GET', '/api/state')
    assert status == 200 and empty_state['donate'] == []
    assert call(empty_port, 'GET', '/api/donate/wechat')[0] == 404

    # Hosted mode with valid donate_dir exposes allowlisted QR assets only.
    _hosted_app, hosted_port = serve(FakePipeline, hosted=True, donate_dir=donate_dir)
    status, page = call(hosted_port, 'GET', '/')
    assert status == 200 and b'id="donate-footer"' in page and b'id="donate-modal"' in page
    status, hosted_state = call(hosted_port, 'GET', '/api/state')
    assert status == 200 and hosted_state['donate'] == ['wechat', 'alipay']
    assert str(donate_dir) not in json.dumps(hosted_state)

    for key, expected_mime, expected_body in (
        ('wechat', 'image/jpeg', wechat_bytes),
        ('alipay', 'image/png', alipay_bytes),
    ):
        conn = http.client.HTTPConnection('127.0.0.1', hosted_port, timeout=10)
        conn.request('GET', f'/api/donate/{key}')
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        assert resp.status == 200
        assert resp.getheader('Content-Type') == expected_mime
        assert body == expected_body

    assert call(hosted_port, 'GET', '/api/donate/secret')[0] == 404
    assert call(hosted_port, 'GET', '/api/donate/..')[0] == 404


def test_hosted_vram_coexistence_batch_and_cache_release(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import wave

    from autodrum.web import build_parser as web_parser

    assert web_parser().parse_args(['--separator-batch-size', '2']).separator_batch_size == 2
    assert Pipeline(separator_batch_size=1, device='cpu').frontend.separator_batch_size == 1
    with pytest.raises(ValueError, match='separator_batch_size'):
        Pipeline(separator_batch_size=0, device='cpu')

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b'\x00\x00' * 1600)
    wav_bytes = wav_buf.getvalue()

    release_calls = 0
    release_lock = threading.Lock()
    release_event = threading.Event()

    def fake_release() -> None:
        nonlocal release_calls
        with release_lock:
            release_calls += 1
        release_event.set()

    monkeypatch.setattr(server_mod, '_release_hosted_gpu_cache', fake_release)

    # Local mode never calls hosted cache release.
    local_app, local_port = serve(FakePipeline, hosted=False)
    wait_for(local_port, lambda s: s['warmup']['state'] == 'ready')
    assert upload(local_port, local_app.token, 'local.mp3', tmp_path / 'local_out')[0] == 201
    wait_for(
        local_port,
        lambda s: len(s['jobs']) == 1 and s['jobs'][0]['status'] == 'done',
    )
    assert release_calls == 0

    class FailOnSecondPipeline(FakePipeline):
        def run(self, source: Path, out_dir: Path, options: RunOptions, *, name: str,
                report: Callable[[str, str, dict[str, Any]], None]) -> RunResult:
            if len(self.ran) >= 1:
                raise RuntimeError('simulated failure')
            return super().run(source, out_dir, options, name=name, report=report)

    pipe = FailOnSecondPipeline()
    _hosted_app, hosted_port = serve(lambda: pipe, hosted=True)
    wait_for(hosted_port, lambda s: s['warmup']['state'] == 'ready')
    assert release_calls == 1

    sid, token, _body, _cookie = _open_hosted_session(hosted_port)

    def wait_hosted_jobs(count: int, expected_status: str, expected_releases: int) -> None:
        deadline = time.time() + 10
        while time.time() < deadline:
            _st, snapshot = call(
                hosted_port, 'GET', '/api/state', headers={'X-Session': sid}
            )
            jobs = snapshot['jobs']
            if len(jobs) == count and jobs[-1]['status'] == expected_status:
                if release_calls >= expected_releases:
                    return
                release_event.wait(0.2)
                if release_calls >= expected_releases:
                    return
            time.sleep(0.02)
        raise AssertionError(
            f'timed out waiting for status={expected_status}, calls={release_calls}'
        )

    release_event.clear()
    st_ok, _ = _hosted_upload(hosted_port, sid, token, 'ok.wav', data=wav_bytes, purposes='edit')
    assert st_ok == 201
    wait_hosted_jobs(1, 'done', 2)
    assert release_calls == 2

    release_event.clear()
    st_fail, _ = _hosted_upload(
        hosted_port, sid, token, 'fail.wav', data=wav_bytes, purposes='edit'
    )
    assert st_fail == 201
    wait_hosted_jobs(2, 'error', 3)
    assert release_calls == 3


def test_index_inlines_initial_state_and_mode_attrs(serve, tmp_path: Path) -> None:
    def _extract_bootstrap(page_bytes: bytes) -> tuple[str, dict[str, Any]]:
        html_text = page_bytes.decode('utf-8')
        assert '{{HTML_ATTRS}}' not in html_text
        assert '{{TOKEN}}' not in html_text
        assert '{{SESSION}}' not in html_text
        assert '{{INITIAL_STATE}}' not in html_text
        tag_m = re.search(r'<html\b([^>]*)>', html_text)
        assert tag_m is not None
        script_m = re.search(
            r'<script id="initial-state" type="application/json">(.*?)</script>',
            html_text,
            re.DOTALL,
        )
        assert script_m is not None
        raw_script = script_m.group(1)
        assert '</script' not in raw_script.lower()
        assert '<img' not in raw_script.lower()
        return tag_m.group(1), json.loads(raw_script)

    # 1. Local mode: no data-hosted or data-no-url, output_dir and url_downloads=True inline.
    local_app, local_port = serve(FakePipeline)
    local_app.output_dir = tmp_path / 'out</script><img src=x>&'
    st, local_page = call(port=local_port, method='GET', path='/')
    assert st == 200
    attrs_local, boot_local = _extract_bootstrap(local_page)
    assert 'data-hosted="1"' not in attrs_local
    assert 'data-no-url="1"' not in attrs_local
    assert boot_local['hosted'] is False
    assert boot_local['offline'] is False
    assert boot_local['url_downloads'] is True
    assert boot_local['output_dir'] == str(local_app.output_dir)

    # XSS check on CSS + JS bootstrap as well: verify app.css has first-paint hiding rules.
    css_st, css_body = call(local_port, 'GET', '/app.css')
    assert css_st == 200
    css_text = css_body.decode('utf-8')
    assert ':root[data-hosted="1"] #pick-dir' in css_text
    assert ':root[data-hosted="1"] #out-row' in css_text
    assert ':root[data-no-url="1"] #url-row' in css_text

    # 2. Local --offline mode: sets data-no-url="1" without data-hosted="1".
    _off_app, off_port = serve(FakePipeline, offline=True)
    st_off, off_page = call(off_port, 'GET', '/')
    assert st_off == 200
    attrs_off, boot_off = _extract_bootstrap(off_page)
    assert 'data-hosted="1"' not in attrs_off
    assert 'data-no-url="1"' in attrs_off
    assert boot_off['hosted'] is False
    assert boot_off['offline'] is True
    assert boot_off['url_downloads'] is False

    # 3. Hosted mode (with donate QR assets): sets both data-hosted="1" and data-no-url="1".
    donate_dir = tmp_path / 'donate'
    donate_dir.mkdir()
    (donate_dir / 'wechat.png').write_bytes(b'\x89PNG\r\n\x1a\nwechat')
    (donate_dir / 'alipay.jpg').write_bytes(b'\xff\xd8\xffalipay')
    hosted_app, hosted_port = serve(FakePipeline, hosted=True, donate_dir=donate_dir)
    _sid, _tok, hosted_page, _cookie = _open_hosted_session(hosted_port)
    attrs_hosted, boot_hosted = _extract_bootstrap(hosted_page)
    assert 'data-hosted="1"' in attrs_hosted
    assert 'data-no-url="1"' in attrs_hosted
    assert boot_hosted['hosted'] is True
    assert boot_hosted['url_downloads'] is False
    assert boot_hosted['output_dir'] == ''
    assert boot_hosted['donate'] == ['wechat', 'alipay']
    assert boot_hosted['max_upload_bytes'] == hosted_app.max_upload_bytes
    assert boot_hosted['max_duration_seconds'] == hosted_app.max_duration_seconds


def test_revise_shift_validation_and_diff() -> None:
    from autodrum.web.revise import (
        _infer_subdivision,
        compute_revision_diff,
        initial_bars_from_prediction,
        validate_and_normalize_bars,
    )

    assert _infer_subdivision([0, 80, 160]) == 24
    assert _infer_subdivision([0, 400]) == 24
    assert _infer_subdivision([0, 240, 480]) == 16
    assert _infer_subdivision([0, 160, 320]) == 12
    assert _infer_subdivision([0, 60]) == 32

    raw_doc = {
        'quantized': {
            'score_bars': [
                {
                    'bar_index': 0,
                    'start_tick': 0,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 0.0,
                    'end_seconds': 2.0,
                    'events': [
                        {'bar_tick': 480, 'label': 'snare', 'source_time_seconds': 0.5},
                    ],
                },
                {
                    'bar_index': 1,
                    'start_tick': 1920,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 2.0,
                    'end_seconds': 4.0,
                    'events': [
                        {'bar_tick': 0, 'label': 'kick', 'source_time_seconds': 2.0},
                    ],
                },
            ]
        }
    }
    orig_bars = initial_bars_from_prediction(raw_doc)
    ev0_id = orig_bars[0]['events'][0]['id']

    # 1. Small 1/16 nudge (0.125s <= 0.35 * 0.5s): preserve source_time_seconds & count modified
    small_draft = json.loads(json.dumps(orig_bars))
    small_draft[0]['events'][0]['bar_tick'] = 600
    small_norm = validate_and_normalize_bars(small_draft, orig_bars)
    assert small_norm[0]['events'][0]['id'] == ev0_id
    assert small_norm[0]['events'][0]['source_time_seconds'] == pytest.approx(0.5)
    assert compute_revision_diff(orig_bars, small_norm, [], None)['modified'] == 1

    # 2. Cross-bar shift to identical bar_tick (bar 0:480 -> bar 1:480):
    #    clears stale source_time_seconds while still counting the bar move as modified
    cross_draft = json.loads(json.dumps(orig_bars))
    moved_ev = cross_draft[0]['events'].pop(0)
    cross_draft[1]['events'].append(moved_ev)
    cross_norm = validate_and_normalize_bars(cross_draft, orig_bars)
    moved_out = next(e for e in cross_norm[1]['events'] if e['id'] == ev0_id)
    assert moved_out['origin'] == 'model'
    assert moved_out['source_time_seconds'] is None
    assert compute_revision_diff(orig_bars, cross_norm, [], None)['modified'] == 1

    # 3. Sextuplet / 16th-triplet grid (subdivision=24, 80 ticks) is preserved on backend validation
    sext_draft = json.loads(json.dumps(orig_bars))
    sext_draft[0]['subdivision'] = 24
    sext_draft[0]['events'].extend(
        [
            {'bar_tick': 80, 'labels': ['snare']},
            {'bar_tick': 400, 'labels': ['tom_high_or_mid']},
        ]
    )
    sext_norm = validate_and_normalize_bars(sext_draft, orig_bars)
    assert sext_norm[0]['subdivision'] == 24
    assert [e['bar_tick'] for e in sext_norm[0]['events']] == [80, 400, 480]


def test_revise_js_keyboard_jump_range_select_and_shift() -> None:
    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    revise_js_path = (
        Path(__file__).resolve().parents[1]
        / 'src'
        / 'autodrum'
        / 'web'
        / 'static'
        / 'revise.js'
    )
    subprocess.run([node, '--check', str(revise_js_path)], check=True)

    rev_doc = {
        'title': 'Test',
        'original_title': 'Test',
        'byline': '',
        'original_byline': '',
        'name': 'test',
        'duration_seconds': 4.0,
        'system_breaks': None,
        'auto_system_breaks': [],
        'audio': {'mix': True, 'drums': True},
        'kit': [
            {
                'id': 'kick',
                'name_zh': '底鼓',
                'name_en': 'Kick',
                'key_hint': '1',
                'group': 'core',
                'allowFlam': False,
                'staff_step': 'F',
                'staff_octave': 4,
                'notehead': 'normal',
            },
            {
                'id': 'snare',
                'name_zh': '军鼓',
                'name_en': 'Snare',
                'key_hint': '2',
                'group': 'core',
                'allowFlam': True,
                'staff_step': 'C',
                'staff_octave': 5,
                'notehead': 'normal',
            },
            {
                'id': 'hihat_closed',
                'name_zh': '闭镲',
                'name_en': 'CHH',
                'key_hint': '3',
                'group': 'core',
                'allowFlam': False,
                'staff_step': 'G',
                'staff_octave': 5,
                'notehead': 'x',
            },
            {
                'id': 'hihat_open',
                'name_zh': '开镲',
                'name_en': 'OHH',
                'key_hint': '4',
                'group': 'core',
                'allowFlam': False,
                'staff_step': 'G',
                'staff_octave': 5,
                'notehead': 'x',
                'openMark': True,
            },
        ],
        'mutex_groups': [['hihat_closed', 'hihat_open']],
        'original_bars': [
            {
                'bar_index': 0,
                'bar_number': 1,
                'start_tick': 0,
                'duration_ticks': 1920,
                'start_seconds': 0.0,
                'end_seconds': 2.0,
                'subdivision': 16,
                'events': [
                    {
                        'id': 'e0',
                        'bar_tick': 0,
                        'labels': ['kick'],
                        'flam': False,
                        'velocity': 90,
                        'origin': 'model',
                        'source_time_seconds': 0.0,
                    },
                    {
                        'id': 'e1',
                        'bar_tick': 480,
                        'labels': ['hihat_open'],
                        'flam': False,
                        'velocity': 90,
                        'origin': 'model',
                        'source_time_seconds': 0.5,
                    },
                    {
                        'id': 'e2',
                        'bar_tick': 1800,
                        'labels': ['snare'],
                        'flam': False,
                        'velocity': 90,
                        'origin': 'model',
                        'source_time_seconds': 1.875,
                    },
                ],
            },
            {
                'bar_index': 1,
                'bar_number': 2,
                'start_tick': 1920,
                'duration_ticks': 1920,
                'start_seconds': 2.0,
                'end_seconds': 4.0,
                'subdivision': 16,
                'events': [
                    {
                        'id': 'e3',
                        'bar_tick': 0,
                        'labels': ['kick', 'hihat_closed'],
                        'flam': False,
                        'velocity': 90,
                        'origin': 'model',
                        'source_time_seconds': 2.0,
                    },
                    {
                        'id': 'e4',
                        'bar_tick': 120,
                        'labels': ['hihat_open'],
                        'flam': False,
                        'velocity': 90,
                        'origin': 'model',
                        'source_time_seconds': 2.125,
                    },
                    {
                        'id': 'e5',
                        'bar_tick': 480,
                        'labels': ['snare'],
                        'flam': False,
                        'velocity': 90,
                        'origin': 'model',
                        'source_time_seconds': 2.5,
                    },
                ],
            },
        ],
        'render': {
            'version': 'v1',
            'layout': {
                'pages': [{'page': 1, 'width': 840, 'height': 1188}],
                'measures': [
                    {
                        'bar_start': 0,
                        'bar_end': 1,
                        'page': 1,
                        'x': 40,
                        'y': 100,
                        'w': 360,
                        'h': 40,
                        'is_multirest': False,
                        'segments': [],
                    },
                    {
                        'bar_start': 1,
                        'bar_end': 2,
                        'page': 1,
                        'x': 400,
                        'y': 100,
                        'w': 360,
                        'h': 40,
                        'is_multirest': False,
                        'segments': [],
                    },
                ],
            },
        },
    }
    rev_doc['bars'] = json.loads(json.dumps(rev_doc['original_bars']))

    driver_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const reviseJsPath = process.argv[1];
const revDoc = JSON.parse(process.argv[2]);
const src = fs.readFileSync(reviseJsPath, 'utf8');

function makeClassList() {
  const set = new Set();
  return {
    add: (c) => set.add(c),
    remove: (c) => set.delete(c),
    toggle: (c, f) => {
      const next = f === undefined ? !set.has(c) : Boolean(f);
      if (next) set.add(c); else set.delete(c);
    },
    contains: (c) => set.has(c),
  };
}

function makeEl(tag = 'div', id = '') {
  const listeners = new Map();
  const attrs = new Map();
  const el = {
    tagName: tag.toUpperCase(),
    id,
    children: [],
    parentElement: null,
    style: { setProperty() {} },
    dataset: {},
    hidden: false,
    disabled: false,
    value: '',
    textContent: '',
    innerHTML: '',
    title: '',
    alt: '',
    src: '',
    draggable: false,
    paused: true,
    ended: false,
    currentTime: 0,
    duration: 4,
    playbackRate: 1,
    scrollTop: 0,
    scrollLeft: 0,
    scrollHeight: 1000,
    clientHeight: 800,
    clientWidth: 840,
    clientLeft: 0,
    clientTop: 0,
    isConnected: true,
    classList: makeClassList(),
    setAttribute: (k, v) => attrs.set(k, String(v)),
    getAttribute: (k) => attrs.get(k) ?? null,
    append: (...nodes) => {
      for (const n of nodes) {
        if (n && typeof n === 'object') { n.parentElement = el; el.children.push(n); }
      }
    },
    appendChild: (n) => {
      if (n && typeof n === 'object') { n.parentElement = el; el.children.push(n); }
      return n;
    },
    replaceChildren: (...nodes) => { el.children = []; el.append(...nodes); },
    remove: () => {},
    focus: () => {},
    blur: () => {},
    select: () => {},
    scrollTo: () => {},
    closest: () => null,
    getBoundingClientRect: () => ({ left: 0, top: 0, bottom: 100, width: 840, height: 100 }),
    createSVGPoint: () => {
      const pt = { x: 0, y: 0, matrixTransform: () => ({ x: pt.x, y: pt.y }) };
      return pt;
    },
    getScreenCTM: () => ({ inverse: () => ({}) }),
    querySelectorAll: () => [],
    addEventListener: (type, fn) => {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent: (type, ev) => {
      for (const fn of listeners.get(type) || []) fn(ev);
    },
    click: () => {
      for (const fn of listeners.get('click') || []) {
        fn({ preventDefault() {}, stopPropagation() {} });
      }
    },
  };
  return el;
}

const byId = new Map();
function getEl(id) {
  if (!byId.has(id)) {
    const el = makeEl(id.startsWith('audio-') ? 'audio' : 'div', id);
    if (id === 'export-modal' || id === 'guide-modal' || id === 'batch-bar' || id === 'notice') {
      el.hidden = true;
    }
    byId.set(id, el);
  }
  return byId.get(id);
}

const viewer = getEl('viewer');
const pages = getEl('pages');
pages.parentElement = viewer;
viewer.children.push(pages);

const docListeners = new Map();
const fakeDoc = {
  documentElement: {
    dataset: {},
    style: { setProperty() {} },
    clientHeight: 800,
    scrollTop: 0,
    scrollHeight: 1000,
  },
  body: { classList: makeClassList(), appendChild() {} },
  title: '',
  getElementById: getEl,
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  querySelector: (sel) => {
    if (sel === 'meta[name=token]') return { content: 'tok' };
    if (sel === 'meta[name=session]') return { content: 'sess' };
    if (sel === 'meta[name=job-id]') return { content: 'job1' };
    return null;
  },
  querySelectorAll: () => [],
  addEventListener: (type, fn) => {
    if (!docListeners.has(type)) docListeners.set(type, []);
    docListeners.get(type).push(fn);
  },
  execCommand: () => false,
};

const ctx = vm.createContext({
  console,
  Math,
  JSON,
  Set,
  Map,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Promise,
  document: fakeDoc,
  navigator: { platform: 'MacIntel', language: 'en-US' },
  localStorage: { getItem: () => null, setItem: () => {} },
  Image: class { set src(_v) { if (this.onload) this.onload(); } },
  fetch: async (path) => ({
    ok: true,
    status: 200,
    json: async () => (String(path).endsWith('/batch') ? {} : JSON.parse(JSON.stringify(revDoc))),
  }),
  innerHeight: 800,
  scrollY: 0,
  pageYOffset: 0,
  addEventListener: () => {},
  scrollTo: () => {},
  setTimeout: () => 1,
  clearTimeout: () => {},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {},
  matchMedia: null,
});
ctx.window = ctx;
ctx.globalThis = ctx;

const wrapped = `${src}\n;globalThis.__api = {
  state: () => ({
    rev, selected, selectedOnsets, selectionAnchor, selectionFocus, activeSubdiv,
    undoLen: undoStack.length,
  }),
  setSubdiv: (v) => { activeSubdiv = v; },
  select: (b, t) => selectSlot(b, t),
  measure: (b) => measureByBar[b],
};`;
vm.runInContext(wrapped, ctx);

function key(k, opts = {}) {
  let prevented = false;
  const ev = {
    key: k,
    code: opts.code || k,
    altKey: Boolean(opts.altKey),
    shiftKey: Boolean(opts.shiftKey),
    metaKey: Boolean(opts.metaKey),
    ctrlKey: Boolean(opts.ctrlKey),
    target: { tagName: 'BODY' },
    preventDefault: () => { prevented = true; },
  };
  for (const fn of docListeners.get('keydown') || []) fn(ev);
  return prevented;
}

function clickMeasure(barIdx, tick, { shiftKey = false } = {}) {
  const m = ctx.__api.measure(barIdx);
  const hud = pages.children[0].children[1];
  const hit = hud.children[1].children[barIdx];
  const x = m.x + m.w * (0.08 + 0.88 * (tick / 1920));
  hit.dispatchEvent('click', {
    clientX: x,
    clientY: m.y + m.h * 0.5,
    shiftKey,
    preventDefault() {},
    stopPropagation() {},
  });
}

const st = () => JSON.parse(JSON.stringify(ctx.__api.state()));

(async () => {
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  let s = st();
  assert.deepStrictEqual([s.selected.barIndex, s.selected.bar_tick], [0, 0]);
  const flamKids = getEl('drum-flam-btn').children;
  assert.strictEqual(flamKids.length, 2);
  assert.strictEqual(flamKids[0].textContent, 'Flam');
  assert.strictEqual(flamKids[1].textContent, 'F');
  assert.strictEqual(flamKids[1].className, 'drum-key');

  // Cmd/Ctrl+Right jumps adjacent onsets across bars
  key('ArrowRight', { metaKey: true });
  s = st();
  assert.deepStrictEqual([s.selected.barIndex, s.selected.bar_tick], [0, 480]);
  key('ArrowRight', { ctrlKey: true });
  key('ArrowRight', { metaKey: true });
  s = st();
  assert.deepStrictEqual([s.selected.barIndex, s.selected.bar_tick], [1, 0]);

  // Shift+Left/Right extends, shrinks, and flips anchor smoothly
  key('ArrowRight', { shiftKey: true });
  s = st();
  assert.deepStrictEqual(
    s.selectedOnsets,
    [{ barIndex: 1, bar_tick: 0 }, { barIndex: 1, bar_tick: 120 }],
  );
  key('ArrowLeft', { shiftKey: true });
  s = st();
  assert.strictEqual(s.selectedOnsets.length, 0);
  assert.deepStrictEqual([s.selected.barIndex, s.selected.bar_tick], [1, 0]);
  key('ArrowLeft', { shiftKey: true });
  s = st();
  assert.deepStrictEqual(
    s.selectedOnsets,
    [{ barIndex: 0, bar_tick: 1800 }, { barIndex: 1, bar_tick: 0 }],
  );

  // Plain Right from range moves outward from right edge and collapses multi-selection
  key('ArrowRight');
  s = st();
  assert.strictEqual(s.selectedOnsets.length, 0);
  assert.deepStrictEqual([s.selected.barIndex, s.selected.bar_tick], [1, 120]);

  // Alt+Left on empty slot is a clean no-op
  ctx.__api.select(0, 240);
  assert.strictEqual(key('ArrowLeft', { altKey: true }), true);
  assert.strictEqual(st().undoLen, 0);

  // Shift+Right from empty slot snaps to next onset without empty multi-select
  key('ArrowRight', { shiftKey: true });
  s = st();
  assert.strictEqual(s.selectedOnsets.length, 0);
  assert.deepStrictEqual([s.selected.barIndex, s.selected.bar_tick], [0, 480]);

  // Boundary no-op: Alt+Left at bar 0 tick 0
  ctx.__api.select(0, 0);
  key('ArrowLeft', { altKey: true });
  assert.strictEqual(st().undoLen, 0);

  // Multi-select cross-bar shift: select (0, 1800) + (1, 0) + (1, 120) -> Alt+Right
  ctx.__api.select(0, 1800);
  key('ArrowRight', { shiftKey: true });
  key('ArrowRight', { shiftKey: true });
  s = st();
  assert.strictEqual(s.selectedOnsets.length, 3);
  key('ArrowRight', { altKey: true });
  s = st();
  assert.deepStrictEqual(s.selectedOnsets, [
    { barIndex: 1, bar_tick: 0 },
    { barIndex: 1, bar_tick: 120 },
    { barIndex: 1, bar_tick: 240 },
  ]);
  assert.deepStrictEqual(
    s.rev.bars[0].events.map((e) => e.bar_tick),
    [0, 480],
  );
  assert.deepStrictEqual(
    s.rev.bars[1].events.map((e) => [e.bar_tick, e.labels]),
    [
      [0, ['snare']],
      [120, ['kick', 'hihat_closed']],
      [240, ['hihat_open']],
      [480, ['snare']],
    ],
  );

  // Cmd+Z restores exact pre-shift events and multi-selection
  key('z', { metaKey: true });
  s = st();
  assert.deepStrictEqual(s.rev.bars[0].events.map((e) => e.bar_tick), [0, 480, 1800]);
  assert.deepStrictEqual(s.rev.bars[1].events.map((e) => e.bar_tick), [0, 120, 480]);
  assert.deepStrictEqual(s.selectedOnsets, [
    { barIndex: 0, bar_tick: 1800 },
    { barIndex: 1, bar_tick: 0 },
    { barIndex: 1, bar_tick: 120 },
  ]);

  // Single-column mutex-safe merge: move (1, 120) onto (1, 0)
  ctx.__api.select(1, 120);
  key('ArrowLeft', { altKey: true });
  s = st();
  assert.deepStrictEqual([s.selected.barIndex, s.selected.bar_tick], [1, 0]);
  assert.deepStrictEqual(s.rev.bars[1].events[0].labels, ['kick', 'hihat_open']);

  // Single off-grid snap shift: move from 120 in 12-subdiv (160) then nudge in 16-subdiv (120)
  key('z', { metaKey: true });
  ctx.__api.setSubdiv(12);
  ctx.__api.select(1, 120);
  key('ArrowRight', { altKey: true });
  assert.strictEqual(st().selected.bar_tick, 160);
  ctx.__api.setSubdiv(16);
  key('ArrowLeft', { altKey: true });
  assert.strictEqual(st().selected.bar_tick, 120);

  // Comma / Period aliases (ASCII, Chinese IME ，/。, Shift </>, macOS Option ≤/≥, Ctrl+,/.)
  ctx.__api.select(0, 0);
  key('。', { code: 'Period' });
  assert.strictEqual(st().selected.bar_tick, 120);
  key('，', { code: 'Comma' });
  assert.strictEqual(st().selected.bar_tick, 0);

  key('.', { code: 'Period', ctrlKey: true });
  assert.strictEqual(st().selected.bar_tick, 480);
  key('>', { code: 'Period', shiftKey: true });
  key('>', { code: 'Period', shiftKey: true });
  assert.deepStrictEqual(st().selectedOnsets, [
    { barIndex: 0, bar_tick: 480 },
    { barIndex: 0, bar_tick: 1800 },
    { barIndex: 1, bar_tick: 0 },
  ]);
  key('<', { code: 'Comma', shiftKey: true });
  assert.deepStrictEqual(st().selectedOnsets, [
    { barIndex: 0, bar_tick: 480 },
    { barIndex: 0, bar_tick: 1800 },
  ]);
  key('≥', { code: 'Period', altKey: true });
  assert.deepStrictEqual(st().selectedOnsets, [
    { barIndex: 0, bar_tick: 600 },
    { barIndex: 1, bar_tick: 0 },
  ]);
  key('≤', { code: 'Comma', altKey: true });
  assert.deepStrictEqual(st().selectedOnsets, [
    { barIndex: 0, bar_tick: 480 },
    { barIndex: 0, bar_tick: 1800 },
  ]);
  key(',', { code: 'Comma', ctrlKey: true });
  assert.deepStrictEqual([st().selected.barIndex, st().selected.bar_tick], [0, 0]);
  key('z', { metaKey: true });
  key('z', { metaKey: true });
  assert.deepStrictEqual(st().rev.bars[1].events.map((e) => e.bar_tick), [0, 120, 480]);

  // Shift+Click multi-selects only the clicked hits (without filling notes in between)
  clickMeasure(0, 0);
  clickMeasure(1, 120, { shiftKey: true });
  assert.deepStrictEqual(st().selectedOnsets, [
    { barIndex: 0, bar_tick: 0 },
    { barIndex: 1, bar_tick: 120 },
  ]);

  // Add another non-adjacent hit (0, 1800)
  clickMeasure(0, 1800, { shiftKey: true });
  assert.deepStrictEqual(st().selectedOnsets, [
    { barIndex: 0, bar_tick: 0 },
    { barIndex: 0, bar_tick: 1800 },
    { barIndex: 1, bar_tick: 120 },
  ]);

  // Shift+Click empty slot leaves selection untouched
  clickMeasure(0, 240, { shiftKey: true });
  assert.deepStrictEqual(st().selectedOnsets, [
    { barIndex: 0, bar_tick: 0 },
    { barIndex: 0, bar_tick: 1800 },
    { barIndex: 1, bar_tick: 120 },
  ]);

  // Shift+Click already-selected (1, 120) toggles it off cleanly
  clickMeasure(1, 120, { shiftKey: true });
  assert.deepStrictEqual(st().selectedOnsets, [
    { barIndex: 0, bar_tick: 0 },
    { barIndex: 0, bar_tick: 1800 },
  ]);

  // Alt+Right shifts ONLY non-contiguous [(0, 0), (0, 1800)], leaving (0, 480) untouched
  key('ArrowRight', { altKey: true });
  s = st();
  assert.deepStrictEqual(s.selectedOnsets, [
    { barIndex: 0, bar_tick: 120 },
    { barIndex: 1, bar_tick: 0 },
  ]);
  assert.deepStrictEqual(s.rev.bars[0].events.map((e) => e.bar_tick), [120, 480]);
  assert.deepStrictEqual(
    s.rev.bars[1].events[0].labels,
    ['kick', 'snare', 'hihat_closed'],
  );

  // Undo restores non-contiguous selection and events, then Shift+Click collapses to single (0, 0)
  key('z', { metaKey: true });
  clickMeasure(0, 1800, { shiftKey: true });
  s = st();
  assert.strictEqual(s.selectedOnsets.length, 0);
  assert.deepStrictEqual([s.selected.barIndex, s.selected.bar_tick], [0, 0]);

  // Multi-select off-grid snap in triplet grid (step=160) matches shifting each note individually:
  // (0, 1800) -> 1760 and (1, 120) -> 0 (merges onto (1, 0))
  ctx.__api.setSubdiv(12);
  clickMeasure(0, 1800);
  clickMeasure(1, 120, { shiftKey: true });
  key('ArrowLeft', { altKey: true });
  s = st();
  assert.deepStrictEqual(s.selectedOnsets, [
    { barIndex: 0, bar_tick: 1760 },
    { barIndex: 1, bar_tick: 0 },
  ]);
  assert.ok(s.rev.bars[0].events.some((e) => e.bar_tick === 1760));
  assert.strictEqual(s.rev.bars[1].events.some((e) => e.bar_tick === 120), false);
  key('z', { metaKey: true });

  // Two closely-spaced selected hits snapping onto the same slot merge cleanly without duplicates:
  // in triplet grid (step=160), both (1, 0) and (1, 120) snap right to (1, 160)
  ctx.__api.setSubdiv(12);
  clickMeasure(1, 0);
  clickMeasure(1, 120, { shiftKey: true });
  key('ArrowRight', { altKey: true });
  s = st();
  assert.strictEqual(s.selectedOnsets.length, 0);
  assert.deepStrictEqual([s.selected.barIndex, s.selected.bar_tick], [1, 160]);
  assert.deepStrictEqual(
    s.rev.bars[1].events.map((e) => e.bar_tick),
    [160, 480],
  );
  assert.deepStrictEqual(
    s.rev.bars[1].events[0].labels,
    ['kick', 'hihat_open'],
  );
  key('z', { metaKey: true });

  // Sextuplet grid (subdivision=24, step=80): step from 0 -> 80, off-grid nudge 120 -> 160 / 80,
  // and backward bar wrap lands on 1840 (last 80-tick slot in 1920-tick bar)
  ctx.__api.setSubdiv(24);
  ctx.__api.select(0, 0);
  key('ArrowRight');
  assert.strictEqual(st().selected.bar_tick, 80);
  ctx.__api.select(1, 120);
  key('ArrowRight', { altKey: true });
  assert.strictEqual(st().selected.bar_tick, 160);
  key('ArrowLeft', { altKey: true });
  assert.strictEqual(st().selected.bar_tick, 80);
  key('z', { metaKey: true });
  key('z', { metaKey: true });
  ctx.__api.select(1, 0);
  key('ArrowLeft');
  assert.deepStrictEqual([st().selected.barIndex, st().selected.bar_tick], [0, 1840]);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    html_src = (revise_js_path.parent / 'revise.html').read_text(encoding='utf-8')
    assert re.findall(r'data-subdiv="(\d+)"', html_src) == ['16', '32', '12', '24']
    subprocess.run(
        [node, '-e', driver_js, str(revise_js_path), json.dumps(rev_doc)],
        check=True,
    )


def test_upload_contrib_zip_retries_transient_ssl_eof_and_formats_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import ssl
    import urllib.error
    import urllib.request

    from autodrum.web.revise import ContribUploadError, upload_contrib_zip

    zip_path = tmp_path / 'sample.zip'
    zip_path.write_bytes(b'PK\x05\x06' + b'\x00' * 18)
    meta = {'version': '0.1.0', 'title': 'Song', 'audio_sha256': 'a' * 64}

    # 1. Transient SSLEOFError on first two attempts succeeds on 3rd try with Connection: close
    attempts: list[dict[str, str]] = []

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    def flaky_urlopen(req: Any, **_kwargs: Any) -> _FakeResp:
        attempts.append({k.lower(): v for k, v in req.header_items()})
        if len(attempts) <= 2:
            raise ssl.SSLEOFError(
                1,
                '[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol '
                '(_ssl.c:1010)',
            )
        return _FakeResp(json.dumps({'ok': True, 'id': 'sub-123', 'bytes': 22}).encode('utf-8'))

    monkeypatch.setattr(urllib.request, 'urlopen', flaky_urlopen)
    receipt = upload_contrib_zip(
        zip_path,
        size_bytes=zip_path.stat().st_size,
        sha256_hex='b' * 64,
        upload_meta=meta,
        endpoint='https://example.invalid/v1/contrib',
        retry_backoff=0.0,
    )
    assert receipt['id'] == 'sub-123'
    assert len(attempts) == 3
    assert attempts[0].get('connection') == 'close'

    # 2. Exhausted transient SSL EOF formats a clean, cause-explaining error (no _ssl.c noise)
    def always_eof(*_args: Any, **_kwargs: Any) -> Any:
        raise urllib.error.URLError(
            ssl.SSLEOFError(
                1,
                '[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol '
                '(_ssl.c:1010)',
            )
        )

    monkeypatch.setattr(urllib.request, 'urlopen', always_eof)
    with pytest.raises(ContribUploadError) as eof_exc:
        upload_contrib_zip(
            zip_path,
            size_bytes=zip_path.stat().st_size,
            sha256_hex='b' * 64,
            upload_meta=meta,
            endpoint='https://example.invalid/v1/contrib',
            max_retries=1,
            retry_backoff=0.0,
        )
    assert eof_exc.value.status == 502
    assert 'TLS connection was closed unexpectedly' in str(eof_exc.value)
    assert '_ssl.c' not in str(eof_exc.value)

    # 3. 429 HTTPError is never retried and preserves server JSON error text
    calls_429 = 0

    def rate_limit_urlopen(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls_429
        calls_429 += 1
        raise urllib.error.HTTPError(
            'https://example.invalid/v1/contrib',
            429,
            'Too Many Requests',
            hdrs={},
            fp=io.BytesIO(json.dumps({'error': 'Too many uploads'}).encode('utf-8')),
        )

    monkeypatch.setattr(urllib.request, 'urlopen', rate_limit_urlopen)
    with pytest.raises(ContribUploadError) as rate_exc:
        upload_contrib_zip(
            zip_path,
            size_bytes=zip_path.stat().st_size,
            sha256_hex='b' * 64,
            upload_meta=meta,
            endpoint='https://example.invalid/v1/contrib',
            max_retries=2,
            retry_backoff=0.0,
        )
    assert calls_429 == 1
    assert rate_exc.value.status == 429
    assert 'Too many uploads' in str(rate_exc.value)

    # 4. SSL certificate verification errors are not retried and explain proxy/clock check
    calls_cert = 0

    def cert_fail_urlopen(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls_cert
        calls_cert += 1
        raise ssl.SSLCertVerificationError(1, 'certificate verify failed (_ssl.c:1010)')

    monkeypatch.setattr(urllib.request, 'urlopen', cert_fail_urlopen)
    with pytest.raises(ContribUploadError) as cert_exc:
        upload_contrib_zip(
            zip_path,
            size_bytes=zip_path.stat().st_size,
            sha256_hex='b' * 64,
            upload_meta=meta,
            endpoint='https://example.invalid/v1/contrib',
            max_retries=2,
            retry_backoff=0.0,
        )
    assert calls_cert == 1
    assert 'TLS certificate verification failed' in str(cert_exc.value)

    # 5. Timeout errors are never retried across multiple rounds
    for timeout_err in (
        TimeoutError('timed out'),
        urllib.error.URLError(TimeoutError('The read operation timed out')),
        ssl.SSLError('The read operation timed out'),
    ):
        calls_timeout = 0

        def timeout_fail_urlopen(
            *_args: Any, _err: BaseException = timeout_err, **_kwargs: Any
        ) -> Any:
            nonlocal calls_timeout
            calls_timeout += 1
            raise _err

        monkeypatch.setattr(urllib.request, 'urlopen', timeout_fail_urlopen)
        with pytest.raises(ContribUploadError) as timeout_exc:
            upload_contrib_zip(
                zip_path,
                size_bytes=zip_path.stat().st_size,
                sha256_hex='b' * 64,
                upload_meta=meta,
                endpoint='https://example.invalid/v1/contrib',
                max_retries=2,
                retry_backoff=0.0,
            )
        assert calls_timeout == 1
        assert timeout_exc.value.status == 502
        assert 'connection timed out' in str(timeout_exc.value)

    # 6. Streaming progress callback reports chunked upload bytes, retry reset, and finalizing
    prog_zip = tmp_path / 'progress.zip'
    prog_payload = b'PK\x03\x04' + (b'x' * 300_000)
    prog_zip.write_bytes(prog_payload)
    prog_events: list[tuple[int, int, str, int]] = []
    prog_attempt = 0

    def chunked_urlopen(req: Any, **_kwargs: Any) -> _FakeResp:
        nonlocal prog_attempt
        prog_attempt += 1
        if prog_attempt == 1:
            req.data.read(65_536)
            req.data.read(65_536)
            raise ssl.SSLEOFError(1, 'eof occurred (_ssl.c:1010)')
        while req.data.read(65_536):
            pass
        return _FakeResp(
            json.dumps({'ok': True, 'id': 'sub-prog', 'bytes': len(prog_payload)}).encode('utf-8')
        )

    monkeypatch.setattr(urllib.request, 'urlopen', chunked_urlopen)
    prog_res = upload_contrib_zip(
        prog_zip,
        size_bytes=len(prog_payload),
        sha256_hex='c' * 64,
        upload_meta=meta,
        endpoint='https://example.invalid/v1/contrib',
        max_retries=1,
        retry_backoff=0.0,
        on_progress=lambda sent, tot, ph, att: prog_events.append((sent, tot, ph, att)),
    )
    assert prog_res['id'] == 'sub-prog'
    att1 = [ev for ev in prog_events if ev[3] == 1]
    att2 = [ev for ev in prog_events if ev[3] == 2]
    assert att1[0] == (0, len(prog_payload), 'uploading', 1)
    assert any(ev[0] > 0 for ev in att1)
    assert att2[0] == (0, len(prog_payload), 'uploading', 2)
    assert att2[-1] == (len(prog_payload), len(prog_payload), 'finalizing', 2)
    att2_up = [ev[0] for ev in att2 if ev[2] == 'uploading']
    assert att2_up == sorted(att2_up) and att2_up[-1] == len(prog_payload)


def test_web_error_formatting_and_modal_partial_success(
    serve: Callable[..., tuple[App, int]],
) -> None:
    import urllib.request

    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    static_dir = Path(__file__).resolve().parents[1] / 'src' / 'autodrum' / 'web' / 'static'
    errors_js_path = static_dir / 'errors.js'
    app_js_path = static_dir / 'app.js'
    revise_js_path = static_dir / 'revise.js'
    revise_html = (static_dir / 'revise.html').read_text(encoding='utf-8')
    assert revise_html.index('/errors.js') < revise_html.index('/revise.js')
    assert 'id="guide-btn"' in revise_html and 'id="guide-modal"' in revise_html

    subprocess.run(
        [node, '--check', str(errors_js_path), str(app_js_path), str(revise_js_path)],
        check=True,
    )

    _app, port = serve(lambda: FakePipeline())
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/') as resp:
        index_html = resp.read().decode('utf-8')
    assert index_html.index('/errors.js') < index_html.index('/app.js')
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/errors.js') as resp:
        assert resp.status == 200
        assert 'AutoDrumErrors' in resp.read().decode('utf-8')

    rev_doc = {
        'title': 'Test',
        'original_title': 'Test',
        'byline': '',
        'original_byline': '',
        'name': 'test',
        'duration_seconds': 2.0,
        'system_breaks': None,
        'auto_system_breaks': [],
        'audio': {'mix': False, 'drums': False},
        'kit': [
            {
                'id': 'kick',
                'name_zh': '底鼓',
                'name_en': 'Kick',
                'key_hint': '1',
                'group': 'core',
                'allowFlam': False,
                'staff_step': 'F',
                'staff_octave': 4,
                'notehead': 'normal',
            },
        ],
        'mutex_groups': [],
        'original_bars': [
            {
                'bar_index': 0,
                'bar_number': 1,
                'start_tick': 0,
                'duration_ticks': 1920,
                'start_seconds': 0.0,
                'end_seconds': 2.0,
                'subdivision': 16,
                'events': [],
            },
        ],
        'bars': [
            {
                'bar_index': 0,
                'bar_number': 1,
                'start_tick': 0,
                'duration_ticks': 1920,
                'start_seconds': 0.0,
                'end_seconds': 2.0,
                'subdivision': 16,
                'events': [],
            },
        ],
        'render': {'version': 'v1', 'layout': {'pages': [], 'measures': []}},
        'out_dir': '/tmp/out',
        'hosted': False,
        'purposes': ['read'],
    }

    driver_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const errorsSrc = fs.readFileSync(process.argv[1], 'utf8');
const reviseSrc = fs.readFileSync(process.argv[2], 'utf8');
const revDoc = JSON.parse(process.argv[3]);

// 1. Test AutoDrumErrors.formatError across key failure classes in zh & en
const errCtx = vm.createContext({ console, globalThis: {} });
errCtx.window = errCtx;
errCtx.globalThis = errCtx;
vm.runInContext(errorsSrc, errCtx);
const { formatError } = errCtx.AutoDrumErrors;

const sslRaw = (
  'Contribution upload failed: [SSL: UNEXPECTED_EOF_WHILE_READING] '
  + 'EOF occurred in violation of protocol (_ssl.c:1010)'
);
const sslZh = formatError(sslRaw, { lang: 'zh', status: 502, context: 'contrib' });
assert.ok(sslZh.includes('贡献包上传失败') && sslZh.includes('TLS'), sslZh);
assert.ok(!sslZh.includes('_ssl.c'), sslZh);
const sslEn = formatError(sslRaw, { lang: 'en', status: 502, context: 'contrib' });
assert.ok(sslEn.includes('TLS connection dropped'), sslEn);
assert.ok(!sslEn.includes('_ssl.c'), sslEn);

assert.ok(
  formatError('TypeError: Failed to fetch', { lang: 'zh' }).includes('无法连接到 AutoDrum'),
);
assert.ok(
  formatError('Failed to fetch', { lang: 'en' }).includes('Could not reach AutoDrum'),
);
assert.ok(
  formatError('Contribution upload is disabled in offline mode', { lang: 'zh' })
    .includes('离线模式'),
);
assert.ok(
  formatError('Too many uploads', { lang: 'zh', status: 429, context: 'contrib' })
    .includes('限流'),
);
assert.ok(
  formatError('file too large (max 30 MB)', { lang: 'zh', status: 400 }).includes('30 MB'),
);
assert.ok(
  formatError('audio too long (650s; max 420s)', { lang: 'zh' }).includes('7 分钟'),
);
assert.ok(
  formatError('YouTube blocked automated access ("confirm you\'re not a bot")', { lang: 'zh' })
    .includes('YouTube'),
);
assert.ok(
  formatError(
    'MuseScore rendering failed: font missing; the MusicXML was kept instead',
    { lang: 'zh' },
  ).includes('MusicXML'),
);
const modelsZh = formatError(
  'models failed to load: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed (_ssl.c:1010)',
  { lang: 'zh' },
);
assert.ok(
  modelsZh.includes('依赖模型加载失败')
    && modelsZh.includes('证书')
    && !modelsZh.includes('_ssl.c'),
  modelsZh,
);

const customZh = formatError('weird crash (_ssl.c:999)', { lang: 'zh', context: 'draft' });
assert.ok(
  customZh.startsWith('保存修订失败：')
    && customZh.includes('weird crash')
    && !customZh.includes('_ssl.c'),
  customZh,
);

// Chinese HTTP error strings remain idempotent on second formatError pass
const http502Zh = formatError('Bad Gateway', { lang: 'zh', status: 502, context: 'contrib' });
assert.strictEqual(formatError(http502Zh, { lang: 'zh', context: 'contrib' }), http502Zh);

// Windows 10053 ConnectionAbortedError (both friendly backend text and raw Errno string)
const winAbortCleanZh = formatError(
  'Contribution upload failed: connection was reset or aborted by the network or proxy '
    + '(please try again)',
  { lang: 'zh', status: 502, context: 'contrib' },
);
assert.ok(
  winAbortCleanZh.includes('贡献包上传失败') && winAbortCleanZh.includes('中断'),
  winAbortCleanZh,
);
const winAbortRawZh = formatError(
  'Contribution upload failed: [Errno 10053] 你的主机中的软件中止了一个已建立的连接。',
  { lang: 'zh', status: 502, context: 'contrib' },
);
assert.ok(
  winAbortRawZh.includes('贡献包上传失败') && !winAbortRawZh.includes('10053'),
  winAbortRawZh,
);
const winAbortEn = formatError(
  '[Errno 10053] Software caused connection abort',
  { lang: 'en', status: 502, context: 'contrib' },
);
assert.ok(winAbortEn.includes('reset or aborted') && !winAbortEn.includes('10053'), winAbortEn);

// 2. Test runUnifiedExport keeps local score result visible when contrib upload fails
function makeClassList() {
  const set = new Set();
  return {
    add: (c) => set.add(c),
    remove: (c) => set.delete(c),
    toggle: (c, f) => {
      const next = f === undefined ? !set.has(c) : Boolean(f);
      if (next) set.add(c); else set.delete(c);
    },
    contains: (c) => set.has(c),
  };
}
function makeEl(id = '') {
  return {
    id,
    children: [],
    hidden: false,
    disabled: false,
    checked: false,
    value: '',
    textContent: '',
    innerHTML: '',
    style: { setProperty() {} },
    dataset: {},
    classList: makeClassList(),
    setAttribute() {},
    append(...nodes) { this.children.push(...nodes); },
    appendChild(n) { this.children.push(n); return n; },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    addEventListener() {},
    querySelectorAll: () => [],
  };
}
const byId = new Map();
function getEl(id) {
  if (!byId.has(id)) byId.set(id, makeEl(id));
  return byId.get(id);
}
const readCb = makeEl('cb-read');
readCb.name = 'export-purpose';
readCb.value = 'read';
readCb.checked = true;
getEl('export-contrib-cb').checked = true;
getEl('contrib-all-verified-cb').checked = true;
getEl('contrib-user').value = 'tester';
getEl('export-modal').hidden = true;
getEl('guide-modal').hidden = true;

const fakeDoc = {
  documentElement: {
    dataset: {},
    style: { setProperty() {} },
    clientHeight: 800,
    scrollTop: 0,
    scrollHeight: 1000,
  },
  body: { classList: makeClassList(), appendChild() {}, append() {} },
  title: '',
  getElementById: getEl,
  createElement: () => makeEl(),
  createElementNS: () => makeEl(),
  querySelector: (sel) => {
    if (sel === 'meta[name=token]') return { content: 'tok' };
    if (sel === 'meta[name=session]') return { content: 'sess' };
    if (sel === 'meta[name=job-id]') return { content: 'job1' };
    return null;
  },
  querySelectorAll: (sel) => (sel === 'input[name="export-purpose"]:checked' ? [readCb] : []),
  addEventListener() {},
};
const ctx = vm.createContext({
  console,
  Math,
  JSON,
  Set,
  Map,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Promise,
  Error,
  document: fakeDoc,
  navigator: { platform: 'MacIntel', language: 'zh-CN' },
  localStorage: { getItem: () => null, setItem: () => {} },
  Image: class { set src(_v) { if (this.onload) this.onload(); } },
  fetch: async (path) => {
    const url = String(path);
    if (url.endsWith('/batch')) return { ok: true, status: 200, json: async () => ({}) };
    if (url.endsWith('/engrave')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({ purposes: ['read'], path: '/tmp/out/song.pdf', warning: '' }),
      };
    }
    if (url.endsWith('/contrib')) {
      return {
        ok: false,
        status: 502,
        statusText: 'Bad Gateway',
        json: async () => ({ error: sslRaw }),
      };
    }
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(revDoc)) };
  },
  innerHeight: 800,
  scrollY: 0,
  pageYOffset: 0,
  addEventListener() {},
  scrollTo() {},
  setTimeout: () => 1,
  clearTimeout() {},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame() {},
  matchMedia: null,
  TextDecoder,
});
ctx.window = ctx;
ctx.globalThis = ctx;

vm.runInContext(errorsSrc, ctx);
vm.runInContext(
  `${reviseSrc}\n;globalThis.__runExport = () => runUnifiedExport();`
  + 'globalThis.__openGuide = () => openGuideModal();'
  + 'globalThis.__closeGuide = () => closeGuideModal();'
  + 'globalThis.__setLang = (v) => { lang = v; renderControls(); };',
  ctx,
);

(async () => {
  await new Promise((r) => setImmediate(r));
  await ctx.__runExport();
  assert.strictEqual(getEl('modal-result').hidden, false);
  assert.strictEqual(getEl('modal-score-result').hidden, false);
  assert.strictEqual(getEl('modal-score-path').textContent, '/tmp/out/song.pdf');
  assert.strictEqual(getEl('modal-contrib-result').hidden, true);
  assert.strictEqual(getEl('modal-status').classList.contains('error'), true);
  assert.ok(getEl('modal-status').textContent.includes('TLS'), getEl('modal-status').textContent);
  assert.ok(!getEl('modal-status').textContent.includes('_ssl.c'));

  // 3. Test SSE streamed contribution progress renders live MB/MB updates cleanly
  const statusHistory = [];
  const statusEl = getEl('modal-status');
  let rawStatusText = statusEl.textContent;
  Object.defineProperty(statusEl, 'textContent', {
    get: () => rawStatusText,
    set: (v) => {
      rawStatusText = String(v);
      statusHistory.push(rawStatusText);
    },
    configurable: true,
  });
  readCb.checked = false;
  getEl('modal-result').hidden = true;
  getEl('modal-contrib-result').hidden = true;
  const enc = (s) => Buffer.from(s, 'utf8');
  const sseChunks = [
    enc('data: {"type":"progress","phase":"packing","sent_bytes":0,"total_bytes":0}\n\n'),
    enc(
      'data: {"type":"progress","phase":"uploading",'
      + '"sent_bytes":4000000,"total_bytes":14500000}\n\n',
    ),
    enc(
      'data: {"type":"progress","phase":"finalizing",'
      + '"sent_bytes":14500000,"total_bytes":14500000}\n\n',
    ),
    enc('data: {"type":"done","result":{"id":"abcd1234-5678","size_bytes":14500000}}\n\n'),
  ];
  ctx.fetch = async (path) => {
    if (String(path).endsWith('/contrib')) {
      let i = 0;
      const ctype = 'text/event-stream; charset=utf-8';
      return {
        ok: true,
        status: 200,
        headers: { get: (k) => (k.toLowerCase() === 'content-type' ? ctype : null) },
        body: {
          getReader: () => ({
            read: async () => {
              if (i < sseChunks.length) return { done: false, value: sseChunks[i++] };
              return { done: true };
            },
          }),
        },
      };
    }
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(revDoc)) };
  };
  await ctx.__runExport();
  assert.ok(statusHistory.includes('正在打包贡献包…'), statusHistory);
  assert.ok(statusHistory.includes('正在上传贡献包 4.0 MB / 14.5 MB…'), statusHistory);
  assert.ok(statusHistory.includes('正在上传贡献包 14.5 MB / 14.5 MB（等待确认…）'), statusHistory);
  assert.strictEqual(getEl('modal-status').textContent, '导出完成');
  assert.strictEqual(getEl('modal-status').classList.contains('error'), false);
  assert.strictEqual(getEl('modal-contrib-result').hidden, false);
  assert.strictEqual(getEl('modal-contrib-size').textContent, '(14.5 MB)');
  assert.strictEqual(getEl('modal-reveal-block').hidden, true);

  // 3b. Local score + video shows all score formats, inline MP4 (7.8 MB),
  // and a single bottom reveal button.
  const vFullCb = getEl('video-full-cb');
  vFullCb.name = 'export-video';
  vFullCb.value = 'full_score';
  vFullCb.checked = true;
  const vStripCb = getEl('video-strip-cb');
  vStripCb.name = 'export-video';
  vStripCb.value = 'video_strip';
  vStripCb.checked = false;
  readCb.checked = true;
  getEl('export-contrib-cb').checked = false;
  const origQsa = fakeDoc.querySelectorAll;
  fakeDoc.querySelectorAll = (sel) => {
    if (sel === 'input[name="export-video"]:checked') return [vStripCb].filter((c) => c.checked);
    return origQsa(sel);
  };
  vFullCb.checked = false;
  vStripCb.checked = true;
  ctx.fetch = async (path) => {
    const u = String(path);
    if (u.endsWith('/batch')) return { ok: true, status: 200, json: async () => ({}) };
    if (u.endsWith('/engrave')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          purposes: ['read', 'edit'],
          path: '/tmp/out/Flim.pdf',
          files: [
            '/tmp/out/Flim.pdf',
            '/tmp/out/Flim-thumbnail.png',
            '/tmp/out/Flim-1.png',
            '/tmp/out/Flim.mscz',
            '/tmp/out/Flim.musicxml',
          ],
          warning: '',
        }),
      };
    }
    if (u.endsWith('/video')) {
      return {
        ok: true,
        status: 200,
        headers: { get: () => 'application/json' },
        json: async () => ({
          videos: [{
            mode: 'video_strip',
            path: '/tmp/out/Flim-video-score.mp4',
            size_bytes: 7800000,
          }],
          video: { available: true, can_fetch: false },
        }),
      };
    }
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(revDoc)) };
  };
  await ctx.__runExport();
  assert.strictEqual(getEl('modal-score-path').textContent, 'PDF · PNG · MuseScore · MusicXML');
  assert.strictEqual(getEl('modal-video-result').hidden, false);
  assert.strictEqual(getEl('modal-video-res-list').children.length, 1);
  assert.deepStrictEqual(
    getEl('modal-video-res-list').children[0].children.map((c) => c.textContent),
    ['视频 + 单行鼓谱', 'MP4 (7.8 MB)'],
  );
  assert.strictEqual(getEl('modal-reveal-block').hidden, false);
  assert.strictEqual(getEl('modal-score-reveal').hidden, false);
  fakeDoc.querySelectorAll = origQsa;

  // 4. Test bilingual Editing Guide button + modal rendering and open/close transitions
  assert.strictEqual(getEl('guide-btn').textContent, '操作说明');
  assert.strictEqual(getEl('guide-modal').hidden, true);
  ctx.__openGuide();
  assert.strictEqual(getEl('guide-modal').hidden, false);
  assert.strictEqual(getEl('guide-title').textContent, '操作说明');
  assert.strictEqual(getEl('guide-body').children.length, 3);
  ctx.__setLang('en');
  assert.strictEqual(getEl('guide-btn').textContent, 'Guide');
  assert.strictEqual(getEl('guide-title').textContent, 'Editing Guide');
  assert.strictEqual(getEl('guide-body').children.length, 3);
  ctx.__closeGuide();
  assert.strictEqual(getEl('guide-modal').hidden, true);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    subprocess.run(
        [node, '-e', driver_js, str(errors_js_path), str(revise_js_path), json.dumps(rev_doc)],
        check=True,
    )


def test_contrib_zip_supports_reextract_rebar_and_raw_onsets(tmp_path: Path) -> None:
    import zipfile

    from audioprep.decode import decode_audio_stereo_44k
    from audioprep.types import RawBeatEvidence
    from autodrum.web.revise import (
        capture_revision_assets,
        initial_bars_from_prediction,
        load_beat_evidence_npz,
        save_revision_draft,
    )
    from bardecoder import decode_bar_grid
    from drumunet.features import extract_stereo_logmel

    sr = 44100
    dur = 4.0
    n_samples = int(sr * dur)
    rng = np.random.default_rng(123)
    wav = rng.normal(0.0, 0.002, size=(2, n_samples)).astype(np.float32)

    def add_impulse(t_sec: float, amp: float = 0.7, band: str = 'mid') -> None:
        idx = int(round(t_sec * sr))
        t = np.arange(0, 1800, dtype=np.float32) / sr
        freq = 90.0 if band == 'low' else (240.0 if band == 'mid' else 4800.0)
        pulse = amp * np.exp(-t * 55.0) * np.sin(2.0 * np.pi * freq * t)
        wav[0, idx : idx + len(pulse)] += pulse
        wav[1, idx : idx + len(pulse)] += 0.8 * pulse

    # Crisp synthetic impulses (including >1.0 peak to verify peak-safe scaling):
    # - t=0.00s: unmoved model exact hit (over-unity peak to exercise drums_peak_scale < 1)
    # - t=0.512s: quantized wrongly to 0.50s (tick 480) or moved closer by human
    # - t=1.00s: old model event shifted away (>60ms) to 1.25s (tick 1200)
    # - t=1.254s: impulse at tick 1200 for the far-shifted event (acoustic_flux)
    # - t=1.508s: missed by score_bars, present in raw_events (model_recovered)
    # - t=2.011s: missed completely by model, present in waveform (acoustic_flux)
    add_impulse(0.015, amp=1.25, band='low')
    add_impulse(0.512, amp=0.75, band='mid')
    add_impulse(1.000, amp=0.65, band='low')
    add_impulse(1.254, amp=0.80, band='mid')
    add_impulse(1.508, amp=0.70, band='high')
    add_impulse(2.011, amp=0.85, band='low')

    feat_orig = extract_stereo_logmel(wav, sample_rate=sr)
    beat_logits = np.full(int(dur * 50), -4.0, dtype=np.float32)
    downbeat_logits = np.full(int(dur * 50), -4.0, dtype=np.float32)
    for b_t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        beat_logits[int(round(b_t * 50))] = 4.0
    for d_t in (0.0, 2.0):
        downbeat_logits[int(round(d_t * 50))] = 4.0
    evidence = RawBeatEvidence(
        raw_beats=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
        raw_downbeats=np.array([0.0, 2.0]),
        beat_logits=beat_logits,
        downbeat_logits=downbeat_logits,
        frame_rate_hz=50.0,
    )
    prepared = SimpleNamespace(
        mix_stereo=wav,
        drums_stereo=wav,
        beat_evidence=evidence,
        sample_rate=sr,
        duration_seconds=dur,
    )

    raw_bars = [
        {
            'bar_index': 0,
            'start_tick': 0,
            'duration_ticks': 1920,
            'numerator': 4,
            'denominator': 4,
            'start_seconds': 0.0,
            'end_seconds': 2.0,
            'events': [
                {'bar_tick': 0, 'label': 'kick', 'source_time_seconds': 0.015},
                {'bar_tick': 360, 'label': 'snare', 'source_time_seconds': 0.512},
                {'bar_tick': 960, 'label': 'kick', 'source_time_seconds': 1.000},
            ],
        },
        {
            'bar_index': 1,
            'start_tick': 1920,
            'duration_ticks': 1920,
            'numerator': 4,
            'denominator': 4,
            'start_seconds': 2.0,
            'end_seconds': 4.0,
            'events': [],
        },
    ]
    raw_doc = {
        'model': 'DrumUNet',
        'checkpoint_sha256': 'c' * 64,
        'bpm': 120.0,
        'meter': [4, 4],
        'bars': [
            {
                'start_seconds': 0.0,
                'end_seconds': 2.0,
                'numerator': 4,
                'denominator': 4,
            },
            {
                'start_seconds': 2.0,
                'end_seconds': 4.0,
                'numerator': 4,
                'denominator': 4,
            },
        ],
        'events': [
            {'bar_index': 0, 'onset_seconds': 0.015, 'labels': ['kick']},
            {'bar_index': 0, 'onset_seconds': 0.512, 'labels': ['snare']},
            {'bar_index': 0, 'onset_seconds': 1.000, 'labels': ['kick']},
            {'bar_index': 0, 'onset_seconds': 1.508, 'labels': ['hihat_closed']},
        ],
        'quantized': {'score_bars': raw_bars, 'diagnostics': {}},
        'score': {'musicxml': '/secret/local/out.musicxml'},
    }

    cache_dir = tmp_path / 'cache'
    dummy_src = tmp_path / 'song.wav'
    dummy_src.write_bytes(b'wav')
    capture_revision_assets(
        cache_dir,
        source=dummy_src,
        kind='song',
        raw_mel=feat_orig[0],
        prepared=prepared,
        result=raw_doc,
        score_bars=None,
        meta=None,
        title='Completeness Check',
        byline=None,
    )

    bars = initial_bars_from_prediction(
        json.loads((cache_dir / 'raw_prediction.json').read_text(encoding='utf-8'))
    )
    # Adjust bar 0 events:
    # - keep m-0-0 (unmoved model_exact)
    # - nudge m-0-360 -> 480 (closer to src 0.512 -> keeps source_time_seconds)
    # - shift m-0-960 -> 1200 (raw evidence kept intact for offline alignment)
    # - add human hit at 1440 (1.50s -> recovers 1.508 from raw_events)
    ev_keep = next(e for e in bars[0]['events'] if e['bar_tick'] == 0)
    ev_nudge = next(e for e in bars[0]['events'] if e['bar_tick'] == 360)
    ev_far = next(e for e in bars[0]['events'] if e['bar_tick'] == 960)
    ev_nudge['bar_tick'] = 480
    ev_far['bar_tick'] = 1200
    ev_rec = {'id': 'h-0-1440-1', 'bar_tick': 1440, 'labels': ['hihat_closed'], 'flam': False}
    ev_flux = {'id': 'h-1-0-1', 'bar_tick': 0, 'labels': ['kick'], 'flam': False}
    bars[0]['events'] = [ev_keep, ev_nudge, ev_far, ev_rec]
    bars[1]['events'] = [ev_flux]

    save_revision_draft(cache_dir, {'bars': bars})

    zip_out = tmp_path / 'contrib.zip'
    build_contrib_zip(
        cache_dir,
        zip_out,
        name='song',
        title='Completeness Check',
        byline=None,
        source_url=None,
        contributor='tester',
        all_bars_verified=True,
    )

    with zipfile.ZipFile(zip_out, 'r') as zf:
        names = set(zf.namelist())
        assert names == {
            'meta.json',
            'revised_labels.json',
            'model_prediction.json',
            'beat_evidence.npz',
            'drums.flac',
        }
        meta = json.loads(zf.read('meta.json'))
        labels = json.loads(zf.read('revised_labels.json'))
        pred = json.loads(zf.read('model_prediction.json'))

        assert meta['schema_version'] == 1
        assert meta['drums_audio'] == 'drums.flac'
        assert 0.5 < meta['drums_peak_scale'] < 1.0
        assert meta['has_beat_evidence'] is True
        assert 'quantized' not in pred and 'score' not in pred and 'bars' not in pred

        extract_dir = tmp_path / 'unzipped'
        extract_dir.mkdir()
        zf.extract('drums.flac', extract_dir)
        zf.extract('beat_evidence.npz', extract_dir)

    # 1. Re-extract full 3-channel features losslessly from drums.flac alone
    wav_re = decode_audio_stereo_44k(extract_dir / 'drums.flac')
    feat_re = extract_stereo_logmel(wav_re, sample_rate=sr)
    assert feat_re.shape == feat_orig.shape
    active = feat_orig[0] > -60.0
    assert float(np.mean(np.abs(feat_orig[0][active] - feat_re[0][active]))) < 0.05
    assert float(np.mean(np.abs(feat_orig[2][active] - feat_re[2][active]))) < 0.05

    # 2. Re-segment bars via BarDecoder using ONLY beat_evidence.npz + re-extracted mel
    ev_re = load_beat_evidence_npz(extract_dir / 'beat_evidence.npz')
    _g1, bars_orig, _ = decode_bar_grid(evidence, dur, drum_logmel=feat_orig[0], align_flux=True)
    _g2, bars_re, _ = decode_bar_grid(ev_re, dur, drum_logmel=feat_re[0], align_flux=True)
    assert len(bars_re) == len(bars_orig)
    for b1, b2 in zip(bars_orig, bars_re, strict=True):
        assert abs(b1['start_seconds'] - b2['start_seconds']) < 0.005

    # 3. Verify strictly raw evidence preserved without export-time alignment fields
    assert 'onset_timing_summary' not in meta
    by_id = {e['id']: e for e in labels['events']}
    for ev in labels['events']:
        assert 'onset_time_seconds' not in ev
        assert 'onset_source' not in ev
        assert 'onset_confidence' not in ev
    assert by_id[ev_keep['id']]['origin'] == 'model'
    assert by_id[ev_keep['id']]['source_time_seconds'] == pytest.approx(0.015, abs=1e-4)
    assert by_id[ev_nudge['id']]['origin'] == 'model'
    assert by_id[ev_nudge['id']]['source_time_seconds'] == pytest.approx(0.512, abs=1e-4)
    assert by_id['h-0-1440-1']['origin'] == 'human'
    assert by_id['h-0-1440-1']['source_time_seconds'] is None
    assert by_id['h-0-1440-1']['grid_time_seconds'] == pytest.approx(1.5, abs=1e-4)
    assert any(abs(e['onset_seconds'] - 1.508) < 1e-4 for e in pred['events'])
    assert by_id['h-1-0-1']['origin'] == 'human'
    assert by_id['h-1-0-1']['source_time_seconds'] is None
    assert by_id['h-1-0-1']['grid_time_seconds'] == pytest.approx(2.0, abs=1e-4)


def test_local_revise_persistence_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorecraft.engraver as engraver
    import scorecraft.render as render_mod
    from autodrum.pipeline import WARMUP_STEPS
    from scorecraft.types import RenderReport

    def fake_render(musicxml: Path, output_dir: Path, **kwargs: Any) -> RenderReport:
        out_dir = Path(output_dir)
        stem = Path(musicxml).stem
        formats = tuple(kwargs.get('formats') or ())
        outputs: dict[str, str] = {}
        pages: dict[str, tuple[str, ...]] = {}
        if 'mscz' in formats:
            mscz = out_dir / f'{stem}.mscz'
            mscz.write_bytes(b'fake-mscz')
            outputs['mscz'] = str(mscz)
        if 'svg' in formats:
            svg1 = out_dir / f'{stem}-1.svg'
            svg1.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" '
                'viewBox="0 0 9921.26 14031.5"><g id="score"/></svg>',
                encoding='utf-8',
            )
            mpos = out_dir / f'{stem}.mpos'
            mpos.write_text(
                '<score><elements>'
                '<element id="0" x="13000" y="25000" sx="30000" sy="3600" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/>'
                '</events></score>',
                encoding='utf-8',
            )
            spos = out_dir / f'{stem}.spos'
            spos.write_text(
                '<score><elements>'
                '<element id="0" x="18000" y="25000" sx="0" sy="3600" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/>'
                '</events></score>',
                encoding='utf-8',
            )
            outputs['mpos'] = str(mpos)
            outputs['spos'] = str(spos)
            pages['svg'] = (str(svg1),)
        return RenderReport(available=True, outputs=outputs, pages=pages)

    monkeypatch.setattr(engraver, 'render_with_musescore', fake_render)
    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_render)

    revise_dir = tmp_path / 'persistent-revisions'
    out_dir = tmp_path / 'scores'
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Start App #1 with persistent revise_dir, run one song, edit and re-engrave
    app1 = App(
        lambda: _tiny_pipeline(tmp_path, monkeypatch),
        out_dir,
        offline=True,
        revise_dir=revise_dir,
    )
    server1 = make_server(app1, '127.0.0.1', 0)
    threading.Thread(target=server1.serve_forever, daemon=True).start()
    app1.start()
    try:
        port1 = server1.server_port
        wait_for(port1, lambda s: s['warmup']['state'] == 'ready')
        st, first = upload(
            port1,
            app1.token,
            'persist_one.wav',
            out_dir,
            purposes='edit',
            title='Persist Song',
            byline='Tester',
            data=b'wav-1',
        )
        assert st == 201
        job1_id = first['id']
        state1 = wait_for(
            port1,
            lambda s: len(s['jobs']) == 1 and s['jobs'][0]['status'] == 'done',
        )
        assert state1['jobs'][0]['cache_bytes'] > 0

        # Modify first bar event at an unoccupied tick and re-engrave
        st_get, rev_state = call(port1, 'GET', f'/api/revise/{job1_id}')
        assert st_get == 200
        bars = rev_state['bars']
        used_ticks = {e['bar_tick'] for e in bars[0]['events']}
        free_tick = next(tk for tk in range(0, 1920, 120) if tk not in used_ticks)
        bars[0]['events'] = [
            *bars[0]['events'],
            {'id': 'h-persist-1', 'bar_tick': free_tick, 'labels': ['snare'], 'flam': False},
        ]
        st_draft, draft_res = post_json(
            port1,
            app1.token,
            f'/api/revise/{job1_id}/draft',
            {'bars': bars, 'title': 'Persist Song Edited'},
        )
        assert st_draft == 200 and draft_res['diff']['added'] == 1
        st_eng, eng_res = post_json(
            port1,
            app1.token,
            f'/api/revise/{job1_id}/engrave',
            {'purposes': ['edit']},
        )
        assert st_eng == 200 and eng_res['revision']['exported_score'] is True
        assert (revise_dir / job1_id / 'job_meta.json').is_file()
        assert (revise_dir / job1_id / 'drums.flac').is_file()
        assert (revise_dir / job1_id / 'beat_evidence.npz').is_file()
    finally:
        server1.shutdown()
        server1.server_close()
        app1.close()

    # Persistent directory and exported score must survive app1.close()
    assert (revise_dir / job1_id / 'raw_prediction.json').is_file()
    exported_musicxml = out_dir / 'Persist Song.musicxml'
    assert exported_musicxml.is_file()

    # Add a corrupt directory to ensure startup skips unreadable caches cleanly
    corrupt_dir = revise_dir / 'corrupt_entry'
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / 'raw_prediction.json').write_text('{not-valid-json', encoding='utf-8')

    # 2. Start App #2 against the SAME revise_dir and verify auto-restore before warmup completes
    app2 = App(
        lambda: _tiny_pipeline(tmp_path, monkeypatch),
        out_dir,
        offline=True,
        revise_dir=revise_dir,
    )
    assert app2.warmup['state'] == 'loading'
    assert app2.warmup['total'] == len(WARMUP_STEPS)
    server2 = make_server(app2, '127.0.0.1', 0)
    threading.Thread(target=server2.serve_forever, daemon=True).start()
    try:
        port2 = server2.server_port
        st_s2, state_before_start = call(port2, 'GET', '/api/state')
        assert st_s2 == 200
        assert state_before_start['warmup']['state'] == 'loading'
        assert len(state_before_start['jobs']) == 1
        restored = state_before_start['jobs'][0]
        assert restored['id'] == job1_id
        assert restored['status'] == 'done'
        assert restored['out_dir'] == str(out_dir.resolve())
        assert restored['cache_bytes'] > 0
        assert restored['revision']['revisable'] is True
        assert restored['revision']['added'] == 1
        assert restored['revision']['meta_changed'] is True
        assert restored['revision']['exported_score'] is True
        assert len(restored['revision']['history']) == 1
        assert restored['stages']['DrumUNet']['state'] == 'done'

        # Verify restored /api/revise/<id> and /api/reveal work immediately
        st_rev2, rev2 = call(port2, 'GET', f'/api/revise/{job1_id}')
        assert st_rev2 == 200
        assert rev2['diff']['added'] == 1
        assert rev2['title'] == 'Persist Song Edited'
        revealed: list[Path] = []
        monkeypatch.setattr(server_mod, 'reveal', revealed.append)
        st_reveal, _ = post_json(port2, app2.token, '/api/reveal', {'path': str(exported_musicxml)})
        assert st_reveal == 200 and revealed == [exported_musicxml.resolve()]

        # Start App #2 models now, transcribe a second song, then test single & bulk cleanup
        app2.start()
        wait_for(port2, lambda s: s['warmup']['state'] == 'ready')
        st2, second = upload(
            port2,
            app2.token,
            'persist_two.wav',
            out_dir,
            purposes='edit',
            title='Second Song',
            data=b'wav-2',
        )
        assert st2 == 201
        job2_id = second['id']
        wait_for(
            port2,
            lambda s: len(s['jobs']) == 2 and all(j['status'] == 'done' for j in s['jobs']),
        )
        second_musicxml = out_dir / 'Second Song.musicxml'
        assert second_musicxml.is_file()

        # Single-card DELETE removes job + disk cache while preserving exported score files
        st_del, _ = call(port2, 'DELETE', f'/api/jobs/{job1_id}', headers={'X-Token': app2.token})
        assert st_del == 200
        assert not (revise_dir / job1_id).exists()
        assert exported_musicxml.is_file()
        st_after_del, after_del = call(port2, 'GET', '/api/state')
        assert st_after_del == 200 and [j['id'] for j in after_del['jobs']] == [job2_id]

        # Clear history deletes remaining finished job + cache dir while keeping exported scores
        st_clr, clr_res = post_json(port2, app2.token, '/api/jobs/clear', {})
        assert st_clr == 200
        assert clr_res['removed'] == 1 and clr_res['freed_bytes'] > 0
        assert not (revise_dir / job2_id).exists()
        assert second_musicxml.is_file()
        st_after_clr, after_clr = call(port2, 'GET', '/api/state')
        assert st_after_clr == 200 and after_clr['jobs'] == []
    finally:
        server2.shutdown()
        server2.server_close()
        app2.close()


def test_upload_contrib_zip_retries_windows_abort_and_direct_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    import autodrum.web.revise as revise_mod
    from autodrum.web.revise import ContribUploadError, upload_contrib_zip

    zip_path = tmp_path / 'sample.zip'
    zip_path.write_bytes(b'PK\x03\x04' + b'x' * 64)
    meta = {'version': '0.1.0', 'title': 'Song', 'audio_sha256': 'a' * 64}

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    # 1. Windows ConnectionAbortedError (Errno 10053) retries and clears noisy message
    monkeypatch.setattr(urllib.request, 'getproxies', lambda: {})
    abort_calls = 0

    def abort_then_ok(_req: Any, **_kw: Any) -> _FakeResp:
        nonlocal abort_calls
        abort_calls += 1
        if abort_calls == 1:
            raise ConnectionAbortedError(10053, '你的主机中的软件中止了一个已建立的连接。')
        payload = json.dumps({'ok': True, 'id': 'win-10053-ok', 'bytes': 68}).encode('utf-8')
        return _FakeResp(payload)

    monkeypatch.setattr(revise_mod, '_open_contrib_request', abort_then_ok)
    res_retry = upload_contrib_zip(
        zip_path,
        size_bytes=zip_path.stat().st_size,
        sha256_hex='b' * 64,
        upload_meta=meta,
        endpoint='https://example.invalid/v1/contrib',
        max_retries=1,
        retry_backoff=0.0,
    )
    assert res_retry['id'] == 'win-10053-ok' and abort_calls == 2

    def always_abort(_req: Any, **_kw: Any) -> Any:
        err = OSError(10053, '你的主机中的软件中止了一个已建立的连接。')
        raise urllib.request.URLError(err)

    monkeypatch.setattr(revise_mod, '_open_contrib_request', always_abort)
    with pytest.raises(ContribUploadError) as abort_exc:
        upload_contrib_zip(
            zip_path,
            size_bytes=zip_path.stat().st_size,
            sha256_hex='b' * 64,
            upload_meta=meta,
            endpoint='https://example.invalid/v1/contrib',
            max_retries=1,
            retry_backoff=0.0,
        )
    assert abort_exc.value.status == 502
    assert 'connection was reset or aborted' in str(abort_exc.value)
    assert '10053' not in str(abort_exc.value) and '你的主机' not in str(abort_exc.value)

    # 2. When proxy is configured and proxy attempts fail, one direct-no-proxy attempt runs
    monkeypatch.setattr(urllib.request, 'getproxies', lambda: {'https': 'http://127.0.0.1:7897'})
    bypass_flags: list[bool] = []

    def proxy_fails_direct_ok(_req: Any, *, bypass_proxy: bool = False, **_kw: Any) -> _FakeResp:
        bypass_flags.append(bypass_proxy)
        if not bypass_proxy:
            raise ConnectionAbortedError(10053, 'proxy aborted connection')
        return _FakeResp(json.dumps({'ok': True, 'id': 'direct-ok', 'bytes': 68}).encode('utf-8'))

    monkeypatch.setattr(revise_mod, '_open_contrib_request', proxy_fails_direct_ok)
    res_direct = upload_contrib_zip(
        zip_path,
        size_bytes=zip_path.stat().st_size,
        sha256_hex='b' * 64,
        upload_meta=meta,
        endpoint='https://example.invalid/v1/contrib',
        max_retries=1,
        retry_backoff=0.0,
    )
    assert res_direct['id'] == 'direct-ok'
    assert bypass_flags == [False, False, True]

    # 3. Dead proxy (ConnectionRefusedError) triggers direct fallback cleanly
    refused_flags: list[bool] = []

    def refused_proxy(_req: Any, *, bypass_proxy: bool = False, **_kw: Any) -> _FakeResp:
        refused_flags.append(bypass_proxy)
        if not bypass_proxy:
            raise ConnectionRefusedError(10061, 'proxy not running')
        return _FakeResp(json.dumps({'ok': True, 'id': 'refused-ok', 'bytes': 68}).encode('utf-8'))

    monkeypatch.setattr(revise_mod, '_open_contrib_request', refused_proxy)
    res_refused = upload_contrib_zip(
        zip_path,
        size_bytes=zip_path.stat().st_size,
        sha256_hex='b' * 64,
        upload_meta=meta,
        endpoint='https://example.invalid/v1/contrib',
        max_retries=2,
        retry_backoff=0.0,
    )
    assert res_refused['id'] == 'refused-ok'
    assert refused_flags == [False, True]

    # 4. TimeoutError does NOT retry or trigger direct fallback
    timeout_flags: list[bool] = []

    def proxy_timeout(_req: Any, *, bypass_proxy: bool = False, **_kw: Any) -> Any:
        timeout_flags.append(bypass_proxy)
        raise TimeoutError('timed out')

    monkeypatch.setattr(revise_mod, '_open_contrib_request', proxy_timeout)
    with pytest.raises(ContribUploadError) as t_exc:
        upload_contrib_zip(
            zip_path,
            size_bytes=zip_path.stat().st_size,
            sha256_hex='b' * 64,
            upload_meta=meta,
            endpoint='https://example.invalid/v1/contrib',
            max_retries=2,
            retry_backoff=0.0,
        )
    assert t_exc.value.status == 502 and timeout_flags == [False]

    # 5. Total wall-clock deadline aborts slow-drip stalled uploads without blind retries
    drip_zip = tmp_path / 'drip.zip'
    drip_zip.write_bytes(b'PK\x03\x04' + b'd' * 96)
    drip_calls = 0

    def slow_drip(req: Any, **_kw: Any) -> Any:
        nonlocal drip_calls
        drip_calls += 1
        assert req.data.read(32)
        time.sleep(0.06)
        req.data.read(32)
        raise AssertionError('deadline should have aborted slow-drip read')

    monkeypatch.setattr(revise_mod, '_open_contrib_request', slow_drip)
    with pytest.raises(ContribUploadError) as drip_exc:
        upload_contrib_zip(
            drip_zip,
            size_bytes=drip_zip.stat().st_size,
            sha256_hex='d' * 64,
            upload_meta=meta,
            endpoint='https://example.invalid/v1/contrib',
            max_total_seconds=0.05,
            max_retries=2,
            retry_backoff=0.0,
        )
    assert drip_calls == 1 and drip_exc.value.status == 502
    assert 'connection timed out' in str(drip_exc.value)

    # 6. NO_PROXY / proxy_bypass disables redundant direct-no-proxy fallback attempt
    monkeypatch.setattr(urllib.request, 'getproxies', lambda: {'https': 'http://127.0.0.1:7897'})
    monkeypatch.setattr(urllib.request, 'proxy_bypass', lambda host: host == 'contrib.example')
    bypass_flags_noproxy: list[bool] = []

    def noproxy_fail(_req: Any, *, bypass_proxy: bool = False, **_kw: Any) -> Any:
        bypass_flags_noproxy.append(bypass_proxy)
        raise ConnectionRefusedError(10061, 'direct connection refused')

    monkeypatch.setattr(revise_mod, '_open_contrib_request', noproxy_fail)
    with pytest.raises(ContribUploadError):
        upload_contrib_zip(
            zip_path,
            size_bytes=zip_path.stat().st_size,
            sha256_hex='b' * 64,
            upload_meta=meta,
            endpoint='https://contrib.example/v1/contrib',
            max_retries=1,
            retry_backoff=0.0,
        )
    assert bypass_flags_noproxy == [False]


def test_contrib_spool_and_hosted_async_upload(
    serve: Callable[..., tuple[App, int]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import zipfile

    from autodrum.web.revise import ContribSpool, ContribUploadError, file_sha256

    # 1. Unit test ContribSpool enqueue, backoff retry, permanent fail, and restart recovery
    spool_root = tmp_path / 'unit-spool'
    attempts: list[str] = []
    mode = {'state': 'transient'}

    def mock_uploader(
        zip_path: Path,
        *,
        size_bytes: int,
        sha256_hex: str,
        upload_meta: dict[str, str],
        max_retries: int = 1,
    ) -> dict[str, Any]:
        assert zip_path.is_file() and zip_path.stat().st_size == size_bytes
        assert file_sha256(zip_path) == sha256_hex
        assert max_retries == 1
        attempts.append(upload_meta.get('title') or '')
        if mode['state'] == 'transient':
            raise ContribUploadError('proxy aborted', status=502)
        if mode['state'] == 'permanent':
            raise ContribUploadError('Payload exceeds limit', status=413)
        return {'id': 'remote-abc123', 'received_at': '2026-12-21T09:10:00Z', 'bytes': size_bytes}

    events: list[tuple[str, dict[str, Any]]] = []
    spool = ContribSpool(
        spool_root,
        uploader=mock_uploader,
        on_event=lambda name, **kw: events.append((name, kw)),
        initial_backoff_seconds=10.0,
        max_backoff_seconds=60.0,
    )
    src1 = tmp_path / 'one.zip'
    src1.write_bytes(b'PK\x03\x04' + b'1' * 120)
    queued1 = spool.enqueue(
        src1,
        size_bytes=src1.stat().st_size,
        sha256_hex=file_sha256(src1),
        upload_meta={'title': 'First Track', 'contributor': 'ysw', 'all_bars_verified': 'true'},
    )
    assert queued1['queued'] is True and spool.pending_count() == 1

    # Transient failure keeps zip in pending/ and returns backoff wait
    wait1 = spool.drain_once(now=100.0)
    assert wait1 == pytest.approx(10.0)
    assert spool.pending_count() == 1
    assert attempts == ['First Track']
    # Before backoff deadline, drain_once skips upload cleanly
    wait2 = spool.drain_once(now=105.0)
    assert wait2 == pytest.approx(5.0)
    assert attempts == ['First Track']

    # After backoff expires, success writes receipt to uploaded/ and removes pending files
    mode['state'] = 'ok'
    wait3 = spool.drain_once(now=111.0)
    assert wait3 is None and spool.pending_count() == 0
    uploaded_receipts = list(spool.uploaded_dir.glob('*.json'))
    assert len(uploaded_receipts) == 1
    rec = json.loads(uploaded_receipts[0].read_text(encoding='utf-8'))
    assert rec['remote_id'] == 'remote-abc123' and rec['attempts'] == 2
    assert rec['spool_id'] == queued1['id'] and rec['all_bars_verified'] is True

    # Permanent 413 moves zip + sidecar into failed/
    src2 = tmp_path / 'two.zip'
    src2.write_bytes(b'PK\x03\x04' + b'2' * 120)
    spool.enqueue(
        src2,
        size_bytes=src2.stat().st_size,
        sha256_hex=file_sha256(src2),
        upload_meta={'title': 'Too Big'},
    )
    mode['state'] = 'permanent'
    assert spool.drain_once(now=200.0) is None
    assert spool.pending_count() == 0
    assert len(list(spool.failed_dir.glob('*.zip'))) == 1
    assert len(list(spool.failed_dir.glob('*.json'))) == 1

    start_evs = [kw for name, kw in events if name == 'contrib_spool.start']
    retry_evs = [kw for name, kw in events if name == 'contrib_spool.retry']
    uploaded_evs = [kw for name, kw in events if name == 'contrib_spool.uploaded']
    failed_evs = [kw for name, kw in events if name == 'contrib_spool.failed']
    assert len(start_evs) == 3 and all(isinstance(e['direct'], bool) for e in start_evs)
    assert len(retry_evs) == 1 and str(retry_evs[0]['elapsed']).endswith('s')
    assert len(uploaded_evs) == 1 and str(uploaded_evs[0]['elapsed']).endswith('s')
    assert len(failed_evs) == 1 and str(failed_evs[0]['elapsed']).endswith('s')

    # Simulate process restart with a leftover pending item on disk; start() drains it
    mode['state'] = 'ok'
    src3 = tmp_path / 'three.zip'
    src3.write_bytes(b'PK\x03\x04' + b'3' * 120)
    spool.enqueue(
        src3,
        size_bytes=src3.stat().st_size,
        sha256_hex=file_sha256(src3),
        upload_meta={'title': 'Recovered On Restart'},
    )
    spool_restarted = ContribSpool(spool_root, uploader=mock_uploader, initial_backoff_seconds=0.1)
    spool_restarted.start()
    try:
        deadline = time.time() + 5.0
        while time.time() < deadline and spool_restarted.pending_count() > 0:
            time.sleep(0.05)
        assert spool_restarted.pending_count() == 0
        assert len(list(spool_restarted.uploaded_dir.glob('*.json'))) == 2
    finally:
        spool_restarted.close()

    # 2. Hosted integration test: POST /api/revise/<id>/contrib returns immediately via spool
    hosted_spool = tmp_path / 'hosted-spool'
    app, port = serve(
        lambda: _tiny_pipeline(tmp_path, monkeypatch),
        hosted=True,
        contrib_dir=hosted_spool,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
    )
    assert app._contrib_spool is not None
    gate = threading.Event()
    delivered: list[dict[str, Any]] = []
    call_idx = {'n': 0}

    def slow_flaky_uploader(
        zip_path: Path,
        *,
        size_bytes: int,
        sha256_hex: str,
        upload_meta: dict[str, str],
        max_retries: int = 1,
    ) -> dict[str, Any]:
        gate.wait(5.0)
        call_idx['n'] += 1
        with zipfile.ZipFile(zip_path, 'r') as zf:
            names = zf.namelist()
        assert 'drums.flac' in names and 'beat_evidence.npz' in names
        if call_idx['n'] == 1:
            raise ContribUploadError('transient drop', status=502)
        delivered.append(
            {'title': upload_meta.get('title'), 'sha256': sha256_hex, 'max': max_retries}
        )
        return {
            'id': f'r2-remote-{call_idx["n"]}',
            'received_at': '2026-12-21T09:12:00Z',
            'bytes': size_bytes,
        }

    app._contrib_spool._initial_backoff = 0.05
    app._contrib_spool._uploader = slow_flaky_uploader

    wait_for(port, lambda s: s['warmup']['state'] == 'ready')
    sid, tok, _, _ = _open_hosted_session(port)
    st_up, created = _hosted_upload(port, sid, tok, 'hosted_demo.wav', data=b'demo-wav')
    assert st_up == 201
    job_id = created['id']

    deadline = time.time() + 10.0
    while time.time() < deadline:
        _st_s, sess_state = call(port, 'GET', '/api/state', headers={'X-Session': sid})
        if sess_state['jobs'] and sess_state['jobs'][0]['status'] == 'done':
            break
        time.sleep(0.05)
    assert sess_state['jobs'][0]['status'] == 'done'

    # Even while remote uploader gate is blocked, /contrib responds immediately (< 3s) via spool!
    t0 = time.perf_counter()
    st_json, res_json = call(
        port,
        'POST',
        f'/api/revise/{quote(job_id)}/contrib',
        json.dumps({'contributor': 'guest', 'all_bars_verified': True}).encode('utf-8'),
        headers={'X-Session': sid, 'X-Token': tok, 'Content-Type': 'application/json'},
    )
    elapsed_json = time.perf_counter() - t0
    assert st_json == 200 and elapsed_json < 3.0
    assert res_json['queued'] is True and res_json['id']
    assert app._contrib_spool.pending_count() == 1

    # Also test SSE mode with spooled hosted contrib
    sse_conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    sse_conn.request(
        'POST',
        f'/api/revise/{quote(job_id)}/contrib',
        body=json.dumps({'contributor': 'guest-sse', 'all_bars_verified': False}).encode('utf-8'),
        headers={
            'X-Session': sid,
            'X-Token': tok,
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream',
        },
    )
    sse_resp = sse_conn.getresponse()
    raw_sse = sse_resp.read().decode('utf-8')
    sse_conn.close()
    assert sse_resp.status == 200
    sse_events = [
        json.loads(line[6:])
        for line in raw_sse.splitlines()
        if line.startswith('data: ')
    ]
    assert sse_events[-1]['type'] == 'done'
    assert sse_events[-1]['result']['queued'] is True
    assert app._contrib_spool.pending_count() == 2

    # Unblock gate -> worker retries first transient failure and drains both to uploaded/
    gate.set()
    deadline = time.time() + 5.0
    while time.time() < deadline and (
        app._contrib_spool.pending_count() > 0 or len(delivered) < 2
    ):
        time.sleep(0.05)
    assert app._contrib_spool.pending_count() == 0
    assert len(delivered) == 2
    assert len(list(app._contrib_spool.uploaded_dir.glob('*.json'))) == 2


def _make_web_test_mp4(
    path: Path, *, width: int = 360, height: int = 640, duration: float = 2.0
) -> Path:
    from audioprep.decode import find_ffmpeg

    ffmpeg = find_ffmpeg()
    assert ffmpeg is not None
    subprocess.run(
        [
            ffmpeg,
            '-hide_banner',
            '-loglevel',
            'error',
            '-y',
            '-f',
            'lavfi',
            '-i',
            f'color=c=0x1e88e5:s={width}x{height}:r=15:d={duration}',
            '-f',
            'lavfi',
            '-i',
            f'sine=frequency=330:duration={duration}:sample_rate=44100',
            '-c:v',
            'libx264',
            '-pix_fmt',
            'yuv420p',
            '-c:a',
            'aac',
            '-shortest',
            str(path),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    return path


def _install_fake_musescore_with_png(monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image, ImageDraw

    import scorecraft.engraver as engraver
    import scorecraft.render as render_mod
    from scorecraft.types import RenderReport

    def fake_render(musicxml: Path, output_dir: Path, **kwargs: Any) -> RenderReport:
        out_dir = Path(output_dir)
        stem = Path(musicxml).stem
        formats = tuple(kwargs.get('formats') or ())
        outputs: dict[str, str] = {}
        pages: dict[str, tuple[str, ...]] = {}
        if 'mscz' in formats:
            mscz = out_dir / f'{stem}.mscz'
            mscz.write_bytes(b'fake-mscz')
            outputs['mscz'] = str(mscz)
        if 'pdf' in formats:
            pdf = out_dir / f'{stem}.pdf'
            pdf.write_bytes(b'%PDF-1.4\n')
            outputs['pdf'] = str(pdf)
        if 'png' in formats:
            png1 = out_dir / f'{stem}-1.png'
            im = Image.new('RGB', (1984, 2806), (255, 255, 255))
            draw = ImageDraw.Draw(im)
            for li in range(5):
                y_line = 435 + li * 15
                draw.line([(140, y_line), (1840, y_line)], fill=(20, 20, 20), width=2)
            im.save(png1, format='PNG')
            outputs['png'] = str(png1)
            pages['png'] = (str(png1),)
        if 'svg' in formats:
            svg1 = out_dir / f'{stem}-1.svg'
            svg1.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" '
                'viewBox="0 0 9921.26 14031.5"><g id="score"/></svg>',
                encoding='utf-8',
            )
            mpos = out_dir / f'{stem}.mpos'
            mpos.write_text(
                '<score><elements>'
                '<element id="0" x="1680" y="5220" sx="6600" sy="720" page="0"/>'
                '<element id="1" x="8280" y="5220" sx="6600" sy="720" page="0"/>'
                '<element id="2" x="14880" y="5220" sx="6600" sy="720" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/>'
                '<event elid="1" position="2000"/>'
                '<event elid="2" position="4000"/>'
                '</events></score>',
                encoding='utf-8',
            )
            spos = out_dir / f'{stem}.spos'
            spos.write_text(
                '<score><elements>'
                '<element id="0" x="2000" y="5220" sx="0" sy="720" page="0"/>'
                '<element id="1" x="4500" y="5220" sx="0" sy="720" page="0"/>'
                '<element id="2" x="9500" y="5220" sx="0" sy="720" page="0"/>'
                '<element id="3" x="16000" y="5220" sx="0" sy="720" page="0"/>'
                '</elements><events>'
                '<event elid="0" position="0"/>'
                '<event elid="1" position="500"/>'
                '<event elid="2" position="2000"/>'
                '<event elid="3" position="4000"/>'
                '</events></score>',
                encoding='utf-8',
            )
            outputs['mpos'] = str(mpos)
            outputs['spos'] = str(spos)
            pages['svg'] = (str(svg1),)
        return RenderReport(available=True, outputs=outputs, pages=pages)

    monkeypatch.setattr(engraver, 'render_with_musescore', fake_render)
    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_render)


def test_revise_dynamic_video_local_upload_sse_reveal_and_engrave_preserves_mp4(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from audioprep.decode import find_ffmpeg
    from autodrum.dynamic_video import probe_video_stream

    if find_ffmpeg() is None:
        pytest.skip('ffmpeg unavailable')
    _install_fake_musescore_with_png(monkeypatch)
    monkeypatch.setattr(server_mod, 'reveal', lambda _p: 'ok')

    app, port = serve(lambda: _tiny_pipeline(tmp_path, monkeypatch))
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    src_mp4 = _make_web_test_mp4(tmp_path / 'clip.mp4', width=360, height=640, duration=2.0)
    out = tmp_path / 'out'
    st_v, j_vid = upload(
        port, app.token, 'clip.mp4', out, purposes='edit', data=src_mp4.read_bytes()
    )
    st_a, j_aud = upload(port, app.token, 'beat.wav', out, purposes='edit', data=b'audio-bytes')
    assert st_v == 201 and st_a == 201

    wait_for(port, lambda s: len(s['jobs']) == 2 and all(j['status'] == 'done' for j in s['jobs']))

    vid_job = app.jobs[j_vid['id']]
    assert vid_job.cache_dir is not None
    assert (vid_job.cache_dir / 'source_video.mp4').is_file()
    assert vid_job.upload is not None and not vid_job.upload.exists()

    st_rv, rev_vid = call(port, 'GET', f"/api/revise/{j_vid['id']}")
    st_ra, rev_aud = call(port, 'GET', f"/api/revise/{j_aud['id']}")
    assert st_rv == 200 and st_ra == 200
    assert rev_vid['video'] == {
        'available': True,
        'can_fetch': False,
        'source_kind': 'local',
        'width': 360,
        'height': 640,
    }
    assert rev_aud['video']['available'] is False and rev_aud['video']['can_fetch'] is False

    # Audio-only job rejects video_strip cleanly with HTTP 400
    st_bad, err_bad = call(
        port,
        'POST',
        f"/api/revise/{j_aud['id']}/video",
        json.dumps({'modes': ['video_strip'], 'resolution': '720p', 'fps': 24}).encode('utf-8'),
        headers={'X-Token': app.token, 'Content-Type': 'application/json'},
    )
    assert st_bad == 400 and 'no source video' in err_bad['error']

    # SSE stream export of both dynamic video modes
    sse_conn = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
    sse_conn.request(
        'POST',
        f"/api/revise/{j_vid['id']}/video",
        body=json.dumps(
            {
                'modes': ['full_score', 'video_strip'],
                'audio_track': 'drums',
                'resolution': '720p',
                'fps': 24,
            }
        ).encode('utf-8'),
        headers={
            'X-Token': app.token,
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream',
        },
    )
    sse_resp = sse_conn.getresponse()
    raw_sse = sse_resp.read().decode('utf-8')
    sse_conn.close()
    assert sse_resp.status == 200
    events = [json.loads(ln[6:]) for ln in raw_sse.splitlines() if ln.startswith('data: ')]
    assert any(ev.get('type') == 'progress' for ev in events)
    assert events[-1]['type'] == 'done'
    videos = events[-1]['result']['videos']
    assert [v['mode'] for v in videos] == ['full_score', 'video_strip']
    for item in videos:
        p = Path(item['path'])
        assert p.is_file() and p.parent == out.resolve()
        info = probe_video_stream(p)
        assert info is not None and info['width'] == 1280 and info['height'] == 720
        assert info['has_audio'] is True

    # Reveal works for exported MP4s
    st_rev, _ = call(
        port,
        'POST',
        '/api/reveal',
        json.dumps({'path': videos[0]['path']}).encode('utf-8'),
        headers={'X-Token': app.token, 'Content-Type': 'application/json'},
    )
    assert st_rev == 200

    # Plain JSON request also works
    st_json, json_res = call(
        port,
        'POST',
        f"/api/revise/{j_vid['id']}/video",
        json.dumps({'modes': ['full_score'], 'resolution': '720p', 'fps': 24}).encode('utf-8'),
        headers={'X-Token': app.token, 'Content-Type': 'application/json'},
    )
    assert st_json == 200 and len(json_res['videos']) == 1

    # Re-engraving static score preserves previously exported MP4s in job.files
    st_eng, _ = call(
        port,
        'POST',
        f"/api/revise/{j_vid['id']}/engrave",
        json.dumps({'purposes': ['edit']}).encode('utf-8'),
        headers={'X-Token': app.token, 'Content-Type': 'application/json'},
    )
    assert st_eng == 200
    _, state_after = call(port, 'GET', '/api/state')
    kept_job = next(j for j in state_after['jobs'] if j['id'] == j_vid['id'])
    assert any(p.endswith('-dynamic-score.mp4') for p in kept_job['files'])
    assert any(p.endswith('-video-score.mp4') for p in kept_job['files'])
    assert any(p.endswith('.musicxml') for p in kept_job['files'])


def test_revise_dynamic_video_local_url_lazy_download(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from audioprep.decode import find_ffmpeg

    if find_ffmpeg() is None:
        pytest.skip('ffmpeg unavailable')
    _install_fake_musescore_with_png(monkeypatch)

    src_mp4 = _make_web_test_mp4(tmp_path / 'remote.mp4', width=480, height=360, duration=1.5)
    dummy_m4a = tmp_path / 'remote.m4a'
    dummy_m4a.write_bytes(b'm4a-audio')

    monkeypatch.setattr(fetch_mod, 'check_public_host', lambda _u: None)
    def fake_download_media(_url: str, dest: Path, stem: str) -> fetch_mod.DownloadedMedia:
        out_m4a = dest / f'{stem}.m4a'
        out_m4a.write_bytes(dummy_m4a.read_bytes())
        return fetch_mod.DownloadedMedia(
            path=out_m4a, title='URL Drum Cover', duration=6.0, source='youtube'
        )

    monkeypatch.setattr(fetch_mod, 'download_media', fake_download_media)

    fetched_calls: list[tuple[str, int]] = []

    def fake_download_video(url: str, dest_dir: Path, stem: str, *, max_height: int = 1080) -> Path:
        fetched_calls.append((url, max_height))
        dst = dest_dir / f'{stem}.mp4'
        dst.write_bytes(src_mp4.read_bytes())
        return dst

    monkeypatch.setattr(fetch_mod, 'download_video', fake_download_video)

    app, port = serve(lambda: _tiny_pipeline(tmp_path, monkeypatch))
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    out = tmp_path / 'out'
    st_u, created = call(
        port,
        'POST',
        '/api/jobs/url',
        json.dumps(
            {
                'url': 'https://www.youtube.com/watch?v=dQw4w9WgXcQ',
                'kind': 'song',
                'purposes': ['edit'],
                'out_dir': str(out),
            }
        ).encode('utf-8'),
        headers={'X-Token': app.token, 'Content-Type': 'application/json'},
    )
    assert st_u == 201
    wait_for(port, lambda s: len(s['jobs']) == 1 and s['jobs'][0]['status'] == 'done')

    jid = created['id']
    st_r, rev_state = call(port, 'GET', f'/api/revise/{jid}')
    assert st_r == 200
    assert rev_state['video']['available'] is False
    assert rev_state['video']['can_fetch'] is True
    assert rev_state['video']['source_kind'] == 'url'

    st_v, vres = call(
        port,
        'POST',
        f'/api/revise/{jid}/video',
        json.dumps({'modes': ['video_strip'], 'resolution': '720p', 'fps': 24}).encode('utf-8'),
        headers={'X-Token': app.token, 'Content-Type': 'application/json'},
    )
    assert st_v == 200
    assert len(fetched_calls) == 1 and fetched_calls[0][1] == 720
    assert Path(vres['videos'][0]['path']).is_file()
    assert vres['video']['available'] is True and vres['video']['can_fetch'] is False


def test_hosted_dynamic_video_export_range_download_zip_and_quota(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import zipfile

    from audioprep.decode import find_ffmpeg

    if find_ffmpeg() is None:
        pytest.skip('ffmpeg unavailable')
    _install_fake_musescore_with_png(monkeypatch)

    app, port = serve(
        lambda: _tiny_pipeline(tmp_path, monkeypatch),
        hosted=True,
        max_upload_bytes=5 * 1024 * 1024,
        max_duration_seconds=None,
        video_max_exports=2,
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    sid_a, tok_a, _, _ = _open_hosted_session(port)
    sid_b, tok_b, _, _ = _open_hosted_session(port)
    src_mp4 = _make_web_test_mp4(tmp_path / 'hosted.mp4', width=360, height=640, duration=1.5)

    st_up, created = _hosted_upload(
        port, sid_a, tok_a, 'hosted_clip.mp4', data=src_mp4.read_bytes(), purposes='edit'
    )
    assert st_up == 201
    jid = created['id']

    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap_a = call(port, 'GET', '/api/state', headers={'X-Session': sid_a})
        if snap_a['jobs'] and snap_a['jobs'][0]['status'] == 'done':
            break
        time.sleep(0.05)
    assert snap_a['jobs'][0]['status'] == 'done'

    # Hosted mode stores source_video.mp4 and scrubs any host path from raw_prediction.json
    job_obj = app.jobs[jid]
    assert job_obj.cache_dir is not None
    assert (job_obj.cache_dir / 'source_video.mp4').is_file()
    raw_doc = json.loads((job_obj.cache_dir / 'raw_prediction.json').read_text(encoding='utf-8'))
    assert 'source_video_path' not in (raw_doc.get('revision_meta') or {})

    # Session B / anonymous requests are rejected (403)
    assert (
        call(
            port,
            'POST',
            f'/api/revise/{quote(jid)}/video',
            json.dumps({'modes': ['full_score']}).encode('utf-8'),
            headers={'X-Session': sid_b, 'X-Token': tok_b, 'Content-Type': 'application/json'},
        )[0]
        == 403
    )

    # First export: both modes
    st_v1, vres = call(
        port,
        'POST',
        f'/api/revise/{quote(jid)}/video',
        json.dumps(
            {'modes': ['full_score', 'video_strip'], 'resolution': '720p', 'fps': 24}
        ).encode('utf-8'),
        headers={'X-Session': sid_a, 'X-Token': tok_a, 'Content-Type': 'application/json'},
    )
    assert st_v1 == 200 and len(vres['videos']) == 2
    for item in vres['videos']:
        assert '/' not in item['path'] and '\\' not in item['path']
        assert item['download_url'].startswith(f'/api/jobs/{quote(jid)}/download?file=')

    # HEAD + Range streaming download on the MP4
    mp4_name = vres['videos'][0]['filename']
    mp4_size = vres['videos'][0]['size_bytes']
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn.request(
        'HEAD',
        f'/api/jobs/{quote(jid)}/download?file={quote(mp4_name)}',
        headers={'X-Session': sid_a},
    )
    head_resp = conn.getresponse()
    head_resp.read()
    conn.close()
    assert head_resp.status == 200
    assert head_resp.getheader('Accept-Ranges') == 'bytes'
    assert int(head_resp.getheader('Content-Length', '0')) == mp4_size

    conn_r = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_r.request(
        'GET',
        f'/api/jobs/{quote(jid)}/download?file={quote(mp4_name)}',
        headers={'X-Session': sid_a, 'Range': 'bytes=0-511'},
    )
    r_resp = conn_r.getresponse()
    r_bytes = r_resp.read()
    conn_r.close()
    assert r_resp.status == 206 and len(r_bytes) == 512
    assert r_resp.getheader('Content-Range', '').startswith('bytes 0-511/')

    # Default ZIP download excludes MP4s when non-video score files are present
    st_zip, zip_data = call(
        port, 'GET', f'/api/jobs/{quote(jid)}/download', headers={'X-Session': sid_a}
    )
    assert st_zip == 200
    with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
        names = zf.namelist()
        assert any(n.endswith('.musicxml') for n in names)
        assert not any(n.endswith('.mp4') for n in names)

    # 2nd export allowed; 3rd export hits hosted rate limit (429)
    st_v2, _ = call(
        port,
        'POST',
        f'/api/revise/{quote(jid)}/video',
        json.dumps({'modes': ['full_score'], 'resolution': '720p', 'fps': 24}).encode('utf-8'),
        headers={'X-Session': sid_a, 'X-Token': tok_a, 'Content-Type': 'application/json'},
    )
    st_v3, err_v3 = call(
        port,
        'POST',
        f'/api/revise/{quote(jid)}/video',
        json.dumps({'modes': ['full_score'], 'resolution': '720p', 'fps': 24}).encode('utf-8'),
        headers={'X-Session': sid_a, 'X-Token': tok_a, 'Content-Type': 'application/json'},
    )
    assert st_v2 == 200
    assert st_v3 == 429 and 'too many video exports' in err_v3['error']


def test_revise_frontend_exposes_dynamic_video_controls() -> None:
    rev_html = (server_mod.STATIC_DIR / 'revise.html').read_text(encoding='utf-8')
    rev_js = (server_mod.STATIC_DIR / 'revise.js').read_text(encoding='utf-8')
    app_js = (server_mod.STATIC_DIR / 'app.js').read_text(encoding='utf-8')
    err_js = (server_mod.STATIC_DIR / 'errors.js').read_text(encoding='utf-8')

    for token in (
        'id="video-full-cb"',
        'id="video-strip-cb"',
        'id="modal-video-opts"',
        'id="video-track-seg"',
        'id="video-res-seg"',
        'id="modal-video-result"',
    ):
        assert token in rev_html

    for token in ('/video', 'videoFullLabel', 'videoStripLabel', 'modalVideoRendering'):
        assert token in rev_js

    assert 'revActionVideo' in app_js and "mp4: 'MP4'" in app_js
    assert 'too many video exports' in err_js and 'no source video available' in err_js


def test_web_serves_adaptive_svg_favicon(serve) -> None:
    import xml.etree.ElementTree as ET

    _app, port = serve(FakePipeline)
    for icon_path in ('/favicon.svg', '/favicon.ico'):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        conn.request('GET', icon_path)
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        assert resp.status == 200
        assert resp.getheader('Content-Type') == 'image/svg+xml'
        root = ET.fromstring(body)
        assert root.tag.endswith('svg')

    link_tag = '<link rel="icon" type="image/svg+xml" href="/favicon.svg">'
    for page_name in ('index.html', 'revise.html'):
        assert link_tag in (server_mod.STATIC_DIR / page_name).read_text(encoding='utf-8')
    status, page = call(port, 'GET', '/')
    assert status == 200 and link_tag.encode('utf-8') in page


def test_revise_hosted_export_defers_download_and_simplifies_video_hints() -> None:
    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    errors_js_path = server_mod.STATIC_DIR / 'errors.js'
    revise_js_path = server_mod.STATIC_DIR / 'revise.js'
    rev_doc = {
        'title': 'Test',
        'original_title': 'Test',
        'byline': '',
        'original_byline': '',
        'name': 'test',
        'duration_seconds': 2.0,
        'system_breaks': None,
        'auto_system_breaks': [],
        'audio': {'mix': True, 'drums': True},
        'video': {'available': True, 'can_fetch': False},
        'kit': [
            {
                'id': 'kick',
                'name_zh': '底鼓',
                'name_en': 'Kick',
                'key_hint': '1',
                'group': 'core',
                'allowFlam': False,
                'staff_step': 'F',
                'staff_octave': 4,
                'notehead': 'normal',
            },
        ],
        'mutex_groups': [],
        'original_bars': [
            {
                'bar_index': 0,
                'bar_number': 1,
                'start_tick': 0,
                'duration_ticks': 1920,
                'start_seconds': 0.0,
                'end_seconds': 2.0,
                'subdivision': 16,
                'events': [],
            },
        ],
        'bars': [
            {
                'bar_index': 0,
                'bar_number': 1,
                'start_tick': 0,
                'duration_ticks': 1920,
                'start_seconds': 0.0,
                'end_seconds': 2.0,
                'subdivision': 16,
                'events': [],
            },
        ],
        'render': {'version': 'v1', 'layout': {'pages': [], 'measures': []}},
        'out_dir': '',
        'hosted': True,
        'purposes': ['read'],
    }

    driver_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const errorsSrc = fs.readFileSync(process.argv[1], 'utf8');
const reviseSrc = fs.readFileSync(process.argv[2], 'utf8');
const revDoc = JSON.parse(process.argv[3]);

function makeClassList() {
  const set = new Set();
  return {
    add: (c) => set.add(c),
    remove: (c) => set.delete(c),
    toggle: (c, f) => {
      const next = f === undefined ? !set.has(c) : Boolean(f);
      if (next) set.add(c); else set.delete(c);
    },
    contains: (c) => set.has(c),
  };
}
function makeEl(id = '') {
  return {
    id,
    href: '',
    children: [],
    hidden: false,
    disabled: false,
    checked: false,
    value: '',
    textContent: '',
    innerHTML: '',
    style: { setProperty() {} },
    dataset: {},
    classList: makeClassList(),
    setAttribute() {},
    append(...nodes) { this.children.push(...nodes); },
    appendChild(n) { this.children.push(n); return n; },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    addEventListener() {},
    remove() {},
    click() {},
    querySelectorAll: () => [],
  };
}

const byId = new Map();
function getEl(id) {
  if (!byId.has(id)) byId.set(id, makeEl(id));
  return byId.get(id);
}
const readCb = makeEl('cb-read');
readCb.name = 'export-purpose';
readCb.value = 'read';
readCb.checked = true;
const videoFullCb = getEl('video-full-cb');
videoFullCb.name = 'export-video';
videoFullCb.value = 'full_score';
const videoStripCb = getEl('video-strip-cb');
videoStripCb.name = 'export-video';
videoStripCb.value = 'video_strip';
getEl('export-contrib-cb').checked = false;
getEl('contrib-all-verified-cb').checked = true;
getEl('contrib-user').value = 'tester';
getEl('export-modal').hidden = true;
getEl('guide-modal').hidden = true;

const events = [];
const fakeDoc = {
  documentElement: {
    dataset: {},
    style: { setProperty() {} },
    clientHeight: 800,
    scrollTop: 0,
    scrollHeight: 1000,
  },
  body: { classList: makeClassList(), appendChild() {}, append() {} },
  title: '',
  getElementById: getEl,
  createElement: (tag) => {
    const el = makeEl(tag);
    if (tag === 'a') {
      el.click = () => events.push(`download:${el.href}`);
    }
    return el;
  },
  createElementNS: () => makeEl(),
  querySelector: (sel) => {
    if (sel === 'meta[name=token]') return { content: 'tok' };
    if (sel === 'meta[name=session]') return { content: 'sess' };
    if (sel === 'meta[name=job-id]') return { content: 'job1' };
    return null;
  },
  querySelectorAll: (sel) => {
    if (sel === 'input[name="export-purpose"]:checked') {
      return [readCb].filter((el) => el.checked);
    }
    if (sel === 'input[name="export-video"]:checked') {
      return [videoFullCb, videoStripCb].filter((el) => el.checked);
    }
    if (sel === 'input[name="export-video"]') {
      return [videoFullCb, videoStripCb];
    }
    return [];
  },
  addEventListener() {},
};

const enc = (s) => Buffer.from(s, 'utf8');
function makeSseResponse(chunks) {
  let i = 0;
  const ctype = 'text/event-stream; charset=utf-8';
  return {
    ok: true,
    status: 200,
    headers: { get: (k) => (k.toLowerCase() === 'content-type' ? ctype : null) },
    body: {
      getReader: () => ({
        read: async () => (
          i < chunks.length ? { done: false, value: chunks[i++] } : { done: true }
        ),
      }),
    },
  };
}

const ctx = vm.createContext({
  console,
  Math,
  JSON,
  Set,
  Map,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Promise,
  Error,
  URLSearchParams,
  document: fakeDoc,
  navigator: { platform: 'MacIntel', language: 'zh-CN' },
  localStorage: { getItem: () => null, setItem: () => {} },
  location: { pathname: '/revise/job1', search: '?sid=sess&keep=1', hash: '#top' },
  history: {
    replaced: '',
    replaceState(_s, _t, url) { this.replaced = url; },
  },
  Image: class { set src(_v) { if (this.onload) this.onload(); } },
  fetch: async (path) => {
    const url = String(path);
    if (url.endsWith('/batch')) return { ok: true, status: 200, json: async () => ({}) };
    if (url.endsWith('/engrave')) {
      events.push('fetch:engrave');
      if (ctx.__singleScoreOnly) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            purposes: ['daw'],
            files: ['song.mid'],
            download_files: [
              { name: 'song.mid', url: '/api/jobs/job1/download?file=song.mid' },
            ],
            download_url: '/api/jobs/job1/download',
            primary_download_url: '/api/jobs/job1/download?file=song.mid',
            warning: '',
          }),
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          purposes: ['read'],
          files: ['song.pdf', 'song-thumbnail.png', 'song-1.png', 'song-2.png'],
          download_files: [
            { name: 'song.pdf', url: '/api/jobs/job1/download?file=song.pdf' },
            { name: 'song-thumbnail.png', url: '/api/jobs/job1/download?file=song-thumbnail.png' },
            { name: 'song-1.png', url: '/api/jobs/job1/download?file=song-1.png' },
            { name: 'song-2.png', url: '/api/jobs/job1/download?file=song-2.png' },
          ],
          download_url: '/api/jobs/job1/download',
          warning: '',
        }),
      };
    }
    if (url.endsWith('/video')) {
      events.push('fetch:video');
      return makeSseResponse([
        enc('data: {"type":"progress","phase":"rendering_full_score","percent":50}\n\n'),
        enc(
          'data: {"type":"done","result":{"videos":[{"mode":"full_score",'
          + '"filename":"song-dynamic-score.mp4","size_bytes":1234567,'
          + '"download_url":"/api/jobs/job1/download?file=song-dynamic-score.mp4"}],'
          + '"video":{"available":true,"can_fetch":false}}}\n\n',
        ),
      ]);
    }
    if (url.endsWith('/contrib')) {
      events.push('fetch:contrib');
      return makeSseResponse([
        enc('data: {"type":"done","result":{"id":"deadbeef","size_bytes":500000}}\n\n'),
      ]);
    }
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(revDoc)) };
  },
  innerHeight: 800,
  scrollY: 0,
  pageYOffset: 0,
  addEventListener() {},
  scrollTo() {},
  setTimeout: () => 1,
  clearTimeout() {},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame() {},
  matchMedia: null,
  TextDecoder,
});
ctx.window = ctx;
ctx.globalThis = ctx;

vm.runInContext(errorsSrc, ctx);
vm.runInContext(
  `${reviseSrc}\n;globalThis.__runExport = () => runUnifiedExport();`
  + 'globalThis.__pageSvgUrl = (p, v) => pageSvgUrl(p, v);'
  + 'globalThis.__setLang = (v) => { lang = v; renderExportModalLabels(); };',
  ctx,
);

(async () => {
  await new Promise((r) => setImmediate(r));

  // 0. Strip ?sid= from address bar and preserve SESSION on hosted resource URLs
  assert.strictEqual(ctx.history.replaced, '/revise/job1?keep=1#top');
  assert.strictEqual(getEl('audio-mix').src, '/api/revise/job1/audio/mix?sid=sess');
  assert.strictEqual(getEl('audio-drums').src, '/api/revise/job1/audio/drums?sid=sess');
  assert.strictEqual(ctx.__pageSvgUrl(1, 'v1'), '/api/revise/job1/page/1.svg?v=v1&sid=sess');

  // 1. Dynamic video hints drop unnecessary "16:9 平滑滚动 / 上视频下谱" details
  ctx.__setLang('zh');
  assert.strictEqual(getEl('video-full-hint').textContent, 'MP4');
  assert.strictEqual(getEl('video-strip-hint').textContent, 'MP4');
  ctx.__setLang('en');
  assert.strictEqual(getEl('video-full-hint').textContent, 'MP4');
  assert.strictEqual(getEl('video-strip-hint').textContent, 'MP4');
  ctx.__setLang('zh');

  // 2. Score + Video: do NOT call triggerBrowserDownload before/during /video,
  // hide raw filenames, and show category links.
  ctx.__singleScoreOnly = false;
  readCb.checked = true;
  videoFullCb.checked = true;
  videoStripCb.checked = false;
  getEl('export-contrib-cb').checked = false;
  events.length = 0;
  await ctx.__runExport();
  assert.deepStrictEqual(events, ['fetch:engrave', 'fetch:video']);
  assert.strictEqual(getEl('modal-score-result').hidden, false);
  assert.strictEqual(getEl('modal-score-path').hidden, true);
  assert.strictEqual(getEl('modal-score-path').textContent, '');
  assert.strictEqual(getEl('modal-score-download').hidden, false);
  assert.strictEqual(getEl('modal-score-download').textContent, '打包下载全部 (.zip)');
  assert.strictEqual(getEl('modal-score-download').href, '/api/jobs/job1/download?sid=sess');
  assert.strictEqual(getEl('modal-score-links').hidden, false);
  assert.deepStrictEqual(
    getEl('modal-score-links').children.map((c) => c.textContent),
    ['PDF', 'PNG'],
  );
  assert.strictEqual(
    getEl('modal-score-links').children[0].href,
    '/api/jobs/job1/download?file=song.pdf&sid=sess',
  );
  assert.strictEqual(
    getEl('modal-score-links').children[1].href,
    '/api/jobs/job1/download?ext=png&sid=sess',
  );
  assert.strictEqual(getEl('modal-video-result').hidden, false);
  assert.strictEqual(getEl('modal-video-res-list').children.length, 1);
  const videoRowTexts = getEl('modal-video-res-list')
    .children[0]
    .children
    .map((c) => c.textContent);
  assert.ok(!videoRowTexts.some((txt) => txt.includes('song-dynamic-score.mp4')), videoRowTexts);
  assert.deepStrictEqual(videoRowTexts, ['全谱面动态鼓谱', '下载 MP4', '(1.2 MB)']);
  assert.strictEqual(getEl('modal-reveal-block').hidden, true);
  assert.strictEqual(getEl('modal-status').textContent, '导出完成');
  assert.strictEqual(getEl('modal-status').classList.contains('error'), false);

  // 3. Score + Contrib: defer download until after /contrib finishes
  readCb.checked = true;
  videoFullCb.checked = false;
  getEl('export-contrib-cb').checked = true;
  events.length = 0;
  await ctx.__runExport();
  assert.deepStrictEqual(
    events,
    ['fetch:engrave', 'fetch:contrib', 'download:/api/jobs/job1/download?sid=sess'],
  );

  // 4. Single video + Contrib: defer MP4 download until after /contrib finishes
  readCb.checked = false;
  videoFullCb.checked = true;
  getEl('export-contrib-cb').checked = true;
  events.length = 0;
  await ctx.__runExport();
  assert.deepStrictEqual(
    events,
    [
      'fetch:video',
      'fetch:contrib',
      'download:/api/jobs/job1/download?file=song-dynamic-score.mp4&sid=sess',
    ],
  );

  // 5. Single video only: auto-download MP4 at completion
  readCb.checked = false;
  videoFullCb.checked = true;
  getEl('export-contrib-cb').checked = false;
  events.length = 0;
  await ctx.__runExport();
  assert.deepStrictEqual(
    events,
    ['fetch:video', 'download:/api/jobs/job1/download?file=song-dynamic-score.mp4&sid=sess'],
  );

  // 6. Score only: auto-download ZIP at completion
  readCb.checked = true;
  videoFullCb.checked = false;
  getEl('export-contrib-cb').checked = false;
  events.length = 0;
  await ctx.__runExport();
  assert.deepStrictEqual(events, ['fetch:engrave', 'download:/api/jobs/job1/download?sid=sess']);

  // 7. Single-file hosted score: shows 下载结果 (<类别>) and hides #modal-score-links
  ctx.__singleScoreOnly = true;
  events.length = 0;
  await ctx.__runExport();
  assert.strictEqual(getEl('modal-score-download').textContent, '下载结果 (MIDI)');
  assert.strictEqual(
    getEl('modal-score-download').href,
    '/api/jobs/job1/download?file=song.mid&sid=sess',
  );
  assert.strictEqual(getEl('modal-score-links').hidden, true);
  assert.deepStrictEqual(
    events,
    ['fetch:engrave', 'download:/api/jobs/job1/download?file=song.mid&sid=sess'],
  );
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    subprocess.run(
        [node, '-e', driver_js, str(errors_js_path), str(revise_js_path), json.dumps(rev_doc)],
        check=True,
    )


def test_hosted_session_cookie_resync_sid_fallback_and_html_revise_errors(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, port = serve(
        FakePipeline,
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
        allowed_hosts=['autodrum.siweiyu.com'],
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    # 1. Cookie SameSite uses Lax on standalone HTTPS domain, None only on embedded iframe hosts
    for host, expected_ss in (
        ('autodrum.siweiyu.com', 'SameSite=Lax; Secure'),
        ('user-autodrum.hf.space', 'SameSite=None; Secure'),
    ):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn.request('GET', '/', headers={'Host': host, 'X-Forwarded-Proto': 'https'})
        resp = conn.getresponse()
        resp.read()
        sc = resp.getheader('Set-Cookie', '')
        conn.close()
        assert resp.status == 200
        assert expected_ss in sc, f'{host}: {sc}'

    # 2. Reproduce two-session overwrite: sid_a in tab, sid_b in browser Cookie
    sid_a, tok_a, _, _ = _open_hosted_session(port, host='autodrum.siweiyu.com')
    sid_b, _tok_b, _, _ = _open_hosted_session(port, host='autodrum.siweiyu.com')
    stale_cookie = f'{server_mod.SESSION_COOKIE}={sid_b}'

    # /api/state?sid=<sid_a>, /api/events?sid=<sid_a>, and POST /api/jobs re-sync Set-Cookie=<sid_a>
    conn_st = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_st.request('GET', f'/api/state?sid={quote(sid_a)}', headers={'Cookie': stale_cookie})
    resp_st = conn_st.getresponse()
    resp_st.read()
    sc_state = resp_st.getheader('Set-Cookie', '')
    conn_st.close()
    assert resp_st.status == 200 and f'{server_mod.SESSION_COOKIE}={sid_a}' in sc_state

    conn_ev = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_ev.request('GET', f'/api/events?sid={quote(sid_a)}', headers={'Cookie': stale_cookie})
    resp_ev = conn_ev.getresponse()
    sc_events = resp_ev.getheader('Set-Cookie', '')
    conn_ev.close()
    assert resp_ev.status == 200 and f'{server_mod.SESSION_COOKIE}={sid_a}' in sc_events

    conn_up = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_up.request(
        'POST',
        '/api/jobs',
        body=b'audio',
        headers={
            'Cookie': stale_cookie,
            'X-Session': sid_a,
            'X-Token': tok_a,
            'X-File-Name': 'race.mp3',
            'X-Kind': 'song',
            'X-Purposes': 'read',
            'Content-Type': 'application/octet-stream',
        },
    )
    resp_up = conn_up.getresponse()
    job_id = json.loads(resp_up.read())['id']
    sc_upload = resp_up.getheader('Set-Cookie', '')
    conn_up.close()
    assert resp_up.status == 201 and f'{server_mod.SESSION_COOKIE}={sid_a}' in sc_upload

    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap_a = call(port, 'GET', '/api/state', headers={'X-Session': sid_a})
        if snap_a['jobs'] and snap_a['jobs'][0]['status'] == 'done':
            break
        time.sleep(0.05)
    else:
        raise AssertionError('hosted job did not finish')
    cache_dir = tmp_path / 'rev_cache_fallback'
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / 'raw_prediction.json').write_text('{}', encoding='utf-8')
    with app._lock:
        app.jobs[job_id].cache_dir = cache_dir
        app.jobs[job_id].revision['revisable'] = True

    # 3. GET /revise/<id>?sid=<sid_a> works even when Cookie holds sid_b,
    # and refreshes Cookie=<sid_a>.
    conn_rev = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_rev.request(
        'GET', f'/revise/{quote(job_id)}?sid={quote(sid_a)}', headers={'Cookie': stale_cookie}
    )
    resp_rev = conn_rev.getresponse()
    rev_html = resp_rev.read()
    sc_rev = resp_rev.getheader('Set-Cookie', '')
    conn_rev.close()
    assert resp_rev.status == 200
    assert f'<meta name="session" content="{sid_a}"'.encode() in rev_html
    assert f'{server_mod.SESSION_COOKIE}={sid_a}' in sc_rev

    # 4. GET /revise/<id> auth/404 failures render friendly HTML; /api/revise/<id> stays JSON
    for url, caller_headers, expected_status in (
        (f'/revise/{quote(job_id)}', {'Cookie': stale_cookie}, 403),
        ('/revise/no_such_job', {}, 404),
    ):
        conn_err = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn_err.request('GET', url, headers=caller_headers)
        resp_err = conn_err.getresponse()
        body_err = resp_err.read()
        ctype = resp_err.getheader('Content-Type', '')
        conn_err.close()
        assert resp_err.status == expected_status
        assert ctype.startswith('text/html')
        assert b'href="/"' in body_err
        assert sid_a.encode() not in body_err and tok_a.encode() not in body_err

    st_api_403, json_403 = call(
        port, 'GET', f'/api/revise/{quote(job_id)}', headers={'Cookie': stale_cookie}
    )
    st_api_404, json_404 = call(port, 'GET', '/api/revise/no_such_job')
    assert st_api_403 == 403 and json_403['error'] == 'reload the page'
    assert st_api_404 == 404 and json_404['error'] == 'revision session not available'

    # 5. app.js attaches withHostedSid to hosted download & /revise/ links (not per-history links)
    app_js = (server_mod.STATIC_DIR / 'app.js').read_text(encoding='utf-8')
    assert 'item.download_url' not in app_js
    assert 'revealFile(item.path' not in app_js
    assert 'withHostedSid(job.download_url)' in app_js
    assert 'withHostedSid(item.url)' in app_js
    assert 'withHostedSid(`/revise/${encodeURIComponent(job.id)}`)' in app_js
    node = shutil.which('node')
    if node is not None:
        subprocess.run([node, '--check', str(server_mod.STATIC_DIR / 'app.js')], check=True)
        vm_check = (
            'const fs=require("fs"),vm=require("vm"),assert=require("assert");'
            'const m=fs.readFileSync(process.argv[1],"utf8")'
            '.match(/function withHostedSid\\(url\\)[\\s\\S]*?^\\}/m);'
            'assert.ok(m);'
            'const ctx={state:{hosted:true},activeSid:"s/1"};'
            'vm.runInNewContext(m[0],ctx);'
            'assert.strictEqual(ctx.withHostedSid("/revise/j1"),"/revise/j1?sid=s%2F1");'
            'assert.strictEqual(ctx.withHostedSid("/dl?file=a.pdf"),"/dl?file=a.pdf&sid=s%2F1");'
            'ctx.state.hosted=false;'
            'assert.strictEqual(ctx.withHostedSid("/revise/j1"),"/revise/j1");'
        )
        subprocess.run([node, '-e', vm_check, str(server_mod.STATIC_DIR / 'app.js')], check=True)


def test_hosted_ext_zip_download_asset_cache_busting_and_category_links(
    serve, tmp_path: Path
) -> None:
    import io
    import zipfile

    app, port = serve(
        FakePipeline,
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    sid, tok, index_bytes, _ = _open_hosted_session(port)
    index_html = index_bytes.decode('utf-8')
    for route, filename in (
        ('/app.css', 'app.css'),
        ('/errors.js', 'errors.js'),
        ('/app.js', 'app.js'),
    ):
        expected_v = server_mod._static_asset_version(filename)
        assert f'"{route}?v={expected_v}"' in index_html
    st_js, app_js_body = call(
        port, 'GET', f"/app.js?v={server_mod._static_asset_version('app.js')}"
    )
    assert st_js == 200 and app_js_body == (server_mod.STATIC_DIR / 'app.js').read_bytes()

    st_up, up_res = _hosted_upload(port, sid, tok, 'song.mp3', purposes='read')
    assert st_up == 201
    jid = up_res['id']
    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap = call(port, 'GET', '/api/state', headers={'X-Session': sid})
        if snap['jobs'] and snap['jobs'][0]['status'] == 'done':
            break
        time.sleep(0.05)
    else:
        raise AssertionError('hosted job did not finish')

    out_dir = tmp_path / 'hosted_multi_png'
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_file = out_dir / 'song.pdf'
    thumb_file = out_dir / 'song-thumbnail.png'
    p1_file = out_dir / 'song-1.png'
    p2_file = out_dir / 'song-2.png'
    mp4_file = out_dir / 'song-dynamic-score.mp4'
    pdf_file.write_bytes(b'%PDF-1.4\n')
    thumb_file.write_bytes(b'\x89PNG-THUMB')
    p1_file.write_bytes(b'\x89PNG-1')
    p2_file.write_bytes(b'\x89PNG-2')
    mp4_file.write_bytes(b'\x00\x00\x00\x18ftypmp42')

    rev_dir = tmp_path / 'rev_cache_assets'
    rev_dir.mkdir(parents=True, exist_ok=True)
    (rev_dir / 'raw_prediction.json').write_text('{}', encoding='utf-8')
    with app._lock:
        job = app.jobs[jid]
        job.cache_dir = rev_dir
        job.revision['revisable'] = True
        job.files = [
            str(pdf_file),
            str(thumb_file),
            str(p1_file),
            str(p2_file),
            str(mp4_file),
        ]

    # /revise/<id> injects ?v=<hash> for app.css, revise.css, errors.js, revise.js
    st_rev, rev_bytes = call(port, 'GET', f'/revise/{quote(jid)}?sid={quote(sid)}')
    rev_html = rev_bytes.decode('utf-8')
    assert st_rev == 200
    for route, filename in (
        ('/app.css', 'app.css'),
        ('/revise.css', 'revise.css'),
        ('/errors.js', 'errors.js'),
        ('/revise.js', 'revise.js'),
    ):
        expected_v = server_mod._static_asset_version(filename)
        assert f'"{route}?v={expected_v}"' in rev_html

    # ?ext=png packs all PNGs (including -thumbnail.png) into <name>-png.zip
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn.request('GET', f'/api/jobs/{quote(jid)}/download?ext=png&sid={quote(sid)}')
    resp_png = conn.getresponse()
    png_zip_bytes = resp_png.read()
    cd_png = resp_png.getheader('Content-Disposition', '')
    ctype_png = resp_png.getheader('Content-Type', '')
    conn.close()
    assert resp_png.status == 200 and ctype_png == 'application/zip'
    assert '-png.zip' in cd_png
    with zipfile.ZipFile(io.BytesIO(png_zip_bytes)) as zf:
        assert zf.namelist() == ['song-1.png', 'song-2.png', 'song-thumbnail.png']
        assert zf.read('song-thumbnail.png') == b'\x89PNG-THUMB'
        assert zf.read('song-1.png') == b'\x89PNG-1'

    # ?ext=pdf serves single PDF directly; missing or invalid ext -> 404
    dl_base = f'/api/jobs/{quote(jid)}/download'
    st_pdf, pdf_data = call(port, 'GET', f'{dl_base}?ext=pdf&sid={quote(sid)}')
    assert st_pdf == 200 and pdf_data == b'%PDF-1.4\n'
    assert call(port, 'GET', f'{dl_base}?ext=mid&sid={quote(sid)}')[0] == 404
    assert call(port, 'GET', f'{dl_base}?ext=bad/ext&sid={quote(sid)}')[0] == 404

    # Frontend hostedDownloadItems displays category labels only and groups multi-PNG via ?ext=png
    node = shutil.which('node')
    if node is not None:
        vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');
const fnMatch = src.match(/function hostedDownloadItems\(job\)[\s\S]*?^\}/m);
assert.ok(fnMatch, 'hostedDownloadItems missing');
const langObj = {
  zh: { videoFullMp4: '全谱面 MP4', videoStripMp4: '视频鼓谱 MP4' },
  en: { videoFullMp4: 'Full-score MP4', videoStripMp4: 'Video+score MP4' },
};
let curLang = 'zh';
const ctx = {
  Map,
  Array,
  String,
  encodeURIComponent,
  FORMATS: {
    musicxml: 'MusicXML',
    mid: 'MIDI',
    pdf: 'PDF',
    png: 'PNG',
    mscz: 'MuseScore',
    json: 'JSON',
    mp4: 'MP4',
  },
  t: (k) => langObj[curLang][k],
};
vm.runInNewContext(fnMatch[0], ctx);

const job1 = {
  download_url: '/api/jobs/j1/download',
  download_files: [
    { name: 'Long Song Name_1.pdf', url: '/api/jobs/j1/download?file=Long%20Song%20Name_1.pdf' },
    { name: 'Long Song Name_1-thumbnail.png', url: '/api/jobs/j1/download?file=thumb.png' },
    { name: 'Long Song Name_1-1.png', url: '/api/jobs/j1/download?file=p1.png' },
    { name: 'Long Song Name_1-2.png', url: '/api/jobs/j1/download?file=p2.png' },
    { name: 'Long Song Name_1-dynamic-score.mp4', url: '/api/jobs/j1/download?file=dyn.mp4' },
  ],
};
const labelsOf = (r) => Array.from(r.items, (x) => x.label);
const r1 = ctx.hostedDownloadItems(job1);
assert.strictEqual(r1.showAllZip, true);
assert.deepStrictEqual(labelsOf(r1), ['PDF', 'PNG', 'MP4']);
assert.strictEqual(r1.items[1].url, '/api/jobs/j1/download?ext=png');
assert.strictEqual(r1.items[2].url, '/api/jobs/j1/download?file=dyn.mp4');

const job2 = {
  download_url: '/api/jobs/j2/download',
  download_files: [
    { name: 'song-dynamic-score.mp4', url: '/api/jobs/j2/download?file=dyn.mp4' },
    { name: 'song-video-score.mp4', url: '/api/jobs/j2/download?file=strip.mp4' },
  ],
};
assert.deepStrictEqual(labelsOf(ctx.hostedDownloadItems(job2)), ['全谱面 MP4', '视频鼓谱 MP4']);
curLang = 'en';
assert.deepStrictEqual(
  labelsOf(ctx.hostedDownloadItems(job2)),
  ['Full-score MP4', 'Video+score MP4'],
);
"""
        subprocess.run([node, '-e', vm_js, str(server_mod.STATIC_DIR / 'app.js')], check=True)


def test_web_head_probes_for_health_and_root_without_minting_sessions(serve) -> None:
    def do_head(port: int, path: str, host: str | None = None) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        headers = {'Host': host} if host is not None else {}
        conn.request('HEAD', path, headers=headers)
        resp = conn.getresponse()
        body = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, hdrs, body

    _local_app, local_port = serve(FakePipeline)
    st, hdrs, body = do_head(local_port, '/health')
    assert st == 200 and body == b''
    assert hdrs.get('content-type', '').startswith('application/json')
    assert hdrs.get('cache-control') == 'no-store'

    for root_path in ('/', '/index.html'):
        st_r, hdrs_r, body_r = do_head(local_port, root_path)
        assert st_r == 200 and body_r == b''
        assert hdrs_r.get('content-type', '').startswith('text/html')
        assert hdrs_r.get('cache-control') == 'no-store'

    assert do_head(local_port, '/nope')[0] == 404

    hosted_app, hosted_port = serve(
        FakePipeline,
        hosted=True,
        allowed_hosts=('autodrum.siweiyu.com',),
    )
    # /health probe succeeds even with an arbitrary Host header (same as do_GET).
    st_hh, _, body_hh = do_head(hosted_port, '/health', host='probe.internal')
    assert st_hh == 200 and body_hh == b''

    # / rejects unallowed Host, accepts allowed Host, and does not mint a session.
    assert do_head(hosted_port, '/', host='evil.example')[0] == 403
    st_hl, hdrs_hl, body_hl = do_head(hosted_port, '/', host='autodrum.siweiyu.com')
    assert st_hl == 200 and body_hl == b''
    assert 'set-cookie' not in hdrs_hl
    with hosted_app._lock:
        assert hosted_app._sessions == {}


def test_hosted_client_duration_precheck_in_app_js() -> None:
    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');

const videoReMatch = src.match(/const VIDEO_EXT = \/[^;]+;/);
const audioReMatch = src.match(/const EXTENSIONS = \[[\s\S]*?\];\s*const AUDIO = [^;]+;/);
const probeMatch = src.match(/function probeLocalMediaDuration[\s\S]*?^\}/m);
const fmtMatch = src.match(/function formatExceededMinutes[\s\S]*?^\}/m);
const addMatch = src.match(/async function addFiles\(items\)[\s\S]*?^\}/m);
const tooLargeZh = src.match(/tooLarge:\s*\(size,\s*max\)\s*=>\s*`[^`]+`/);
const tooLongZh = src.match(/tooLong:\s*\(actualMin,\s*maxMin\)\s*=>\s*`[^`]+`/);
const tooLargeEn = src.match(
  /en:\s*\{[\s\S]*?(tooLarge:\s*\(size,\s*max\)\s*=>\s*`[^`]+`)/,
);
const tooLongEn = src.match(
  /en:\s*\{[\s\S]*?(tooLong:\s*\(actualMin,\s*maxMin\)\s*=>\s*`[^`]+`)/,
);
assert.ok(videoReMatch && audioReMatch && probeMatch && fmtMatch && addMatch);
assert.ok(tooLargeZh && tooLongZh && tooLargeEn && tooLongEn);

const urlToFile = new Map();
const createdUrls = [];
const revokedUrls = [];
const createdTags = [];
let urlSeq = 0;

const LANG = {};
vm.runInNewContext(
  `LANG.zh = { ${tooLargeZh[0]}, ${tooLongZh[0]}, skippedFiles: (n) => 'skip:' + n.length };`
  + `LANG.en = { ${tooLargeEn[1]}, ${tooLongEn[1]}, skippedFiles: (n) => 'skip:' + n.length };`,
  { LANG },
);

let curLang = 'zh';
const pending = [];
const notices = [];
let renderedCount = 0;
const state = {
  hosted: true,
  max_upload_bytes: 30 * 1024 * 1024,
  max_duration_seconds: 420,
};

const ctx = {
  Promise,
  Set,
  Number,
  Math,
  RegExp,
  setTimeout,
  clearTimeout,
  pending,
  state,
  megabytes: (b) => `${(b / (1024 * 1024)).toFixed(1)} MB`,
  t: (k, ...a) => {
    const v = LANG[curLang][k];
    return typeof v === 'function' ? v(...a) : v;
  },
  say: (msg, isErr) => { notices.push({ msg, isErr: Boolean(isErr) }); },
  renderPending: () => { renderedCount += 1; },
  URL: {
    createObjectURL: (f) => {
      urlSeq += 1;
      const u = `blob:mock-${urlSeq}`;
      urlToFile.set(u, f);
      createdUrls.push(u);
      return u;
    },
    revokeObjectURL: (u) => { revokedUrls.push(u); },
  },
  document: {
    createElement: (tag) => {
      createdTags.push(tag);
      const el = {
        tag,
        preload: '',
        muted: false,
        duration: NaN,
        onloadedmetadata: null,
        ondurationchange: null,
        onerror: null,
        _src: '',
        removeAttribute: (name) => {
          if (name === 'src') el._src = '';
        },
        load: () => {},
      };
      Object.defineProperty(el, 'src', {
        get: () => el._src,
        set: (u) => {
          el._src = u;
          const f = urlToFile.get(u);
          setTimeout(() => {
            if (!f) return;
            if (f._err) {
              if (el.onerror) el.onerror();
            } else {
              el.duration = f._dur;
              if (el.onloadedmetadata) el.onloadedmetadata();
            }
          }, f?._delay || 2);
        },
      });
      return el;
    },
  },
};

const code = [
  audioReMatch[0],
  videoReMatch[0],
  probeMatch[0],
  fmtMatch[0],
  addMatch[0],
].join('\n');
vm.runInNewContext(code, ctx);

async function run() {
  // 1. Oversized file (>30 MB) fails fast without creating a blob URL
  await ctx.addFiles([{
    path: 'huge.mp3',
    file: { name: 'huge.mp3', size: 31 * 1024 * 1024, _dur: 120 },
  }]);
  assert.strictEqual(createdUrls.length, 0);
  assert.strictEqual(pending.length, 0);
  assert.ok(notices.at(-1).isErr && notices.at(-1).msg.includes('31.0 MB'));

  // 2. 428s MP3 uses <audio>, shows Chinese error, revokes blob URL, keeps pending empty
  await ctx.addFiles([{
    path: 'long.mp3',
    file: { name: 'long.mp3', size: 16 * 1024 * 1024, _dur: 428 },
  }]);
  assert.strictEqual(createdTags.at(-1), 'audio');
  assert.strictEqual(revokedUrls.length, createdUrls.length);
  assert.strictEqual(pending.length, 0);
  assert.strictEqual(
    notices.at(-1).msg,
    '音频时长超出限制（约 7.1 分钟，单曲上限 7 分钟），建议截取片段后重试',
  );
  assert.strictEqual(notices.at(-1).isErr, true);

  // 3. 420.4s MP4 uses <video>, shows English error with 7.1 min (not 7.0)
  curLang = 'en';
  await ctx.addFiles([{
    path: 'edge.mp4',
    file: { name: 'edge.mp4', type: 'video/mp4', size: 10 * 1024 * 1024, _dur: 420.4 },
  }]);
  assert.strictEqual(createdTags.at(-1), 'video');
  assert.strictEqual(revokedUrls.length, createdUrls.length);
  assert.strictEqual(pending.length, 0);
  assert.strictEqual(
    notices.at(-1).msg,
    'Audio is too long (7.1 min; max 7 min); trim to a shorter clip and retry',
  );

  // 4. Valid 210s MP3 passes pre-check
  curLang = 'zh';
  await ctx.addFiles([{
    path: 'ok.mp3',
    file: { name: 'ok.mp3', size: 5 * 1024 * 1024, _dur: 210 },
  }]);
  assert.strictEqual(pending.map((x) => x.path).join(','), 'ok.mp3');
  assert.strictEqual(notices.at(-1).msg, '');

  // 5. Unsupported browser format (onerror) and Infinity duration fail-open into pending
  await ctx.addFiles([
    { path: 'badcodec.wma', file: { name: 'badcodec.wma', size: 2 * 1024 * 1024, _err: true } },
    { path: 'inf.ogg', file: { name: 'inf.ogg', size: 2 * 1024 * 1024, _dur: Infinity } },
  ]);
  assert.strictEqual(
    pending.map((x) => x.path).join(','),
    'ok.mp3,badcodec.wma,inf.ogg',
  );
  assert.strictEqual(revokedUrls.length, createdUrls.length);

  // 6. Concurrent overlapping drops of the same path do not duplicate pending items
  await Promise.all([
    ctx.addFiles([{
      path: 'race.mp3',
      file: { name: 'race.mp3', size: 1024, _dur: 100, _delay: 20 },
    }]),
    ctx.addFiles([{
      path: 'race.mp3',
      file: { name: 'race.mp3', size: 1024, _dur: 100, _delay: 10 },
    }]),
  ]);
  assert.strictEqual(pending.filter((x) => x.path === 'race.mp3').length, 1);

  // 7. Local mode skips duration pre-check completely even for 428s files
  const beforeUrls = createdUrls.length;
  state.hosted = false;
  await ctx.addFiles([{
    path: 'local-long.mp3',
    file: { name: 'local-long.mp3', size: 40 * 1024 * 1024, _dur: 428 },
  }]);
  assert.strictEqual(createdUrls.length, beforeUrls);
  assert.ok(pending.some((x) => x.path === 'local-long.mp3'));
  assert.ok(renderedCount >= 7);
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    subprocess.run([node, '-e', vm_js, str(server_mod.STATIC_DIR / 'app.js')], check=True)


def test_decode_error_formatting_and_server_disconnect_suppression(capsys) -> None:
    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    err_js = str(server_mod.STATIC_DIR / 'errors.js')
    vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const ctx = vm.createContext({ console, globalThis: {} });
ctx.window = ctx;
ctx.globalThis = ctx;
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);
const fmt = ctx.AutoDrumErrors.formatError;

const cases = [
  ['audio decode failed for bad.m4a: moov atom not found', 'zh', '音频解码失败'],
  [
    'audio decode failed for bad.m4a: moov atom not found',
    'en',
    'Could not decode this audio file',
  ],
  [
    "Command '['ffmpeg', '-f', 'f32le', '-acodec', 'pcm_f32le']' returned non-zero exit status 1.",
    'zh',
    '音频解码失败',
  ],
  [
    'audio decode failed for silent.mp4: Output file does not contain any stream',
    'zh',
    '未检测到有效音轨',
  ],
  [
    'audio decode failed for silent.mp4: Output file does not contain any stream',
    'en',
    'No playable audio stream',
  ],
  ['ffmpeg produced zero audio samples for empty.m4a', 'zh', '未检测到有效音轨'],
  ['decoded audio truncated: 12.0s of 180.0s (bad.mp3)', 'zh', '不完整或中途损坏'],
  ['decoded audio truncated: 12.0s of 180.0s (bad.mp3)', 'en', 'incomplete or corrupted'],
  ['audio decode timed out for slow.m4a', 'zh', '音频解码超时'],
  ['audio decode timed out for slow.m4a', 'en', 'Audio decoding timed out'],
  ['audio too long (max 420s)', 'zh', '单曲上限 7 分钟'],
  ['audio too long (max 420s)', 'en', 'max 7 min'],
];
for (const [raw, lang, substr] of cases) {
  const out = fmt(raw, { lang });
  assert.ok(out.includes(substr), `lang=${lang} raw=${raw} -> ${out}`);
}
"""
    subprocess.run([node, '-e', vm_js, err_js], check=True)

    srv = server_mod.Server.__new__(server_mod.Server)
    for exc_cls in (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        try:
            raise exc_cls('client vanished')
        except exc_cls:
            srv.handle_error(None, ('127.0.0.1', 12345))
    captured = capsys.readouterr()
    assert captured.err == ''

    try:
        raise RuntimeError('genuine bug')
    except RuntimeError:
        srv.handle_error(None, ('127.0.0.1', 12345))
    captured = capsys.readouterr()
    assert 'RuntimeError: genuine bug' in captured.err


def test_revise_mobile_default_zoom_safe_center_and_touch_guard() -> None:
    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    rev_css = (server_mod.STATIC_DIR / 'revise.css').read_text(encoding='utf-8')
    assert 'justify-content: safe center;' in rev_css
    assert '@media (max-width: 640px)' in rev_css
    assert 'padding: 12px 8px 80px;' in rev_css

    errors_js_path = server_mod.STATIC_DIR / 'errors.js'
    revise_js_path = server_mod.STATIC_DIR / 'revise.js'
    rev_doc = {
        'title': 'Mobile Test',
        'original_title': 'Mobile Test',
        'byline': '',
        'original_byline': '',
        'name': 'mobile_test',
        'duration_seconds': 2.0,
        'system_breaks': None,
        'auto_system_breaks': [],
        'audio': {'mix': True, 'drums': True},
        'video': {'available': False, 'can_fetch': False},
        'kit': [
            {
                'id': 'kick',
                'name_zh': '底鼓',
                'name_en': 'Kick',
                'key_hint': '1',
                'group': 'core',
                'allowFlam': False,
                'staff_step': 'F',
                'staff_octave': 4,
                'notehead': 'normal',
            },
        ],
        'mutex_groups': [],
        'original_bars': [
            {
                'bar_index': 0,
                'bar_number': 1,
                'start_tick': 0,
                'duration_ticks': 1920,
                'start_seconds': 0.0,
                'end_seconds': 2.0,
                'subdivision': 16,
                'events': [],
            },
        ],
        'bars': [
            {
                'bar_index': 0,
                'bar_number': 1,
                'start_tick': 0,
                'duration_ticks': 1920,
                'start_seconds': 0.0,
                'end_seconds': 2.0,
                'subdivision': 16,
                'events': [],
            },
        ],
        'render': {
            'version': 'v1',
            'layout': {
                'pages': [
                    {'page': 1, 'width': 1000, 'height': 1414},
                    {'page': 2, 'width': 1000, 'height': 1414},
                ],
                'measures': [],
                'rows': [],
            },
        },
        'out_dir': '',
        'hosted': True,
        'purposes': ['read'],
    }

    driver_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const errorsSrc = fs.readFileSync(process.argv[1], 'utf8');
const reviseSrc = fs.readFileSync(process.argv[2], 'utf8');
const revDoc = JSON.parse(process.argv[3]);

function makeClassList() {
  const set = new Set();
  return {
    add: (c) => set.add(c),
    remove: (c) => set.delete(c),
    toggle: (c, f) => {
      const next = f === undefined ? !set.has(c) : Boolean(f);
      if (next) set.add(c); else set.delete(c);
    },
    contains: (c) => set.has(c),
  };
}

function attachEvents(obj) {
  const listeners = new Map();
  obj.addEventListener = (type, fn) => {
    if (!listeners.has(type)) listeners.set(type, []);
    listeners.get(type).push(fn);
  };
  obj.dispatch = (type, ev = {}) => {
    for (const fn of listeners.get(type) || []) fn(ev);
  };
  return obj;
}

function makeEl(id = '') {
  const el = {
    id,
    href: '',
    children: [],
    parentElement: null,
    hidden: false,
    disabled: false,
    checked: false,
    value: '',
    textContent: '',
    innerHTML: '',
    scrollLeft: 0,
    scrollTop: 0,
    scrollWidth: 390,
    scrollHeight: 800,
    clientWidth: 390,
    clientHeight: 800,
    clientLeft: 0,
    clientTop: 0,
    style: { setProperty() {} },
    dataset: {},
    classList: makeClassList(),
    setAttribute() {},
    append(...nodes) { this.children.push(...nodes); },
    appendChild(n) { this.children.push(n); return n; },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    remove() {},
    click() { this.dispatch('click', {}); },
    querySelectorAll: () => [],
    closest: () => null,
    getBoundingClientRect: () => ({
      left: 0,
      top: 0,
      right: 390,
      bottom: 800,
      width: 390,
      height: 800,
    }),
  };
  return attachEvents(el);
}

const byId = new Map();
function getEl(id) {
  if (!byId.has(id)) byId.set(id, makeEl(id));
  return byId.get(id);
}

const viewerEl = getEl('viewer');
const pagesEl = getEl('pages');
pagesEl.parentElement = viewerEl;
getEl('export-modal').hidden = true;
getEl('guide-modal').hidden = true;
getEl('marquee-box').hidden = true;

const cssVars = {};
const bodyEl = attachEvents({ classList: makeClassList(), appendChild() {}, append() {} });
const fakeDoc = attachEvents({
  documentElement: {
    dataset: {},
    style: { setProperty: (k, v) => { cssVars[k] = v; } },
    clientHeight: 800,
    scrollTop: 0,
    scrollHeight: 1000,
  },
  body: bodyEl,
  title: '',
  getElementById: getEl,
  createElement: (tag) => makeEl(tag),
  createElementNS: () => makeEl(),
  querySelector: (sel) => {
    if (sel === 'meta[name=token]') return { content: 'tok' };
    if (sel === 'meta[name=session]') return { content: 'sess' };
    if (sel === 'meta[name=job-id]') return { content: 'job1' };
    return null;
  },
  querySelectorAll: () => [],
});

let computedPadding = '8px';
const ctx = vm.createContext({
  console,
  Math,
  JSON,
  Set,
  Map,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Promise,
  Error,
  URLSearchParams,
  document: fakeDoc,
  navigator: { platform: 'iPhone', language: 'zh-CN' },
  localStorage: { getItem: () => null, setItem: () => {} },
  location: { pathname: '/revise/job1', search: '', hash: '' },
  history: { replaceState() {} },
  Image: class { set src(_v) { queueMicrotask(() => { if (this.onload) this.onload(); }); } },
  fetch: async (path) => {
    const url = String(path);
    if (url.endsWith('/batch')) return { ok: true, status: 200, json: async () => ({}) };
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(revDoc)) };
  },
  innerWidth: 390,
  innerHeight: 844,
  scrollY: 0,
  pageYOffset: 0,
  getComputedStyle: (el) => (
    el === viewerEl
      ? { paddingLeft: computedPadding, paddingRight: computedPadding }
      : { paddingLeft: '0px', paddingRight: '0px' }
  ),
  scrollTo() {},
  setTimeout: () => 1,
  clearTimeout() {},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame() {},
  matchMedia: null,
  TextDecoder,
});
attachEvents(ctx);
ctx.window = ctx;
ctx.globalThis = ctx;

vm.runInContext(errorsSrc, ctx);
vm.runInContext(reviseSrc, ctx);

(async () => {
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  // 1. Mobile viewport (390px, 8px side padding -> 374px) defaults to 44%
  assert.strictEqual(cssVars['--zoom'], '0.44');
  assert.strictEqual(getEl('zoom-reset').textContent, '44%');

  // 2. Manual zoom-in changes percentage, zoom-reset returns to device default + scrollLeft = 0
  getEl('zoom-in').click();
  assert.strictEqual(getEl('zoom-reset').textContent, '56%');
  viewerEl.scrollLeft = 120;
  getEl('zoom-reset').click();
  assert.strictEqual(cssVars['--zoom'], '0.44');
  assert.strictEqual(getEl('zoom-reset').textContent, '44%');
  assert.strictEqual(viewerEl.scrollLeft, 0);

  // 3. Overview on narrow viewport stays single-page width fit (44%)
  getEl('zoom-overview').click();
  assert.strictEqual(cssVars['--zoom'], '0.44');
  assert.strictEqual(getEl('zoom-reset').textContent, '44%');

  // 4. Orientation/width changes auto-refit when not manually zoomed; height-only resize keeps zoom
  ctx.innerWidth = 844;
  viewerEl.clientWidth = 844;
  computedPadding = '20px';
  ctx.dispatch('resize');
  assert.strictEqual(cssVars['--zoom'], '0.95');
  assert.strictEqual(getEl('zoom-reset').textContent, '95%');

  viewerEl.clientWidth = 500;
  ctx.dispatch('resize');
  assert.strictEqual(getEl('zoom-reset').textContent, '95%');

  ctx.innerWidth = 1280;
  viewerEl.clientWidth = 1280;
  ctx.dispatch('resize');
  assert.strictEqual(cssVars['--zoom'], '1');
  assert.strictEqual(getEl('zoom-reset').textContent, '100%');

  // Once user manually zooms, subsequent width changes respect manual zoom
  getEl('zoom-in').click();
  assert.strictEqual(getEl('zoom-reset').textContent, '112%');
  ctx.innerWidth = 390;
  viewerEl.clientWidth = 390;
  computedPadding = '8px';
  ctx.dispatch('resize');
  assert.strictEqual(getEl('zoom-reset').textContent, '112%');

  // 5. Touch pointerdown + move on #viewer must not trigger marquee drag selection
  viewerEl.dispatch('pointerdown', {
    pointerType: 'touch',
    pointerId: 1,
    button: 0,
    shiftKey: false,
    clientX: 40,
    clientY: 120,
    target: { closest: () => null },
  });
  ctx.dispatch('pointermove', {
    pointerType: 'touch',
    pointerId: 1,
    clientX: 140,
    clientY: 220,
  });
  assert.strictEqual(bodyEl.classList.contains('is-marquee'), false);
  assert.strictEqual(getEl('marquee-box').hidden, true);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    subprocess.run(
        [
            node,
            '-e',
            driver_js,
            str(errors_js_path),
            str(revise_js_path),
            json.dumps(rev_doc),
        ],
        check=True,
    )


def test_hosted_session_max_age_resilient_cookie_and_cross_tab_recovery(
    serve, tmp_path: Path
) -> None:
    app, port = serve(
        FakePipeline,
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
        allowed_hosts=['autodrum.siweiyu.com'],
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    # 1. Persistent Max-Age=7200 on HTTPS (SameSite=Lax / SameSite=None) and HTTP
    for headers, expected_parts in (
        (
            {'Host': 'autodrum.siweiyu.com', 'X-Forwarded-Proto': 'https'},
            ('Max-Age=7200', 'SameSite=Lax; Secure'),
        ),
        (
            {'Host': 'user-autodrum.hf.space', 'X-Forwarded-Proto': 'https'},
            ('Max-Age=7200', 'SameSite=None; Secure'),
        ),
        (
            {'Host': '127.0.0.1'},
            ('Max-Age=7200', 'SameSite=Lax'),
        ),
    ):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn.request('GET', '/', headers=headers)
        resp = conn.getresponse()
        resp.read()
        sc = resp.getheader('Set-Cookie', '')
        conn.close()
        assert resp.status == 200
        for part in expected_parts:
            assert part in sc, f'{headers}: {sc}'

    # 2. Resilient _cookie_sid() ignores malformed sibling cookies
    sid, tok, _, _ = _open_hosted_session(port, host='autodrum.siweiyu.com')
    dirty_cookie = f'bad:name=foo[bar]; broken; {server_mod.SESSION_COOKIE}={sid}; other="v"'
    st_dirty, dirty_state = call(port, 'GET', '/api/state', headers={'Cookie': dirty_cookie})
    assert st_dirty == 200 and dirty_state['session_ok'] is True

    # 3. /revise/<id> 403 HTML includes one-shot storage recovery; 404 HTML does not
    job_id = 'revjob1'
    cache_dir = tmp_path / 'rev_cache_recover'
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / 'raw_prediction.json').write_text('{}', encoding='utf-8')
    with app._lock:
        app.jobs[job_id] = server_mod.Job(
            id=job_id,
            name='demo',
            filename='demo.mp3',
            upload=None,
            kind='song',
            purposes=('read',),
            out_dir=tmp_path,
            title='Demo',
            byline=None,
            status='done',
            owner_sid=sid,
            cache_dir=cache_dir,
        )
    sid_other, _tok_other, _, _ = _open_hosted_session(port, host='autodrum.siweiyu.com')
    st_403, html_403 = call(
        port,
        'GET',
        f'/revise/{job_id}',
        headers={'Cookie': f'{server_mod.SESSION_COOKIE}={sid_other}'},
    )
    st_404, html_404 = call(port, 'GET', '/revise/missing_job')
    assert st_403 == 403
    assert b'autodrum_hosted_session' in html_403 and b'autodrum_revise_retry:' in html_403
    assert sid.encode() not in html_403 and tok.encode() not in html_403
    assert st_404 == 404 and b'autodrum_revise_retry:' not in html_404

    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    # 4. revise.js persists session to both storages, clears retry marker, and keeps ?sid on .brand
    rev_vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const errorsSrc = fs.readFileSync(process.argv[1], 'utf8');
const reviseSrc = fs.readFileSync(process.argv[2], 'utf8');

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: (k) => { map.delete(k); },
    _map: map,
  };
}
function makeEl(id = '') {
  return {
    id,
    href: '/',
    children: [],
    parentElement: null,
    hidden: false,
    disabled: false,
    checked: false,
    value: '',
    textContent: '',
    innerHTML: '',
    scrollLeft: 0,
    scrollTop: 0,
    clientWidth: 1280,
    clientHeight: 800,
    style: { setProperty() {} },
    dataset: {},
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute() {},
    append() {},
    appendChild(n) { return n; },
    replaceChildren() {},
    remove() {},
    addEventListener() {},
    querySelectorAll: () => [],
  };
}

const byId = new Map();
const getEl = (id) => {
  if (!byId.has(id)) byId.set(id, makeEl(id));
  return byId.get(id);
};
getEl('export-modal').hidden = true;
getEl('guide-modal').hidden = true;
const brandLink = makeEl('brand');
const sessStore = makeStorage({ 'autodrum_revise_retry:/revise/revjob1': 'old_sid' });
const localStore = makeStorage();

const fakeDoc = {
  documentElement: { dataset: {}, style: { setProperty() {} }, clientHeight: 800 },
  body: { classList: { add() {}, remove() {}, toggle() {}, contains: () => false } },
  title: '',
  getElementById: getEl,
  createElement: (t) => makeEl(t),
  createElementNS: () => makeEl(),
  querySelector: (sel) => {
    if (sel === 'meta[name=token]') return { content: 'tok_rev' };
    if (sel === 'meta[name=session]') return { content: 'sid_rev' };
    if (sel === 'meta[name=job-id]') return { content: 'revjob1' };
    if (sel === '#rev-header .brand') return brandLink;
    return null;
  },
  querySelectorAll: () => [],
  addEventListener() {},
};

const ctx = vm.createContext({
  console, Math, JSON, Set, Map, Array, Object, Number, String, Boolean, Promise, Error,
  URLSearchParams,
  document: fakeDoc,
  navigator: { platform: 'iPhone', language: 'zh-CN' },
  sessionStorage: sessStore,
  localStorage: localStore,
  location: { pathname: '/revise/revjob1', search: '?sid=sid_rev', hash: '' },
  history: { replaceState() {} },
  Image: class { set src(_v) { if (this.onload) this.onload(); } },
  fetch: async (path) => {
    if (String(path).endsWith('/batch')) return { ok: true, status: 200, json: async () => ({}) };
    return {
      ok: true,
      status: 200,
      json: async () => ({
        title: 'T', original_title: 'T', byline: '', original_byline: '', name: 't',
        duration_seconds: 1, system_breaks: null, auto_system_breaks: [],
        audio: { mix: false, drums: false }, video: { available: false, can_fetch: false },
        kit: [], mutex_groups: [], original_bars: [], bars: [],
        render: { version: 'v1', layout: { pages: [], measures: [], rows: [] } },
        out_dir: '', hosted: true, purposes: ['read'],
      }),
    };
  },
  innerWidth: 390,
  innerHeight: 844,
  scrollY: 0,
  pageYOffset: 0,
  addEventListener() {},
  scrollTo() {},
  setTimeout: () => 1,
  clearTimeout() {},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame() {},
  matchMedia: null,
  TextDecoder,
});
ctx.window = ctx;
ctx.globalThis = ctx;
vm.runInContext(errorsSrc, ctx);
vm.runInContext(reviseSrc, ctx);

(async () => {
  await new Promise((r) => setImmediate(r));
  const expected = JSON.stringify({ sid: 'sid_rev', token: 'tok_rev' });
  assert.strictEqual(sessStore.getItem('autodrum_hosted_session'), expected);
  assert.strictEqual(localStore.getItem('autodrum_hosted_session'), expected);
  assert.strictEqual(sessStore.getItem('autodrum_revise_retry:/revise/revjob1'), null);
  assert.strictEqual(brandLink.href, '/?sid=sid_rev');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    subprocess.run(
        [
            node,
            '-e',
            rev_vm_js,
            str(server_mod.STATIC_DIR / 'errors.js'),
            str(server_mod.STATIC_DIR / 'revise.js'),
        ],
        check=True,
    )

    # 5. app.js strips ?sid=, recovers cross-tab localStorage session when empty, else keeps own
    app_vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const appSrc = fs.readFileSync(process.argv[1], 'utf8');
const topMatch = appSrc.match(/'use strict';[\s\S]*?(?=const STAGES =)/);
const sessMatch = appSrc.match(
  /const HOSTED_SESSION_KEY =[\s\S]*?async function startEvents\(\)[\s\S]*?^\}/m,
);
assert.ok(topMatch && sessMatch);

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
  };
}

async function runCase({ seedSession, seedLocal, initialJobs, search }) {
  const sessStore = makeStorage(seedSession);
  const localStore = makeStorage(seedLocal);
  const esUrls = [];
  const fetchedUrls = [];
  const applied = [];
  let replacedUrl = null;
  const ctx = vm.createContext({
    console, JSON, Set, Array, Object, Promise, RegExp, URLSearchParams,
    encodeURIComponent,
    document: {
      querySelector: (sel) => {
        if (sel === 'meta[name=token]') return { content: 'tok_new' };
        if (sel === 'meta[name=session]') return { content: 'sid_new' };
        return null;
      },
    },
    location: { pathname: '/', search, hash: '#top' },
    history: { replaceState(_s, _t, u) { replacedUrl = u; } },
    sessionStorage: sessStore,
    localStorage: localStore,
    state: { jobs: initialJobs },
    apply: (ev) => {
      applied.push(ev);
      if (ev.type === 'state') ctx.state = ev.state;
    },
    fetch: async (url) => {
      fetchedUrls.push(String(url));
      return {
        ok: true,
        status: 200,
        json: async () => ({
          session_ok: true,
          jobs: [{ id: 'j_saved' }],
        }),
      };
    },
    EventSource: class {
      constructor(url) { esUrls.push(url); }
    },
  });
  ctx.window = ctx;
  ctx.globalThis = ctx;
  vm.runInContext(`${topMatch[0]}\n${sessMatch[0]}`, ctx);
  await ctx.startEvents();
  return { ctx, sessStore, localStore, esUrls, fetchedUrls, applied, replacedUrl };
}

(async () => {
  // Empty new tab recovers session from localStorage & strips ?sid= from URL bar
  const c1 = await runCase({
    seedSession: {},
    seedLocal: {
      autodrum_hosted_session: JSON.stringify({ sid: 'sid_saved', token: 'tok_saved' }),
    },
    initialJobs: [],
    search: '?sid=sid_new&keep=1',
  });
  assert.strictEqual(c1.replacedUrl, '/?keep=1#top');
  assert.deepStrictEqual(c1.fetchedUrls, ['/api/state?sid=sid_saved']);
  assert.deepStrictEqual(c1.esUrls, ['/api/events?sid=sid_saved']);
  assert.strictEqual(
    c1.sessStore.getItem('autodrum_hosted_session'),
    JSON.stringify({ sid: 'sid_saved', token: 'tok_saved' }),
  );

  // waitForSessionReady blocks until async recovery completes; SSE onerror triggers state sync
  let releaseRecovery;
  const recoveryGate = new Promise((r) => { releaseRecovery = r; });
  const esInstances = [];
  const syncUrls = [];
  const syncApplied = [];
  let stateCallCount = 0;
  const ctx3 = vm.createContext({
    console, JSON, Set, Array, Object, Promise, RegExp, URLSearchParams,
    encodeURIComponent,
    document: {
      querySelector: (sel) => {
        if (sel === 'meta[name=token]') return { content: 'tok_new' };
        if (sel === 'meta[name=session]') return { content: 'sid_new' };
        return null;
      },
    },
    location: { pathname: '/', search: '', hash: '' },
    history: { replaceState() {} },
    sessionStorage: makeStorage({}),
    localStorage: makeStorage({
      autodrum_hosted_session: JSON.stringify({ sid: 'sid_saved', token: 'tok_saved' }),
    }),
    state: { jobs: [] },
    apply: (ev) => {
      syncApplied.push(ev);
      if (ev.type === 'state') ctx3.state = ev.state;
    },
    fetch: async (url) => {
      syncUrls.push(String(url));
      stateCallCount += 1;
      if (stateCallCount === 1) await recoveryGate;
      return {
        ok: true,
        status: 200,
        json: async () => ({
          session_ok: true,
          jobs: [{ id: stateCallCount === 1 ? 'j_saved' : 'j_after_err' }],
        }),
      };
    },
    EventSource: class {
      constructor(url) {
        this.url = url;
        this.readyState = 1;
        this.onmessage = null;
        this.onerror = null;
        esInstances.push(this);
      }
      close() { this.readyState = 2; }
    },
  });
  ctx3.window = ctx3;
  ctx3.globalThis = ctx3;
  vm.runInContext(`${topMatch[0]}\n${sessMatch[0]}`, ctx3);
  const startPromise = ctx3.startEvents();
  let waiterResolved = false;
  const waiter = ctx3.waitForSessionReady().then(() => { waiterResolved = true; });
  await new Promise((r) => setImmediate(r));
  assert.strictEqual(waiterResolved, false);
  releaseRecovery();
  await Promise.all([startPromise, waiter]);
  assert.strictEqual(waiterResolved, true);
  assert.strictEqual(ctx3.state.jobs[0].id, 'j_saved');
  assert.strictEqual(esInstances.length, 1);
  assert.strictEqual(esInstances[0].url, '/api/events?sid=sid_saved');
  esInstances[0].onerror();
  await new Promise((r) => setImmediate(r));
  assert.strictEqual(syncUrls.length, 2);
  assert.strictEqual(syncUrls[1], '/api/state?sid=sid_saved');
  assert.strictEqual(ctx3.state.jobs[0].id, 'j_after_err');

  // Tab that already has server-matched active jobs keeps its own session
  const c2 = await runCase({
    seedSession: {},
    seedLocal: {
      autodrum_hosted_session: JSON.stringify({ sid: 'sid_other', token: 'tok_other' }),
    },
    initialJobs: [{ id: 'j_current' }],
    search: '',
  });
  assert.deepStrictEqual(c2.fetchedUrls, []);
  assert.deepStrictEqual(c2.esUrls, ['/api/events?sid=sid_new']);
  assert.strictEqual(
    c2.localStore.getItem('autodrum_hosted_session'),
    JSON.stringify({ sid: 'sid_new', token: 'tok_new' }),
  );
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    subprocess.run([node, '-e', app_vm_js, str(server_mod.STATIC_DIR / 'app.js')], check=True)


def test_subprocess_text_calls_enforce_utf8_and_probe_handles_non_gbk_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast

    src_root = Path(server_mod.__file__).resolve().parents[2]
    subprocess_names = {'run', 'Popen', 'check_output', 'check_call', 'call'}
    violations: list[str] = []
    checked = 0
    for py_path in sorted(src_root.rglob('*.py')):
        tree = ast.parse(py_path.read_text(encoding='utf-8'), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == 'subprocess'
                and func.attr in subprocess_names
            ):
                continue
            kw = {item.arg: item.value for item in node.keywords if item.arg is not None}
            is_text = any(
                k in kw and isinstance(kw[k], ast.Constant) and kw[k].value is True
                for k in ('text', 'universal_newlines')
            )
            if not is_text:
                continue
            checked += 1
            enc_ok = (
                'encoding' in kw
                and isinstance(kw['encoding'], ast.Constant)
                and isinstance(kw['encoding'].value, str)
                and kw['encoding'].value.lower() == 'utf-8'
            )
            err_ok = (
                'errors' in kw
                and isinstance(kw['errors'], ast.Constant)
                and isinstance(kw['errors'].value, str)
                and bool(kw['errors'].value)
            )
            if not (enc_ok and err_ok):
                rel = py_path.relative_to(src_root)
                violations.append(f'{rel}:{node.lineno}')
    assert checked >= 20
    assert not violations, f'text subprocess calls missing utf-8/errors: {violations}'

    assert '[Console]::OutputEncoding = [System.Text.Encoding]::UTF8;' in Path(
        server_mod.__file__
    ).read_text(encoding='utf-8')

    import audioprep.decode as decode_mod

    dummy_m4a = tmp_path / 'track.m4a'
    dummy_m4a.write_bytes(b'\x00\x00\x00\x18ftypM4A ')
    fake_ffmpeg = tmp_path / 'ffmpeg'
    seen_calls: list[dict[str, object]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_calls.append({'cmd': cmd, **kwargs})
        assert kwargs.get('encoding') == 'utf-8'
        assert kwargs.get('errors') == 'replace'
        stderr = (
            'Metadata:\n'
            '  copyright       : \u00a7 2026 测试\u30c6\u30b9\u30c8 \U0001f941\n'
            '  Duration: 00:03:25.50, start: 0.000000, bitrate: 256 kb/s\n'
            '  Stream #0:0: Audio: aac (LC), 44100 Hz, stereo, fltp\n'
        )
        return subprocess.CompletedProcess(cmd, 0, stdout='', stderr=stderr)

    monkeypatch.setattr(decode_mod, 'find_ffmpeg', lambda: str(fake_ffmpeg))
    monkeypatch.setattr(server_mod.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(server_mod.subprocess, 'run', fake_run)

    dur = server_mod._probe_audio_duration(dummy_m4a, max_probe_seconds=420.0)
    assert dur == pytest.approx(205.5)
    assert len(seen_calls) == 1


def test_revise_loading_speed_gzip_cache_prewarm_and_progressive_client(
    serve: Callable[..., tuple[App, int]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scorecraft.render as render_mod
    from scorecraft import RenderReport

    prewarm_done = threading.Event()
    render_calls = 0

    def fake_svg_render(
        xml_path: Path, out_dir: Path, *, formats: Any = (), **_kwargs: Any
    ) -> RenderReport:
        nonlocal render_calls
        render_calls += 1
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = xml_path.stem
        outputs: dict[str, str] = {}
        pages: dict[str, tuple[str, ...]] = {}
        if 'svg' in formats:
            svg1 = out_dir / f'{stem}-1.svg'
            svg1.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg">'
                + ('<!-- drum-score -->' * 120)
                + '</svg>',
                encoding='utf-8',
            )
            mpos = out_dir / f'{stem}.mpos'
            mpos.write_text(
                '<score><elements>'
                '<element id="0" x="13000" y="25000" sx="30000" sy="3600" page="0"/>'
                '</elements><events><event elid="0" position="0"/></events></score>',
                encoding='utf-8',
            )
            spos = out_dir / f'{stem}.spos'
            spos.write_text(
                '<score><elements>'
                '<element id="0" x="18000" y="25000" sx="0" sy="3600" page="0"/>'
                '</elements><events><event elid="0" position="0"/></events></score>',
                encoding='utf-8',
            )
            outputs['mpos'] = str(mpos)
            outputs['spos'] = str(spos)
            pages['svg'] = (str(svg1),)
        prewarm_done.set()
        return RenderReport(available=True, outputs=outputs, pages=pages)

    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_svg_render)

    app, port = serve(
        FakePipeline,
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')
    sid, _tok, _, _ = _open_hosted_session(port)

    # 1. Versioned static asset sends immutable Cache-Control and gzip when accepted
    js_ver = server_mod._static_asset_version('revise.js')
    conn_js = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_js.request('GET', f'/revise.js?v={js_ver}', headers={'Accept-Encoding': 'gzip'})
    resp_js = conn_js.getresponse()
    body_js = resp_js.read()
    conn_js.close()
    assert resp_js.status == 200
    assert resp_js.getheader('Content-Encoding') == 'gzip'
    assert 'Accept-Encoding' in resp_js.getheader('Vary', '')
    assert resp_js.getheader('Cache-Control') == 'public, max-age=31536000, immutable'
    assert gzip.decompress(body_js) == (server_mod.STATIC_DIR / 'revise.js').read_bytes()

    # Unversioned or stale static asset keeps no-store
    conn_plain = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_plain.request('GET', '/revise.js')
    resp_plain = conn_plain.getresponse()
    body_plain = resp_plain.read()
    conn_plain.close()
    assert resp_plain.status == 200
    assert resp_plain.getheader('Content-Encoding') is None
    assert resp_plain.getheader('Cache-Control') == 'no-store'
    assert body_plain == (server_mod.STATIC_DIR / 'revise.js').read_bytes()

    # 2. Dummy '{}' raw_prediction.json skips prewarm; real prediction triggers it once
    dummy_id = 'dummy_job'
    dummy_dir = tmp_path / 'dummy_rev'
    dummy_dir.mkdir(parents=True, exist_ok=True)
    (dummy_dir / 'raw_prediction.json').write_text('{}', encoding='utf-8')
    with app._lock:
        app.jobs[dummy_id] = server_mod.Job(
            id=dummy_id,
            name='dummy',
            filename='dummy.mp3',
            upload=None,
            kind='song',
            purposes=('read',),
            out_dir=tmp_path,
            title='Dummy',
            byline=None,
            status='done',
            owner_sid=sid,
            cache_dir=dummy_dir,
        )
        app.jobs[dummy_id].revision['revisable'] = True

    conn_d = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_d.request('GET', f'/revise/{dummy_id}?sid={quote(sid)}')
    conn_d.getresponse().read()
    conn_d.close()
    time.sleep(0.08)
    assert render_calls == 0

    real_id = 'fast_job'
    real_dir = tmp_path / 'real_rev'
    real_dir.mkdir(parents=True, exist_ok=True)
    raw_doc = {
        'title': 'Fast Revise Song',
        'bpm': 120.0,
        'meter': [4, 4],
        'revision_meta': {
            'title': 'Fast Revise Song',
            'byline': '',
            'kind': 'song',
            'bpm': 120.0,
            'numerator': 4,
            'denominator': 4,
            'duration_seconds': 8.0,
            'auto_system_breaks': [],
        },
        'quantized': {
            'score_bars': [
                {
                    'bar_index': 0,
                    'start_tick': 0,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 0.0,
                    'end_seconds': 2.0,
                    'events': [{'bar_tick': 0, 'label': 'kick'}],
                }
            ]
        },
    }
    (real_dir / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')
    with app._lock:
        app.jobs[real_id] = server_mod.Job(
            id=real_id,
            name='fast',
            filename='fast.mp3',
            upload=None,
            kind='song',
            purposes=('read',),
            out_dir=tmp_path,
            title='Fast Revise Song',
            byline=None,
            status='done',
            owner_sid=sid,
            cache_dir=real_dir,
        )
        app.jobs[real_id].revision['revisable'] = True

    conn_p = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_p.request(
        'GET', f'/revise/{real_id}?sid={quote(sid)}', headers={'Accept-Encoding': 'gzip'}
    )
    resp_p = conn_p.getresponse()
    body_p = resp_p.read()
    conn_p.close()
    assert resp_p.status == 200
    assert resp_p.getheader('Content-Encoding') == 'gzip'
    html_p = gzip.decompress(body_p).decode('utf-8')
    assert 'id="viewer-loading"' in html_p
    assert 'id="audio-mix" preload="none"' in html_p
    assert 'id="audio-drums" preload="none"' in html_p
    assert prewarm_done.wait(timeout=3.0)
    # Give worker thread a moment to finish writing cache after render_with_musescore returns
    deadline = time.time() + 2.0
    while not (real_dir / 'preview' / 'current.txt').is_file() and time.time() < deadline:
        time.sleep(0.02)
    assert (real_dir / 'preview' / 'current.txt').is_file()
    assert render_calls == 1

    # 3. /api/revise/<id> hits cached preview (render_calls stays 1) and gzips JSON
    conn_api = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_api.request(
        'GET', f'/api/revise/{real_id}?sid={quote(sid)}', headers={'Accept-Encoding': 'gzip'}
    )
    resp_api = conn_api.getresponse()
    body_api = resp_api.read()
    conn_api.close()
    assert resp_api.status == 200
    assert resp_api.getheader('Content-Encoding') == 'gzip'
    rev_state = json.loads(gzip.decompress(body_api).decode('utf-8'))
    assert render_calls == 1
    svg_ver = rev_state['render']['version']

    # Second GET /revise/<id> sees preview/current.txt and does not re-prewarm
    conn_p2 = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_p2.request('GET', f'/revise/{real_id}?sid={quote(sid)}')
    conn_p2.getresponse().read()
    conn_p2.close()
    time.sleep(0.08)
    assert render_calls == 1

    # 4. /api/revise/<id>/page/1.svg?v=<ver> gzips SVG and keeps private max-age=3600
    conn_svg = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_svg.request(
        'GET',
        f'/api/revise/{real_id}/page/1.svg?v={quote(svg_ver)}&sid={quote(sid)}',
        headers={'Accept-Encoding': 'gzip'},
    )
    resp_svg = conn_svg.getresponse()
    body_svg = resp_svg.read()
    conn_svg.close()
    assert resp_svg.status == 200
    assert resp_svg.getheader('Content-Encoding') == 'gzip'
    assert 'Accept-Encoding' in resp_svg.getheader('Vary', '')
    assert resp_svg.getheader('Cache-Control') == 'private, max-age=3600'
    assert b'<svg ' in gzip.decompress(body_svg)

    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    # 5. revise.js skips hosted /batch, renders without waiting for Image(), upgrades audio lazily
    client_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const errorsSrc = fs.readFileSync(process.argv[1], 'utf8');
const reviseSrc = fs.readFileSync(process.argv[2], 'utf8');
const fetchedUrls = [];
const preloadedUrls = [];

function makeClassList() {
  const set = new Set();
  return {
    add: (...xs) => xs.forEach((x) => set.add(x)),
    remove: (...xs) => xs.forEach((x) => set.delete(x)),
    toggle: (x, f) => (
      f === undefined ? !set.delete(x) && !!set.add(x) : (f ? set.add(x) : set.delete(x))
    ),
    contains: (x) => set.has(x),
  };
}
function makeEl(tag = '') {
  const listeners = new Map();
  const el = {
    tagName: String(tag).toUpperCase(),
    id: '',
    children: [],
    parentElement: null,
    hidden: false,
    disabled: false,
    checked: false,
    value: '',
    textContent: '',
    src: '',
    href: '',
    alt: '',
    draggable: true,
    decoding: '',
    fetchPriority: '',
    preload: 'none',
    readyState: 0,
    networkState: 0,
    currentTime: 0,
    duration: 30,
    playbackRate: 1,
    paused: true,
    ended: false,
    loadCalls: 0,
    playCalls: 0,
    scrollTop: 0,
    scrollLeft: 0,
    clientWidth: 960,
    clientHeight: 800,
    style: { setProperty() {} },
    dataset: {},
    classList: makeClassList(),
    setAttribute() {},
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
    addEventListener(type, fn, opts) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push({ fn, once: Boolean(opts && opts.once) });
    },
    removeEventListener(type, fn) {
      if (!listeners.has(type)) return;
      listeners.set(type, listeners.get(type).filter((x) => x.fn !== fn));
    },
    dispatchEvent(type) {
      const list = [...(listeners.get(type) || [])];
      for (const entry of list) {
        if (entry.once) el.removeEventListener(type, entry.fn);
        entry.fn({ target: el });
      }
    },
    append(...nodes) {
      for (const n of nodes) {
        if (n && typeof n === 'object') {
          n.parentElement = el;
          el.children.push(n);
        }
      }
    },
    appendChild(n) { el.append(n); return n; },
    replaceChildren(...nodes) { el.children = []; el.append(...nodes); },
    load() { el.loadCalls += 1; },
    play: async () => { el.playCalls += 1; el.paused = false; },
    pause() { el.paused = true; },
    querySelectorAll: () => [],
  };
  return el;
}

const byId = new Map();
const getEl = (id) => {
  if (!byId.has(id)) {
    const el = makeEl(id);
    el.id = id;
    byId.set(id, el);
  }
  return byId.get(id);
};
getEl('export-modal').hidden = true;
getEl('guide-modal').hidden = true;
getEl('viewer-loading').hidden = true;
getEl('pages').parentElement = getEl('viewer');

const fakeDoc = {
  documentElement: { dataset: {}, style: { setProperty() {} }, clientHeight: 800 },
  body: { classList: makeClassList() },
  title: '',
  activeElement: null,
  getElementById: getEl,
  createElement: (t) => makeEl(t),
  createElementNS: (_ns, t) => makeEl(t),
  querySelector: (sel) => {
    if (sel === 'meta[name=token]') return { content: 'tok' };
    if (sel === 'meta[name=session]') return { content: 'sess' };
    if (sel === 'meta[name=job-id]') return { content: 'job1' };
    return null;
  },
  querySelectorAll: () => [],
  addEventListener() {},
};

const revPayload = {
  title: 'Fast Demo', original_title: 'Fast Demo', byline: '', original_byline: '',
  name: 'fast_demo', duration_seconds: 30, system_breaks: null, auto_system_breaks: [],
  audio: { mix: true, drums: true }, video: { available: false, can_fetch: false },
  kit: [{ id: 'kick', label_zh: '底鼓', label_en: 'Kick', key: '0' }],
  mutex_groups: [],
  original_bars: [{
    bar_index: 0, bar_number: 1, duration_ticks: 1920,
    start_seconds: 0, end_seconds: 2, subdivision: 16, events: [],
  }],
  bars: [{
    bar_index: 0, bar_number: 1, duration_ticks: 1920,
    start_seconds: 0, end_seconds: 2, subdivision: 16, events: [],
  }],
  render: {
    version: 'v1',
    layout: {
      pages: [
        { page: 1, width: 1000, height: 1414, file: 'p-1.svg' },
        { page: 2, width: 1000, height: 1414, file: 'p-2.svg' },
      ],
      measures: [],
      rows: [],
    },
  },
  out_dir: '', hosted: true, purposes: ['read'],
};

const ctx = vm.createContext({
  console, Math, JSON, Set, Map, Array, Object, Number, String, Boolean, Promise, Error,
  URLSearchParams,
  document: fakeDoc,
  navigator: { platform: 'MacIntel', language: 'zh-CN' },
  localStorage: { getItem: () => null, setItem() {} },
  location: { pathname: '/revise/job1', search: '', hash: '' },
  history: { replaceState() {} },
  // Image never fires onload: init() must NOT block on preloadRender!
  Image: class { set src(v) { preloadedUrls.push(v); } },
  fetch: async (url) => {
    fetchedUrls.push(String(url));
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(revPayload)) };
  },
  innerWidth: 1280,
  innerHeight: 800,
  scrollY: 0,
  pageYOffset: 0,
  addEventListener() {},
  scrollTo() {},
  setTimeout: () => 1,
  clearTimeout() {},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame() {},
  matchMedia: null,
  TextDecoder,
});
ctx.window = ctx;
ctx.globalThis = ctx;

vm.runInContext(errorsSrc, ctx);
vm.runInContext(`${reviseSrc}\n;globalThis.__playAt = (s) => playAt(s);`, ctx);

(async () => {
  await new Promise((r) => setImmediate(r));
  assert.ok(!fetchedUrls.some((u) => u.includes('/api/revise/batch')), fetchedUrls);
  assert.strictEqual(preloadedUrls.length, 0);
  assert.strictEqual(getEl('viewer-loading').hidden, true);
  assert.strictEqual(getEl('pages').children.length, 2);

  const img1 = getEl('pages').children[0].children[0];
  const img2 = getEl('pages').children[1].children[0];
  assert.strictEqual(img1.fetchPriority, 'high');
  assert.strictEqual(img1.decoding, 'async');
  assert.strictEqual(img2.decoding, 'async');
  assert.notStrictEqual(img2.fetchPriority, 'high');

  const mix = getEl('audio-mix');
  assert.strictEqual(mix.preload, 'none');
  assert.strictEqual(mix.loadCalls, 0);

  // Page 1 SVG load upgrades active track preload from none -> metadata
  img1.dispatchEvent('load');
  assert.strictEqual(mix.preload, 'metadata');
  assert.strictEqual(mix.loadCalls, 1);

  // playAt on unloaded preload="none" audio calls load(), awaits metadata, seeks, plays
  mix.preload = 'none';
  mix.readyState = 0;
  mix.loadCalls = 0;
  const playPromise = ctx.__playAt(12.5);
  assert.strictEqual(mix.preload, 'auto');
  assert.strictEqual(mix.loadCalls, 1);
  mix.readyState = 1;
  mix.dispatchEvent('loadedmetadata');
  await playPromise;
  assert.strictEqual(mix.currentTime, 12.5);
  assert.strictEqual(mix.playCalls, 1);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    subprocess.run(
        [
            node,
            '-e',
            client_js,
            str(server_mod.STATIC_DIR / 'errors.js'),
            str(server_mod.STATIC_DIR / 'revise.js'),
        ],
        check=True,
    )


def test_hosted_state_dir_persists_sessions_outputs_and_revisions_across_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import zipfile

    import autodrum.web as web_mod
    import scorecraft.engraver as engraver
    import scorecraft.render as render_mod
    from scorecraft import RenderReport

    parsed = web_mod.build_parser().parse_args(
        ['--hosted', '--state-dir', str(tmp_path / 'cli_state')]
    )
    assert parsed.hosted is True
    assert parsed.state_dir == tmp_path / 'cli_state'

    raw_doc = {
        'title': 'Persist Song',
        'bpm': 120.0,
        'meter': [4, 4],
        'revision_meta': {
            'title': 'Persist Song',
            'byline': '',
            'kind': 'song',
            'bpm': 120.0,
            'numerator': 4,
            'denominator': 4,
            'duration_seconds': 4.0,
            'auto_system_breaks': [],
        },
        'quantized': {
            'score_bars': [
                {
                    'bar_index': 0,
                    'start_tick': 0,
                    'duration_ticks': 1920,
                    'numerator': 4,
                    'denominator': 4,
                    'start_seconds': 0.0,
                    'end_seconds': 2.0,
                    'events': [{'bar_tick': 0, 'label': 'kick'}],
                }
            ]
        },
    }

    class PersistPipeline(FakePipeline):
        def run(
            self,
            source: Path,
            out_dir: Path,
            options: RunOptions,
            *,
            name: str,
            report: Callable[[str, str, dict[str, Any]], None],
        ) -> RunResult:
            res = super().run(source, out_dir, options, name=name, report=report)
            if options.cache_dir is not None:
                options.cache_dir.mkdir(parents=True, exist_ok=True)
                (options.cache_dir / 'raw_prediction.json').write_text(
                    json.dumps(raw_doc), encoding='utf-8'
                )
                (options.cache_dir / 'mix.mp3').write_bytes(b'ID3mix')
            return res

    def fake_render(
        xml_path: Path, out_dir: Path, *, formats: Any = (), **_kwargs: Any
    ) -> RenderReport:
        outputs: dict[str, str] = {}
        pages: dict[str, tuple[str, ...]] = {}
        stem = xml_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            if fmt == 'png':
                f_png = out_dir / f'{stem}-1.png'
                f_png.write_bytes(b'pngdata')
                pages['png'] = (str(f_png),)
            elif fmt not in ('svg', 'mpos', 'spos'):
                f = out_dir / f'{stem}.{fmt}'
                f.write_bytes(b'data')
                outputs[fmt] = str(f)
        if 'svg' in formats:
            svg1 = out_dir / f'{stem}-1.svg'
            svg1.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 1000"></svg>',
                encoding='utf-8',
            )
            mpos = out_dir / f'{stem}.mpos'
            spos = out_dir / f'{stem}.spos'
            mpos.write_text(
                '<score><elements>'
                '<element id="0" x="13000" y="25000" sx="30000" sy="3600" page="0"/>'
                '</elements><events><event elid="0" position="0"/></events></score>',
                encoding='utf-8',
            )
            spos.write_text(
                '<score><elements>'
                '<element id="0" x="18000" y="25000" sx="0" sy="3600" page="0"/>'
                '</elements><events><event elid="0" position="0"/></events></score>',
                encoding='utf-8',
            )
            outputs['mpos'] = str(mpos)
            outputs['spos'] = str(spos)
            pages['svg'] = (str(svg1),)
        return RenderReport(available=True, outputs=outputs, pages=pages)

    monkeypatch.setattr(render_mod, 'render_with_musescore', fake_render)
    monkeypatch.setattr(engraver, 'render_with_musescore', fake_render)

    state_dir = tmp_path / 'hosted_state'
    default_out = tmp_path / 'unused_out'

    def start_instance() -> tuple[Any, App, int]:
        app = App(
            PersistPipeline,
            default_out,
            hosted=True,
            max_upload_bytes=1024 * 1024,
            max_duration_seconds=None,
            state_dir=state_dir,
        )
        srv = make_server(app, '127.0.0.1', 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        app.start()
        wait_for(srv.server_port, lambda s: s['warmup']['state'] == 'ready')
        return srv, app, srv.server_port

    srv1, app1, port1 = start_instance()
    try:
        sid, tok, _, _ = _open_hosted_session(port1)
        st_up, created = _hosted_upload(port1, sid, tok, 'persist.mp3', purposes='read,daw')
        assert st_up == 201
        job_id = created['id']

        deadline = time.time() + 10
        while time.time() < deadline:
            _, snap1 = call(port1, 'GET', '/api/state', headers={'X-Session': sid})
            if snap1['jobs'] and snap1['jobs'][0]['status'] == 'done':
                break
            time.sleep(0.05)
        else:
            raise AssertionError('job did not complete before restart')

        st_dl1, _ = call(port1, 'GET', f'/api/jobs/{quote(job_id)}/download?sid={quote(sid)}')
        assert st_dl1 == 200

        st_rs1, rstate1 = call(port1, 'GET', f'/api/revise/{quote(job_id)}?sid={quote(sid)}')
        assert st_rs1 == 200
        orig_eid = rstate1['bars'][0]['events'][0]['id']

        draft_body = json.dumps({
            'title': 'Revised Title',
            'byline': 'ByTester',
            'bars': [
                {
                    'bar_index': 0,
                    'subdivision': 16,
                    'events': [{'id': orig_eid, 'bar_tick': 0, 'labels': ['snare']}],
                }
            ],
        }).encode('utf-8')
        rev_headers = {'X-Session': sid, 'X-Token': tok, 'Content-Type': 'application/json'}
        st_dr1, dr1 = call(
            port1, 'POST', f'/api/revise/{quote(job_id)}/draft', draft_body, headers=rev_headers
        )
        assert st_dr1 == 200 and dr1['revision']['modified'] == 1

        st_en1, _ = call(
            port1,
            'POST',
            f'/api/revise/{quote(job_id)}/engrave',
            json.dumps({'purposes': ['read', 'daw']}).encode('utf-8'),
            headers=rev_headers,
        )
        assert st_en1 == 200

        # Seed expired job, orphan output dir, and expired idle session before shutdown
        exp_cache = state_dir / 'revise' / 'expired_job'
        exp_cache.mkdir(parents=True, exist_ok=True)
        (exp_cache / 'raw_prediction.json').write_text(json.dumps(raw_doc), encoding='utf-8')
        (exp_cache / server_mod.JOB_META_FILENAME).write_text(
            json.dumps({
                'version': 1,
                'id': 'expired_job',
                'name': 'expired_job',
                'filename': 'expired.mp3',
                'kind': 'song',
                'purposes': ['read'],
                'owner_sid': sid,
                'expires_at': time.time() - 30.0,
                'files': [],
            }),
            encoding='utf-8',
        )
        exp_out = state_dir / 'outputs' / 'expired_job'
        exp_out.mkdir(parents=True, exist_ok=True)
        (exp_out / 'stale.pdf').write_bytes(b'old')
        orphan_out = state_dir / 'outputs' / 'orphan_dir'
        orphan_out.mkdir(parents=True, exist_ok=True)
        (orphan_out / 'junk.txt').write_text('junk', encoding='utf-8')

        sessions_path = state_dir / server_mod.HOSTED_SESSIONS_FILENAME
        sess_doc = json.loads(sessions_path.read_text(encoding='utf-8'))
        sess_doc['sessions']['expired_idle_sid'] = {
            'token': 'dead_tok',
            'seen_at': time.time() - 100000.0,
        }
        sessions_path.write_text(json.dumps(sess_doc), encoding='utf-8')
    finally:
        srv1.shutdown()
        srv1.server_close()
        app1.close()

    # Persisted files survive shutdown cleanly
    assert (state_dir / server_mod.HOSTED_SESSIONS_FILENAME).is_file()
    assert (state_dir / 'revise' / job_id / 'draft.json').is_file()
    assert (state_dir / 'outputs' / job_id).is_dir()

    # Restart instance #2 on the same state_dir
    srv2, app2, port2 = start_instance()
    try:
        st_s2, snap2 = call(port2, 'GET', f'/api/state?sid={quote(sid)}')
        assert st_s2 == 200 and snap2['session_ok'] is True
        assert len(snap2['jobs']) == 1
        restored_job = snap2['jobs'][0]
        assert restored_job['id'] == job_id
        assert restored_job['revision']['modified'] == 1
        assert restored_job['revision']['meta_changed'] is True
        assert restored_job['revision']['exported_score'] is True
        assert len(restored_job['revision']['history']) >= 1
        assert restored_job['download_files']

        # Download ZIP works after restart
        st_dl2, zip_bytes = call(
            port2, 'GET', f'/api/jobs/{quote(job_id)}/download?sid={quote(sid)}'
        )
        assert st_dl2 == 200
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            assert any(name.endswith('.pdf') for name in zf.namelist())
            assert any(name.endswith('.mid') for name in zf.namelist())

        # Revise page & state API preserve saved edits and allow drafting with original token
        st_rp2, html_rp2 = call(port2, 'GET', f'/revise/{quote(job_id)}?sid={quote(sid)}')
        assert st_rp2 == 200 and tok.encode() in html_rp2
        st_rs2, rstate2 = call(port2, 'GET', f'/api/revise/{quote(job_id)}?sid={quote(sid)}')
        assert st_rs2 == 200
        assert rstate2['title'] == 'Revised Title'
        assert rstate2['byline'] == 'ByTester'
        assert rstate2['bars'][0]['events'][0]['labels'] == ['snare']

        draft_body2 = json.dumps({
            'title': 'Revised Title 2',
            'byline': 'ByTester',
            'bars': [
                {
                    'bar_index': 0,
                    'subdivision': 16,
                    'events': [{'id': orig_eid, 'bar_tick': 0, 'labels': ['crash']}],
                }
            ],
        }).encode('utf-8')
        rev_headers = {'X-Session': sid, 'X-Token': tok, 'Content-Type': 'application/json'}
        st_dr2, dr2 = call(
            port2, 'POST', f'/api/revise/{quote(job_id)}/draft', draft_body2, headers=rev_headers
        )
        assert st_dr2 == 200 and dr2['title'] == 'Revised Title 2'

        # Foreign session cannot access restored job
        sid_other, _tok_other, _, _ = _open_hosted_session(port2)
        other_hdr = {'Cookie': f'{server_mod.SESSION_COOKIE}={sid_other}', 'X-Session': sid_other}
        assert call(port2, 'GET', f'/revise/{quote(job_id)}', headers=other_hdr)[0] == 403
        assert call(port2, 'GET', f'/api/revise/{quote(job_id)}', headers=other_hdr)[0] == 403
        assert (
            call(port2, 'GET', f'/api/jobs/{quote(job_id)}/download', headers=other_hdr)[0] == 403
        )

        # Expired job, orphan outputs dir, and expired idle session were cleaned at startup
        assert not exp_cache.exists()
        assert not exp_out.exists()
        assert not orphan_out.exists()
        saved_sess2 = json.loads(
            (state_dir / server_mod.HOSTED_SESSIONS_FILENAME).read_text(encoding='utf-8')
        )
        assert sid in saved_sess2['sessions']
        assert 'expired_idle_sid' not in saved_sess2['sessions']

        # Deleting the job clears persisted folders so instance #3 does not resurrect it
        st_del, _ = call(
            port2,
            'DELETE',
            f'/api/jobs/{quote(job_id)}',
            headers={'X-Session': sid, 'X-Token': tok},
        )
        assert st_del == 200
        assert not (state_dir / 'revise' / job_id).exists()
        assert not (state_dir / 'outputs' / job_id).exists()
    finally:
        srv2.shutdown()
        srv2.server_close()
        app2.close()

    srv3, app3, port3 = start_instance()
    try:
        st_s3, snap3 = call(port3, 'GET', f'/api/state?sid={quote(sid)}')
        assert st_s3 == 200 and snap3['session_ok'] is True and snap3['jobs'] == []
    finally:
        srv3.shutdown()
        srv3.server_close()
        app3.close()

    # Check flushDraft preserves draftDirty on transient error and retries on syncPendingDraft
    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')
    retry_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const errorsSrc = fs.readFileSync(process.argv[1], 'utf8');
const reviseSrc = fs.readFileSync(process.argv[2], 'utf8');
let postDraftCalls = 0;
function makeEl(id = '') {
  return {
    id, children: [], parentElement: null, hidden: false, disabled: false, checked: false,
    value: '', textContent: '', src: '', href: '', scrollTop: 0, scrollLeft: 0,
    clientWidth: 960, clientHeight: 800,
    style: { setProperty() {} }, dataset: {},
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute() {}, append() {}, appendChild(n) { return n; }, replaceChildren() {},
    addEventListener() {}, querySelectorAll: () => [],
  };
}
const byId = new Map();
const getEl = (id) => (byId.has(id) ? byId.get(id) : byId.set(id, makeEl(id)).get(id));
getEl('export-modal').hidden = true;
getEl('guide-modal').hidden = true;
const ctx = vm.createContext({
  console, Math, JSON, Set, Map, Array, Object, Number, String, Boolean, Promise, Error,
  URLSearchParams,
  document: {
    documentElement: { dataset: {}, style: { setProperty() {} }, clientHeight: 800 },
    body: { classList: { add() {}, remove() {}, toggle() {}, contains: () => false } },
    title: '', activeElement: null, getElementById: getEl,
    createElement: (t) => makeEl(t), createElementNS: () => makeEl(),
    querySelector: (sel) => (
      sel === 'meta[name=token]' ? { content: 'tok' }
      : sel === 'meta[name=session]' ? { content: 'sess' }
      : sel === 'meta[name=job-id]' ? { content: 'job1' } : null
    ),
    querySelectorAll: () => [], addEventListener() {},
  },
  navigator: { platform: 'MacIntel', language: 'zh-CN' },
  localStorage: { getItem: () => null, setItem() {} },
  location: { pathname: '/revise/job1', search: '', hash: '' },
  history: { replaceState() {} },
  Image: class { set src(_v) { if (this.onload) this.onload(); } },
  fetch: async (url) => {
    if (String(url).endsWith('/draft')) {
      postDraftCalls += 1;
      if (postDraftCalls === 1) throw new Error('network down');
      return {
        ok: true, status: 200,
        json: async () => ({
          diff: { modified: 1, added: 0, deleted: 0, layout_changed: false, meta_changed: false },
          updated_at: 2, title: 'T', byline: '', revision: { modified: 1 },
        }),
      };
    }
    return {
      ok: true, status: 200,
      json: async () => ({
        title: 'T', original_title: 'T', byline: '', original_byline: '', name: 't',
        duration_seconds: 2, system_breaks: null, auto_system_breaks: [],
        audio: { mix: false, drums: false }, video: { available: false, can_fetch: false },
        kit: [], mutex_groups: [], original_bars: [],
        bars: [{ bar_index: 0, bar_number: 1, duration_ticks: 1920,
                 start_seconds: 0, end_seconds: 2, subdivision: 16, events: [] }],
        render: { version: 'v1', layout: { pages: [], measures: [], rows: [] } },
        out_dir: '', hosted: true, purposes: ['read'],
      }),
    };
  },
  innerWidth: 1280, innerHeight: 800, scrollY: 0, pageYOffset: 0,
  addEventListener() {}, scrollTo() {}, setTimeout: () => 1, clearTimeout() {},
  requestAnimationFrame: () => 1, cancelAnimationFrame() {}, matchMedia: null, TextDecoder,
});
ctx.window = ctx;
ctx.globalThis = ctx;
vm.runInContext(errorsSrc, ctx);
vm.runInContext(
  `${reviseSrc}\n;globalThis.__setDirty = () => { draftDirty = true; };`
  + 'globalThis.__isDirty = () => draftDirty;'
  + 'globalThis.__flush = () => flushDraft();'
  + 'globalThis.__syncPending = () => syncPendingDraft();',
  ctx,
);
(async () => {
  await new Promise((r) => setImmediate(r));
  ctx.__setDirty();
  await ctx.__flush();
  assert.strictEqual(postDraftCalls, 1);
  assert.strictEqual(ctx.__isDirty(), true);
  await ctx.__syncPending();
  assert.strictEqual(postDraftCalls, 2);
  assert.strictEqual(ctx.__isDirty(), false);
})().catch((err) => { console.error(err); process.exit(1); });
"""
    subprocess.run(
        [
            node,
            '-e',
            retry_js,
            str(server_mod.STATIC_DIR / 'errors.js'),
            str(server_mod.STATIC_DIR / 'revise.js'),
        ],
        check=True,
    )


def test_donate_thanks_triggers_after_five_seconds_including_background_time() -> None:
    html_src = (server_mod.STATIC_DIR / 'index.html').read_text(encoding='utf-8')
    for token in (
        'id="donate-body" class="modal-body"',
        'id="donate-thanks"',
        'id="donate-thanks-title"',
        'id="donate-thanks-date"',
        'id="donate-thanks-body"',
        'id="donate-thanks-close"',
    ):
        assert token in html_src

    app_css = (server_mod.STATIC_DIR / 'app.css').read_text(encoding='utf-8')
    assert 'max-height: 90vh;' not in app_css
    assert 'min(88dvh, 100%)' in app_css
    assert 'align-items: safe center;' in app_css
    assert '#donate-modal .modal-body' in app_css and 'overflow-y: auto;' in app_css

    revise_css = (server_mod.STATIC_DIR / 'revise.css').read_text(encoding='utf-8')
    assert 'min(88dvh, 100%)' in revise_css
    assert 'align-items: safe center;' in revise_css

    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    donate_vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const appSrc = fs.readFileSync(process.argv[1], 'utf8');
const dailyData = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const textMatch = appSrc.match(/const TEXT = \{[\s\S]*?\n\};\n/);
const donateMatch = appSrc.match(
  /function donateKeys\(\)[\s\S]*?function closeDonateModal\(\) \{[\s\S]*?\n\}/,
);
assert.ok(textMatch && donateMatch);

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: (k) => { map.delete(k); },
    _map: map,
  };
}

function makeInstance({ nowMs, seedSession = {}, seedLocal = {}, fetchImpl }) {
  let curNow = nowMs;
  const RealDate = Date;
  class FakeDate extends RealDate {
    constructor(...args) {
      super(args.length ? args[0] : curNow, ...args.slice(1));
    }
    static now() { return curNow; }
  }
  const byId = new Map();
  const makeEl = (id = '') => ({
    id, hidden: id === 'donate-modal' || id === 'donate-thanks',
    textContent: '', attrs: {}, children: [], focus() {},
    setAttribute(k, v) { this.attrs[k] = String(v); },
    replaceChildren(...xs) { this.children = xs; },
  });
  const getEl = (id) => (byId.has(id) ? byId.get(id) : byId.set(id, makeEl(id)).get(id));
  const sessStore = makeStorage(seedSession);
  const localStore = makeStorage(seedLocal);
  const fetchCalls = [];
  const defaultFetch = async (url) => {
    fetchCalls.push(url);
    const m = String(url).match(/day=([0-9-]+)/);
    const day = m ? m[1] : '';
    const entry = dailyData[day];
    if (!entry) return { ok: false, status: 404, json: async () => ({}) };
    return {
      ok: true,
      status: 200,
      json: async () => ({ day, zh: entry.zh, en: entry.en }),
    };
  };

  const ctx = vm.createContext({
    console, Math, JSON, Set, Map, Array, Object, Number, String, Boolean, Promise, Date: FakeDate,
    ON_MAC: true,
    encodeURIComponent,
    fetch: fetchImpl === undefined ? defaultFetch : fetchImpl,
    document: { getElementById: getEl },
    sessionStorage: sessStore,
    localStorage: localStore,
    lang: 'zh',
    state: { hosted: true, donate: ['wechat', 'alipay'] },
    $: getEl,
    el: (tag, attrs = {}, ...children) => ({ tag, attrs, children }),
    store: {
      get: (k) => localStore.getItem(k),
      set: (k, v) => localStore.setItem(k, v),
    },
  });
  ctx.window = ctx;
  ctx.globalThis = ctx;
  const code = `${textMatch[0]}\nconst t = (k, ...a) => (`
    + 'typeof TEXT[lang][k] === "function" ? TEXT[lang][k](...a) : TEXT[lang][k]);\n'
    + `${donateMatch[0]}\n`
    + ';globalThis.__setLang = (l) => { lang = l; renderDonate(); };';
  vm.runInContext(code, ctx);
  return {
    ctx,
    getEl,
    sessStore,
    localStore,
    fetchCalls,
    advance: (ms) => { curNow += ms; },
  };
}

(async () => {
  const baseNow = new Date(2026, 11, 24, 18, 0, 0).getTime();

  // 1. Short glance (<5s) prefetches daily copy, does not show thank-you card
  const inst = makeInstance({ nowMs: baseNow });
  inst.ctx.renderDonate();
  inst.ctx.openDonateModal();
  assert.strictEqual(inst.getEl('donate-modal').hidden, false);
  assert.strictEqual(inst.sessStore.getItem('autodrum_donate_opened_at'), String(baseNow));
  assert.deepStrictEqual(inst.fetchCalls, ['/api/donate/daily?day=12-24']);
  await flush();
  inst.advance(2000);
  inst.ctx.closeDonateModal();
  assert.strictEqual(inst.getEl('donate-modal').hidden, true);
  assert.strictEqual(inst.getEl('donate-thanks').hidden, true);
  assert.strictEqual(inst.sessStore.getItem('autodrum_donate_opened_at'), null);

  // 2. Keeping modal open >=5s (including background payment time) shows 12-24 trivia on close
  inst.ctx.openDonateModal();
  inst.advance(6500);
  inst.ctx.closeDonateModal();
  assert.strictEqual(inst.fetchCalls.length, 1);
  assert.strictEqual(inst.getEl('donate-thanks').hidden, false);
  assert.ok(inst.getEl('donate-thanks-title').textContent.includes('谢谢'));
  assert.strictEqual(inst.getEl('donate-thanks-date').textContent, '12月24日');
  assert.strictEqual(inst.getEl('donate-thanks-body').textContent, dailyData['12-24'].zh);
  assert.strictEqual(inst.localStore.getItem('autodrum_donate_thanked_day'), '2026-12-24');

  // Language toggle refreshes visible thank-you copy cleanly from in-memory cache
  inst.ctx.__setLang('en');
  assert.strictEqual(inst.fetchCalls.length, 1);
  assert.strictEqual(inst.getEl('donate-thanks').hidden, false);
  assert.ok(inst.getEl('donate-thanks-title').textContent.includes('Thank you'));
  assert.strictEqual(inst.getEl('donate-thanks-date').textContent, 'Dec 24');
  assert.strictEqual(inst.getEl('donate-thanks-body').textContent, dailyData['12-24'].en);

  // Dismiss hides card, and reopening >=5s the same day does not pop up again
  inst.ctx.hideDonateThanks();
  assert.strictEqual(inst.getEl('donate-thanks').hidden, true);
  inst.ctx.openDonateModal();
  inst.advance(10000);
  inst.ctx.closeDonateModal();
  assert.strictEqual(inst.getEl('donate-thanks').hidden, true);

  // 3. Reloaded background tab recovers from sessionStorage opened_at >= 5s and fetches 12-25
  const instReload = makeInstance({
    nowMs: baseNow + 24 * 3600 * 1000,
    seedSession: { autodrum_donate_opened_at: String(baseNow + 24 * 3600 * 1000 - 8000) },
  });
  instReload.ctx.renderDonate();
  assert.strictEqual(instReload.getEl('donate-thanks').hidden, false);
  assert.strictEqual(instReload.getEl('donate-thanks-date').textContent, '12月25日');
  assert.strictEqual(instReload.sessStore.getItem('autodrum_donate_opened_at'), null);
  assert.strictEqual(instReload.localStore.getItem('autodrum_donate_thanked_day'), '2026-12-25');
  assert.deepStrictEqual(instReload.fetchCalls, ['/api/donate/daily?day=12-25']);
  await flush();
  assert.strictEqual(instReload.getEl('donate-thanks-body').textContent, dailyData['12-25'].zh);

  // 4. Failed / offline fetch falls back gracefully to default thank-you copy
  const instOffline = makeInstance({
    nowMs: baseNow,
    fetchImpl: () => { throw new Error('offline'); },
  });
  instOffline.ctx.openDonateModal();
  await flush();
  instOffline.advance(6500);
  instOffline.ctx.closeDonateModal();
  assert.strictEqual(instOffline.getEl('donate-thanks').hidden, false);
  assert.strictEqual(instOffline.getEl('donate-thanks-date').textContent, '12月24日');
  assert.ok(instOffline.getEl('donate-thanks-body').textContent.includes('AutoDrum'));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    subprocess.run(
        [
            node,
            '-e',
            donate_vm_js,
            str(server_mod.STATIC_DIR / 'app.js'),
            str(server_mod.STATIC_DIR / 'donate_daily.json'),
        ],
        check=True,
    )


def test_donate_daily_dataset_and_endpoint(
    serve: Callable[..., tuple[App, int]], tmp_path: Path
) -> None:
    from datetime import date, timedelta

    daily_path = server_mod.STATIC_DIR / 'donate_daily.json'
    daily = json.loads(daily_path.read_text(encoding='utf-8'))
    expected_days = []
    cur = date(2024, 1, 1)
    while cur <= date(2024, 12, 31):
        expected_days.append(cur.strftime('%m-%d'))
        cur += timedelta(days=1)
    assert list(daily.keys()) == expected_days
    assert len(daily) == 366

    zh_values: set[str] = set()
    en_values: set[str] = set()
    for day, item in daily.items():
        zh = item['zh']
        en = item['en']
        assert isinstance(zh, str) and len(zh) >= 30 and '$' not in zh and '`' not in zh, day
        assert isinstance(en, str) and len(en) >= 60, day
        assert not re.search(r'[\u4e00-\u9fff]', en), f'Chinese leftover in {day}: {en}'
        assert '*' not in en and '`' not in en, f'Markdown symbol in {day}: {en}'
        zh_values.add(zh)
        en_values.add(en)
    assert len(zh_values) == 366
    assert len(en_values) == 366

    donate_dir = tmp_path / 'donate_daily_qrs'
    donate_dir.mkdir()
    (donate_dir / 'wechat.jpg').write_bytes(b'\xff\xd8\xffwechat')

    _local_app, local_port = serve(FakePipeline, hosted=False, donate_dir=donate_dir)
    assert call(local_port, 'GET', '/api/donate/daily?day=12-24')[0] == 404

    _empty_app, empty_port = serve(FakePipeline, hosted=True, donate_dir=tmp_path / 'missing')
    assert call(empty_port, 'GET', '/api/donate/daily?day=12-24')[0] == 404

    _hosted_app, hosted_port = serve(FakePipeline, hosted=True, donate_dir=donate_dir)
    status, payload = call(hosted_port, 'GET', '/api/donate/daily?day=12-24')
    assert status == 200
    assert payload == {
        'day': '12-24',
        'zh': daily['12-24']['zh'],
        'en': daily['12-24']['en'],
    }

    conn = http.client.HTTPConnection('127.0.0.1', hosted_port, timeout=5)
    conn.request('GET', '/api/donate/daily?day=12-24')
    resp = conn.getresponse()
    resp.read()
    etag = resp.getheader('ETag')
    assert resp.status == 200
    assert resp.getheader('Cache-Control') == 'public, max-age=86400'
    assert etag and '12-24' in etag
    conn.close()

    conn2 = http.client.HTTPConnection('127.0.0.1', hosted_port, timeout=5)
    conn2.request('GET', '/api/donate/daily?day=12-24', headers={'If-None-Match': etag})
    resp2 = conn2.getresponse()
    assert resp2.status == 304 and resp2.read() == b''
    conn2.close()

    status_leap, payload_leap = call(hosted_port, 'GET', '/api/donate/daily?day=02-29')
    assert status_leap == 200 and payload_leap['en'] == daily['02-29']['en']

    for bad_path in (
        '/api/donate/daily',
        '/api/donate/daily?day=13-99',
        '/api/donate/daily?day=../etc',
    ):
        assert call(hosted_port, 'GET', bad_path)[0] == 404


def test_homepage_perf_zip_mixed_compression_gzip_downloads_caches_and_xhr_upload(
    serve: Callable[..., tuple[App, int]], tmp_path: Path
) -> None:
    import io
    import zipfile

    donate_dir = tmp_path / 'donate_cache'
    donate_dir.mkdir()
    wechat_bytes = b'\xff\xd8\xffwechat-qr-bytes'
    (donate_dir / 'wechat.jpg').write_bytes(wechat_bytes)

    app, port = serve(
        FakePipeline,
        hosted=True,
        donate_dir=donate_dir,
        max_upload_bytes=10 * 1024 * 1024,
        max_duration_seconds=None,
    )
    wait_for(port, lambda s: s['warmup']['state'] == 'ready')

    # 1. Favicon cache policy (unversioned max-age=86400 vs versioned immutable)
    fav_ver = server_mod._static_asset_version('favicon.svg')
    for icon_path, expected_cc in (
        ('/favicon.svg', 'public, max-age=86400'),
        ('/favicon.ico', 'public, max-age=86400'),
        (f'/favicon.svg?v={fav_ver}', 'public, max-age=31536000, immutable'),
    ):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        conn.request('GET', icon_path)
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 200
        assert resp.getheader('Cache-Control') == expected_cc

    # 2. Donate QR returns Cache-Control + ETag and honors If-None-Match -> 304
    conn_d1 = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    conn_d1.request('GET', '/api/donate/wechat')
    resp_d1 = conn_d1.getresponse()
    body_d1 = resp_d1.read()
    etag = resp_d1.getheader('ETag')
    conn_d1.close()
    assert resp_d1.status == 200 and body_d1 == wechat_bytes
    assert resp_d1.getheader('Cache-Control') == 'public, max-age=86400'
    assert etag

    conn_d2 = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    conn_d2.request('GET', '/api/donate/wechat', headers={'If-None-Match': etag})
    resp_d2 = conn_d2.getresponse()
    body_d2 = resp_d2.read()
    conn_d2.close()
    assert resp_d2.status == 304 and body_d2 == b''
    assert resp_d2.getheader('ETag') == etag
    assert resp_d2.getheader('Cache-Control') == 'public, max-age=86400'

    # 3. Full bundle ZIP mixes STORED (pdf/png/mscz) and DEFLATED (musicxml/json),
    # and single-file .musicxml/.json support gzip (unless Range requested) while .pdf stays raw.
    sid, tok, _, _ = _open_hosted_session(port)
    st_up, created = _hosted_upload(port, sid, tok, 'bundle.mp3', purposes='read,edit,dev')
    assert st_up == 201
    job_id = created['id']
    deadline = time.time() + 10
    while time.time() < deadline:
        _, snap = call(port, 'GET', '/api/state', headers={'X-Session': sid})
        if snap['jobs'] and snap['jobs'][0]['status'] == 'done':
            break
        time.sleep(0.05)
    else:
        raise AssertionError('job did not complete')

    out_dir = app.jobs[job_id].out_dir
    xml_bytes = ('<score-partwise>' + ('<measure/>' * 300) + '</score-partwise>').encode('utf-8')
    json_bytes = (json.dumps({'events': [{'tick': i} for i in range(250)]})).encode('utf-8')
    pdf_bytes = b'%PDF-1.4\n' + b'0' * 4096
    png_bytes = b'\x89PNG\r\n\x1a\n' + b'1' * 4096
    mscz_bytes = b'PK\x03\x04' + b'2' * 4096
    file_specs = {
        'bundle.pdf': pdf_bytes,
        'bundle-1.png': png_bytes,
        'bundle.mscz': mscz_bytes,
        'bundle.musicxml': xml_bytes,
        'bundle.json': json_bytes,
    }
    written_paths: list[str] = []
    for fname, raw in file_specs.items():
        fp = out_dir / fname
        fp.write_bytes(raw)
        written_paths.append(str(fp))
    with app._lock:
        app.jobs[job_id].files = written_paths
        app.written.update(Path(p).resolve() for p in written_paths)

    conn_zip = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_zip.request('GET', f'/api/jobs/{quote(job_id)}/download?sid={quote(sid)}')
    resp_zip = conn_zip.getresponse()
    zip_data = resp_zip.read()
    conn_zip.close()
    assert resp_zip.status == 200
    with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
        by_name = {info.filename: info for info in zf.infolist()}
        assert by_name['bundle.pdf'].compress_type == zipfile.ZIP_STORED
        assert by_name['bundle-1.png'].compress_type == zipfile.ZIP_STORED
        assert by_name['bundle.mscz'].compress_type == zipfile.ZIP_STORED
        assert by_name['bundle.musicxml'].compress_type == zipfile.ZIP_DEFLATED
        assert by_name['bundle.json'].compress_type == zipfile.ZIP_DEFLATED
        for fname, raw in file_specs.items():
            assert zf.read(fname) == raw

    for fname, raw in (('bundle.musicxml', xml_bytes), ('bundle.json', json_bytes)):
        conn_gz = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn_gz.request(
            'GET',
            f'/api/jobs/{quote(job_id)}/download?file={quote(fname)}&sid={quote(sid)}',
            headers={'Accept-Encoding': 'gzip'},
        )
        resp_gz = conn_gz.getresponse()
        body_gz = resp_gz.read()
        conn_gz.close()
        assert resp_gz.status == 200
        assert resp_gz.getheader('Content-Encoding') == 'gzip'
        assert 'Accept-Encoding' in resp_gz.getheader('Vary', '')
        assert gzip.decompress(body_gz) == raw

    # Range request on .musicxml stays uncompressed 206 Partial Content
    conn_rng = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_rng.request(
        'GET',
        f'/api/jobs/{quote(job_id)}/download?file=bundle.musicxml&sid={quote(sid)}',
        headers={'Accept-Encoding': 'gzip', 'Range': 'bytes=0-15'},
    )
    resp_rng = conn_rng.getresponse()
    body_rng = resp_rng.read()
    conn_rng.close()
    assert resp_rng.status == 206
    assert resp_rng.getheader('Content-Encoding') is None
    assert body_rng == xml_bytes[:16]

    # Single .pdf stays uncompressed even with Accept-Encoding: gzip
    conn_pdf = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn_pdf.request(
        'GET',
        f'/api/jobs/{quote(job_id)}/download?file=bundle.pdf&sid={quote(sid)}',
        headers={'Accept-Encoding': 'gzip'},
    )
    resp_pdf = conn_pdf.getresponse()
    body_pdf = resp_pdf.read()
    conn_pdf.close()
    assert resp_pdf.status == 200
    assert resp_pdf.getheader('Content-Encoding') is None
    assert body_pdf == pdf_bytes

    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    # 4. app.js parallel duration precheck + .wma/.mkv skip + XHR upload progress/errors
    vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const appSrc = fs.readFileSync(process.argv[1], 'utf8');
const textMatch = appSrc.match(/const TEXT = \{[\s\S]*?\n\};/);
const videoReMatch = appSrc.match(/const VIDEO_EXT = \/[^;]+;/);
const audioReMatch = appSrc.match(/const EXTENSIONS = \[[\s\S]*?\];\s*const AUDIO = [^;]+;/);
const probeMatch = appSrc.match(/function probeLocalMediaDuration[\s\S]*?^\}/m);
const fmtMatch = appSrc.match(/function formatExceededMinutes[\s\S]*?^\}/m);
const addMatch = appSrc.match(/async function addFiles\(items\)[\s\S]*?^\}/m);
const parseJsonMatch = appSrc.match(/function parseJsonSafe[\s\S]*?^\}/m);
const xhrFnMatch = appSrc.match(/function uploadFileWithProgress[\s\S]*?^\}/m);
assert.ok(
  textMatch && videoReMatch && audioReMatch && probeMatch
  && fmtMatch && addMatch && parseJsonMatch && xhrFnMatch
);

let activeProbes = 0;
let maxConcurrentProbes = 0;
const urlToFile = new Map();
const blobUrls = [];
let seq = 0;
const pending = [];
const state = { hosted: true, max_upload_bytes: 30 * 1024 * 1024, max_duration_seconds: 420 };
const LANG = {};
vm.runInNewContext(`${textMatch[0]}; out.zh = TEXT.zh; out.en = TEXT.en;`, {
  out: LANG, ON_MAC: true, navigator: { platform: 'MacIntel' },
});

class MockXHR {
  constructor() {
    this.headers = {};
    this.upload = {};
    this.status = 0;
    this.statusText = '';
    this.responseText = '';
  }
  open(method, path) { this.method = method; this.path = path; }
  setRequestHeader(k, v) { this.headers[k] = v; }
  send(body) { MockXHR.handler(this, body); }
}

const ctx = {
  Promise, Set, Map, Array, Object, Number, String, Boolean, TypeError, Error, JSON, Math, RegExp,
  setTimeout, clearTimeout,
  pending,
  state,
  activeToken: 'tok_x',
  activeSid: 'sid_x',
  XMLHttpRequest: MockXHR,
  t: (k, ...a) => (typeof LANG.zh[k] === 'function' ? LANG.zh[k](...a) : LANG.zh[k]),
  megabytes: (b) => `${(b / 1e6).toFixed(1)} MB`,
  formatUserError: (err, opts = {}) => `${opts.status || ''}:${err?.message || err}`,
  say() {},
  renderPending() {},
  URL: {
    createObjectURL: (f) => {
      seq += 1;
      const u = `blob:${seq}`;
      urlToFile.set(u, f);
      blobUrls.push(u);
      return u;
    },
    revokeObjectURL() {},
  },
  document: {
    createElement: () => {
      const el = {
        preload: '', muted: false, duration: NaN,
        onloadedmetadata: null, ondurationchange: null, onerror: null, _src: '',
        removeAttribute() { el._src = ''; },
        load() {},
      };
      Object.defineProperty(el, 'src', {
        get: () => el._src,
        set: (u) => {
          el._src = u;
          const f = urlToFile.get(u);
          if (!f) return;
          activeProbes += 1;
          maxConcurrentProbes = Math.max(maxConcurrentProbes, activeProbes);
          setTimeout(() => {
            activeProbes -= 1;
            el.duration = f._dur;
            if (el.onloadedmetadata) el.onloadedmetadata();
          }, 25);
        },
      });
      return el;
    },
  },
};
vm.runInNewContext([
  audioReMatch[0], videoReMatch[0], probeMatch[0], fmtMatch[0],
  addMatch[0], parseJsonMatch[0], xhrFnMatch[0],
].join('\n'), ctx);

(async () => {
  await ctx.addFiles([
    { path: 'a.mp3', file: { name: 'a.mp3', size: 1000, _dur: 120 } },
    { path: 'b.mp3', file: { name: 'b.mp3', size: 1000, _dur: 120 } },
    { path: 'c.mp3', file: { name: 'c.mp3', size: 1000, _dur: 120 } },
    { path: 'skip.wma', file: { name: 'skip.wma', size: 1000, _dur: 120 } },
    { path: 'skip.mkv', file: { name: 'skip.mkv', size: 1000, _dur: 120 } },
  ]);
  assert.strictEqual(blobUrls.length, 3);
  assert.strictEqual(maxConcurrentProbes, 3);
  assert.strictEqual(pending.length, 5);

  const progressEvents = [];
  MockXHR.handler = (xhr, body) => {
    assert.strictEqual(xhr.headers['X-Token'], 'tok_x');
    assert.strictEqual(xhr.headers['X-Session'], 'sid_x');
    assert.strictEqual(body.size, 1000);
    xhr.upload.onprogress({ lengthComputable: true, loaded: 500, total: 1000 });
    xhr.upload.onprogress({ lengthComputable: true, loaded: 1000, total: 1000 });
    xhr.upload.onload();
    xhr.status = 201;
    xhr.responseText = JSON.stringify({ id: 'job_xhr', name: 'a' });
    xhr.onload();
  };
  const created = await ctx.uploadFileWithProgress(
    '/api/jobs',
    { size: 1000 },
    { 'X-File-Name': 'a.mp3' },
    (ev) => progressEvents.push(ev),
  );
  assert.strictEqual(created.id, 'job_xhr');
  assert.deepStrictEqual(
    progressEvents.map((e) => e.phase),
    ['uploading', 'verifying', 'verifying'],
  );
  assert.strictEqual(progressEvents[0].loaded, 500);

  MockXHR.handler = (xhr) => {
    xhr.status = 403;
    xhr.responseText = JSON.stringify({ error: 'reload the page' });
    xhr.onload();
  };
  await assert.rejects(
    ctx.uploadFileWithProgress('/api/jobs', { size: 10 }, {}),
    /403:reload the page/,
  );

  assert.ok(LANG.zh.uploadingProgress(1, 1, 50, '5.0 MB', '10.0 MB').includes('50%'));
  assert.strictEqual(LANG.zh.uploadingVerifying(1, 1), '正在校验音频…');
})().catch((err) => { console.error(err); process.exit(1); });
"""
    subprocess.run([node, '-e', vm_js, str(server_mod.STATIC_DIR / 'app.js')], check=True)


def test_hosted_delete_and_clear_copy_warns_server_deletion() -> None:
    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const appSrc = fs.readFileSync(process.argv[1], 'utf8');
const textMatch = appSrc.match(/const TEXT = \{[\s\S]*?\n\};\n/);
const fnMatch = appSrc.match(
  /async function removeJob\(job\)[\s\S]*?async function clearHistory\(\) \{[\s\S]*?\n\}/,
);
assert.ok(textMatch && fnMatch);

async function runMode(hosted, lang) {
  const confirms = [];
  const says = [];
  const calls = [];
  const ctx = vm.createContext({
    console, JSON, Number, Boolean, String, Array, Object, Promise, encodeURIComponent,
    ON_MAC: true,
    navigator: { platform: 'MacIntel', language: 'zh-CN' },
    state: {
      hosted,
      jobs: [
        { id: 'j1', filename: 'a.mp3', status: 'done', cache_bytes: 1024, revision: {} },
        {
          id: 'j2', filename: 'b.mp3', status: 'done',
          cache_bytes: 2048, revision: { modified: 2 },
        },
        { id: 'j3', filename: 'c.mp3', status: 'error', cache_bytes: 0, revision: {} },
      ],
    },
    lang,
    t: (key, ...args) => {
      const v = ctx.TEXT[ctx.lang][key];
      return typeof v === 'function' ? v(...args) : v;
    },
    diffParts: (rev) => (rev && rev.modified ? [`m:${rev.modified}`] : []),
    megabytes: (b) => `${Math.round(b / 1000)} KB`,
    say: (msg, isErr) => says.push({ msg, isErr: Boolean(isErr) }),
    api: async (method, path) => {
      calls.push({ method, path });
      return { removed: 3, freed_bytes: 3072 };
    },
  });
  ctx.window = {
    confirm: (msg) => { confirms.push(msg); return true; },
  };
  vm.runInContext(`${textMatch[0]}\nthis.TEXT = TEXT;\n${fnMatch[0]}`, ctx);

  await ctx.removeJob(ctx.state.jobs[0]);
  await ctx.removeJob(ctx.state.jobs[1]);
  await ctx.removeJob(ctx.state.jobs[2]);
  await ctx.clearHistory();
  return { confirms, says, calls };
}

(async () => {
  const hz = await runMode(true, 'zh');
  assert.strictEqual(hz.confirms.length, 3);
  assert.ok(hz.confirms[0].includes('服务器上的乐谱、视频和修订记录将被删除'));
  assert.ok(!hz.confirms[0].includes('已导出的乐谱文件会保留'));
  assert.ok(hz.confirms[1].includes('包含已保存的修订记录'));
  assert.ok(hz.confirms[1].includes('服务器上的乐谱、视频和修订记录将被删除'));
  assert.ok(hz.confirms[2].includes('服务器上的乐谱、视频和修订记录将被删除'));
  assert.strictEqual(hz.says[0].msg, '已清空 3 条记录');

  const he = await runMode(true, 'en');
  assert.strictEqual(he.confirms.length, 3);
  assert.ok(he.confirms[0].includes('from the server'));
  assert.ok(he.confirms[2].includes('from the server'));
  assert.strictEqual(he.says[0].msg, 'Cleared 3 records');

  const lz = await runMode(false, 'zh');
  assert.strictEqual(lz.confirms.length, 2);
  assert.ok(lz.confirms[0].includes('已导出的乐谱文件会保留'));
  assert.ok(lz.confirms[1].includes('已导出的乐谱文件都会保留'));
  assert.ok(lz.says[0].msg.includes('已导出的乐谱文件不受影响'));
})().catch((err) => { console.error(err); process.exit(1); });
"""
    subprocess.run([node, '-e', vm_js, str(server_mod.STATIC_DIR / 'app.js')], check=True)


def test_revise_autosave_validation_retry_and_unload_protection() -> None:
    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const errorsSrc = fs.readFileSync(process.argv[1], 'utf8');
const reviseSrc = fs.readFileSync(process.argv[2], 'utf8');

function makeEl(id = '') {
  return {
    id, children: [], parentElement: null, hidden: false, disabled: false, checked: false,
    value: '', textContent: '', src: '', href: '', scrollTop: 0, scrollLeft: 0,
    clientWidth: 960, clientHeight: 800, onclick: null,
    style: { setProperty() {} }, dataset: {},
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute() {}, append() {}, appendChild(n) { return n; }, replaceChildren() {},
    addEventListener() {}, querySelectorAll: () => [],
  };
}

const byId = new Map();
const getEl = (id) => (byId.has(id) ? byId.get(id) : byId.set(id, makeEl(id)).get(id));
getEl('export-modal').hidden = true;
getEl('guide-modal').hidden = true;

const winListeners = new Map();
const docListeners = new Map();
const timers = [];
let nextTimerId = 1;
const fetchCalls = [];
let draftMode = 'invalid_json';

const ctx = vm.createContext({
  console, Math, JSON, Set, Map, Array, Object, Number, String, Boolean, Promise, Error,
  URLSearchParams,
  document: {
    visibilityState: 'visible',
    documentElement: { dataset: {}, style: { setProperty() {} }, clientHeight: 800 },
    body: { classList: { add() {}, remove() {}, toggle() {}, contains: () => false } },
    title: '', activeElement: null, getElementById: getEl,
    createElement: (t) => makeEl(t), createElementNS: () => makeEl(),
    querySelector: (sel) => (
      sel === 'meta[name=token]' ? { content: 'tok' }
      : sel === 'meta[name=session]' ? { content: 'sess' }
      : sel === 'meta[name=job-id]' ? { content: 'job1' } : null
    ),
    querySelectorAll: () => [],
    addEventListener: (name, fn) => {
      if (!docListeners.has(name)) docListeners.set(name, []);
      docListeners.get(name).push(fn);
    },
  },
  navigator: { platform: 'MacIntel', language: 'zh-CN' },
  localStorage: { getItem: () => null, setItem() {} },
  location: { pathname: '/revise/job1', search: '', hash: '' },
  history: { replaceState() {} },
  Image: class { set src(_v) { if (this.onload) this.onload(); } },
  fetch: async (url, init) => {
    fetchCalls.push({ url: String(url), init: init || {} });
    if (String(url).endsWith('/draft')) {
      if (draftMode === 'invalid_json') {
        return {
          ok: true, status: 200,
          json: async () => { throw new SyntaxError('Unexpected token <'); },
        };
      }
      if (draftMode === 'empty_obj') {
        return { ok: true, status: 200, json: async () => ({}) };
      }
      if (draftMode === 'forbidden') {
        return { ok: false, status: 403, json: async () => ({ error: 'expired' }) };
      }
      return {
        ok: true, status: 200,
        json: async () => ({
          diff: { modified: 1, added: 0, deleted: 0, layout_changed: false, meta_changed: false },
          updated_at: 3, title: 'T', byline: '', revision: { modified: 1 },
        }),
      };
    }
    return {
      ok: true, status: 200,
      json: async () => ({
        title: 'T', original_title: 'T', byline: '', original_byline: '', name: 't',
        duration_seconds: 2, system_breaks: null, auto_system_breaks: [],
        audio: { mix: false, drums: false }, video: { available: false, can_fetch: false },
        kit: [], mutex_groups: [], original_bars: [],
        bars: [{ bar_index: 0, bar_number: 1, duration_ticks: 1920,
                 start_seconds: 0, end_seconds: 2, subdivision: 16, events: [] }],
        render: { version: 'v1', layout: { pages: [], measures: [], rows: [] } },
        out_dir: '', hosted: true, purposes: ['read'],
      }),
    };
  },
  innerWidth: 1280, innerHeight: 800, scrollY: 0, pageYOffset: 0,
  addEventListener: (name, fn) => {
    if (!winListeners.has(name)) winListeners.set(name, []);
    winListeners.get(name).push(fn);
  },
  scrollTo() {},
  setTimeout: (fn, ms) => {
    const id = nextTimerId++;
    timers.push({ id, fn, ms, cleared: false });
    return id;
  },
  clearTimeout: (id) => {
    const hit = timers.find((x) => x.id === id);
    if (hit) hit.cleared = true;
  },
  requestAnimationFrame: () => 1, cancelAnimationFrame() {}, matchMedia: null, TextDecoder,
});
ctx.window = ctx;
ctx.globalThis = ctx;
vm.runInContext(errorsSrc, ctx);
vm.runInContext(
  `${reviseSrc}\n;globalThis.__setDirty = () => { draftDirty = true; };`
  + 'globalThis.__isDirty = () => draftDirty;'
  + 'globalThis.__hasUnsaved = () => hasUnsavedDraft();'
  + 'globalThis.__flush = () => flushDraft();'
  + 'globalThis.__resetRetry = () => { saveRetryAttempts = 0; clearSaveRetryTimer(); };',
  ctx,
);

(async () => {
  await new Promise((r) => setImmediate(r));

  // 1. HTTP 200 with invalid JSON must NOT report saved and must schedule retry
  draftMode = 'invalid_json';
  ctx.__setDirty();
  await ctx.__flush();
  assert.strictEqual(ctx.__isDirty(), true);
  assert.strictEqual(ctx.__hasUnsaved(), true);
  assert.ok(!getEl('notice-text').textContent.includes('已同步乐谱'));
  assert.ok(getEl('notice-text').textContent.includes('自动重试'));
  assert.strictEqual(getEl('notice-reveal').hidden, false);
  assert.strictEqual(getEl('notice-reveal').textContent, '立即重试');
  const retryTimer1 = timers.find((x) => !x.cleared && x.ms === 2000);
  assert.ok(retryTimer1);

  // 2. HTTP 200 with empty object {} must also fail validation
  ctx.__resetRetry();
  draftMode = 'empty_obj';
  await ctx.__flush();
  assert.strictEqual(ctx.__isDirty(), true);
  assert.ok(!getEl('notice-text').textContent.includes('已同步乐谱'));

  // 3. Retry succeeds -> clears dirty and shows 已同步乐谱; beforeunload allows leaving
  draftMode = 'ok';
  const latestRetry = [...timers].reverse().find((x) => !x.cleared && x.ms === 2000);
  assert.ok(latestRetry);
  latestRetry.fn();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.strictEqual(ctx.__isDirty(), false);
  assert.strictEqual(ctx.__hasUnsaved(), false);
  assert.strictEqual(getEl('notice-text').textContent, '已同步乐谱');
  const cleanEv = {
    prevented: false,
    returnValue: null,
    preventDefault() { this.prevented = true; },
  };
  for (const fn of winListeners.get('beforeunload') || []) fn(cleanEv);
  assert.strictEqual(cleanEv.prevented, false);

  // 4. When unsaved, beforeunload warns & pagehide fires keepalive POST
  ctx.__setDirty();
  const beforeEv = {
    prevented: false,
    returnValue: null,
    preventDefault() { this.prevented = true; },
  };
  for (const fn of winListeners.get('beforeunload') || []) fn(beforeEv);
  assert.strictEqual(beforeEv.prevented, true);
  assert.strictEqual(beforeEv.returnValue, '');
  const beforeCount = fetchCalls.length;
  for (const fn of winListeners.get('pagehide') || []) fn();
  assert.strictEqual(fetchCalls.length, beforeCount + 1);
  assert.strictEqual(fetchCalls[fetchCalls.length - 1].init.keepalive, true);

  // 5. HTTP 403 must NOT schedule automatic retry
  const timersBefore403 = timers.length;
  draftMode = 'forbidden';
  ctx.__setDirty();
  await ctx.__flush();
  assert.strictEqual(ctx.__isDirty(), true);
  assert.strictEqual(timers.length, timersBefore403);
})().catch((err) => { console.error(err); process.exit(1); });
"""
    subprocess.run(
        [
            node,
            '-e',
            vm_js,
            str(server_mod.STATIC_DIR / 'errors.js'),
            str(server_mod.STATIC_DIR / 'revise.js'),
        ],
        check=True,
    )


def test_hosted_quota_returns_retry_after_and_max_active_jobs(serve, tmp_path: Path) -> None:
    gate = threading.Event()
    app, port = serve(
        lambda: FakePipeline(gate),
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
        rate_max_uploads=2,
        rate_window_seconds=120.0,
        max_queue_jobs=10,
    )
    _, local_snap = call(serve(lambda: FakePipeline())[1], 'GET', '/api/state')
    assert local_snap['max_active_jobs'] is None

    sid_a, tok_a, _, _ = _open_hosted_session(port)
    _, hosted_snap = call(port, 'GET', '/api/state', headers={'X-Session': sid_a})
    assert hosted_snap['max_active_jobs'] == server_mod.HOSTED_MAX_ACTIVE_JOBS

    # Trigger per-IP rate limit (2 uploads in 120s window)
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        for i in range(2):
            conn.request(
                'POST',
                '/api/jobs',
                body=b'ID3',
                headers={
                    'Content-Length': '3',
                    'X-Session': sid_a,
                    'X-Token': tok_a,
                    'X-File-Name': f'r{i}.mp3',
                    'X-Kind': 'song',
                    'X-Purposes': 'dev',
                    'X-Forwarded-For': '198.51.100.44',
                },
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 201
        conn.request(
            'POST',
            '/api/jobs',
            body=b'ID3',
            headers={
                'Content-Length': '3',
                'X-Session': sid_a,
                'X-Token': tok_a,
                'X-File-Name': 'r2.mp3',
                'X-Kind': 'song',
                'X-Purposes': 'dev',
                'X-Forwarded-For': '198.51.100.44',
            },
        )
        resp = conn.getresponse()
        body = json.loads(resp.read().decode())
        retry_hdr = resp.getheader('Retry-After')
        assert resp.status == 429
        assert retry_hdr is not None and int(retry_hdr) >= 1
        assert body['code'] == 'rate_limit'
        assert 1 <= int(body['retry_after']) <= 120
    finally:
        conn.close()

    # Check global queue full returns 503 + server_busy + Retry-After
    app_busy, port_busy = serve(
        lambda: FakePipeline(gate),
        hosted=True,
        max_upload_bytes=1024 * 1024,
        max_duration_seconds=None,
        max_queue_jobs=1,
    )
    sid_b, tok_b, _, _ = _open_hosted_session(port_busy)
    conn2 = http.client.HTTPConnection('127.0.0.1', port_busy, timeout=10)
    try:
        for idx, expected_status in ((0, 201), (1, 503)):
            conn2.request(
                'POST',
                '/api/jobs',
                body=b'ID3',
                headers={
                    'Content-Length': '3',
                    'X-Session': sid_b,
                    'X-Token': tok_b,
                    'X-File-Name': f'q{idx}.mp3',
                    'X-Kind': 'song',
                    'X-Purposes': 'dev',
                },
            )
            resp = conn2.getresponse()
            data = json.loads(resp.read().decode())
            assert resp.status == expected_status
            if expected_status == 503:
                assert data['code'] == 'server_busy'
                assert int(resp.getheader('Retry-After') or '0') >= 1
                assert int(data['retry_after']) >= 1
    finally:
        conn2.close()
        gate.set()
        app_busy.close()
        app.close()


def test_upload_timeouts_cancel_and_hosted_batch_queue() -> None:
    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const appSrc = fs.readFileSync(process.argv[1], 'utf8');
const textMatch = appSrc.match(/const TEXT = \{[\s\S]*?\n\};\n/);
const parseJsonMatch = appSrc.match(/function parseJsonSafe[\s\S]*?^\}/m);
const xhrFnMatch = appSrc.match(/function uploadFileWithProgress[\s\S]*?^\}/m);
const queueMatch = appSrc.match(
  /function createCancelSignal\(\)[\s\S]*?async function runUploadBatch[\s\S]*?^\}/m,
);
assert.ok(textMatch && parseJsonMatch && xhrFnMatch && queueMatch);

// Part A: uploadFileWithProgress stall / verify timeout / cancel / 429 retryAfter
(async () => {
  const LANG = {};
  vm.runInNewContext(`${textMatch[0]}; out.zh = TEXT.zh; out.en = TEXT.en;`, {
    out: LANG, ON_MAC: true, navigator: { platform: 'MacIntel' },
  });

  class FakeXHR {
    constructor() {
      this.headers = {};
      this.respHeaders = {};
      this.upload = {};
      this.status = 0;
      this.statusText = '';
      this.responseText = '';
      this.aborted = false;
    }
    open(method, path) { this.method = method; this.path = path; }
    setRequestHeader(k, v) { this.headers[k] = v; }
    getResponseHeader(k) { return this.respHeaders[k] || ''; }
    abort() {
      this.aborted = true;
      if (typeof this.onabort === 'function') this.onabort();
    }
    send(body) { FakeXHR.handler(this, body); }
  }

  const xhrCtx = vm.createContext({
    Promise, Set, Map, Array, Object, Number, String, Boolean, TypeError, Error, JSON, Math, RegExp,
    setTimeout, clearTimeout,
    activeToken: 'tok_x',
    activeSid: 'sid_x',
    XMLHttpRequest: FakeXHR,
    t: (k, ...a) => (typeof LANG.zh[k] === 'function' ? LANG.zh[k](...a) : LANG.zh[k]),
    formatUserError: (err, opts = {}) => `${opts.status || ''}:${err?.message || err}`,
  });
  vm.runInContext([parseJsonMatch[0], xhrFnMatch[0]].join('\n'), xhrCtx);

  // A1: stall timeout aborts XHR
  FakeXHR.handler = () => {};
  await assert.rejects(
    xhrCtx.uploadFileWithProgress('/api/jobs', { size: 1000 }, {}, null, {
      stallTimeoutMs: 25, verifyTimeoutMs: 200,
    }),
    (err) => err.code === 'stall_timeout' && err.uncertain === false,
  );

  // A2: steady progress resets stall timer so healthy slow upload completes
  FakeXHR.handler = (xhr) => {
    setTimeout(
      () => xhr.upload.onprogress({ lengthComputable: true, loaded: 300, total: 1000 }),
      20,
    );
    setTimeout(
      () => xhr.upload.onprogress({ lengthComputable: true, loaded: 700, total: 1000 }),
      40,
    );
    setTimeout(() => {
      xhr.status = 201;
      xhr.responseText = JSON.stringify({ id: 'ok_slow' });
      xhr.onload();
    }, 60);
  };
  const okSlow = await xhrCtx.uploadFileWithProgress('/api/jobs', { size: 1000 }, {}, null, {
    stallTimeoutMs: 40, verifyTimeoutMs: 200,
  });
  assert.strictEqual(okSlow.id, 'ok_slow');

  // A3: verifying timeout aborts XHR with uncertain=true
  FakeXHR.handler = (xhr) => {
    setTimeout(() => {
      xhr.upload.onprogress({ lengthComputable: true, loaded: 1000, total: 1000 });
      xhr.upload.onload();
    }, 5);
  };
  await assert.rejects(
    xhrCtx.uploadFileWithProgress('/api/jobs', { size: 1000 }, {}, null, {
      stallTimeoutMs: 200, verifyTimeoutMs: 25,
    }),
    (err) => err.code === 'verify_timeout' && err.uncertain === true,
  );

  // A4: cancel signal aborts XHR immediately
  const abortCbs = new Set();
  const sig = {
    aborted: false,
    addEventListener: (e, fn) => { if (e === 'abort') abortCbs.add(fn); },
    removeEventListener: (e, fn) => { if (e === 'abort') abortCbs.delete(fn); },
    abort() { this.aborted = true; for (const fn of [...abortCbs]) fn(); },
  };
  let lastXhr = null;
  FakeXHR.handler = (xhr) => { lastXhr = xhr; };
  const cancelPromise = xhrCtx.uploadFileWithProgress(
    '/api/jobs', { size: 1000 }, {}, null, { signal: sig, stallTimeoutMs: 500 },
  );
  setTimeout(() => sig.abort(), 10);
  await assert.rejects(cancelPromise, (err) => err.cancelled === true);
  assert.strictEqual(lastXhr.aborted, true);

  // A5: 429 extracts code & retryAfter from Retry-After header when body omits it
  FakeXHR.handler = (xhr) => {
    xhr.status = 429;
    xhr.respHeaders['Retry-After'] = '12';
    xhr.responseText = JSON.stringify({ error: 'upload rate limit exceeded', code: 'rate_limit' });
    xhr.onload();
  };
  await assert.rejects(
    xhrCtx.uploadFileWithProgress('/api/jobs', { size: 10 }, {}),
    (err) => err.status === 429 && err.code === 'rate_limit' && err.retryAfter === 12,
  );

  // Part B: runUploadBatch hosted auto-queue, rate limit countdown, cancel, reconciliation
  function makeBatchEnv(uploadImpl, syncImpl) {
    const messages = [];
    const waiters = new Set();
    const pending = [];
    const state = { hosted: true, max_active_jobs: 3, jobs: [] };
    const ctx = vm.createContext({
      Promise, Set, Map, Array, Object, Number, String, Boolean,
      TypeError, Error, JSON, Math, RegExp,
      encodeURIComponent, setTimeout, clearTimeout,
      state,
      pending,
      stateChangeWaiters: waiters,
      activeEventSource: { readyState: 1 },
      t: (k, ...a) => (typeof LANG.zh[k] === 'function' ? LANG.zh[k](...a) : LANG.zh[k]),
      megabytes: (b) => `${(b / 1e6).toFixed(1)} MB`,
      say: (msg, isErr) => messages.push({ msg, isErr: Boolean(isErr) }),
      renderPending() {},
      $: () => null,
      syncStateFromServer: async () => {
        const res = await syncImpl(state);
        if (res && Array.isArray(res.jobs)) {
          state.jobs = res.jobs;
          for (const fn of [...waiters]) fn();
        }
        return res;
      },
      uploadFileWithProgress: uploadImpl,
      api: async () => ({}),
    });
    vm.runInContext(queueMatch[0], ctx);
    ctx.__notify = () => { for (const fn of [...waiters]) fn(); };
    return { ctx, state, pending, messages };
  }

  // B1: 5 files with max_active_jobs=3 submits 3, waits, then submits 4 & 5 as slots free
  const submittedNames = [];
  const env1 = makeBatchEnv(
    async (_path, file) => {
      submittedNames.push(file.name);
      const job = { id: `j_${file.name}`, filename: file.name, status: 'queued' };
      env1.state.jobs.push(job);
      env1.ctx.__notify();
      return { id: job.id, name: file.name };
    },
    async (st) => ({ jobs: st.jobs }),
  );
  const items5 = [1, 2, 3, 4, 5].map((i) => ({
    type: 'file', path: `s${i}.mp3`, stem: `s${i}`, title: `s${i}`,
    file: { name: `s${i}.mp3`, size: 1000 },
  }));
  env1.pending.push(...items5);
  const batchPromise = env1.ctx.runUploadBatch(items5, {
    chosen: ['read'], purposes: 'read', pollMs: 50, tickMs: 10,
  });
  await new Promise((r) => setTimeout(r, 35));
  assert.strictEqual(submittedNames.length, 3);
  assert.ok(env1.messages.some((m) => m.msg.includes('等待当前任务完成后自动继续')));
  // Finish 2 active jobs via SSE -> remaining 2 auto-submit
  env1.state.jobs[0].status = 'done';
  env1.state.jobs[1].status = 'done';
  env1.ctx.__notify();
  await batchPromise;
  assert.strictEqual(submittedNames.length, 5);
  assert.strictEqual(env1.ctx.pending.length, 0);

  // B2: 429 rate_limit triggers countdown and auto-resumes to finish batch
  let rlHits = 0;
  const env2 = makeBatchEnv(
    async (_path, file) => {
      if (file.name === 'r2.mp3' && rlHits === 0) {
        rlHits += 1;
        const err = new Error('upload rate limit exceeded');
        err.status = 429;
        err.code = 'rate_limit';
        err.retryAfter = 2;
        throw err;
      }
      const job = { id: `j_${file.name}`, filename: file.name, status: 'done' };
      env2.state.jobs.push(job);
      return { id: job.id, name: file.name };
    },
    async (st) => ({ jobs: st.jobs }),
  );
  const items2 = [1, 2].map((i) => ({
    type: 'file', path: `r${i}.mp3`, stem: `r${i}`, title: `r${i}`,
    file: { name: `r${i}.mp3`, size: 1000 },
  }));
  env2.pending.push(...items2);
  await env2.ctx.runUploadBatch(items2, {
    chosen: ['read'], purposes: 'read', pollMs: 30, tickMs: 10,
  });
  assert.strictEqual(rlHits, 1);
  assert.strictEqual(env2.ctx.pending.length, 0);
  assert.ok(env2.messages.some((m) => m.msg.includes('触发上传频率限制')));

  // B3: Cancel during rate-limit countdown stops immediately and keeps remaining file
  const env3 = makeBatchEnv(
    async () => {
      const err = new Error('upload rate limit exceeded');
      err.status = 429;
      err.code = 'rate_limit';
      err.retryAfter = 30;
      throw err;
    },
    async (st) => ({ jobs: st.jobs }),
  );
  const items3 = [{
    type: 'file', path: 'c1.mp3', stem: 'c1', title: 'c1', file: { name: 'c1.mp3', size: 1000 },
  }];
  env3.pending.push(...items3);
  const sig3 = env3.ctx.createCancelSignal();
  setTimeout(() => sig3.abort(), 25);
  await env3.ctx.runUploadBatch(items3, {
    chosen: ['read'], purposes: 'read', signal: sig3, tickMs: 20,
  });
  assert.strictEqual(env3.ctx.pending.length, 1);
  assert.ok(env3.messages[env3.messages.length - 1].msg.includes('已取消上传'));

  // B4: Uncertain verify_timeout reconciles existing server job without failing
  const env4 = makeBatchEnv(
    async () => {
      const err = new Error('verify timeout');
      err.code = 'verify_timeout';
      err.uncertain = true;
      throw err;
    },
    async () => ({ jobs: [{ id: 'j_srv', filename: 'u1.mp3', status: 'running' }] }),
  );
  const items4 = [{
    type: 'file', path: 'u1.mp3', stem: 'u1', title: 'u1', file: { name: 'u1.mp3', size: 1000 },
  }];
  env4.pending.push(...items4);
  await env4.ctx.runUploadBatch(items4, { chosen: ['read'], purposes: 'read' });
  assert.strictEqual(env4.ctx.pending.length, 0);
  assert.ok(env4.messages[env4.messages.length - 1].msg.includes('服务器已收到任务'));

  // B5: Uncertain verify_timeout with NO matching server job surfaces error
  const env5 = makeBatchEnv(
    async () => {
      const err = new Error('verify timeout');
      err.code = 'verify_timeout';
      err.uncertain = true;
      throw err;
    },
    async () => ({ jobs: [] }),
  );
  const items5b = [{
    type: 'file', path: 'u2.mp3', stem: 'u2', title: 'u2', file: { name: 'u2.mp3', size: 1000 },
  }];
  env5.pending.push(...items5b);
  await assert.rejects(
    env5.ctx.runUploadBatch(items5b, { chosen: ['read'], purposes: 'read' }),
    (err) => err.code === 'verify_timeout',
  );
  assert.strictEqual(env5.ctx.pending.length, 1);
})().catch((err) => { console.error(err); process.exit(1); });
"""
    subprocess.run([node, '-e', vm_js, str(server_mod.STATIC_DIR / 'app.js')], check=True)


def test_hosted_feedback_submit_reply_cookie_recovery_and_isolation(
    serve: Callable[..., tuple[App, int]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autodrum.web import feedback as fb_mod

    def _raw_req(
        port: int,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, list[str], Any]:
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        set_cookies = resp.msg.get_all('Set-Cookie') or []
        ctype = resp.getheader('Content-Type', '')
        retry_after = resp.getheader('Retry-After')
        conn.close()
        parsed = json.loads(data) if ctype.startswith('application/json') else data
        if retry_after is not None and isinstance(parsed, dict):
            parsed = {**parsed, '_retry_after_hdr': retry_after}
        return resp.status, set_cookies, parsed

    def _parse_cookie(set_cookies: list[str], name: str) -> str | None:
        prefix = f'{name}='
        for hdr in set_cookies:
            if hdr.startswith(prefix):
                return hdr[len(prefix) :].split(';', 1)[0]
        return None

    def _extract_page_meta(page_bytes: bytes) -> tuple[str, str, dict[str, Any]]:
        page_text = page_bytes.decode('utf-8')
        m_tok = re.search(r'<meta name="token" content="([^"]+)"', page_text)
        m_sid = re.search(r'<meta name="session" content="([^"]*)"', page_text)
        m_state = re.search(
            r'<script id="initial-state" type="application/json">(.*?)</script>',
            page_text,
            re.DOTALL,
        )
        assert m_tok and m_sid and m_state
        return m_tok.group(1), m_sid.group(1), json.loads(m_state.group(1))

    # 1. Local mode keeps feedback completely disabled.
    _local_app, local_port = serve(FakePipeline, hosted=False)
    status, local_state = call(local_port, 'GET', '/api/state')
    assert status == 200 and local_state['feedback'] is False
    assert call(local_port, 'GET', '/api/feedback/replies')[0] == 404
    assert (
        call(
            local_port,
            'POST',
            '/api/feedback',
            body=json.dumps({'text': 'hi'}).encode('utf-8'),
            headers={'X-Token': _local_app.token, 'Content-Type': 'application/json'},
        )[0]
        == 404
    )
    assert (
        call(
            local_port,
            'POST',
            '/api/feedback/ack',
            body=json.dumps({'id': 'fb_1'}).encode('utf-8'),
            headers={'X-Token': _local_app.token, 'Content-Type': 'application/json'},
        )[0]
        == 404
    )

    # 2. Hosted mode with persistent state_dir.
    state_dir = tmp_path / 'hosted_state'
    _hosted_app, hosted_port = serve(FakePipeline, hosted=True, state_dir=state_dir)
    status, cookies0, page0 = _raw_req(hosted_port, 'GET', '/')
    assert status == 200
    assert _parse_cookie(cookies0, 'autodrum_fb') is None
    tok1, sid1, boot1 = _extract_page_meta(page0)
    assert boot1['feedback'] is True
    assert 'feedback_client_id' not in boot1
    assert 'feedback_replies' not in boot1

    auth1 = {'X-Token': tok1, 'X-Session': sid1, 'Content-Type': 'application/json'}

    # Empty & too-long submissions fail without consuming rate-limit slots.
    st_empty, _, body_empty = _raw_req(
        hosted_port, 'POST', '/api/feedback', json.dumps({'text': '   '}).encode('utf-8'), auth1
    )
    assert st_empty == 400 and body_empty['code'] == 'feedback_empty'
    st_long, _, body_long = _raw_req(
        hosted_port,
        'POST',
        '/api/feedback',
        json.dumps({'text': 'a' * (fb_mod.FEEDBACK_MAX_CHARS + 1)}).encode('utf-8'),
        auth1,
    )
    assert st_long == 400 and body_long['code'] == 'feedback_too_long'

    # Valid submission persists feedback + metadata and sets 365-day HttpOnly cookie.
    st_sub, cookies_sub, body_sub = _raw_req(
        hosted_port,
        'POST',
        '/api/feedback',
        json.dumps({'text': '鼓谱第 12 小节有点抢拍', 'lang': 'zh'}).encode('utf-8'),
        {**auth1, 'User-Agent': 'AutoDrumTestAgent/1.0'},
    )
    assert st_sub == 200 and body_sub['ok'] is True
    fb_id = body_sub['id']
    cid1 = body_sub['client_id']
    assert fb_mod.is_valid_feedback_client_id(cid1)
    fb_cookie_hdr = next(h for h in cookies_sub if h.startswith('autodrum_fb='))
    assert f'autodrum_fb={cid1}' in fb_cookie_hdr
    assert f'Max-Age={fb_mod.FEEDBACK_COOKIE_MAX_AGE}' in fb_cookie_hdr
    assert 'HttpOnly' in fb_cookie_hdr and 'SameSite=Lax' in fb_cookie_hdr

    fb_path = state_dir / fb_mod.FEEDBACK_FILENAME
    saved = json.loads(fb_path.read_text(encoding='utf-8'))
    assert len(saved['items']) == 1
    assert saved['items'][0]['meta']['lang'] == 'zh'
    assert saved['items'][0]['meta']['ua'] == 'AutoDrumTestAgent/1.0'
    assert saved['items'][0]['meta']['version']

    # Author replies via CLI (no server restart).
    assert fb_mod.main(['--file', str(fb_path), 'list', '--pending']) == 0
    assert fb_id in capsys.readouterr().out
    assert fb_mod.main(['--file', str(fb_path), 'show', fb_id[:12]]) == 0
    assert 'AutoDrumTestAgent/1.0' in capsys.readouterr().out
    assert (
        fb_mod.main(['--file', str(fb_path), 'reply', fb_id[:12], '已修复，刷新试试']) == 0
    )
    capsys.readouterr()

    # Returning visit with Cookie renews both session & feedback cookies and delivers reply.
    st_ret, cookies_ret, page_ret = _raw_req(
        hosted_port, 'GET', '/', headers={'Cookie': f'autodrum_fb={cid1}'}
    )
    assert st_ret == 200
    assert _parse_cookie(cookies_ret, 'autodrum_sid') is not None
    assert _parse_cookie(cookies_ret, 'autodrum_fb') == cid1
    _tok_ret, _sid_ret, boot_ret = _extract_page_meta(page_ret)
    assert boot_ret['feedback_client_id'] == cid1
    assert len(boot_ret['feedback_replies']) == 1
    reply_obj = boot_ret['feedback_replies'][0]
    assert reply_obj['id'] == fb_id
    assert reply_obj['reply'] == '已修复，刷新试试'
    assert 'meta' not in reply_obj and 'ip' not in reply_obj and 'ua' not in reply_obj

    # Returning user with missing cookie but X-Feedback-Client recovers reply and cookie.
    st_hdr, cookies_hdr, body_hdr = _raw_req(
        hosted_port, 'GET', '/api/feedback/replies', headers={'X-Feedback-Client': cid1}
    )
    assert st_hdr == 200 and body_hdr['client_id'] == cid1
    assert len(body_hdr['replies']) == 1
    assert _parse_cookie(cookies_hdr, 'autodrum_fb') == cid1

    # Unknown header does NOT mint a cookie.
    st_unk, cookies_unk, body_unk = _raw_req(
        hosted_port,
        'GET',
        '/api/feedback/replies',
        headers={'X-Feedback-Client': 'unknown_valid_token_123456'},
    )
    assert st_unk == 200 and body_unk == {'replies': [], 'client_id': None}
    assert _parse_cookie(cookies_unk, 'autodrum_fb') is None

    # Different user cannot ack cid1's reply.
    st_other, _, body_other = _raw_req(
        hosted_port,
        'POST',
        '/api/feedback/ack',
        json.dumps({'id': fb_id}).encode('utf-8'),
        {**auth1, 'X-Feedback-Client': 'other_client_token_987654'},
    )
    assert st_other == 200 and body_other['acked'] is False

    # Original user ack clears unread list cleanly.
    st_ack, _, body_ack = _raw_req(
        hosted_port,
        'POST',
        '/api/feedback/ack',
        json.dumps({'id': fb_id}).encode('utf-8'),
        {**auth1, 'Cookie': f'autodrum_fb={cid1}'},
    )
    assert st_ack == 200 and body_ack['acked'] is True
    st_after, _, body_after = _raw_req(
        hosted_port, 'GET', '/api/feedback/replies', headers={'Cookie': f'autodrum_fb={cid1}'}
    )
    assert st_after == 200 and body_after['replies'] == []

    # Rate limit: 2 more succeed (3 total in 10 min), 4th returns 429 with Retry-After.
    for idx in (2, 3):
        st_n, _, _ = _raw_req(
            hosted_port,
            'POST',
            '/api/feedback',
            json.dumps({'text': f'msg {idx}'}).encode('utf-8'),
            {**auth1, 'Cookie': f'autodrum_fb={cid1}'},
        )
        assert st_n == 200
    st_429, _, body_429 = _raw_req(
        hosted_port,
        'POST',
        '/api/feedback',
        json.dumps({'text': 'msg 4'}).encode('utf-8'),
        {**auth1, 'Cookie': f'autodrum_fb={cid1}'},
    )
    assert st_429 == 429 and body_429['code'] == 'feedback_rate_limit'
    assert int(body_429['_retry_after_hdr']) >= 1

    # Restart persistence: fresh App pointing at same state_dir preserves records.
    _hosted_app2, hosted_port2 = serve(FakePipeline, hosted=True, state_dir=state_dir)
    assert _hosted_app2._feedback_store is not None
    assert len(_hosted_app2._feedback_store.list_items(pending_only=False)) == 3
    assert (
        _raw_req(hosted_port2, 'GET', '/api/feedback/replies', headers={'X-Feedback-Client': cid1})[
            2
        ]['replies']
        == []
    )
    capsys.readouterr()
    assert fb_mod.main(['--file', str(fb_path), 'list', '--all', '--json']) == 0
    assert len(json.loads(capsys.readouterr().out)) == 3


def test_feedback_frontend_modal_and_unified_toast_vm() -> None:
    html_src = (server_mod.STATIC_DIR / 'index.html').read_text(encoding='utf-8')
    for token in (
        'id="donate-row" class="footer-row"',
        'id="feedback-row" class="footer-row"',
        'id="feedback-btn"',
        'id="feedback-modal"',
        'id="feedback-input"',
        'id="feedback-submit"',
        'id="feedback-toast" class="donate-thanks"',
        'id="feedback-toast-title"',
        'id="feedback-toast-date"',
        'id="feedback-toast-quote"',
        'id="feedback-toast-body"',
        'id="feedback-toast-close"',
    ):
        assert token in html_src

    app_css = (server_mod.STATIC_DIR / 'app.css').read_text(encoding='utf-8')
    assert '.feedback-input { font-size: 16px; }' in app_css
    assert '#feedback-toast[hidden]' in app_css

    node = shutil.which('node')
    if node is None:
        pytest.skip('node executable not available')

    vm_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const appSrc = fs.readFileSync(process.argv[1], 'utf8');
const textMatch = appSrc.match(/const TEXT = \{[\s\S]*?\n\};\n/);
const fbMatch = appSrc.match(
  /\/\/ Feedback \(hosted only\) -+\n[\s\S]*?\nfunction initFeedback\(bootState\) \{[\s\S]*?\n\}/,
);
assert.ok(textMatch && fbMatch);

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: (k) => { map.delete(k); },
  };
}

function makeEnv({ nowMs, seedLocal = {}, apiImpl, fetchImpl }) {
  const RealDate = Date;
  class FakeDate extends RealDate {
    constructor(...args) {
      super(args.length ? args[0] : nowMs, ...args.slice(1));
    }
    static now() { return nowMs; }
  }
  const byId = new Map();
  const makeEl = (id = '') => ({
    id,
    hidden: id === 'feedback-modal' || id === 'feedback-toast' || id === 'donate-thanks'
      || id === 'feedback-toast-quote',
    value: '',
    textContent: '',
    placeholder: '',
    disabled: false,
    scrollTop: 0,
    attrs: {},
    classes: new Set(),
    classList: {
      toggle(cls, on) { if (on) this._s.add(cls); else this._s.delete(cls); },
      _s: null,
    },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    focus() {},
  });
  const getEl = (id) => {
    if (!byId.has(id)) {
      const node = makeEl(id);
      node.classList._s = node.classes;
      byId.set(id, node);
    }
    return byId.get(id);
  };
  const localStore = makeStorage(seedLocal);
  const apiCalls = [];
  const fetchCalls = [];
  const ctx = vm.createContext({
    console, Math, JSON, Set, Map, Array, Object, Number, String, Boolean, Promise, RegExp,
    Date: FakeDate,
    ON_MAC: true,
    lang: 'zh',
    state: { hosted: true, feedback: true, donate: ['wechat'] },
    $: getEl,
    store: {
      get: (k) => localStore.getItem(k),
      set: (k, v) => localStore.setItem(k, v),
    },
    donateKeys: () => ['wechat'],
    hideDonateThanks: () => { getEl('donate-thanks').hidden = true; },
    waitForSessionReady: async () => {},
    api: async (method, path, body, headers, opts) => {
      apiCalls.push({ method, path, body, headers, opts });
      return apiImpl ? apiImpl(method, path, body, headers, opts) : { ok: true };
    },
    fetch: async (url, opts) => {
      fetchCalls.push({ url, opts });
      return fetchImpl
        ? fetchImpl(url, opts)
        : { ok: true, json: async () => ({ replies: [], client_id: null }) };
    },
  });
  ctx.globalThis = ctx;
  const code = `${textMatch[0]}\nconst t = (k, ...a) => (`
    + 'typeof TEXT[lang][k] === "function" ? TEXT[lang][k](...a) : TEXT[lang][k]);\n'
    + `${fbMatch[0]}\n`
    + ';globalThis.__setLang = (l) => { lang = l; renderFeedback(); };';
  vm.runInContext(code, ctx);
  return { ctx, getEl, localStore, apiCalls, fetchCalls };
}

(async () => {
  const baseMs = new Date(2026, 11, 25, 23, 0, 0).getTime();

  // 1. Submit feedback opens unified floating toast and persists client_id
  const cid = 'client_token_0123456789abcdef';
  const env1 = makeEnv({
    nowMs: baseMs,
    apiImpl: async () => ({ ok: true, id: 'fb_20261225_aaa11111', client_id: cid }),
  });
  env1.ctx.initFeedback({ feedback: true });
  env1.ctx.openFeedbackModal();
  assert.strictEqual(env1.getEl('feedback-modal').hidden, false);
  env1.getEl('feedback-input').value = '第 8 小节底鼓少了一拍';
  await env1.ctx.submitFeedback();
  assert.strictEqual(env1.apiCalls.length, 1);
  assert.strictEqual(env1.localStore.getItem('autodrum_feedback_client'), cid);
  assert.strictEqual(env1.getEl('feedback-input').value, '');
  assert.strictEqual(env1.getEl('feedback-modal').hidden, true);
  assert.strictEqual(env1.getEl('feedback-toast').hidden, false);
  assert.strictEqual(env1.getEl('feedback-toast-title').textContent, '收到你的反馈了 ✉️');
  assert.strictEqual(env1.getEl('feedback-toast-date').textContent, '12月25日');
  assert.strictEqual(env1.getEl('feedback-toast-quote').hidden, true);
  assert.ok(env1.getEl('feedback-toast-body').textContent.includes('本浏览器'));

  env1.ctx.__setLang('en');
  assert.strictEqual(env1.getEl('feedback-toast-title').textContent, 'Got your feedback ✉️');
  assert.strictEqual(env1.getEl('feedback-toast-date').textContent, 'Dec 25');

  // 2. Bootstrap with 2 unread replies shows them sequentially and acks with keepalive
  const replyTs = Math.floor(new Date(2026, 11, 26, 10, 0, 0).getTime() / 1000);
  const env2 = makeEnv({ nowMs: baseMs });
  env2.ctx.initFeedback({
    feedback: true,
    feedback_client_id: cid,
    feedback_replies: [
      { id: 'fb_1', text: '第一条反馈内容', reply: '第一条回复', replied_at: replyTs },
      { id: 'fb_2', text: '第二条反馈内容', reply: '第二条回复', replied_at: replyTs + 60 },
    ],
  });
  assert.strictEqual(env2.getEl('feedback-toast').hidden, false);
  assert.strictEqual(env2.getEl('feedback-toast-title').textContent, '收到作者回复 💬');
  assert.strictEqual(env2.getEl('feedback-toast-date').textContent, '12月26日');
  assert.strictEqual(env2.getEl('feedback-toast-quote').hidden, false);
  assert.ok(env2.getEl('feedback-toast-quote').textContent.includes('第一条反馈内容'));
  assert.strictEqual(env2.getEl('feedback-toast-body').textContent, '第一条回复');

  env2.ctx.dismissFeedbackToast();
  await flush();
  assert.strictEqual(env2.apiCalls.length, 1);
  assert.strictEqual(env2.apiCalls[0].path, '/api/feedback/ack');
  assert.strictEqual(env2.apiCalls[0].opts.keepalive, true);
  assert.strictEqual(env2.getEl('feedback-toast-body').textContent, '第二条回复');

  env2.ctx.dismissFeedbackToast();
  await flush();
  assert.strictEqual(env2.getEl('feedback-toast').hidden, true);
  assert.strictEqual(env2.apiCalls.length, 2);

  // 3. Expired cookie recovery: localStorage client_id triggers GET /api/feedback/replies
  const env3 = makeEnv({
    nowMs: baseMs,
    seedLocal: { autodrum_feedback_client: cid },
    fetchImpl: async () => ({
      ok: true,
      json: async () => ({
        client_id: cid,
        replies: [{ id: 'fb_9', text: 'Safari 恢复测试', reply: '收到啦', replied_at: replyTs }],
      }),
    }),
  });
  env3.ctx.initFeedback({ feedback: true });
  await flush();
  assert.strictEqual(env3.fetchCalls.length, 1);
  assert.strictEqual(env3.fetchCalls[0].url, '/api/feedback/replies');
  assert.strictEqual(env3.fetchCalls[0].opts.headers['X-Feedback-Client'], cid);
  assert.strictEqual(env3.getEl('feedback-toast').hidden, false);
  assert.strictEqual(env3.getEl('feedback-toast-body').textContent, '收到啦');
})().catch((err) => { console.error(err); process.exit(1); });
"""
    subprocess.run([node, '-e', vm_js, str(server_mod.STATIC_DIR / 'app.js')], check=True)





