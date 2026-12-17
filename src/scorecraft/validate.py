"""Structural and strict local W3C MusicXML 4.0 XSD schema verification."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from .types import ValidationReport

MUSICXML_SCHEMA_SHA256: dict[str, str] = {
    'musicxml.xsd': 'a9973e5b953c00b6561e54d8f45f6cda7369c3b04f9eb67f39a0cd1d62fd2209',
    'xml.xsd': '616a3077df5cfc954ac74a75abe9697b95eef7a85dbe09367d995a483e840eb5',
    'xlink.xsd': '6e601f8eeb41618b50e4c7f944dff754e57ea43b602755470dda24c9c2f6df92',
}
_MUSICXML_SCHEMA_LF_SHA256: dict[str, str] = {
    'musicxml.xsd': '220741d45d7e36e978b6a51eecdfb728ae9adcce9f5166c39eb34a66b35c815f',
    'xml.xsd': '616a3077df5cfc954ac74a75abe9697b95eef7a85dbe09367d995a483e840eb5',
    'xlink.xsd': '6d889dcf39f90695e03819a3e5c88faedf0123b669965d6255b0bdfa0793f0ff',
}
MUSICXML_VALIDATOR = 'w3c-musicxml-4-xsd+lxml-local'

_LXML_THREAD_LOCAL = threading.local()
_SCHEMA_VALIDATE_LOCK = threading.Lock()


def get_scorecraft_backend() -> Literal['lxml', 'stdlib']:
    """Return active XML parser/XSD validation backend without eagerly importing `lxml`."""
    if 'lxml' in sys.modules or importlib.util.find_spec('lxml') is not None:
        return 'lxml'
    return 'stdlib'


def _musicxml_schema(schema_dir: Path | None = None) -> Path:
    resolved_dir = schema_dir or (Path(__file__).resolve().parent / 'schemas' / 'musicxml-4.0')
    for filename, expected_sha256 in MUSICXML_SCHEMA_SHA256.items():
        target = resolved_dir / filename
        if not target.is_file():
            raise RuntimeError(f'bundled MusicXML schema is missing: {target}')
        raw = target.read_bytes()
        if hashlib.sha256(raw).hexdigest() == expected_sha256:
            continue
        # Tolerate CRLF/LF checkout translation across platforms (XML 1.0 §2.11 normalizes EOL).
        expected_lf_sha256 = _MUSICXML_SCHEMA_LF_SHA256.get(filename)
        normalized_digest = hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()
        if expected_lf_sha256 is None or normalized_digest != expected_lf_sha256:
            raise RuntimeError(
                f'bundled MusicXML schema failed integrity verification: {filename}'
            )
    return resolved_dir / 'musicxml.xsd'


def _lxml_parser() -> Any:
    parser = getattr(_LXML_THREAD_LOCAL, 'parser', None)
    if parser is None:
        from lxml import etree

        parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
        _LXML_THREAD_LOCAL.parser = parser
    return parser


@lru_cache(maxsize=1)
def _compiled_musicxml_schema() -> Any:
    from lxml import etree

    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    schema_document = etree.parse(str(_musicxml_schema()), parser)
    return etree.XMLSchema(schema_document)


def warmup_scorecraft() -> Literal['lxml', 'stdlib']:
    """Pre-verify and pre-compile bundled MusicXML 4.0 XSD schema when `lxml` is available."""
    if get_scorecraft_backend() == 'lxml':
        try:
            _compiled_musicxml_schema()
            return 'lxml'
        except ImportError:
            return 'stdlib'
    return 'stdlib'


def _validate_structural_root(root: Any) -> list[str]:
    errors: list[str] = []
    if root.tag != 'score-partwise':
        errors.append('root must be score-partwise')

    measures = [
        measure
        for part in root
        if part.tag == 'part'
        for measure in part
        if measure.tag == 'measure'
    ]
    if not measures:
        errors.append('score contains no measures')

    divisions = 480
    beats = 4
    beat_type = 4
    for measure in measures:
        found_div = False
        found_time = False
        voice_durations: dict[str, int] = {}
        voice_starts: dict[str, int] = {}
        voice_stops: dict[str, int] = {}

        for child in measure:
            tag = child.tag
            if tag == 'attributes':
                for attr_child in child:
                    atag = attr_child.tag
                    if atag == 'divisions' and not found_div:
                        divisions = int(attr_child.text or '480')
                        found_div = True
                    elif atag == 'time' and not found_time:
                        found_time = True
                        for tchild in attr_child:
                            if tchild.tag == 'beats' and tchild.text is not None:
                                beats = int(tchild.text)
                            elif tchild.tag == 'beat-type' and tchild.text is not None:
                                beat_type = int(tchild.text)
            elif tag == 'note':
                voice = ''
                dur_val = 0
                is_chord_or_grace = False
                starts_delta = 0
                stops_delta = 0
                for nchild in child:
                    ntag = nchild.tag
                    if ntag == 'chord' or ntag == 'grace':
                        is_chord_or_grace = True
                    elif ntag == 'voice':
                        voice = nchild.text or ''
                    elif ntag == 'duration':
                        dur_val = int(nchild.text or '0')
                    elif ntag == 'notations':
                        for notation in nchild:
                            if notation.tag == 'tuplet':
                                ttype = notation.get('type')
                                if ttype == 'start':
                                    starts_delta += 1
                                elif ttype == 'stop':
                                    stops_delta += 1
                if voice:
                    if not is_chord_or_grace:
                        voice_durations[voice] = voice_durations.get(voice, 0) + dur_val
                    elif voice not in voice_durations:
                        voice_durations[voice] = 0
                    if starts_delta:
                        voice_starts[voice] = voice_starts.get(voice, 0) + starts_delta
                    if stops_delta:
                        voice_stops[voice] = voice_stops.get(voice, 0) + stops_delta

        expected = beats * divisions * 4 // beat_type
        measure_num = measure.get('number')
        if not voice_durations:
            errors.append(f'measure {measure_num} has no voice entries')
            continue
        for voice in sorted(voice_durations):
            duration = voice_durations[voice]
            if duration != expected:
                errors.append(
                    f'measure {measure_num} voice {voice} duration {duration} != {expected}'
                )
            starts = voice_starts.get(voice, 0)
            stops = voice_stops.get(voice, 0)
            if starts != stops:
                errors.append(
                    f'measure {measure_num} voice {voice} '
                    f'unbalanced tuplet markers ({starts} start != {stops} stop)'
                )

    return errors


def validate_musicxml_bytes(xml_bytes: bytes, *, strict_xsd: bool = True) -> ValidationReport:
    """Validate measure voice duration sums, tuplet balance, and W3C MusicXML 4.0 XSD."""
    etree: Any = None
    if get_scorecraft_backend() == 'lxml':
        try:
            from lxml import etree as _etree

            etree = _etree
        except ImportError:
            etree = None

    if etree is not None:
        try:
            root = etree.fromstring(xml_bytes, parser=_lxml_parser())
        except etree.XMLSyntaxError as error:
            return ValidationReport(valid=False, validator='structural', errors=(str(error),))

        errors = _validate_structural_root(root)
        if errors:
            return ValidationReport(
                valid=False, validator='structural-precheck', errors=tuple(errors)
            )
        if not strict_xsd:
            return ValidationReport(valid=True, validator='structural', errors=())

        try:
            schema = _compiled_musicxml_schema()
            with _SCHEMA_VALIDATE_LOCK:
                valid = bool(schema.validate(root))
                if not valid:
                    errors.extend(str(entry) for entry in schema.error_log)
            return ValidationReport(valid=valid, validator=MUSICXML_VALIDATOR, errors=tuple(errors))
        except Exception as error:
            return ValidationReport(
                valid=False,
                validator=MUSICXML_VALIDATOR,
                errors=(
                    f'strict local XSD validation unavailable: {type(error).__name__}: {error}',
                ),
            )

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as error:
        return ValidationReport(valid=False, validator='structural', errors=(str(error),))

    errors = _validate_structural_root(root)
    if errors:
        return ValidationReport(valid=False, validator='structural-precheck', errors=tuple(errors))
    if not strict_xsd:
        return ValidationReport(valid=True, validator='structural', errors=())
    return ValidationReport(
        valid=False,
        validator=MUSICXML_VALIDATOR,
        errors=(
            'strict local XSD validation unavailable: ModuleNotFoundError: No module named lxml',
        ),
    )


def validate_musicxml(path: Path | str, *, strict_xsd: bool = True) -> ValidationReport:
    """Validate measure voice duration sums, tuplet balance, and W3C MusicXML 4.0 XSD."""
    return validate_musicxml_bytes(Path(path).read_bytes(), strict_xsd=strict_xsd)
