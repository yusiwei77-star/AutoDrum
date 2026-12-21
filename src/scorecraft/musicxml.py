"""MusicXML 4.0 and compressed `.mxl` engraving serialization for `scorecraft`."""
from __future__ import annotations

import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .layout import (
    DEFAULT_LAYOUT_CONFIG as DEFAULT_LAYOUT_CONFIG,
)
from .layout import (
    BarWidth as BarWidth,
)
from .layout import (
    LayoutConfig as LayoutConfig,
)
from .layout import (
    compute_auto_system_breaks as compute_auto_system_breaks,
)
from .layout import (
    prepare_score_layout,
    systems_need_lock,
)
from .notation import (
    _DURATION_TABLE,
    VoiceSlot,
    resolve_flam_note,
)
from .phrasing import (
    bar_rhythmic_signature,
    structural_turnaround_score,
)
from .presets import STANDARD_PERCUSSION_KIT
from .types import (
    TPQ,
    EngraveConfig,
    InstrumentSpec,
    NotationProfile,
    ScoreBar,
    ScoreMetadata,
    SwingSpec,
)

_systems_need_lock = systems_need_lock
_bar_rhythmic_signature = bar_rhythmic_signature
_structural_turnaround_score = structural_turnaround_score


def _esc_text(value: object) -> str:
    text = value if isinstance(value, str) else str(value)
    if '&' in text:
        text = text.replace('&', '&amp;')
    if '<' in text:
        text = text.replace('<', '&lt;')
    if '>' in text:
        text = text.replace('>', '&gt;')
    return text


def _esc_attr(value: object) -> str:
    text = _esc_text(value)
    return text.replace('"', '&quot;') if '"' in text else text


_CJK_CHAR_RE = re.compile(
    r'[\u2e80-\u2eff\u3000-\u30ff\u31f0-\u31ff\u3400-\u4dbf'
    r'\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef'
    r'\U00020000-\U0002ebef]'
)


def _resolve_credit_font_family(base_family: str, cjk_fallback: str, text: str) -> str:
    """Append serif CJK font fallbacks when credit text contains CJK/kana/hangul characters."""
    if not text or not cjk_fallback.strip() or _CJK_CHAR_RE.search(text) is None:
        return base_family
    families: list[str] = []
    seen: set[str] = set()
    for raw in f'{base_family},{cjk_fallback}'.split(','):
        token = raw.strip()
        if not token:
            continue
        key = token.casefold()
        if key not in seen:
            seen.add(key)
            families.append(token)
    return ', '.join(families) if families else base_family


def _format_duration_notation(
    note_type: str | None, dots: int, time_mod: tuple[int, int] | None
) -> str:
    parts: list[str] = []
    if note_type is not None:
        parts.append(f'        <type>{note_type}</type>\n')
    for _ in range(dots):
        parts.append('        <dot/>\n')
    if time_mod is not None:
        parts.append(
            '        <time-modification>\n'
            f'          <actual-notes>{time_mod[0]}</actual-notes>\n'
            f'          <normal-notes>{time_mod[1]}</normal-notes>\n'
            '        </time-modification>\n'
        )
    return ''.join(parts)


_DURATION_NOTATION_XML: dict[tuple[str | None, int, tuple[int, int] | None], str] = {
    entry: _format_duration_notation(*entry) for entry in _DURATION_TABLE.values()
}
_DURATION_NOTATION_XML[(None, 0, None)] = ''


@dataclass(frozen=True)
class _InstrumentXmlFragments:
    inst_xml: str
    pitch_xml: str
    grace_notehead_xml: str
    notehead_normal_xml: str
    notehead_ghost_xml: str
    open_hihat_mark: bool


def _build_instrument_fragments(
    assigned: list[tuple[str, InstrumentSpec]],
) -> dict[str, _InstrumentXmlFragments]:
    frags: dict[str, _InstrumentXmlFragments] = {}
    for inst_id, spec in assigned:
        if spec.pitched:
            alter_xml = f'          <alter>{spec.alter}</alter>\n' if spec.alter != 0 else ''
            pitch_xml = (
                '        <pitch>\n'
                f'          <step>{_esc_text(spec.display_step)}</step>\n'
                f'{alter_xml}'
                f'          <octave>{spec.display_octave}</octave>\n'
                '        </pitch>\n'
            )
        else:
            pitch_xml = (
                '        <unpitched>\n'
                f'          <display-step>{_esc_text(spec.display_step)}</display-step>\n'
                f'          <display-octave>{spec.display_octave}</display-octave>\n'
                '        </unpitched>\n'
            )
        inst_xml = f'        <instrument id="{_esc_attr(inst_id)}"/>\n'
        has_base_nh = (
            not spec.pitched or spec.notehead != 'normal' or spec.notehead_filled is not None
        )
        filled_attr = ' filled="no"' if spec.notehead_filled is False else ''
        nh_val = _esc_text(spec.notehead)
        grace_nh = f'        <notehead{filled_attr}>{nh_val}</notehead>\n' if has_base_nh else ''
        ghost_nh = f'        <notehead{filled_attr} parentheses="yes">{nh_val}</notehead>\n'
        frags[spec.label] = _InstrumentXmlFragments(
            inst_xml=inst_xml,
            pitch_xml=pitch_xml,
            grace_notehead_xml=grace_nh,
            notehead_normal_xml=grace_nh,
            notehead_ghost_xml=ghost_nh,
            open_hihat_mark=bool(spec.open_hihat_mark),
        )
    return frags


def _append_slot_xml(
    out: list[str],
    slot: VoiceSlot,
    voice_id: int,
    stem: str,
    specs: dict[str, InstrumentSpec],
    inst_frags: dict[str, _InstrumentXmlFragments],
    *,
    hand_labels_by_tick: dict[int, set[str]] | None = None,
    ghost_velocity_max: int | None = None,
    accent_velocity_min: int | None = None,
) -> None:
    if slot.is_rest:
        rest_tag = (
            '        <rest measure="yes"/>\n' if slot.is_measure_rest else '        <rest/>\n'
        )
        dur_not_xml = (
            ''
            if slot.is_measure_rest
            else _DURATION_NOTATION_XML.get((slot.note_type, slot.dots, slot.time_mod))
            or _format_duration_notation(slot.note_type, slot.dots, slot.time_mod)
        )
        tuplet_xml = ''
        if slot.tuplet_mark is not None:
            tuplet_tag = (
                '          <tuplet type="start" bracket="yes"/>\n'
                if slot.tuplet_mark == 'start'
                else '          <tuplet type="stop"/>\n'
            )
            tuplet_xml = f'        <notations>\n{tuplet_tag}        </notations>\n'
        out.append(
            '      <note>\n'
            f'{rest_tag}'
            f'        <duration>{slot.duration}</duration>\n'
            f'        <voice>{voice_id}</voice>\n'
            f'{dur_not_xml}'
            '        <staff>1</staff>\n'
            f'{tuplet_xml}'
            '      </note>\n'
        )
        return

    if slot.note_type is None:
        raise ValueError(f'note duration {slot.duration} cannot be notated exactly')

    dur_not_xml = _DURATION_NOTATION_XML.get((slot.note_type, slot.dots, slot.time_mod))
    if dur_not_xml is None:
        dur_not_xml = _format_duration_notation(slot.note_type, slot.dots, slot.time_mod)
    voice_xml = f'        <voice>{voice_id}</voice>\n'
    stem_xml = f'        <stem>{stem}</stem>\n'
    dur_xml = f'        <duration>{slot.duration}</duration>\n'

    flam_note = resolve_flam_note(slot, specs, hand_labels_by_tick)
    if flam_note is not None:
        flam_frag = inst_frags[flam_note.label]
        out.append(
            '      <note>\n'
            '        <grace slash="yes"/>\n'
            f'{flam_frag.pitch_xml}'
            f'{flam_frag.inst_xml}'
            f'{voice_xml}'
            '        <type>eighth</type>\n'
            f'{stem_xml}'
            f'{flam_frag.grace_notehead_xml}'
            '        <staff>1</staff>\n'
            '        <notations>\n'
            '          <slur type="start" number="1" placement="below"/>\n'
            '        </notations>\n'
            '      </note>\n'
        )

    slot_accent = accent_velocity_min is not None and any(
        int(n.velocity) >= accent_velocity_min for n in slot.notes
    )
    beam_xml = ''
    if slot.beam_levels:
        beam_xml = ''.join(
            f'        <beam number="{level}">{slot.beam_levels[level]}</beam>\n'
            for level in sorted(slot.beam_levels)
        )

    for idx, note in enumerate(slot.notes):
        frag = inst_frags[note.label]
        chord_xml = '        <chord/>\n' if idx > 0 else ''
        is_ghost = ghost_velocity_max is not None and int(note.velocity) <= ghost_velocity_max
        notehead_xml = frag.notehead_ghost_xml if is_ghost else frag.notehead_normal_xml

        has_tuplet = idx == 0 and slot.tuplet_mark is not None
        has_accent = idx == 0 and slot_accent
        has_flam_stop = flam_note is not None and (
            note is flam_note or (note.note_id is not None and note.note_id == flam_note.note_id)
        )
        notations_xml = ''
        if (
            has_tuplet
            or note.double_stroke
            or frag.open_hihat_mark
            or has_accent
            or has_flam_stop
        ):
            nparts = ['        <notations>\n']
            if has_tuplet:
                nparts.append(
                    '          <tuplet type="start" bracket="yes"/>\n'
                    if slot.tuplet_mark == 'start'
                    else '          <tuplet type="stop"/>\n'
                )
            if note.double_stroke:
                nparts.append(
                    '          <ornaments>\n'
                    '            <tremolo type="single">1</tremolo>\n'
                    '          </ornaments>\n'
                )
            if frag.open_hihat_mark:
                nparts.append(
                    '          <technical>\n'
                    '            <open placement="above" smufl="brassMuteOpen"/>\n'
                    '          </technical>\n'
                )
            if has_accent:
                nparts.append(
                    '          <articulations>\n'
                    '            <accent/>\n'
                    '          </articulations>\n'
                )
            if has_flam_stop:
                nparts.append('          <slur type="stop" number="1"/>\n')
            nparts.append('        </notations>\n')
            notations_xml = ''.join(nparts)

        out.append(
            '      <note>\n'
            f'{chord_xml}'
            f'{frag.pitch_xml}'
            f'{dur_xml}'
            f'{frag.inst_xml}'
            f'{voice_xml}'
            f'{dur_not_xml}'
            f'{stem_xml}'
            f'{notehead_xml}'
            '        <staff>1</staff>\n'
            f'{beam_xml if idx == 0 else ""}'
            f'{notations_xml}'
            '      </note>\n'
        )


def _swing_params(swing: SwingSpec | None) -> tuple[str, int, int, str] | None:
    if swing is None:
        return None
    if swing.mode == 'SW16':
        raw = 0.60 if swing.playback_ratio is None else float(swing.playback_ratio)
        clipped = max(0.51, min(0.85, raw))
        frac = Fraction(clipped).limit_denominator(24)
        first = max(1, int(frac.numerator))
        second = max(1, int(frac.denominator - frac.numerator))
        return ('16th', first, second, 'Swing 16ths')
    if swing.mode == 'SW8' or swing.swing8_feel_ratio is not None:
        raw_sw8 = (
            swing.swing8_feel_ratio
            if swing.swing8_feel_ratio is not None
            else (2.0 / 3.0 if swing.playback_ratio is None else float(swing.playback_ratio))
        )
        clipped = max(0.51, min(0.85, float(raw_sw8)))
        frac = Fraction(clipped).limit_denominator(24)
        first = max(1, int(frac.numerator))
        second = max(1, int(frac.denominator - frac.numerator))
        return ('eighth', first, second, 'Swing 8ths')
    return None


def _assign_instrument_ids(profile: NotationProfile) -> list[tuple[str, InstrumentSpec]]:
    used: set[str] = set()
    assigned: list[tuple[str, InstrumentSpec]] = []
    for idx, spec in enumerate(profile.instruments.values()):
        cand = f'P1-I{spec.midi_note}'
        if cand in used:
            cand = f'P1-I{spec.midi_note}-{idx}'
        used.add(cand)
        assigned.append((cand, spec))
    return assigned


_CONTAINER_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<container>\n'
    '  <rootfiles>\n'
    '    <rootfile full-path="score.musicxml" '
    'media-type="application/vnd.recordare.musicxml+xml"/>\n'
    '  </rootfiles>\n'
    '</container>\n'
)


def _build_musicxml_str_with_lock_hint(
    bars: Sequence[ScoreBar],
    metadata: ScoreMetadata | None = None,
    *,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    swing: SwingSpec | None = None,
    config: EngraveConfig | None = None,
) -> tuple[str, bool]:
    """Serialize MusicXML 4.0 XML text and report whether systems require MuseScore locks."""
    meta = metadata or ScoreMetadata()
    cfg = config or EngraveConfig()
    layout = prepare_score_layout(bars, meta, profile=profile, config=cfg)

    title_text = _esc_text(meta.title)
    font_family_attr = _esc_attr(cfg.title_font_family)
    title_font_attr = _esc_attr(
        _resolve_credit_font_family(cfg.title_font_family, cfg.cjk_font_family, meta.title)
    )
    artist_font_attr = (
        _esc_attr(
            _resolve_credit_font_family(cfg.title_font_family, cfg.cjk_font_family, meta.artist)
        )
        if meta.artist
        else font_family_attr
    )
    artist_xml = (
        f'    <creator type="artist">{_esc_text(meta.artist)}</creator>\n' if meta.artist else ''
    )
    sys_layout_xml = (
        '    <system-layout>\n'
        '      <system-margins>\n'
        '        <left-margin>0</left-margin>\n'
        '        <right-margin>0</right-margin>\n'
        '      </system-margins>\n'
        '    </system-layout>\n'
        if not profile.part_name.strip()
        else ''
    )
    font_weight_attr = ' font-weight="bold"' if cfg.title_font_weight == 'bold' else ''
    artist_credit_xml = (
        '  <credit page="1">\n'
        '    <credit-type>composer</credit-type>\n'
        '    <credit-words justify="right" halign="right" valign="bottom" '
        'default-x="1218.75" default-y="1650" '
        f'font-family="{artist_font_attr}" font-size="{cfg.artist_font_size:g}">'
        f'{_esc_text(meta.artist)}</credit-words>\n'
        '  </credit>\n'
        if meta.artist
        else ''
    )
    part_name_xml = (
        f'      <part-name>{_esc_text(profile.part_name)}</part-name>\n'
        if profile.part_name
        else '      <part-name/>\n'
    )

    assigned = _assign_instrument_ids(profile)
    inst_frags = _build_instrument_fragments(assigned)
    score_inst_parts: list[str] = []
    midi_inst_parts: list[str] = []
    for inst_id, spec in assigned:
        esc_id = _esc_attr(inst_id)
        score_inst_parts.append(
            f'      <score-instrument id="{esc_id}">\n'
            f'        <instrument-name>{_esc_text(spec.display_name or spec.label)}'
            '</instrument-name>\n'
            '      </score-instrument>\n'
        )
        midi_line = (
            '        <midi-program>1</midi-program>\n'
            if spec.pitched
            else f'        <midi-unpitched>{spec.midi_note + 1}</midi-unpitched>\n'
        )
        midi_inst_parts.append(
            f'      <midi-instrument id="{esc_id}">\n'
            f'        <midi-channel>{profile.midi_channel}</midi-channel>\n'
            f'{midi_line}'
            '      </midi-instrument>\n'
        )

    out: list[str] = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        '<score-partwise version="4.0">\n'
        '  <work>\n'
        f'    <work-title>{title_text}</work-title>\n'
        '  </work>\n'
        '  <identification>\n'
        f'{artist_xml}'
        '    <encoding>\n'
        f'      <software>{_esc_text(meta.software)}</software>\n'
        '    </encoding>\n'
        '  </identification>\n'
        '  <defaults>\n'
        '    <scaling>\n'
        '      <millimeters>6.4</millimeters>\n'
        '      <tenths>40</tenths>\n'
        '    </scaling>\n'
        '    <page-layout>\n'
        '      <page-height>1856.25</page-height>\n'
        '      <page-width>1312.5</page-width>\n'
        '      <page-margins type="even">\n'
        '        <left-margin>93.75</left-margin>\n'
        '        <right-margin>93.75</right-margin>\n'
        '        <top-margin>93.75</top-margin>\n'
        '        <bottom-margin>93.75</bottom-margin>\n'
        '      </page-margins>\n'
        '      <page-margins type="odd">\n'
        '        <left-margin>93.75</left-margin>\n'
        '        <right-margin>93.75</right-margin>\n'
        '        <top-margin>93.75</top-margin>\n'
        '        <bottom-margin>93.75</bottom-margin>\n'
        '      </page-margins>\n'
        '    </page-layout>\n'
        f'{sys_layout_xml}'
        f'    <word-font font-family="{font_family_attr}" font-size="10"/>\n'
        '  </defaults>\n'
        '  <credit page="1">\n'
        '    <credit-type>title</credit-type>\n'
        '    <credit-words justify="center" halign="center" valign="middle" '
        'default-x="656.25" default-y="1732.5" '
        f'font-family="{title_font_attr}" font-size="{cfg.title_font_size:g}"'
        f'{font_weight_attr}>{title_text}</credit-words>\n'
        '  </credit>\n'
        f'{artist_credit_xml}'
        '  <part-list>\n'
        '    <score-part id="P1">\n'
        f'{part_name_xml}'
        f'{"".join(score_inst_parts)}'
        f'{"".join(midi_inst_parts)}'
        '    </score-part>\n'
        '  </part-list>\n'
        '  <part id="P1">\n'
    ]

    work_bars = layout.work_bars
    rest_groups = layout.rest_groups
    prepared = layout.prepared
    system_breaks = layout.system_breaks
    current_meter = prepared[0].meter if prepared else (meta.numerator, layout.default_den)
    swing_meta = _swing_params(swing) if cfg.show_swing else None
    specs = profile.instruments
    ghost_max = cfg.ghost_velocity_max
    accent_min = cfg.accent_velocity_min
    last_bar_idx = len(work_bars) - 1
    clef_sign_xml = _esc_text(profile.clef_sign)

    for index, bar in enumerate(work_bars):
        prep = prepared[index]
        bar_meter = prep.meter
        out.append(f'    <measure number="{bar.bar_number}">\n')
        if index in system_breaks:
            out.append('      <print new-system="yes"/>\n')

        mr_count = rest_groups.get(index)
        mr_xml = (
            '        <measure-style>\n'
            f'          <multiple-rest use-symbols="no">{mr_count}</multiple-rest>\n'
            '        </measure-style>\n'
            if mr_count is not None
            else ''
        )

        if index == 0:
            out.append(
                '      <attributes>\n'
                f'        <divisions>{TPQ}</divisions>\n'
                '        <time>\n'
                f'          <beats>{bar_meter[0]}</beats>\n'
                f'          <beat-type>{bar_meter[1]}</beat-type>\n'
                '        </time>\n'
                '        <clef>\n'
                f'          <sign>{clef_sign_xml}</sign>\n'
                f'          <line>{profile.clef_line}</line>\n'
                '        </clef>\n'
                f'{mr_xml}'
                '      </attributes>\n'
            )
            if cfg.show_tempo or swing_meta is not None:
                out.append('      <direction placement="above">\n')
                if swing_meta is not None:
                    sw_type, first_n, second_n, sw_label = swing_meta
                    sw_text = _esc_text(sw_label)
                    words_tag = (
                        f'          <words>{sw_text}</words>\n'
                        if cfg.show_tempo
                        else f'          <words font-weight="bold">{sw_text}</words>\n'
                    )
                    out.append(
                        '        <direction-type>\n'
                        f'{words_tag}'
                        '        </direction-type>\n'
                    )
                if cfg.show_tempo:
                    dot_xml = ''
                    if bar_meter[1] == 8 and bar_meter[0] % 3 == 0:
                        dot_xml = '            <beat-unit-dot/>\n'
                        per_min = round(meta.bpm * 2.0 / 3.0)
                    else:
                        per_min = round(meta.bpm)
                    out.append(
                        '        <direction-type>\n'
                        '          <metronome parentheses="no">\n'
                        '            <beat-unit>quarter</beat-unit>\n'
                        f'{dot_xml}'
                        f'            <per-minute>{per_min}</per-minute>\n'
                        '          </metronome>\n'
                        '        </direction-type>\n'
                    )
                sound_attr = f' tempo="{meta.bpm:.3f}"' if cfg.show_tempo else ''
                if swing_meta is not None:
                    sw_type, first_n, second_n, _sw_label = swing_meta
                    out.append(
                        f'        <sound{sound_attr}>\n'
                        '          <swing>\n'
                        f'            <first>{first_n}</first>\n'
                        f'            <second>{second_n}</second>\n'
                        f'            <swing-type>{sw_type}</swing-type>\n'
                        '            <swing-style>Swing</swing-style>\n'
                        '          </swing>\n'
                        '        </sound>\n'
                    )
                else:
                    out.append(f'        <sound{sound_attr}/>\n')
                out.append('      </direction>\n')
        elif bar_meter != current_meter:
            current_meter = bar_meter
            out.append(
                '      <attributes>\n'
                '        <time>\n'
                f'          <beats>{bar_meter[0]}</beats>\n'
                f'          <beat-type>{bar_meter[1]}</beat-type>\n'
                '        </time>\n'
                f'{mr_xml}'
                '      </attributes>\n'
            )
        elif mr_xml:
            out.append(f'      <attributes>\n{mr_xml}      </attributes>\n')

        for v_idx, voice_spec in enumerate(prep.voices):
            if v_idx > 0:
                out.append(
                    '      <backup>\n'
                    f'        <duration>{bar.duration_ticks}</duration>\n'
                    '      </backup>\n'
                )
            for slot in prep.slots_by_voice[voice_spec.voice_id]:
                _append_slot_xml(
                    out,
                    slot,
                    voice_spec.voice_id,
                    voice_spec.stem,
                    specs,
                    inst_frags,
                    hand_labels_by_tick=prep.hand_labels_by_tick,
                    ghost_velocity_max=ghost_max,
                    accent_velocity_min=accent_min,
                )

        if index == last_bar_idx:
            out.append(
                '      <barline location="right">\n'
                '        <bar-style>light-heavy</bar-style>\n'
                '      </barline>\n'
            )
        out.append('    </measure>\n')

    out.append('  </part>\n</score-partwise>\n')
    return ''.join(out), layout.needs_lock


def build_musicxml_str(
    bars: Sequence[ScoreBar],
    metadata: ScoreMetadata | None = None,
    *,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    swing: SwingSpec | None = None,
    config: EngraveConfig | None = None,
) -> str:
    """Serialize a `ScoreBar` sequence directly to indented MusicXML 4.0 XML text."""
    xml_str, _ = _build_musicxml_str_with_lock_hint(
        bars, metadata, profile=profile, swing=swing, config=config
    )
    return xml_str


def _build_musicxml_bytes_with_lock_hint(
    bars: Sequence[ScoreBar],
    metadata: ScoreMetadata | None = None,
    *,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    swing: SwingSpec | None = None,
    config: EngraveConfig | None = None,
) -> tuple[bytes, bool]:
    """Serialize UTF-8 MusicXML 4.0 bytes and report whether systems require MuseScore locks."""
    xml_str, needs_lock = _build_musicxml_str_with_lock_hint(
        bars, metadata, profile=profile, swing=swing, config=config
    )
    return xml_str.encode('utf-8'), needs_lock


def build_musicxml_bytes(
    bars: Sequence[ScoreBar],
    metadata: ScoreMetadata | None = None,
    *,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    swing: SwingSpec | None = None,
    config: EngraveConfig | None = None,
) -> bytes:
    """Serialize a `ScoreBar` sequence directly to UTF-8 encoded MusicXML 4.0 bytes."""
    xml_bytes, _ = _build_musicxml_bytes_with_lock_hint(
        bars, metadata, profile=profile, swing=swing, config=config
    )
    return xml_bytes


def build_musicxml(
    path: Path | str,
    bars: Sequence[ScoreBar],
    metadata: ScoreMetadata | None = None,
    *,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    swing: SwingSpec | None = None,
    config: EngraveConfig | None = None,
) -> Path:
    """Write a `ScoreBar` sequence conforming to MusicXML 4.0."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(
        build_musicxml_bytes(bars, metadata, profile=profile, swing=swing, config=config)
    )
    return out_path


def write_mxl_bytes(xml_bytes: bytes, mxl_path: Path | str) -> Path:
    """Package raw UTF-8 MusicXML 4.0 bytes into a compressed `.mxl` archive."""
    dst_mxl = Path(mxl_path)
    dst_mxl.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst_mxl, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        zf.writestr('META-INF/container.xml', _CONTAINER_XML)
        zf.writestr('score.musicxml', xml_bytes)
    return dst_mxl


def write_mxl(musicxml_path: Path | str, mxl_path: Path | str) -> Path:
    """Package a `.musicxml` score into a compressed MusicXML 4.0 `.mxl` archive."""
    return write_mxl_bytes(Path(musicxml_path).read_bytes(), mxl_path)
