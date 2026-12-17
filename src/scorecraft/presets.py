"""Built-in notation presets for percussion kits and pitched instruments."""
from __future__ import annotations

import re
from collections.abc import Sequence

from .types import InstrumentSpec, NotationProfile, VoiceSpec

_STANDARD_PERCUSSION_SPECS: tuple[InstrumentSpec, ...] = (
    InstrumentSpec(
        label='kick',
        midi_note=36,
        voice=2,
        display_step='F',
        display_octave=4,
        notehead='normal',
        uses_hand=False,
    ),
    InstrumentSpec(
        label='snare',
        midi_note=38,
        voice=1,
        display_step='C',
        display_octave=5,
        notehead='normal',
        allow_flam=True,
    ),
    InstrumentSpec(
        label='side_stick',
        midi_note=37,
        voice=1,
        display_step='C',
        display_octave=5,
        notehead='x',
    ),
    InstrumentSpec(
        label='hihat_closed',
        midi_note=42,
        voice=1,
        display_step='G',
        display_octave=5,
        notehead='x',
    ),
    InstrumentSpec(
        label='hihat_open',
        midi_note=46,
        voice=1,
        display_step='G',
        display_octave=5,
        notehead='x',
        open_hihat_mark=True,
    ),
    InstrumentSpec(
        label='crash',
        midi_note=49,
        voice=1,
        display_step='A',
        display_octave=5,
        notehead='circle-x',
    ),
    InstrumentSpec(
        label='ride_or_bell',
        midi_note=51,
        voice=1,
        display_step='F',
        display_octave=5,
        notehead='diamond',
        notehead_filled=False,
    ),
    InstrumentSpec(
        label='tom_high_or_mid',
        midi_note=47,
        voice=1,
        display_step='E',
        display_octave=5,
        notehead='normal',
        allow_flam=True,
    ),
    InstrumentSpec(
        label='tom_floor',
        midi_note=43,
        voice=1,
        display_step='A',
        display_octave=4,
        notehead='normal',
        allow_flam=True,
    ),
)

STANDARD_PERCUSSION_KIT: NotationProfile = NotationProfile(
    name='standard_percussion_kit',
    instruments={spec.label: spec for spec in _STANDARD_PERCUSSION_SPECS},
    voices=(
        VoiceSpec(voice_id=1, stem='up'),
        VoiceSpec(voice_id=2, stem='down'),
    ),
    clef_sign='percussion',
    clef_line=2,
    midi_channel=10,
    part_name='',
)

_EXTENDED_PERCUSSION_EXTRA_SPECS: tuple[InstrumentSpec, ...] = (
    InstrumentSpec(
        label='tom_high',
        midi_note=48,
        voice=1,
        display_step='E',
        display_octave=5,
        notehead='normal',
        allow_flam=True,
        display_name='High Tom',
    ),
    InstrumentSpec(
        label='tom_mid',
        midi_note=45,
        voice=1,
        display_step='D',
        display_octave=5,
        notehead='normal',
        allow_flam=True,
        display_name='Mid Tom',
    ),
    InstrumentSpec(
        label='ride',
        midi_note=59,
        voice=1,
        display_step='F',
        display_octave=5,
        notehead='x',
        display_name='Ride Cymbal',
    ),
    InstrumentSpec(
        label='ride_bell',
        midi_note=53,
        voice=1,
        display_step='F',
        display_octave=5,
        notehead='diamond',
        notehead_filled=False,
        display_name='Ride Bell',
    ),
    InstrumentSpec(
        label='hihat_pedal',
        midi_note=44,
        voice=2,
        display_step='D',
        display_octave=4,
        notehead='x',
        uses_hand=False,
        display_name='Hi-Hat Pedal',
    ),
    InstrumentSpec(
        label='rimshot',
        midi_note=40,
        voice=1,
        display_step='C',
        display_octave=5,
        notehead='slash',
        allow_flam=True,
        display_name='Snare Rimshot',
    ),
    InstrumentSpec(
        label='splash',
        midi_note=55,
        voice=1,
        display_step='B',
        display_octave=5,
        notehead='x',
        display_name='Splash Cymbal',
    ),
    InstrumentSpec(
        label='china',
        midi_note=52,
        voice=1,
        display_step='A',
        display_octave=5,
        notehead='diamond',
        display_name='China Cymbal',
    ),
    InstrumentSpec(
        label='cowbell',
        midi_note=56,
        voice=1,
        display_step='G',
        display_octave=5,
        notehead='triangle',
        display_name='Cowbell',
    ),
    InstrumentSpec(
        label='tambourine',
        midi_note=54,
        voice=1,
        display_step='E',
        display_octave=5,
        notehead='diamond',
        display_name='Tambourine',
    ),
    InstrumentSpec(
        label='shaker',
        midi_note=70,
        voice=1,
        display_step='B',
        display_octave=4,
        notehead='x',
        display_name='Shaker',
    ),
)

EXTENDED_PERCUSSION_KIT: NotationProfile = NotationProfile(
    name='extended_percussion_kit',
    instruments={
        spec.label: spec
        for spec in (*_STANDARD_PERCUSSION_SPECS, *_EXTENDED_PERCUSSION_EXTRA_SPECS)
    },
    voices=STANDARD_PERCUSSION_KIT.voices,
    clef_sign='percussion',
    clef_line=2,
    midi_channel=10,
    part_name='',
)

CANONICAL_9_MAP: dict[str, str | None] = {
    'kick': 'kick',
    'snare': 'snare',
    'side_stick': 'side_stick',
    'hihat_closed': 'hihat_closed',
    'hihat_open': 'hihat_open',
    'crash': 'crash',
    'ride_or_bell': 'ride_or_bell',
    'tom_high_or_mid': 'tom_high_or_mid',
    'tom_floor': 'tom_floor',
    'tom_high': 'tom_high_or_mid',
    'tom_mid': 'tom_high_or_mid',
    'ride': 'ride_or_bell',
    'ride_bell': 'ride_or_bell',
    'hihat_pedal': None,
    'rimshot': 'snare',
    'splash': 'crash',
    'china': 'crash',
    'cowbell': None,
    'tambourine': None,
    'shaker': None,
}

_PITCH_RE = re.compile(r'^([A-Ga-g])([#b]?)(-?\d+)$')
_SEMITONES: dict[str, int] = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def pitched_profile(
    labels: Sequence[str],
    *,
    name: str = 'pitched',
    clef_sign: str = 'G',
    clef_line: int = 2,
    midi_channel: int = 1,
    part_name: str = '',
) -> NotationProfile:
    """Create a pitched single-voice `NotationProfile` from note names like `C4`, `F#4`, `Bb3`."""
    instruments: dict[str, InstrumentSpec] = {}
    for raw_label in labels:
        m = _PITCH_RE.match(raw_label.strip())
        if m is None:
            raise ValueError(
                f'Unsupported pitch label {raw_label!r}; expected e.g. C4, F#4, Bb3'
            )
        step = m.group(1).upper()
        acc = m.group(2)
        octave = int(m.group(3))
        alter = 1 if acc == '#' else (-1 if acc == 'b' else 0)
        midi_note = max(0, min(127, (octave + 1) * 12 + _SEMITONES[step] + alter))
        instruments[raw_label] = InstrumentSpec(
            label=raw_label,
            midi_note=midi_note,
            voice=1,
            display_step=step,
            display_octave=octave,
            notehead='normal',
            pitched=True,
            alter=alter,
            display_name=raw_label,
        )
    return NotationProfile(
        name=name,
        instruments=instruments,
        voices=(VoiceSpec(voice_id=1, stem='up'),),
        clef_sign=clef_sign,
        clef_line=clef_line,
        midi_channel=midi_channel,
        part_name=part_name,
    )
