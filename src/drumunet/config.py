"""Configuration dataclasses and acoustic constants for DrumUNet."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FPS: float = 44100.0 / 256.0

CANONICAL_DRUM_LABELS: tuple[str, ...] = (
    'kick',
    'snare',
    'side_stick',
    'hihat_closed',
    'hihat_open',
    'crash',
    'ride_or_bell',
    'tom_high_or_mid',
    'tom_floor',
)

ONSET_GROUP_NAMES: tuple[str, ...] = ('low', 'mid', 'high')
# Low: kick(0), tom_high_or_mid(7), tom_floor(8)
# Mid: snare(1), side_stick(2)
# High: hihat_closed(3), hihat_open(4), crash(5), ride_or_bell(6)
ONSET_GROUP_LABEL_INDICES: tuple[tuple[int, ...], ...] = (
    (0, 7, 8),
    (1, 2),
    (3, 4, 5, 6),
)


@dataclass(frozen=True)
class StereoLogMelConfig:
    """Dual-window 128-Mel + song-relative stereo ILD front-end parameters (5.805 ms hop)."""

    sample_rate: int = 44100
    hop_length: int = 256
    n_fft: int = 2048
    win_lengths: tuple[int, int] = (512, 2048)
    n_mels: int = 128
    fmin: float = 30.0
    fmax: float = 20000.0
    htk: bool = False
    db_floor: float = -100.0
    db_ceiling: float = 20.0
    spec_2048_scale: float = 0.25
    ild_clip_db: float = 20.0
    ild_soft_limit_db: float = 12.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters into a JSON-compatible dictionary."""
        doc = asdict(self)
        doc['win_lengths'] = list(self.win_lengths)
        return doc


@dataclass(frozen=True)
class DrumUNetConfig:
    """Architecture and regularization configuration for DrumUNet."""

    in_channels: int = 3
    n_mels: int = 128
    d_model: int = 256
    band_proj_channels: int = 32
    freq_downsample: int = 8
    tf_layers: int = 4
    tf_channels: int = 128
    tf_heads: int = 4
    tf_dilations: tuple[int, ...] = (1, 2, 4, 8)
    temporal_dilations: tuple[int, ...] = (1, 2, 4)
    n_heads: int = 8
    ffn_dim: int = 1024
    encoder_layers: int = 2
    decoder_layers: int = 2
    onset_band_dim: int = 64
    band_cal_heads: int = 4
    band_cal_gate_init: float = 0.15
    band_offsets: tuple[float, ...] = (2.0, 6.0, 16.0, 32.0, 48.0)
    song_event_layers: int = 3
    song_event_heads: int = 8
    song_event_ref_keys: float = 20.0
    head_mlp_hidden: int = 256
    n_labels: int = 9
    chunk_halo_frames: int = 128
    context_pad_frames: int = 12
    downbeat_shift_frames: int = 3
    dropout: float = 0.15
    decoder_dropout: float | None = None
    memory_dropout: float = 0.0
    song_event_dropout: float = 0.15
    mixstyle_prob: float = 0.0
    mixstyle_alpha: float = 0.3
    bottleneck_kit_cal: bool = False
    separate_onset_kit_cal: bool = False
    metric_field_slots: int = 48
    metric_field_dim: int = 192
    metric_field_layers: int = 0
    metric_field_heads: int = 6
    metric_field_local_heads: int = 0
    metric_field_ref_keys: float = 4.0
    metric_field_dropout: float = 0.20
    song_ssmax: bool = False
    song_ssmax_kit_ref: float = 2016.0
    song_ssmax_event_ref: float = 88.0
    metric_field_ev_gate: bool = False
    metric_field_bar_affinity: bool = False
    detach_onset_kit_cal: bool = False
    drop_path: float = 0.0

    @property
    def effective_decoder_dropout(self) -> float:
        """Return decoder and classification head dropout rate."""
        return float(self.dropout if self.decoder_dropout is None else self.decoder_dropout)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, 'temporal_dilations', tuple(int(d) for d in self.temporal_dilations)
        )
        object.__setattr__(self, 'band_offsets', tuple(float(x) for x in self.band_offsets))
        object.__setattr__(self, 'tf_dilations', tuple(int(d) for d in self.tf_dilations))

        if int(self.tf_layers) < 1:
            raise ValueError(f'tf_layers ({self.tf_layers}) must be >= 1')
        if len(self.tf_dilations) != int(self.tf_layers):
            raise ValueError(
                f'len(tf_dilations) ({len(self.tf_dilations)}) must match '
                f'tf_layers ({self.tf_layers})'
            )
        if any(d <= 0 for d in self.tf_dilations):
            raise ValueError(f'tf_dilations ({self.tf_dilations}) must be positive')
        if len(self.temporal_dilations) < 2 or any(d <= 0 for d in self.temporal_dilations):
            raise ValueError(
                f'temporal_dilations ({self.temporal_dilations}) must have >= 2 positive values'
            )
        if int(self.freq_downsample) not in (4, 8):
            raise ValueError(f'freq_downsample ({self.freq_downsample}) must be 4 or 8')
        if int(self.n_mels) % int(self.freq_downsample) != 0:
            raise ValueError(
                f'n_mels ({self.n_mels}) must be divisible by '
                f'freq_downsample ({self.freq_downsample})'
            )
        if int(self.chunk_halo_frames) % 2 != 0:
            raise ValueError(
                f'chunk_halo_frames ({self.chunk_halo_frames}) must be even for 2-scale alignment'
            )
        if int(self.n_heads) <= 0 or int(self.d_model) % int(self.n_heads) != 0:
            raise ValueError(
                f'd_model ({self.d_model}) must be divisible by positive n_heads ({self.n_heads})'
            )
        if int(self.tf_channels) <= 0 or int(self.tf_heads) <= 0:
            raise ValueError('tf_channels and tf_heads must be positive')
        if int(self.tf_channels) % int(self.tf_heads) != 0:
            raise ValueError(
                f'tf_channels ({self.tf_channels}) must be divisible by tf_heads ({self.tf_heads})'
            )
        if int(self.onset_band_dim) <= 0:
            raise ValueError(f'onset_band_dim ({self.onset_band_dim}) must be positive')
        if int(self.band_cal_heads) < 1:
            raise ValueError(f'band_cal_heads ({self.band_cal_heads}) must be >= 1')
        if float(self.band_cal_gate_init) < 0.0:
            raise ValueError(
                f'band_cal_gate_init ({self.band_cal_gate_init}) must be non-negative'
            )
        if not self.band_offsets:
            raise ValueError('band_offsets must be non-empty')
        if int(self.song_event_layers) < 1:
            raise ValueError(f'song_event_layers ({self.song_event_layers}) must be >= 1')
        if (
            int(self.song_event_heads) <= 0
            or int(self.d_model) % int(self.song_event_heads) != 0
        ):
            raise ValueError(
                f'd_model ({self.d_model}) must be divisible by '
                f'song_event_heads ({self.song_event_heads})'
            )
        if float(self.song_event_ref_keys) <= 0.0:
            raise ValueError(
                f'song_event_ref_keys ({self.song_event_ref_keys}) must be positive'
            )
        if int(self.head_mlp_hidden) < 0:
            raise ValueError(f'head_mlp_hidden ({self.head_mlp_hidden}) must be non-negative')
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f'dropout ({self.dropout}) must lie in [0, 1)')
        if not (0.0 <= self.effective_decoder_dropout < 1.0):
            raise ValueError(
                f'effective_decoder_dropout ({self.effective_decoder_dropout}) must lie in [0, 1)'
            )
        if not (0.0 <= float(self.memory_dropout) < 1.0):
            raise ValueError(f'memory_dropout ({self.memory_dropout}) must lie in [0, 1)')
        if not (0.0 <= float(self.song_event_dropout) < 1.0):
            raise ValueError(f'song_event_dropout ({self.song_event_dropout}) must lie in [0, 1)')
        if not (0.0 <= float(self.mixstyle_prob) <= 1.0):
            raise ValueError(f'mixstyle_prob ({self.mixstyle_prob}) must lie in [0, 1]')
        if float(self.mixstyle_alpha) <= 0.0:
            raise ValueError(f'mixstyle_alpha ({self.mixstyle_alpha}) must be positive')
        if bool(self.separate_onset_kit_cal) and not bool(self.bottleneck_kit_cal):
            raise ValueError('separate_onset_kit_cal=True requires bottleneck_kit_cal=True')
        if int(self.metric_field_layers) < 0:
            raise ValueError(
                f'metric_field_layers ({self.metric_field_layers}) must be non-negative'
            )
        if not (0.0 <= float(self.metric_field_dropout) < 1.0):
            raise ValueError(
                f'metric_field_dropout ({self.metric_field_dropout}) must lie in [0, 1)'
            )
        if int(self.metric_field_layers) > 0:
            if int(self.metric_field_slots) < 4:
                raise ValueError(
                    f'metric_field_slots ({self.metric_field_slots}) must be >= 4'
                )
            if int(self.metric_field_dim) <= 0 or int(self.metric_field_heads) <= 0:
                raise ValueError('metric_field_dim and metric_field_heads must be positive')
            if int(self.metric_field_dim) % int(self.metric_field_heads) != 0:
                raise ValueError(
                    f'metric_field_dim ({self.metric_field_dim}) must be divisible by '
                    f'metric_field_heads ({self.metric_field_heads})'
                )
            if not (0 <= int(self.metric_field_local_heads) <= int(self.metric_field_heads)):
                raise ValueError(
                    f'metric_field_local_heads ({self.metric_field_local_heads}) must lie in '
                    f'[0, metric_field_heads ({self.metric_field_heads})]'
                )
            if float(self.metric_field_ref_keys) <= 0.0:
                raise ValueError(
                    f'metric_field_ref_keys ({self.metric_field_ref_keys}) must be positive'
                )
        if bool(self.song_ssmax):
            if float(self.song_ssmax_kit_ref) <= 1.0:
                raise ValueError(
                    f'song_ssmax_kit_ref ({self.song_ssmax_kit_ref}) must be > 1.0'
                )
            if float(self.song_ssmax_event_ref) <= 1.0:
                raise ValueError(
                    f'song_ssmax_event_ref ({self.song_ssmax_event_ref}) must be > 1.0'
                )
        if (bool(self.metric_field_ev_gate) or bool(self.metric_field_bar_affinity)) and (
            int(self.metric_field_layers) <= 0
        ):
            raise ValueError(
                'metric_field_ev_gate / metric_field_bar_affinity require metric_field_layers > 0'
            )
        if bool(self.detach_onset_kit_cal) and not bool(self.separate_onset_kit_cal):
            raise ValueError('detach_onset_kit_cal=True requires separate_onset_kit_cal=True')
        if not (0.0 <= float(self.drop_path) < 1.0):
            raise ValueError(f'drop_path ({self.drop_path}) must lie in [0, 1)')

    def to_dict(self) -> dict[str, Any]:
        """Serialize all configuration fields into a JSON-compatible dictionary."""
        doc = asdict(self)
        doc['temporal_dilations'] = list(self.temporal_dilations)
        doc['band_offsets'] = list(self.band_offsets)
        doc['tf_dilations'] = list(self.tf_dilations)
        return doc

    def to_inference_dict(self) -> dict[str, Any]:
        """Serialize core architecture fields without training-only regularization metadata."""
        doc = self.to_dict()
        for key in (
            'decoder_dropout',
            'memory_dropout',
            'mixstyle_prob',
            'mixstyle_alpha',
            'song_event_dropout',
            'metric_field_dropout',
            'drop_path',
            'detach_onset_kit_cal',
        ):
            doc.pop(key, None)
        return doc
