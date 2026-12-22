"""Generate sound files: noise, bytebeat, FM, harmonics, and texture generators."""

from sound_generator.ambient import (
    generate_drone,
    generate_freeze,
    generate_room,
    generate_weather,
)
from sound_generator.dsp import (
    CHORD_VOICINGS,
    DRUM_TYPES,
    DUB_RHYTHMS,
    FILTER_TYPES,
    GRAIN_SOURCES,
    LOOP_MODES,
    MODAL_MATERIALS,
    NOISE_COLORS,
    PERC_KITS,
    RISER_DIRECTIONS,
    VOICE_TYPES,
    VOWELS,
    WAVEFORMS,
    WEATHER_KINDS,
    NoiseColor,
)
from sound_generator.effects import apply_adsr, apply_effects
from sound_generator.percussion import generate_drum, generate_modal
from sound_generator.sequence import (
    generate_acid,
    generate_dub,
    generate_euclid,
    generate_rumble,
)
from sound_generator.textures import (
    generate_crackle,
    generate_graincloud,
    generate_pluck,
    generate_riser,
    generate_swarm,
)
from sound_generator.tones import (
    generate_bytebeat,
    generate_fm,
    generate_harmonics,
    generate_random_audio,
)
from sound_generator.vocal import generate_choir, generate_talk, generate_vocal
from sound_generator.wav import read_wav, wav_bytes, write_wav

__all__ = [
    "CHORD_VOICINGS",
    "DRUM_TYPES",
    "DUB_RHYTHMS",
    "FILTER_TYPES",
    "GRAIN_SOURCES",
    "LOOP_MODES",
    "MODAL_MATERIALS",
    "NOISE_COLORS",
    "PERC_KITS",
    "RISER_DIRECTIONS",
    "VOICE_TYPES",
    "VOWELS",
    "WAVEFORMS",
    "WEATHER_KINDS",
    "NoiseColor",
    "apply_adsr",
    "apply_effects",
    "generate_acid",
    "generate_bytebeat",
    "generate_choir",
    "generate_crackle",
    "generate_drone",
    "generate_drum",
    "generate_dub",
    "generate_euclid",
    "generate_fm",
    "generate_freeze",
    "generate_graincloud",
    "generate_harmonics",
    "generate_modal",
    "generate_pluck",
    "generate_random_audio",
    "generate_riser",
    "generate_room",
    "generate_rumble",
    "generate_swarm",
    "generate_talk",
    "generate_vocal",
    "generate_weather",
    "read_wav",
    "wav_bytes",
    "write_wav",
]
