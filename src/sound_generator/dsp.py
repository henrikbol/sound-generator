"""Shared DSP helpers and constants for the synthesis modules."""

import numpy as np

NoiseColor = str  # "white" | "pink" | "brown"

NOISE_COLORS = ("white", "pink", "brown")
WAVEFORMS = ("saw", "sine", "square", "triangle")
GRAIN_SOURCES = ("sine", "noise")
FILTER_TYPES = ("off", "lowpass", "bandpass", "highpass")
DRUM_TYPES = ("kick", "snare", "hihat", "sub")
RISER_DIRECTIONS = ("up", "down")
DUB_RHYTHMS = ("single", "offbeat", "dub", "push", "sparse")
PERC_KITS = ("drums", "wood", "metal", "glass")
WEATHER_KINDS = ("rain", "wind", "water")
# Modes whose generators wrap around the clip boundary, so the effects chain
# should wrap its filter state too.
LOOP_MODES = ("drone", "freeze", "dub", "acid", "rumble", "euclid", "room", "weather")
VOWELS = ("a", "e", "i", "o", "u")
VOICE_TYPES = ("bass", "tenor", "alto", "soprano")

# Open voicings in semitones above the root, shared by drone and dub.
CHORD_VOICINGS: dict[str, tuple[int, ...]] = {
    "root": (0, 12),
    "fifth": (0, 7, 12),
    "minor": (0, 7, 12, 15),
    "sus2": (0, 7, 12, 14),
    "sus4": (0, 7, 12, 17),
    "min7": (0, 7, 10, 15),
    "min9": (0, 7, 10, 14, 15),
    "min11": (0, 7, 10, 15, 17),
    "maj7": (0, 7, 11, 16),
}

# Per material: (freq_ratio, gain, decay_scale) per mode. Ratios are classic
# modal series — free bar (transverse), Risset church bell, singing bowl,
# wine glass, woodblock. decay_scale shortens higher modes; MODAL_DECAY_MULT scales the
# whole material's ring time.
MODAL_MATERIALS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "bar": (
        (1.0, 1.0, 1.0),
        (2.756, 0.7, 0.55),
        (5.404, 0.45, 0.35),
        (8.933, 0.3, 0.25),
        (13.345, 0.18, 0.18),
        (18.645, 0.1, 0.12),
    ),
    "bell": (
        (0.56, 0.8, 1.0),
        (0.92, 1.0, 0.8),
        (1.19, 0.75, 0.65),
        (1.71, 0.6, 0.5),
        (2.0, 0.55, 0.4),
        (2.74, 0.4, 0.32),
        (3.0, 0.35, 0.28),
        (3.76, 0.25, 0.22),
        (4.07, 0.2, 0.18),
    ),
    "bowl": (
        (1.0, 1.0, 1.0),
        (2.77, 0.55, 0.7),
        (5.18, 0.3, 0.5),
        (8.16, 0.18, 0.35),
        (11.66, 0.1, 0.25),
    ),
    "glass": (
        (1.0, 1.0, 1.0),
        (2.32, 0.5, 0.7),
        (4.25, 0.3, 0.5),
        (6.63, 0.15, 0.35),
        (9.38, 0.08, 0.25),
    ),
    "wood": (
        (1.0, 1.0, 1.0),
        (2.55, 0.5, 0.5),
        (4.62, 0.3, 0.3),
        (6.98, 0.18, 0.2),
    ),
}

MODAL_DECAY_MULT = {"bar": 0.8, "bell": 1.2, "bowl": 1.8, "glass": 1.4, "wood": 0.15}

# Per voice type and vowel: five formants of (freq_hz, gain_db, bandwidth_hz).
# The classic sung-vowel measurements published in the Csound manual — F1/F2
# carry the vowel identity, F3-F5 the voice's body and brightness.
# fmt: off
VOWEL_FORMANTS: dict[str, dict[str, tuple[tuple[float, float, float], ...]]] = {
    "bass": {
        "a": ((600, 0, 60), (1040, -7, 70), (2250, -9, 110), (2450, -9, 120), (2750, -20, 130)),
        "e": ((400, 0, 40), (1620, -12, 80), (2400, -9, 100), (2800, -12, 120), (3100, -18, 120)),
        "i": ((250, 0, 60), (1750, -30, 90), (2600, -16, 100), (3050, -22, 120), (3340, -28, 120)),
        "o": ((400, 0, 40), (750, -11, 80), (2400, -21, 100), (2600, -20, 120), (2900, -40, 120)),
        "u": ((350, 0, 40), (600, -20, 80), (2400, -32, 100), (2675, -28, 120), (2950, -36, 120)),
    },
    "tenor": {
        "a": ((650, 0, 80), (1080, -6, 90), (2650, -7, 120), (2900, -8, 130), (3250, -22, 140)),
        "e": ((400, 0, 70), (1700, -14, 80), (2600, -12, 100), (3200, -14, 120), (3580, -20, 120)),
        "i": ((290, 0, 40), (1870, -15, 90), (2800, -18, 100), (3250, -20, 120), (3540, -30, 120)),
        "o": ((400, 0, 70), (800, -10, 80), (2600, -12, 100), (2800, -12, 130), (3000, -26, 135)),
        "u": ((350, 0, 40), (600, -20, 60), (2700, -17, 100), (2900, -14, 120), (3300, -26, 120)),
    },
    "alto": {
        "a": ((800, 0, 80), (1150, -4, 90), (2800, -20, 120), (3500, -36, 130), (4950, -60, 140)),
        "e": ((400, 0, 60), (1600, -24, 80), (2700, -30, 120), (3300, -35, 150), (4950, -60, 200)),
        "i": ((350, 0, 50), (1700, -20, 100), (2700, -30, 120), (3700, -36, 150), (4950, -60, 200)),
        "o": ((450, 0, 70), (800, -9, 80), (2830, -16, 100), (3500, -28, 130), (4950, -55, 135)),
        "u": ((325, 0, 50), (700, -12, 60), (2530, -30, 170), (3500, -40, 180), (4950, -64, 200)),
    },
    "soprano": {
        "a": ((800, 0, 80), (1150, -6, 90), (2900, -32, 120), (3900, -20, 130), (4950, -50, 140)),
        "e": ((350, 0, 60), (2000, -20, 100), (2800, -15, 120), (3600, -40, 150), (4950, -56, 200)),
        "i": ((270, 0, 60), (2140, -12, 90), (2950, -26, 100), (3900, -26, 120), (4950, -44, 120)),
        "o": ((450, 0, 70), (800, -11, 80), (2830, -22, 100), (3800, -22, 130), (4950, -50, 135)),
        "u": ((325, 0, 50), (700, -16, 60), (2700, -35, 170), (3800, -40, 180), (4950, -60, 200)),
    },
}
# fmt: on


def _pan_gains(pan: float) -> tuple[float, float]:
    """Compute equal-power left/right gains for a pan position in [-1, 1]."""
    angle = (pan + 1.0) * np.pi / 4.0
    return float(np.cos(angle)), float(np.sin(angle))


def _new_buffer(num_samples: int, stereo: bool) -> np.ndarray:
    """Allocate a zeroed mono (n,) or stereo (n, 2) float buffer."""
    return np.zeros((num_samples, 2) if stereo else num_samples)


def _add_event(
    buffer: np.ndarray, start: int, chunk: np.ndarray, pan: float = 0.0
) -> None:
    """Mix a mono chunk into a mono or stereo buffer with equal-power panning.

    Chunks that run past the end of the buffer are truncated.

    Args:
        buffer: Target buffer, shape (n,) or (n, 2). Modified in place.
        start: Sample offset at which the chunk begins.
        chunk: Mono samples to add.
        pan: Stereo position in [-1, 1]; ignored for mono buffers.
    """
    if start < 0:
        chunk = chunk[-start:]
        start = 0
    end = min(start + len(chunk), buffer.shape[0])
    if end <= start:
        return
    part = chunk[: end - start]
    if buffer.ndim == 1:
        buffer[start:end] += part
    else:
        left, right = _pan_gains(pan)
        buffer[start:end, 0] += left * part
        buffer[start:end, 1] += right * part


def _add_wrapped(
    buffer: np.ndarray, start: int, chunk: np.ndarray, pan: float = 0.0
) -> None:
    """Mix a mono chunk into a buffer, wrapping any overhang to the start.

    Args:
        buffer: Target buffer, shape (n,) or (n, 2). Modified in place.
        start: Sample offset at which the chunk begins.
        chunk: Mono samples to add; may be longer than the buffer.
        pan: Stereo position in [-1, 1]; ignored for mono buffers.
    """
    num_samples = buffer.shape[0]
    start %= num_samples
    offset = 0
    while offset < len(chunk):
        part = chunk[offset : offset + num_samples - start]
        _add_event(buffer, start, part, pan)
        offset += len(part)
        start = 0


def _step_onsets(num_samples: int, sample_rate: int, bpm: float) -> np.ndarray:
    """Return the sample offset of every 16th note that starts inside the clip."""
    step = 15.0 / bpm * sample_rate
    # The epsilon stops float error adding a step at an exact bar boundary.
    count = max(1, int(np.ceil(num_samples / step - 1e-3)))
    return np.minimum(np.round(np.arange(count) * step), num_samples - 1).astype(int)


def _blep_saw(cycles: np.ndarray, increment: np.ndarray | float) -> np.ndarray:
    """Evaluate a polyBLEP saw, which aliases far less than ``_waveform``.

    Args:
        cycles: Oscillator phase in cycles.
        increment: Phase advance per sample in cycles.

    Returns:
        Saw samples, nominally in [-1, 1].
    """
    frac = cycles % 1.0
    out = 2.0 * frac - 1.0
    after = frac / increment
    before = (frac - 1.0) / increment
    out -= np.where(after < 1.0, 2.0 * after - after**2 - 1.0, 0.0)
    out -= np.where(before > -1.0, before**2 + 2.0 * before + 1.0, 0.0)
    return out


def _normalize(signal: np.ndarray, amplitude: float) -> np.ndarray:
    """Scale a signal so its peak equals ``amplitude`` and cast to float32."""
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal * (amplitude / peak)
    return signal.astype(np.float32)


def _waveform(phase: np.ndarray, wave_name: str) -> np.ndarray:
    """Evaluate a basic waveform at the given phase (radians).

    Naive (non-band-limited) shapes — aliasing above Nyquist is accepted
    as part of the texture character.

    Args:
        phase: Instantaneous phase in radians.
        wave_name: One of WAVEFORMS.

    Returns:
        Waveform samples in [-1, 1].
    """
    if wave_name not in WAVEFORMS:
        raise ValueError(f"Unknown waveform: {wave_name!r}")
    if wave_name == "sine":
        return np.sin(phase)
    cycles = (phase / (2.0 * np.pi)) % 1.0
    if wave_name == "saw":
        return 2.0 * cycles - 1.0
    if wave_name == "square":
        return np.where(cycles < 0.5, 1.0, -1.0)
    return 4.0 * np.abs(cycles - 0.5) - 1.0  # triangle


def _formant_coeffs(
    freqs: np.ndarray, gains: np.ndarray, bandwidths: np.ndarray, sample_rate: int
) -> list[tuple[list[float], list[float]] | None]:
    """Build two-pole resonator coefficients for a bank of formants.

    Each resonator is scaled so its magnitude at the centre frequency is
    exactly ``gain``, which keeps the relative formant levels of the vowel
    table intact whatever the bandwidth. Formants at or above
    ``0.45 * sample_rate`` yield None rather than being dropped, so callers
    can hold one filter state per table slot even as a formant crosses
    Nyquist mid-clip.

    Args:
        freqs: Formant centre frequencies in Hz.
        gains: Linear gain per formant.
        bandwidths: -3 dB bandwidth per formant in Hz.
        sample_rate: Sample rate in Hz.

    Returns:
        One (b, a) coefficient pair per formant, or None where it is muted.
    """
    coeffs: list[tuple[list[float], list[float]] | None] = []
    for freq, gain, bandwidth in zip(freqs, gains, bandwidths, strict=True):
        if not 0.0 < freq < 0.45 * sample_rate:
            coeffs.append(None)
            continue
        pole = float(np.exp(-np.pi * bandwidth / sample_rate))
        omega = 2.0 * np.pi * freq / sample_rate
        a1 = -2.0 * pole * np.cos(omega)
        a2 = pole * pole
        # Evaluating the denominator at the pole frequency gives the exact
        # reciprocal of the peak gain.
        z = np.exp(-1j * omega)
        peak = abs(1.0 + a1 * z + a2 * z * z)
        coeffs.append(([float(gain * peak), 0.0, 0.0], [1.0, float(a1), float(a2)]))
    return coeffs
