"""Seamlessly looping beds: drone, spectral freeze, room tone, and weather.

Everything here is built in the frequency domain on the clip's own FFT grid.
Each component therefore completes a whole number of cycles per clip, and the
result repeats without a seam.
"""

import numpy as np

from sound_generator.dsp import (
    CHORD_VOICINGS,
    WEATHER_KINDS,
    _add_wrapped,
    _new_buffer,
    _normalize,
    _pan_gains,
)

# Crossover frequencies of the independently moving bands.
_MOTION_EDGES = (200.0, 600.0, 1800.0)


def _loop_lfo(
    num_samples: int, cycles: np.ndarray, phases: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Sum sines that each complete whole cycles per clip, scaled to [-1, 1]."""
    turn = 2.0 * np.pi * np.arange(num_samples) / num_samples
    total = np.zeros(num_samples)
    for cycle, phase, weight in zip(cycles, phases, weights, strict=True):
        total += weight * np.sin(cycle * turn + phase)
    return total / np.sum(weights)


def _phase_spectra(
    rng: np.random.Generator, freqs: np.ndarray, stereo: bool
) -> np.ndarray:
    """Draw random-phase unit spectra, shape (channels, bins).

    The channels share phase below roughly 150 Hz and decorrelate above it,
    so the bass survives a mono sum. Both phase sets are always drawn, and
    the mono output equals the left channel.
    """
    phases = rng.uniform(0.0, 2.0 * np.pi, (2, len(freqs)))
    left = np.exp(1j * phases[0])
    if not stereo:
        return left[np.newaxis]
    split = (freqs / 150.0) ** 4
    side = split / (1.0 + split)
    right = np.sqrt(1.0 - side**2) * left + side * np.exp(1j * phases[1])
    return np.stack((left, right))


def _render_channels(spectra: np.ndarray, num_samples: int) -> np.ndarray:
    """Inverse-transform (channels, bins) spectra to (samples, channels)."""
    return np.fft.irfft(spectra, n=num_samples, axis=1).T


def _render_moving(
    magnitude: np.ndarray,
    freqs: np.ndarray,
    num_samples: int,
    duration_seconds: float,
    motion: float,
    rng: np.random.Generator,
    stereo: bool,
) -> np.ndarray:
    """Turn a magnitude spectrum into audio whose bands swell independently.

    Args:
        magnitude: Target magnitude per FFT bin.
        freqs: Bin frequencies in Hz.
        num_samples: Clip length in samples.
        duration_seconds: Clip length in seconds, which sets the swell rate.
        motion: Swell depth 0–1; higher bands move further.
        rng: Generator for phases and swell shapes.
        stereo: Render two channels.

    Returns:
        Float64 buffer, shape (num_samples, channels).
    """
    spectra = magnitude * _phase_spectra(rng, freqs, stereo)
    max_cycles = max(1, round(duration_seconds / 8.0))
    out = np.zeros((num_samples, len(spectra)))
    log_freqs = np.log2(np.maximum(freqs, 1.0))
    remaining = np.ones(len(freqs))
    for band in range(len(_MOTION_EDGES) + 1):
        if band < len(_MOTION_EDGES):
            edge = np.log2(_MOTION_EDGES[band])
            above = 1.0 / (1.0 + np.exp(-6.0 * (log_freqs - edge)))
            mask = remaining * (1.0 - above)
            remaining = remaining * above
        else:
            mask = remaining
        cycles = rng.integers(1, max_cycles + 1, 2) + np.array([0, 1])
        phases = rng.uniform(0.0, 2.0 * np.pi, 2)
        swell = _loop_lfo(num_samples, cycles, phases, np.ones(2))
        gain = 10.0 ** (motion * (3.0 + 4.0 * band) * swell / 20.0)
        out += gain[:, np.newaxis] * _render_channels(spectra * mask, num_samples)
    return out


def _finish(out: np.ndarray, amplitude: float, stereo: bool) -> np.ndarray:
    """Normalise an (n, channels) buffer and drop the mono channel axis."""
    return _normalize(out if stereo else out[:, 0], amplitude)


def generate_drone(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    freq: float = 55.0,
    voicing: str = "fifth",
    width: float = 20.0,
    brightness: float = 0.3,
    motion: float = 0.5,
    sub: float = 0.3,
    air: float = 0.1,
    amplitude: float = 0.8,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate an endless chordal drone by PADsynth spectral synthesis.

    Every harmonic of every chord note is drawn into the spectrum as a narrow
    Gaussian ``width`` cents wide, given random phases, and inverse
    transformed once. The spread makes each harmonic waver like an ensemble.
    Four frequency bands then swell at their own slow, loop-locked rates.

    Args:
        duration_seconds: Loop length in seconds.
        sample_rate: Sample rate in Hz.
        freq: Root frequency in Hz.
        voicing: Key of CHORD_VOICINGS.
        width: Harmonic bandwidth in cents (thin and glassy to choir-like).
        brightness: Harmonic rolloff 0–1 (dark to open).
        motion: Depth of the slow spectral swells 0–1.
        sub: Level of a pure low sine 0–1. It sits an octave below the root,
            or on the root when that would fall under 30 Hz.
        air: Level of the breathy noise layer 0–1.
        amplitude: Peak amplitude (0–1).
        seed: Optional RNG seed for reproducible output.
        stereo: Decorrelate the channels above the bass.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    if voicing not in CHORD_VOICINGS:
        raise ValueError(f"Unknown voicing: {voicing!r}")
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(num_samples, 1.0 / sample_rate)
    bin_width = sample_rate / num_samples
    magnitude = np.zeros(len(freqs))

    def add_partial(centre: float, level: float, cents: float) -> None:
        spread = max(centre * (2.0 ** (cents / 1200.0) - 1.0), 0.6 * bin_width)
        low, high = np.searchsorted(
            freqs, (centre - 4.0 * spread, centre + 4.0 * spread)
        )
        shape = np.exp(-0.5 * ((freqs[low:high] - centre) / spread) ** 2)
        # Unit energy per partial keeps loudness independent of width.
        energy = np.sqrt(np.sum(shape**2))
        if energy > 0:
            magnitude[low:high] += level * shape / energy

    rolloff = 2.2 - 1.6 * brightness
    for semitones in CHORD_VOICINGS[voicing]:
        root = freq * 2.0 ** (semitones / 12.0)
        note_level = 1.0 if semitones == 0 else 0.7
        for number in range(1, int(0.45 * sample_rate / root) + 1):
            add_partial(root * number, note_level * number**-rolloff, width)
    add_partial(freq / 2.0 if freq >= 60.0 else freq, 1.5 * sub, 1.0)

    haze = np.zeros(len(freqs))
    haze[1:] = np.exp(-0.5 * np.log2(freqs[1:] / 3000.0) ** 2)
    magnitude += 0.5 * air * haze / max(float(np.sqrt(np.sum(haze**2))), 1e-12)

    out = _render_moving(
        magnitude, freqs, num_samples, duration_seconds, motion, rng, stereo
    )
    return _finish(out, amplitude, stereo)


def generate_freeze(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    source: np.ndarray,
    source_rate: int = 44100,
    position: float = 0.3,
    window: float = 0.5,
    transpose: float = 0.0,
    smear: float = 10.0,
    motion: float = 0.3,
    amplitude: float = 0.8,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Freeze one moment of a recording into an endless, looping pad.

    The magnitude spectrum of a Hann window at ``position`` is mapped onto
    the loop's FFT grid and given fresh random phases, which keeps the colour
    of the moment and discards its timing.

    Args:
        duration_seconds: Loop length in seconds.
        sample_rate: Output sample rate in Hz.
        source: Recording to freeze, shape (n,) or (n, channels).
        source_rate: Sample rate of ``source`` in Hz.
        position: Where in the recording to freeze, 0–1.
        window: Length of the frozen moment in seconds. Short is grainy and
            blurred; long resolves separate pitches.
        transpose: Pitch shift in semitones.
        smear: Spectral blur in cents.
        motion: Depth of the slow spectral swells 0–1.
        amplitude: Peak amplitude (0–1).
        seed: Optional RNG seed for reproducible output.
        stereo: Decorrelate the channels above the bass.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    mono = source if source.ndim == 1 else source.mean(axis=1)
    if len(mono) < 16:
        raise ValueError("Freeze source is too short")
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(num_samples, 1.0 / sample_rate)

    length = min(len(mono), max(16, int(window * source_rate)))
    start = int(np.clip(position, 0.0, 1.0) * (len(mono) - length))
    moment = mono[start : start + length].astype(np.float64)
    moment = (moment - moment.mean()) * np.hanning(length)
    # Zero-padding oversamples the spectrum so interpolation keeps its peaks.
    padded = 4 * length
    power = np.abs(np.fft.rfft(moment, n=padded)) ** 2
    source_freqs = np.fft.rfftfreq(padded, 1.0 / source_rate)

    wanted = freqs / 2.0 ** (transpose / 12.0)
    # Differencing the running integral averages power over the smear width.
    integral = np.concatenate(([0.0], np.cumsum(power)))
    edges = (np.arange(len(integral)) - 0.5) * (source_rate / padded)
    ratio = 2.0 ** (smear / 1200.0)
    half_bin = 0.5 * source_freqs[1]
    low = np.minimum(wanted / ratio, wanted - half_bin)
    high = np.maximum(wanted * ratio, wanted + half_bin)
    blurred = (np.interp(high, edges, integral) - np.interp(low, edges, integral)) / (
        high - low
    )
    blurred[(freqs < 20.0) | (wanted >= source_rate / 2.0)] = 0.0

    out = _render_moving(
        np.sqrt(np.maximum(blurred, 0.0)),
        freqs,
        num_samples,
        duration_seconds,
        motion,
        rng,
        stereo,
    )
    return _finish(out, amplitude, stereo)


def _unit_noise(shape: np.ndarray, spectra: np.ndarray, num_samples: int) -> np.ndarray:
    """Render looping noise with the given magnitude shape at unit RMS."""
    noise = _render_channels(shape * spectra, num_samples)
    level = float(np.sqrt(np.mean(noise**2)))
    return noise / level if level > 0 else noise


def generate_room(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    hiss: float = 0.4,
    hum: float = 0.3,
    hum_freq: float = 50.0,
    rumble: float = 0.4,
    wow: float = 0.3,
    amplitude: float = 0.5,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate a looping tape and room bed: hiss, mains hum, and rumble.

    Args:
        duration_seconds: Loop length in seconds.
        sample_rate: Sample rate in Hz.
        hiss: Tape-hiss level 0–1.
        hum: Mains-hum level 0–1.
        hum_freq: Mains frequency in Hz (50 in Europe, 60 in the US).
        rumble: Level of distant low rumble 0–1.
        wow: Tape-transport instability 0–1: slow wow and fast flutter on the
            hum's pitch, and dropouts in the hiss.
        amplitude: Peak amplitude (0–1).
        seed: Optional RNG seed for reproducible output.
        stereo: Decorrelate the noise layers above the bass.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(num_samples, 1.0 / sample_rate)
    spectra = _phase_spectra(rng, freqs, stereo)

    slow = max(1, round(0.7 * duration_seconds))
    flutter = max(1, round(7.3 * duration_seconds))
    phases = rng.uniform(0.0, 2.0 * np.pi, 5)
    wander = _loop_lfo(
        num_samples, np.array([slow, slow + 1]), phases[:2], np.array([1.0, 0.6])
    )
    shake = _loop_lfo(num_samples, np.array([flutter]), phases[2:3], np.ones(1))
    dropout = _loop_lfo(
        num_samples, np.array([slow, 2 * slow + 1]), phases[3:], np.ones(2)
    )

    hiss_shape = freqs / (freqs + 2500.0) / (1.0 + (freqs / 11000.0) ** 4)
    rumble_shape = np.zeros(len(freqs))
    audible = freqs >= 18.0
    rumble_shape[audible] = 1.0 / (1.0 + (freqs[audible] / 70.0) ** 3)
    out = (
        0.3
        * hiss
        * (1.0 + 0.35 * wow * dropout)[:, np.newaxis]
        * _unit_noise(hiss_shape, spectra, num_samples)
    )
    out += rumble * _unit_noise(rumble_shape, spectra, num_samples)

    cycles = max(1, round(hum_freq * duration_seconds))
    turn = 2.0 * np.pi * cycles * np.arange(num_samples) / num_samples
    turn += wow * (2.5 * wander + 0.12 * shake)
    tone = np.zeros(num_samples)
    # Even harmonics lead, as in rectified mains hum.
    for number, level in ((1, 0.6), (2, 1.0), (3, 0.25), (4, 0.4), (6, 0.2), (8, 0.1)):
        if hum_freq * number < 0.45 * sample_rate:
            tone += level * np.sin(number * turn + number)
    out += 0.7 * hum * tone[:, np.newaxis]
    return _finish(out, amplitude, stereo)


def _scatter(
    grains: list[np.ndarray],
    num_events: int,
    num_samples: int,
    rng: np.random.Generator,
    stereo: bool,
) -> np.ndarray:
    """Scatter grains at random times, gains, and pans around the loop.

    Returns:
        Float64 buffer, shape (num_samples, channels).
    """
    starts = rng.integers(0, num_samples, num_events)
    kinds = rng.integers(0, len(grains), num_events)
    # Cubing leaves many faint events and a few close ones.
    gains = rng.uniform(0.05, 1.0, num_events) ** 3
    pans = rng.uniform(-1.0, 1.0, num_events)
    buffer = _new_buffer(num_samples, stereo)
    for start, kind, gain, pan in zip(starts, kinds, gains, pans, strict=True):
        _add_wrapped(buffer, int(start), gain * grains[kind], float(pan))
    return buffer if stereo else buffer[:, np.newaxis]


def _rain_grains(
    rng: np.random.Generator, sample_rate: int, tone: float
) -> list[np.ndarray]:
    """Build raindrop impacts: tiny filtered noise ticks with a faint ping."""
    grains = []
    for _ in range(6):
        length = max(8, int(rng.uniform(0.004, 0.014) * sample_rate))
        t = np.arange(length) / length
        ping_freq = min(rng.uniform(1500.0, 3500.0) * 2.0**tone, 0.4 * sample_rate)
        ping = np.sin(2.0 * np.pi * ping_freq * np.arange(length) / sample_rate)
        noise = rng.uniform(-1.0, 1.0, length)
        # Averaging neighbours darkens the tick.
        dark = 0.5 * (noise + np.roll(noise, 1))
        tick = tone * noise + (1.0 - tone) * dark
        grains.append((0.6 * tick + 0.4 * ping) * np.exp(-6.0 * t))
    return grains


def _bubble_grains(
    rng: np.random.Generator, sample_rate: int, tone: float
) -> list[np.ndarray]:
    """Build bubbles: damped sines whose pitch rises as they near the surface."""
    grains = []
    for ratio in np.linspace(-1.3, 1.3, 10):
        base = 550.0 * 2.0 ** (1.6 * tone + ratio + rng.uniform(-0.1, 0.1))
        length = max(8, int(min(0.12, 40.0 / base) * sample_rate))
        t = np.arange(length) / sample_rate
        rise = base * (1.0 + rng.uniform(0.2, 0.6) * t / t[-1])
        body = np.sin(2.0 * np.pi * np.cumsum(rise) / sample_rate)
        attack = np.minimum(np.arange(length) / (0.002 * sample_rate), 1.0)
        # Small bubbles are quieter and die sooner.
        grains.append(550.0 / base * attack * body * np.exp(-5.0 * t / t[-1]))
    return grains


def generate_weather(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    kind: str = "rain",
    intensity: float = 0.5,
    tone: float = 0.5,
    motion: float = 0.5,
    amplitude: float = 0.6,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate a looping synthetic field recording: rain, wind, or water.

    Rain is a wash of distant drops under individually audible close ones.
    Wind is noise shaped by a resonance that wanders with the gusts. Water is
    a stream of rising-pitch bubbles over a low murmur.

    Args:
        duration_seconds: Loop length in seconds.
        sample_rate: Sample rate in Hz.
        kind: One of WEATHER_KINDS.
        intensity: Drizzle to downpour, breeze to gale, trickle to torrent.
        tone: Dark to bright 0–1.
        motion: Depth of the slow gusts 0–1.
        amplitude: Peak amplitude (0–1).
        seed: Optional RNG seed for reproducible output.
        stereo: Spread the drops and decorrelate the noise.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    if kind not in WEATHER_KINDS:
        raise ValueError(f"Unknown weather kind: {kind!r}")
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(num_samples, 1.0 / sample_rate)
    spectra = _phase_spectra(rng, freqs, stereo)
    base = max(1, round(duration_seconds / 9.0))
    gust = _loop_lfo(
        num_samples,
        np.array([base, 2 * base + 1, 5 * base + 2]),
        rng.uniform(0.0, 2.0 * np.pi, 3),
        np.array([1.0, 0.7, 0.4]),
    )

    if kind == "wind":
        log_freqs = np.log2(np.maximum(freqs, 1.0) / 100.0)
        # The resonance wanders over a bank of overlapping bands, because a
        # truly time-varying filter would not close the loop.
        centre = 1.0 + 1.6 * tone + 0.8 * intensity + 1.3 * motion * gust
        out = np.zeros((num_samples, len(spectra)))
        for position in np.arange(-0.5, 6.0, 1.0):
            band = np.exp(-0.5 * ((log_freqs - position) / 0.55) ** 2)
            band[freqs < 20.0] = 0.0
            layer = _unit_noise(band, spectra, num_samples)
            focus = np.exp(-0.5 * ((position - centre) / 0.6) ** 2)
            bed = 0.12 * 2.0 ** (-0.6 * position)
            out += (focus + bed)[:, np.newaxis] * layer
        out *= 10.0 ** ((6.0 + 8.0 * intensity) * motion * gust / 20.0)[:, np.newaxis]
        return _finish(out, amplitude, stereo)

    if kind == "rain":
        rate = 15.0 * 60.0**intensity
        grains = _rain_grains(rng, sample_rate, tone)
        corner = 2500.0 + 6000.0 * tone
        bed_shape = freqs / (freqs + 700.0) / (1.0 + (freqs / corner) ** 2)
        bed_level = 0.02 + 0.16 * intensity
    else:
        rate = 6.0 * 30.0**intensity
        grains = _bubble_grains(rng, sample_rate, tone)
        corner = 250.0 + 700.0 * tone
        bed_shape = freqs / (freqs + 120.0) / (1.0 + (freqs / corner) ** 2)
        bed_level = 0.01 + 0.07 * intensity
    drops = _scatter(
        grains,
        max(1, round(rate * duration_seconds)),
        num_samples,
        rng,
        stereo,
    )
    if not stereo:
        drops *= _pan_gains(0.0)[0]
    out = drops + bed_level * _unit_noise(bed_shape, spectra, num_samples)
    out *= 10.0 ** (6.0 * motion * gust / 20.0)[:, np.newaxis]
    return _finish(out, amplitude, stereo)
