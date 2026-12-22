"""Vocal synthesis: glottal source, formant filtering, and vowel morphing.

The source-filter model of the human voice. A source — buzzing vocal folds
(a Rosenberg glottal pulse train) or hiss — is shaped by the resonances of
the vocal tract, a bank of two-pole formant filters read from
VOWEL_FORMANTS. Move the formants and the same buzz becomes "ah", "ee" or
"oo"; scale them all with ``formant_shift`` and the tract grows or shrinks,
which is what carries the voice from human into monster or insect.
"""

import re

import numpy as np

from sound_generator.dsp import (
    VOICE_TYPES,
    VOWEL_FORMANTS,
    VOWELS,
    _formant_coeffs,
    _new_buffer,
    _normalize,
    _pan_gains,
)

NUM_FORMANTS = 5
# A choir is a crowd of imperfect throats: heavy per-period irregularity is
# what gives a stack its shimmer, so it is baked in rather than exposed.
_CHOIR_JITTER = 0.35
# Formants move slowly, so rebuilding the filter bank every ~12 ms tracks a
# vowel glide smoothly while keeping the per-block Python overhead affordable.
_CONTROL_SECONDS = 0.012


def _unit_peak(signal: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(signal))
    return signal / peak if peak > 0 else signal


def _parse_vowels(text: str) -> tuple[str, ...]:
    """Split a vowel sequence like "a e i" into validated vowel tokens.

    Args:
        text: Whitespace-, comma- or hyphen-separated vowel names.

    Returns:
        The sequence of vowels, in order. A single token is a held vowel.
    """
    tokens = tuple(
        token for token in re.split(r"[\s,\-]+", text.strip().lower()) if token
    )
    if not tokens:
        raise ValueError("Empty vowel sequence")
    for token in tokens:
        if token not in VOWELS:
            raise ValueError(f"Unknown vowel: {token!r}")
    return tokens


def _control_grid(num_samples: int, sample_rate: int) -> tuple[int, np.ndarray]:
    """Return the formant-bank block size and each block's normalised centre."""
    block = max(64, int(sample_rate * _CONTROL_SECONDS))
    starts = np.arange(0, max(num_samples, 1), block)
    ends = np.minimum(starts + block, num_samples)
    return block, (starts + ends) / 2.0 / max(num_samples, 1)


def _vowel_track(
    vowels: tuple[str, ...], voice: str, shift: float, positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate the formant table across a vowel sequence.

    Targets are spaced evenly over the clip and frequencies are interpolated
    in the log domain — a linear sweep from "ee" to "oo" passes through the
    wrong vowels on the way.

    Args:
        vowels: Vowel sequence; one entry holds a single vowel throughout.
        voice: One of VOICE_TYPES.
        shift: Vocal-tract scaling in semitones.
        positions: Normalised positions in [0, 1] to evaluate at.

    Returns:
        (freqs, gains, bandwidths), each shaped (len(positions), NUM_FORMANTS).
    """
    if voice not in VOICE_TYPES:
        raise ValueError(f"Unknown voice type: {voice!r}")
    table = VOWEL_FORMANTS[voice]
    targets = np.array([table[vowel] for vowel in vowels], dtype=np.float64)
    knots = np.linspace(0.0, 1.0, len(vowels))
    scale = 2.0 ** (shift / 12.0)

    def sweep(column: int, logarithmic: bool) -> np.ndarray:
        values = targets[:, :, column]
        if logarithmic:
            values = np.log(values)
        out = np.stack(
            [np.interp(positions, knots, values[:, i]) for i in range(NUM_FORMANTS)],
            axis=1,
        )
        return np.exp(out) if logarithmic else out

    freqs = sweep(0, True) * scale
    gains = 10.0 ** (sweep(1, False) / 20.0)
    bandwidths = sweep(2, True) * scale
    return freqs, gains, bandwidths


def _rosenberg(phase_frac: np.ndarray, open_quotient: float) -> np.ndarray:
    """Evaluate the Rosenberg glottal pulse over normalised phase in [0, 1).

    A cubic opening ramp, a quadratic closing ramp, then a closed phase — the
    standard two-piece model. ``open_quotient`` is the fraction of the period
    the folds are apart, and doubles as the source's brightness control.
    """
    quotient = float(np.clip(open_quotient, 0.05, 0.95))
    rise, fall = 0.6 * quotient, 0.4 * quotient
    opening = phase_frac / rise
    closing = (phase_frac - rise) / fall
    return np.where(
        phase_frac < rise,
        3.0 * opening**2 - 2.0 * opening**3,
        np.where(phase_frac < quotient, 1.0 - closing**2, 0.0),
    )


def _voice_layout(
    count: int, detune: float, spread: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lay out a unison stack: detune in cents, pan positions, phase offsets.

    Draws happen in a fixed order regardless of channel count so a pinned
    seed produces the same performance in mono and stereo.
    """
    if count > 1:
        offsets = np.linspace(-detune / 2.0, detune / 2.0, count)
        pans = np.linspace(-spread, spread, count)
    else:
        offsets = np.zeros(1)
        pans = np.zeros(1)
    offsets = offsets + rng.uniform(-1.0, 1.0, count)
    return offsets, pans, rng.uniform(0.0, 1.0, count)


def _phase_and_periods(
    inst: np.ndarray, sample_rate: int, phase0: float, max_periods: int
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate instantaneous frequency into phase and a sample-to-period map.

    The integer part of the phase numbers the pitch periods, so indexing a
    per-period random array with it sample-and-holds that array — which is
    how jitter is expressed without ever looping over periods in Python.
    """
    phase = np.cumsum(inst) / sample_rate + phase0
    return phase, np.clip(phase.astype(np.int64), 0, max_periods - 1)


def _max_periods(f0: np.ndarray, num_samples: int, sample_rate: int) -> int:
    """Bound the pitch-period count, with headroom for detuning and jitter."""
    return int(num_samples * float(np.max(f0)) / sample_rate * 1.1) + 2


def _glottal_source(
    f0: np.ndarray,
    sample_rate: int,
    *,
    voices: int,
    detune: float,
    jitter: float,
    open_quotient: float,
    spread: float,
    stereo: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a panned Rosenberg pulse train for a stack of detuned voices.

    ``jitter`` perturbs both the length and the loudness of every individual
    pitch period — the cycle-to-cycle irregularity that separates a throat
    from an oscillator. It is expressed without a Python loop over periods:
    integrating the instantaneous frequency gives a phase whose integer part
    is a ready-made sample-to-period map, and indexing the per-period random
    arrays with it sample-and-holds them.

    Args:
        f0: Per-sample fundamental frequency in Hz.
        sample_rate: Sample rate in Hz.
        voices: Number of unison voices.
        detune: Total spread across the stack in cents.
        jitter: Per-period pitch and amplitude irregularity, 0-1.
        open_quotient: Glottal open quotient, 0-1.
        spread: Stereo width of the stack, 0-1.
        stereo: Pan the voices across the stereo field.
        rng: Seeded generator.

    Returns:
        Float64 buffer, shape (n,) or (n, 2).
    """
    num_samples = len(f0)
    count = max(1, voices)
    offsets, pans, phase0 = _voice_layout(count, detune, spread, rng)
    max_periods = _max_periods(f0, num_samples, sample_rate)
    wobble = rng.normal(0.0, 1.0, (count, max_periods))
    shimmer = rng.uniform(-1.0, 1.0, (count, max_periods))

    amount = float(np.clip(jitter, 0.0, 1.0))
    buffer = _new_buffer(num_samples, stereo)
    for index, (offset, pan) in enumerate(zip(offsets, pans, strict=True)):
        inst = f0 * 2.0 ** (offset / 1200.0)
        phase, periods = _phase_and_periods(
            inst, sample_rate, phase0[index], max_periods
        )
        if amount > 0:
            # Re-integrate with the per-period wobble applied; the unjittered
            # period map is accurate enough to look the wobble up with.
            inst = inst * (1.0 + 0.06 * amount * wobble[index][periods])
            phase, periods = _phase_and_periods(
                inst, sample_rate, phase0[index], max_periods
            )
        pulse = _rosenberg(phase % 1.0, open_quotient)
        pulse = pulse * (1.0 + 0.5 * amount * shimmer[index][periods])
        if stereo:
            left, right = _pan_gains(float(pan))
            buffer[:, 0] += left * pulse
            buffer[:, 1] += right * pulse
        else:
            buffer += pulse
    # Lip radiation: the tract is excited by the derivative of the glottal
    # flow, which tilts the source up 6 dB/octave so the formants are not
    # buried under the fundamental. It also removes the pulse's DC offset,
    # which would otherwise thump through the resonators.
    return np.diff(buffer, axis=0, prepend=buffer[:1])


def _formant_bank(
    source: np.ndarray,
    sample_rate: int,
    freqs: np.ndarray,
    gains: np.ndarray,
    bandwidths: np.ndarray,
) -> np.ndarray:
    """Run a source through a bank of formant resonators that move over time.

    Coefficients are rebuilt once per control block and filter state is
    carried across the boundary, the same structure the resonant sweep in
    apply_effects uses. The track arrays must be evaluated on the grid
    _control_grid returns for this sample count.

    Args:
        source: Excitation, shape (n,) or (n, 2).
        sample_rate: Sample rate in Hz.
        freqs: Formant centres per block, shape (blocks, NUM_FORMANTS).
        gains: Linear gain per block, same shape.
        bandwidths: Bandwidth in Hz per block, same shape.

    Returns:
        Float64 buffer with the same shape as the source.
    """
    # Lazy import keeps scipy off the package's default import path.
    from scipy.signal import lfilter  # type: ignore[import-untyped]

    mono = source.ndim == 1
    work = source[:, np.newaxis] if mono else source
    num_samples, channels = work.shape
    block, _ = _control_grid(num_samples, sample_rate)
    out = np.zeros_like(work)
    states = [np.zeros((2, channels)) for _ in range(NUM_FORMANTS)]

    for index, start in enumerate(range(0, num_samples, block)):
        end = min(start + block, num_samples)
        chunk = work[start:end]
        coeffs = _formant_coeffs(
            freqs[index], gains[index], bandwidths[index], sample_rate
        )
        for formant, pair in enumerate(coeffs):
            if pair is None:
                continue
            b, a = pair
            filtered, states[formant] = lfilter(b, a, chunk, axis=0, zi=states[formant])
            out[start:end] += filtered
            # Flush denormals: silent stretches would otherwise decay the
            # state into denormal range and stall lfilter.
            states[formant][np.abs(states[formant]) < 1e-15] = 0.0
    return out[:, 0] if mono else out


def generate_vocal(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    freq: float = 130.0,
    vowels: str = "a e i o u",
    voice: str = "tenor",
    formant_shift: float = 0.0,
    vibrato_rate: float = 5.5,
    vibrato_depth: float = 0.3,
    jitter: float = 0.02,
    breath: float = 0.15,
    voices: int = 1,
    detune: float = 15.0,
    amplitude: float = 0.8,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate a sung vowel: glottal pulses through a moving formant bank.

    A stack of detuned Rosenberg pulse trains, optionally crossfaded towards
    hiss by ``breath``, is filtered by the five formants of the requested
    voice type. The vowel glides through ``vowels`` over the length of the
    clip, so "a" holds one vowel and "i u" morphs between two.
    ``formant_shift`` scales the whole vocal tract: 0 is human, positive
    shrinks it towards chipmunk and insect, negative grows it into a giant.

    Args:
        duration_seconds: Length of the audio in seconds.
        sample_rate: Sample rate in Hz.
        freq: Fundamental frequency in Hz.
        vowels: Vowel sequence glided through across the clip.
        voice: Formant table to use; one of VOICE_TYPES.
        formant_shift: Vocal-tract scaling in semitones.
        vibrato_rate: Vibrato rate in Hz.
        vibrato_depth: Vibrato depth in semitones.
        jitter: Per-period pitch and amplitude irregularity, 0-1.
        breath: Voiced-to-hiss balance; 0 is fully voiced, 1 a whisper.
        voices: Unison voice count.
        detune: Spread across the unison stack in cents.
        amplitude: Peak amplitude (0-1).
        seed: Optional RNG seed for detuning, jitter, and breath noise.
        stereo: Spread the unison stack across the stereo field.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    sequence = _parse_vowels(vowels)
    if voice not in VOICE_TYPES:
        raise ValueError(f"Unknown voice type: {voice!r}")
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples) / sample_rate

    vibrato = vibrato_depth * np.sin(2.0 * np.pi * vibrato_rate * t)
    f0 = np.maximum(freq, 1.0) * 2.0 ** (vibrato / 12.0)
    source = _glottal_source(
        f0,
        sample_rate,
        voices=voices,
        detune=detune,
        jitter=jitter,
        open_quotient=0.5,
        spread=0.7,
        stereo=stereo,
        rng=rng,
    )
    # Noise is always drawn (n, 2) — mono uses one column — so the RNG draw
    # count never depends on the stereo flag.
    hiss = rng.uniform(-1.0, 1.0, (num_samples, 2))
    # Only the pulse train carries lip radiation; noise is already flat and
    # would just turn harsh, so the two layers are peak-matched and mixed.
    mix = float(np.clip(breath, 0.0, 1.0))
    source = (1.0 - mix) * _unit_peak(source) + mix * _unit_peak(
        hiss if stereo else hiss[:, 0]
    )

    _, positions = _control_grid(num_samples, sample_rate)
    freqs, gains, bandwidths = _vowel_track(sequence, voice, formant_shift, positions)
    return _normalize(
        _formant_bank(source, sample_rate, freqs, gains, bandwidths), amplitude
    )


def _unit_rms(signal: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(signal**2)))
    return signal / rms if rms > 0 else signal


def _fof_grain(
    freq: float, gain: float, bandwidth: float, skirt: float, sample_rate: int
) -> np.ndarray:
    """Render one FOF grain — a single formant's impulse response.

    A sinusoid at the formant frequency under a raised-cosine attack and an
    exponential decay. The decay rate sets the formant's bandwidth exactly;
    the attack length sets the width of its spectral skirts, which is the
    control a plain resonator cannot offer.

    Args:
        freq: Formant centre frequency in Hz.
        gain: Linear gain.
        bandwidth: -3 dB bandwidth in Hz.
        skirt: 0 gives a long attack and clean formant, 1 a short buzzy one.
        sample_rate: Sample rate in Hz.

    Returns:
        The grain waveform.
    """
    decay = np.pi * max(bandwidth, 1.0)
    attack = 0.0005 + 0.0095 * (1.0 - float(np.clip(skirt, 0.0, 1.0)))
    # Truncate once the exponential has fallen ~60 dB.
    length = max(8, int((attack + 6.9 / decay) * sample_rate))
    t = np.arange(length) / sample_rate
    envelope = np.where(
        t < attack,
        0.5 * (1.0 - np.cos(np.pi * t / attack)),
        np.exp(-decay * np.maximum(t - attack, 0.0)),
    )
    return gain * envelope * np.sin(2.0 * np.pi * freq * t)


def _excitation_train(
    f0: np.ndarray,
    sample_rate: int,
    *,
    voices: int,
    detune: float,
    jitter: float,
    drift: float,
    spread: float,
    stereo: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a panned impulse train, one impulse per pitch period per voice.

    This is the excitation FOF synthesis convolves with: one grain fires per
    glottal closure, exactly as the folds do. ``drift`` adds a slow random
    pitch wander per voice, interpolated from a coarse control grid, which is
    what keeps a large stack sounding like people rather than an oscillator.

    Args:
        f0: Per-sample fundamental frequency in Hz.
        sample_rate: Sample rate in Hz.
        voices: Number of voices in the stack.
        detune: Static spread across the stack in cents.
        jitter: Per-period pitch and amplitude irregularity, 0-1.
        drift: Slow per-voice pitch wander, 0-1.
        spread: Stereo width of the stack, 0-1.
        stereo: Pan the voices across the stereo field.
        rng: Seeded generator.

    Returns:
        Float64 buffer, shape (n,) or (n, 2).
    """
    num_samples = len(f0)
    count = max(1, voices)
    offsets, pans, phase0 = _voice_layout(count, detune, spread, rng)
    max_periods = _max_periods(f0, num_samples, sample_rate)
    wobble = rng.normal(0.0, 1.0, (count, max_periods))
    shimmer = rng.uniform(-1.0, 1.0, (count, max_periods))
    # Slow wander lives on a 0.5 s control grid, as the swarm's drift does.
    num_ctrl = max(2, int(np.ceil(num_samples / sample_rate / 0.5)) + 1)
    wander = rng.uniform(-1.0, 1.0, (count, num_ctrl))
    ctrl_x = np.linspace(0.0, max(num_samples - 1, 1), num_ctrl)
    grid = np.arange(num_samples)

    amount = float(np.clip(jitter, 0.0, 1.0))
    buffer = _new_buffer(num_samples, stereo)
    for index, (offset, pan) in enumerate(zip(offsets, pans, strict=True)):
        cents = offset + 50.0 * drift * np.interp(grid, ctrl_x, wander[index])
        inst = f0 * 2.0 ** (cents / 1200.0)
        _, periods = _phase_and_periods(inst, sample_rate, phase0[index], max_periods)
        if amount > 0:
            inst = inst * (1.0 + 0.06 * amount * wobble[index][periods])
            _, periods = _phase_and_periods(
                inst, sample_rate, phase0[index], max_periods
            )
        onsets = np.flatnonzero(np.diff(periods, prepend=periods[0] - 1) > 0)
        gains = 1.0 + 0.5 * amount * shimmer[index][periods[onsets]]
        if stereo:
            left, right = _pan_gains(float(pan))
            buffer[onsets, 0] += left * gains
            buffer[onsets, 1] += right * gains
        else:
            buffer[onsets] += gains
    return buffer


def generate_choir(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    freq: float = 140.0,
    vowels: str = "a",
    voice: str = "alto",
    formant_shift: float = 0.0,
    voices: int = 6,
    detune: float = 25.0,
    drift: float = 0.3,
    breath: float = 0.2,
    bandwidth: float = 1.0,
    skirt: float = 0.5,
    spread: float = 0.8,
    amplitude: float = 0.8,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate a choir by FOF synthesis: one formant grain per pitch period.

    The same source-filter physics as generate_vocal, computed the other way
    round. Rather than filtering a buzz, each formant is a train of tiny
    damped sinusoids fired on every glottal closure. There is no filter
    feedback, so it stays composed at settings that would make a resonator
    ring out of control, and a large drifting stack costs no more than a
    small one — which is what makes it the ensemble engine.

    Args:
        duration_seconds: Length of the audio in seconds.
        sample_rate: Sample rate in Hz.
        freq: Fundamental frequency in Hz.
        vowels: Vowel sequence glided through across the clip.
        voice: Formant table to use; one of VOICE_TYPES.
        formant_shift: Vocal-tract scaling in semitones.
        voices: Number of singers in the stack.
        detune: Static spread across the stack in cents.
        drift: Slow per-voice pitch wander, 0-1.
        breath: Balance between glottal pulses and hiss, 0-1.
        bandwidth: Formant bandwidth scaling; below 1 rings tighter.
        skirt: Grain attack; 0 is clean and hollow, 1 short and buzzy.
        spread: Stereo width of the stack, 0-1.
        amplitude: Peak amplitude (0-1).
        seed: Optional RNG seed for the stack, drift, jitter, and breath.
        stereo: Spread the stack across the stereo field.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    sequence = _parse_vowels(vowels)
    if voice not in VOICE_TYPES:
        raise ValueError(f"Unknown voice type: {voice!r}")
    # Lazy import keeps scipy off the package's default import path.
    from scipy.signal import fftconvolve  # type: ignore[import-untyped]

    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    f0 = np.full(num_samples, max(freq, 1.0))
    train = _excitation_train(
        f0,
        sample_rate,
        voices=voices,
        detune=detune,
        jitter=_CHOIR_JITTER,
        drift=drift,
        spread=spread,
        stereo=stereo,
        rng=rng,
    )
    # Noise is always drawn (n, 2) — mono uses one column — so the RNG draw
    # count never depends on the stereo flag. The two layers are matched by
    # RMS, not peak: an impulse train is mostly silence, so peak-matching
    # would bury it under the hiss.
    hiss = rng.uniform(-1.0, 1.0, (num_samples, 2))
    mix = float(np.clip(breath, 0.0, 1.0))
    excitation = (1.0 - mix) * _unit_rms(train) + mix * _unit_rms(
        hiss if stereo else hiss[:, 0]
    )

    # Grains are rebuilt per segment rather than per sample: one FFT
    # convolution covers half a second of a formant at a time, so the cost
    # is independent of how many voices are in the stack.
    work = excitation[:, np.newaxis] if excitation.ndim == 1 else excitation
    num_segments = max(2, int(np.ceil(max(duration_seconds, 0.0) / 0.5)))
    bounds = np.linspace(0, num_samples, num_segments + 1).astype(np.int64)
    positions = (bounds[:-1] + bounds[1:]) / 2.0 / max(num_samples, 1)
    freqs, gains, bandwidths = _vowel_track(sequence, voice, formant_shift, positions)
    scale = max(bandwidth, 0.05)

    out = np.zeros_like(work)
    for segment in range(num_segments):
        start, end = int(bounds[segment]), int(bounds[segment + 1])
        if end <= start:
            continue
        for formant in range(NUM_FORMANTS):
            centre = float(freqs[segment, formant])
            if not 0.0 < centre < 0.45 * sample_rate:
                continue
            grain = _fof_grain(
                centre,
                float(gains[segment, formant]),
                float(bandwidths[segment, formant]) * scale,
                skirt,
                sample_rate,
            )
            # Grains ring past the segment they were fired in, so the tail
            # overlap-adds into whatever follows.
            wet = fftconvolve(work[start:end], grain[:, np.newaxis], axes=0)
            length = min(len(wet), num_samples - start)
            out[start : start + length] += wet[:length]
    return _normalize(out[:, 0] if excitation.ndim == 1 else out, amplitude)


_VOWEL_LETTERS = {"a": "a", "e": "e", "i": "i", "o": "o", "u": "u", "y": "i"}

# Consonant letters collapsed onto the four articulations this synth can
# actually make. Letters outside this map (and digraph subtleties like "sh")
# fall back to whichever class their first letter lands in — the point is
# speech-shaped rhythm, not a pronunciation dictionary.
_CONSONANT_CLASSES = {
    "b": "plosive",
    "c": "plosive",
    "d": "plosive",
    "g": "plosive",
    "k": "plosive",
    "p": "plosive",
    "q": "plosive",
    "t": "plosive",
    "x": "plosive",
    "f": "fricative",
    "h": "fricative",
    "j": "fricative",
    "s": "fricative",
    "v": "fricative",
    "z": "fricative",
    "m": "nasal",
    "n": "nasal",
    "l": "liquid",
    "r": "liquid",
    "w": "liquid",
}

# Each consonant is rendered as a distortion of its syllable's vowel tract:
# (per-formant frequency scales, gain offset in dB, bandwidth scale). A
# fricative throws F1 far up so its noise sits high and hisses; a nasal drops
# and damps it into a murmur; a liquid darkens it into a glide.
_CONSONANT_SHAPES: dict[str, tuple[tuple[float, ...], float, float]] = {
    "closure": ((1.0, 1.0, 1.0, 1.0, 1.0), -3.0, 2.0),
    "burst": ((1.0, 1.0, 1.0, 1.0, 1.0), -3.0, 2.0),
    "fricative": ((2.2, 1.3, 1.1, 1.0, 1.0), -6.0, 3.0),
    "nasal": ((0.6, 0.75, 1.0, 1.0, 1.0), -5.0, 2.5),
    "liquid": ((0.85, 0.65, 1.0, 1.0, 1.0), 0.0, 1.5),
}

# Per segment kind: how much glottal pulse and how much noise excites the
# tract. A plosive is a silent closure followed by a burst of noise.
_SOURCE_MIX = {
    "vowel": (1.0, 0.0),
    "nasal": (0.85, 0.0),
    "liquid": (1.0, 0.0),
    "fricative": (0.0, 1.0),
    "closure": (0.0, 0.0),
    "burst": (0.0, 1.0),
}

Syllable = tuple[str | None, str | None, str | None]
Segment = tuple[int, int, str, str]


def _syllables(text: str) -> tuple[Syllable, ...]:
    """Turn text into (onset, vowel, coda) syllables, with pauses for spaces.

    Consonants between two vowels become the onset of the following syllable;
    a cluster at the end of a word becomes the coda of the preceding one. A
    syllable whose vowel is None is a pause between words.

    Args:
        text: Free text; anything outside a-z is treated as a word break.

    Returns:
        The syllable sequence, ending in a pause.
    """
    out: list[list[str | None]] = []
    for word in re.split(r"[^a-z]+", text.lower()):
        pending: str | None = None
        previous_was_vowel = False
        start = len(out)
        for letter in word:
            if letter in _VOWEL_LETTERS:
                # A vowel run ("oo", "ea") is one nucleus, not two syllables.
                if not previous_was_vowel:
                    out.append([pending, _VOWEL_LETTERS[letter], None])
                    pending = None
                previous_was_vowel = True
                continue
            previous_was_vowel = False
            if pending is None:
                pending = _CONSONANT_CLASSES.get(letter)
        if pending is not None and len(out) > start:
            out[-1][2] = pending
        if len(out) > start:
            out.append([None, None, None])
    if not any(syllable[1] for syllable in out):
        raise ValueError(f"Text has no pronounceable syllables: {text!r}")
    return tuple((s[0], s[1], s[2]) for s in out)


def _talk_timeline(
    syllables: tuple[Syllable, ...],
    num_samples: int,
    sample_rate: int,
    rate: float,
    consonants: float,
) -> list[Segment]:
    """Lay the syllables out in time, looping the text to fill the clip."""
    step = max(4, int(sample_rate / max(rate, 0.1)))
    strength = float(np.clip(consonants, 0.0, 1.0))
    segments: list[Segment] = []
    cursor = 0
    index = 0
    held = next(s[1] for s in syllables if s[1])
    while cursor < num_samples:
        onset, vowel, coda = syllables[index % len(syllables)]
        index += 1
        if vowel is None:
            # Word gap: hold the last tract shape and stop exciting it.
            segments.append((cursor, cursor + step // 2, "closure", held))
            cursor += step // 2
            continue
        held = vowel
        onset_span = int(step * 0.3 * strength) if onset else 0
        coda_span = int(step * 0.25 * strength) if coda else 0
        if onset:
            if onset == "plosive":
                gap = int(onset_span * 0.7)
                segments.append((cursor, cursor + gap, "closure", vowel))
                segments.append((cursor + gap, cursor + onset_span, "burst", vowel))
            else:
                segments.append((cursor, cursor + onset_span, onset, vowel))
        nucleus = cursor + onset_span
        segments.append((nucleus, cursor + step - coda_span, "vowel", vowel))
        if coda:
            kind = "burst" if coda == "plosive" else coda
            segments.append((cursor + step - coda_span, cursor + step, kind, vowel))
        cursor += step
    return segments


def _segment_target(kind: str, vowel: str, voice: str) -> np.ndarray:
    """Return the (freq, gain_db, bandwidth) formant target for one segment."""
    table = np.array(VOWEL_FORMANTS[voice][vowel], dtype=np.float64)
    shape = _CONSONANT_SHAPES.get(kind)
    if shape is None:
        return table
    scales, gain_offset, bandwidth_scale = shape
    shaped = table.copy()
    shaped[:, 0] *= np.array(scales)
    shaped[:, 1] += gain_offset
    shaped[:, 2] *= bandwidth_scale
    return shaped


def _box_smooth(values: np.ndarray, width: int) -> np.ndarray:
    """Edge-padded moving average along axis 0, in O(n) via a cumulative sum."""
    if width < 2:
        return values
    head = np.repeat(values[:1], width // 2, axis=0)
    tail = np.repeat(values[-1:], width - 1 - width // 2, axis=0)
    cumulative = np.cumsum(np.concatenate([head, values, tail], axis=0), axis=0)
    cumulative = np.concatenate([np.zeros_like(cumulative[:1]), cumulative], axis=0)
    return (cumulative[width:] - cumulative[:-width]) / width


def generate_talk(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    freq: float = 110.0,
    text: str = "hello world",
    rate: float = 3.5,
    consonants: float = 0.8,
    contour: float = 4.0,
    voice: str = "tenor",
    formant_shift: float = 0.0,
    breath: float = 0.1,
    jitter: float = 0.05,
    amplitude: float = 0.8,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate speech-shaped babble from text.

    The text is mapped to syllables by a crude letter-to-phoneme heuristic and
    laid out in time at ``rate`` syllables a second, looping to fill the clip.
    Each segment picks a formant target and a source — glottal pulses for
    vowels, nasals and liquids, noise for fricatives and plosive bursts,
    silence for the closure before a plosive — and the whole timeline is
    smoothed so the tract glides between targets rather than jumping, which
    is most of what makes it sound like a mouth. It is not intelligible
    speech; the rhythm and vowel colours track what you typed.

    Args:
        duration_seconds: Length of the audio in seconds.
        sample_rate: Sample rate in Hz.
        freq: Fundamental frequency in Hz.
        text: Words to babble; anything outside a-z is a word break.
        rate: Syllables per second.
        consonants: How much room consonants take, 0-1; 0 leaves bare vowels.
        contour: Semitones the pitch falls over each pass through the text.
            Negative rises instead, which reads as a question.
        voice: Formant table to use; one of VOICE_TYPES.
        formant_shift: Vocal-tract scaling in semitones.
        breath: Hiss mixed under the voiced segments, 0-1.
        jitter: Per-period pitch and amplitude irregularity, 0-1.
        amplitude: Peak amplitude (0-1).
        seed: Optional RNG seed for jitter and the noise layers.
        stereo: Render stereo; the noise layers decorrelate, the voice does not.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    if voice not in VOICE_TYPES:
        raise ValueError(f"Unknown voice type: {voice!r}")
    syllables = _syllables(text)
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    segments = _talk_timeline(syllables, num_samples, sample_rate, rate, consonants)

    # Pitch falls across each pass through the text, so repeated babble reads
    # as repeated sentences rather than one long drone.
    phrase = max(1, int(sample_rate / max(rate, 0.1)) * len(syllables))
    position = (np.arange(num_samples) % phrase) / phrase
    f0 = np.maximum(freq, 1.0) * 2.0 ** (-contour * position / 12.0)

    block, positions = _control_grid(num_samples, sample_rate)
    centres = (positions * max(num_samples, 1)).astype(np.int64)
    targets = np.repeat(
        _segment_target(segments[0][2], segments[0][3], voice)[np.newaxis],
        len(centres),
        axis=0,
    )
    voiced_gate = np.zeros(num_samples)
    noise_gate = np.zeros(num_samples)
    for start, end, kind, vowel in segments:
        low, high = np.searchsorted(centres, (start, end))
        if high > low:
            targets[low:high] = _segment_target(kind, vowel, voice)
        voiced, noisy = _SOURCE_MIX[kind]
        clipped = min(end, num_samples)
        voiced_gate[start:clipped] = voiced
        noise_gate[start:clipped] = noisy

    # Coarticulation: the tract takes ~35 ms to travel between targets, and
    # the source gates ramp over ~5 ms so segment edges do not click.
    targets = _box_smooth(targets, max(1, int(0.035 * sample_rate / block)))
    ramp = max(1, int(0.005 * sample_rate))
    voiced_gate = _box_smooth(voiced_gate, ramp)
    noise_gate = np.maximum(_box_smooth(noise_gate, ramp), breath * voiced_gate)

    source = _glottal_source(
        f0,
        sample_rate,
        voices=1,
        detune=0.0,
        jitter=jitter,
        open_quotient=0.5,
        spread=0.0,
        stereo=stereo,
        rng=rng,
    )
    # Noise is always drawn (n, 2) — mono uses one column — so the RNG draw
    # count never depends on the stereo flag.
    hiss = rng.uniform(-1.0, 1.0, (num_samples, 2))
    if stereo:
        voiced_gate = voiced_gate[:, np.newaxis]
        noise_gate = noise_gate[:, np.newaxis]
    excitation = voiced_gate * _unit_peak(source) + noise_gate * 0.7 * _unit_peak(
        hiss if stereo else hiss[:, 0]
    )

    scale = 2.0 ** (formant_shift / 12.0)
    return _normalize(
        _formant_bank(
            excitation,
            sample_rate,
            targets[:, :, 0] * scale,
            10.0 ** (targets[:, :, 1] / 20.0),
            targets[:, :, 2] * scale,
        ),
        amplitude,
    )
