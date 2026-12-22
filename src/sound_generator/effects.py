"""Post-processing: distortion chain, resonant filter, and ADSR envelope."""

import math

import numpy as np

from sound_generator.dsp import FILTER_TYPES, VOWEL_FORMANTS, VOWELS, _formant_coeffs


def _biquad(
    filter_type: str, freq: float, q: float, sample_rate: int
) -> tuple[list[float], list[float]]:
    """Compute normalised RBJ biquad coefficients for one filter type."""
    omega = 2.0 * math.pi * freq / sample_rate
    alpha = math.sin(omega) / (2.0 * q)
    cos_w = math.cos(omega)
    if filter_type == "lowpass":
        b = [(1.0 - cos_w) / 2.0, 1.0 - cos_w, (1.0 - cos_w) / 2.0]
    elif filter_type == "highpass":
        b = [(1.0 + cos_w) / 2.0, -(1.0 + cos_w), (1.0 + cos_w) / 2.0]
    else:  # bandpass (constant 0 dB peak gain)
        b = [alpha, 0.0, -alpha]
    a0 = 1.0 + alpha
    return [c / a0 for c in b], [1.0, -2.0 * cos_w / a0, (1.0 - alpha) / a0]


def _apply_filter(
    out: np.ndarray,
    sample_rate: int,
    filter_type: str,
    cutoff: float,
    resonance: float,
    cutoff_end: float,
) -> np.ndarray:
    """Run the resonant biquad over the buffer, sweeping cutoff if requested."""
    if filter_type not in FILTER_TYPES:
        raise ValueError(f"Unknown filter type: {filter_type!r}")
    # Lazy import keeps scipy off the package's default import path.
    from scipy.signal import lfilter  # type: ignore[import-untyped]

    q = float(np.clip(resonance, 0.5, 20.0))
    f_max = 0.45 * sample_rate
    f0 = float(np.clip(cutoff, 10.0, f_max))
    f1 = float(np.clip(cutoff_end, 10.0, f_max)) if cutoff_end > 0 else f0
    mono = out.ndim == 1
    work = out[:, np.newaxis] if mono else out
    zi = np.zeros((2, work.shape[1]))

    if f1 == f0:
        b, a = _biquad(filter_type, f0, q, sample_rate)
        work, _ = lfilter(b, a, work, axis=0, zi=zi)
    else:
        block = 128
        n = work.shape[0]
        filtered = np.empty_like(work)
        for start in range(0, n, block):
            end = min(start + block, n)
            # Exponential (log-domain) cutoff interpolation at block centre.
            u = (start + end) / 2.0 / n
            b, a = _biquad(filter_type, f0 * (f1 / f0) ** u, q, sample_rate)
            filtered[start:end], zi = lfilter(b, a, work[start:end], axis=0, zi=zi)
            # Flush denormals: long silent stretches (padded one-shots) would
            # otherwise decay the state into denormal range and stall lfilter.
            zi[np.abs(zi) < 1e-15] = 0.0
        work = filtered

    result = work[:, 0] if mono else work
    peak = np.max(np.abs(result))
    if peak > 1.0:
        result = result / peak
    return result


def _apply_formant(
    out: np.ndarray, sample_rate: int, vowel: str, amount: float, shift: float
) -> np.ndarray:
    """Push the buffer through a static vowel's formant bank, mixed dry/wet.

    A neutral tenor tract is used and ``shift`` scales it, which covers the
    voice types without adding a second knob to the effects panel.

    Args:
        out: Input audio, shape (n,) or (n, 2).
        sample_rate: Sample rate in Hz.
        vowel: One of VOWELS.
        amount: Dry/wet mix, 0-1.
        shift: Vocal-tract scaling in semitones.

    Returns:
        Array with the same shape as the input.
    """
    if vowel not in VOWELS:
        raise ValueError(f"Unknown formant vowel: {vowel!r}")
    # Lazy import keeps scipy off the package's default import path.
    from scipy.signal import lfilter  # type: ignore[import-untyped]

    table = np.array(VOWEL_FORMANTS["tenor"][vowel], dtype=np.float64)
    scale = 2.0 ** (shift / 12.0)
    coeffs = _formant_coeffs(
        table[:, 0] * scale,
        10.0 ** (table[:, 1] / 20.0),
        table[:, 2] * scale,
        sample_rate,
    )
    mono = out.ndim == 1
    work = out[:, np.newaxis] if mono else out
    wet = np.zeros_like(work)
    for pair in coeffs:
        if pair is None:
            continue
        b, a = pair
        wet += lfilter(b, a, work, axis=0)
    wet_peak = np.max(np.abs(wet))
    if wet_peak > 0:
        # Match the dry level so the mix knob is a balance, not a volume drop.
        wet = wet * (np.max(np.abs(work)) / wet_peak)
    mix = float(np.clip(amount, 0.0, 1.0))
    result = (1.0 - mix) * work + mix * wet
    return result[:, 0] if mono else result


def apply_effects(
    samples: np.ndarray,
    sample_rate: int,
    drive: float = 0.0,
    fold: float = 0.0,
    crush_bits: int = 16,
    crush_rate: float = 0.0,
    filter_type: str = "off",
    cutoff: float = 1000.0,
    resonance: float = 0.707,
    cutoff_end: float = 0.0,
    formant: str = "off",
    formant_amount: float = 1.0,
    formant_shift: float = 0.0,
    loop: bool = False,
) -> np.ndarray:
    """Apply the chain: drive → wavefold → crush → formant → resonant filter.

    All defaults are exact no-ops. Drive uses a normalised tanh whose gain
    goes to identity as the amount approaches 0, so the knob has no jump.
    The wavefolder pre-gains by ``1 + fold`` and reflects through a
    period-4 triangle that is exact identity on [-1, 1]. Rate crush and
    bit crush commute, so their order is presentational. The formant stage
    imposes a sung vowel on whatever came before it, so any mode can be made
    to speak. The resonant filter runs last so it can tame and animate the
    wideband harmonics the distortions add; when ``filter_type`` or
    ``formant`` is "off" that stage touches no sample at all.

    Args:
        samples: Input audio, shape (n,) or (n, 2), values in [-1, 1].
        sample_rate: Sample rate in Hz.
        drive: Saturation amount 0–1 (tanh gain = 10 * drive).
        fold: Wavefolder amount 0–4.
        crush_bits: Bit depth 1–16; 16 = off.
        crush_rate: Sample-hold rate in Hz; 0 or >= sample_rate = off.
        filter_type: One of FILTER_TYPES; "off" bypasses the filter.
        cutoff: Filter cutoff in Hz (sweep start), clamped to [10, 0.45 * sr].
        resonance: Filter Q, clamped to [0.5, 20].
        cutoff_end: Sweep target in Hz; 0 = static filter.
        formant: Vowel to impose; one of VOWELS, or "off" to bypass.
        formant_amount: Formant dry/wet mix, 0-1.
        formant_shift: Vocal-tract scaling in semitones.
        loop: Treat the clip as a loop: static filters run through it twice
            and keep the second pass, so their state matches at the seam. A
            swept filter ends somewhere else than it began and ignores this.

    Returns:
        Float32 array with the same shape as the input.
    """
    num_samples = samples.shape[0]
    out = samples.astype(np.float64)
    gain = drive * 10.0
    if gain > 1e-6:
        out = np.tanh(gain * out) / np.tanh(gain)
    if fold > 0:
        gained = out * (1.0 + fold)
        out = 4.0 * np.abs(np.mod((gained - 1.0) / 4.0, 1.0) - 0.5) - 1.0
    if 0 < crush_rate < sample_rate:
        held = np.floor(np.arange(out.shape[0]) * crush_rate / sample_rate)
        idx = (held * (sample_rate / crush_rate)).astype(np.int64)
        out = out[np.minimum(idx, out.shape[0] - 1)]
    if crush_bits < 16:
        levels = float(2 ** (max(crush_bits, 1) - 1))
        out = np.round(out * levels) / levels
    if formant != "off":
        work = np.concatenate((out, out)) if loop else out
        work = _apply_formant(work, sample_rate, formant, formant_amount, formant_shift)
        out = work[-num_samples:]
    if filter_type != "off":
        static = cutoff_end <= 0 or cutoff_end == cutoff
        work = np.concatenate((out, out)) if loop and static else out
        work = _apply_filter(
            work, sample_rate, filter_type, cutoff, resonance, cutoff_end
        )
        out = work[-num_samples:]
    return out.astype(np.float32)


def apply_adsr(
    samples: np.ndarray,
    sample_rate: int,
    attack: float = 0.0,
    decay: float = 0.0,
    sustain: float = 1.0,
    release: float = 0.0,
) -> np.ndarray:
    """Apply an attack/decay/sustain/release amplitude envelope.

    Linear ramps: 0→1 over the attack, 1→sustain over the decay, hold at
    the sustain level, then sustain→0 over the release. The defaults form
    an identity envelope. If attack + decay + release exceed the clip
    length, the three segments are scaled proportionally to fit.

    Args:
        samples: Input audio samples.
        sample_rate: Sample rate in Hz.
        attack: Attack time in seconds.
        decay: Decay time in seconds.
        sustain: Sustain level (0–1).
        release: Release time in seconds.

    Returns:
        Float32 array of enveloped samples.
    """
    num_samples = len(samples)
    attack_n = int(attack * sample_rate)
    decay_n = int(decay * sample_rate)
    release_n = int(release * sample_rate)

    total = attack_n + decay_n + release_n
    if total > num_samples and total > 0:
        scale = num_samples / total
        attack_n = int(attack_n * scale)
        decay_n = int(decay_n * scale)
        release_n = num_samples - attack_n - decay_n
    sustain_n = num_samples - attack_n - decay_n - release_n

    envelope = np.concatenate(
        [
            np.linspace(0.0, 1.0, attack_n, endpoint=False),
            np.linspace(1.0, sustain, decay_n, endpoint=False),
            np.full(sustain_n, sustain),
            np.linspace(sustain, 0.0, release_n),
        ]
    )
    if samples.ndim == 2:
        envelope = envelope[:, np.newaxis]
    return (samples * envelope).astype(np.float32)
