"""Tempo-locked generators: dub chords, acid lines, rumble kick, euclidean beats.

Patterns run on a 16th-note grid at ``bpm``, and tails wrap around the end of
the clip, so a clip that is a whole number of bars loops without a seam. All
output is dry: echo and reverb are left to the DAW.
"""

import numpy as np

from sound_generator.dsp import (
    CHORD_VOICINGS,
    DUB_RHYTHMS,
    PERC_KITS,
    _add_event,
    _add_wrapped,
    _blep_saw,
    _new_buffer,
    _normalize,
    _step_onsets,
)
from sound_generator.percussion import generate_drum, generate_modal

_CONTROL_BLOCK = 128
_STEPS_PER_BAR = 16

# 16th-note positions of the stabs in each bar; "single" is a one-shot.
_DUB_STEPS: dict[str, tuple[int, ...]] = {
    "offbeat": (2, 6, 10, 14),
    "dub": (3, 6),
    "push": (0, 3, 6, 11),
    "sparse": (6,),
}
_DUB_VARIANTS = 8

# Semitone pool for acid lines, weighted towards the root.
_ACID_NOTES = (0, 0, 0, 0, 3, 5, 7, 10, 12, 12, -2)

# Per kit layer: (sound, pitch, hits per bar, rotation, pan, gain). Pitch is
# semitones for drums and Hz for modal materials.
_KIT_LAYERS: dict[str, tuple[tuple[str, float, int, int, float, float], ...]] = {
    "drums": (
        ("kick", 0.0, 4, 0, 0.0, 1.0),
        ("snare", 2.0, 2, 4, 0.1, 0.5),
        ("hihat", 0.0, 7, 2, -0.35, 0.3),
        ("hihat", 7.0, 5, 1, 0.45, 0.2),
    ),
    "wood": (
        ("wood", 330.0, 5, 0, -0.3, 0.9),
        ("wood", 495.0, 3, 2, 0.4, 0.8),
        ("wood", 740.0, 7, 1, 0.1, 0.5),
        ("hihat", 5.0, 4, 2, -0.5, 0.2),
    ),
    "metal": (
        ("bar", 392.0, 5, 0, -0.4, 0.8),
        ("bar", 587.0, 3, 3, 0.4, 0.7),
        ("bell", 294.0, 2, 6, 0.0, 0.7),
        ("hihat", 0.0, 7, 1, 0.5, 0.2),
    ),
    "glass": (
        ("glass", 523.0, 5, 0, -0.5, 0.8),
        ("glass", 784.0, 3, 2, 0.5, 0.7),
        ("glass", 1175.0, 4, 3, 0.2, 0.4),
        ("wood", 262.0, 3, 0, 0.0, 0.6),
    ),
}


def _sweep_lowpass(
    signal: np.ndarray, cutoffs: np.ndarray, resonance: np.ndarray, sample_rate: int
) -> np.ndarray:
    """Run a 24 dB/octave lowpass whose cutoff and Q change per control block.

    Args:
        signal: Mono input.
        cutoffs: Cutoff in Hz per _CONTROL_BLOCK samples.
        resonance: Q of the resonant stage per block.
        sample_rate: Sample rate in Hz.

    Returns:
        Float64 filtered signal.
    """
    # Lazy import keeps scipy off the package's default import path.
    from scipy.signal import sosfilt  # type: ignore[import-untyped]

    omega = 2.0 * np.pi * np.clip(cutoffs, 20.0, 0.45 * sample_rate) / sample_rate
    cos_w = np.cos(omega)
    sections = np.zeros((len(cutoffs), 2, 6))
    # Only one stage resonates, so the peak stays musical at high Q.
    for stage, q in enumerate((np.full(len(cutoffs), 0.6), resonance)):
        alpha = np.sin(omega) / (2.0 * q)
        a0 = 1.0 + alpha
        sections[:, stage, 0] = (1.0 - cos_w) / 2.0 / a0
        sections[:, stage, 1] = (1.0 - cos_w) / a0
        sections[:, stage, 2] = (1.0 - cos_w) / 2.0 / a0
        sections[:, stage, 3] = 1.0
        sections[:, stage, 4] = -2.0 * cos_w / a0
        sections[:, stage, 5] = (1.0 - alpha) / a0
    out = np.empty(len(signal))
    state = np.zeros((2, 2))
    for index, start in enumerate(range(0, len(signal), _CONTROL_BLOCK)):
        chunk = signal[start : start + _CONTROL_BLOCK]
        out[start : start + len(chunk)], state = sosfilt(
            sections[index], chunk, zi=state
        )
        # Rests would otherwise decay the state into slow denormals.
        state[np.abs(state) < 1e-15] = 0.0
    return out


def _smooth_loop(values: np.ndarray, width: int) -> np.ndarray:
    """Box-average a looping control signal over ``width`` samples."""
    width = min(max(1, width), len(values))
    padded = np.concatenate((values[len(values) - width :], values))
    integral = np.concatenate(([0.0], np.cumsum(padded)))
    return ((integral[width:] - integral[:-width]) / width)[1:]


def generate_dub(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    freq: float = 110.0,
    voicing: str = "min9",
    rhythm: str = "offbeat",
    bpm: float = 122.0,
    cutoff: float = 500.0,
    env: float = 2.0,
    resonance: float = 1.5,
    decay: float = 0.25,
    detune: float = 12.0,
    hiss: float = 0.1,
    variation: float = 0.4,
    amplitude: float = 0.8,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate dry dub-techno chord stabs through a closing lowpass filter.

    Args:
        duration_seconds: Length of the audio in seconds.
        sample_rate: Sample rate in Hz.
        freq: Chord root in Hz.
        voicing: Key of CHORD_VOICINGS.
        rhythm: One of DUB_RHYTHMS. "single" plays one stab at the start and
            does not wrap its tail.
        bpm: Tempo in beats per minute.
        cutoff: Resting filter cutoff in Hz.
        env: How far the filter opens above ``cutoff``, in octaves.
        resonance: Filter Q.
        decay: Stab decay time constant in seconds.
        detune: Spread between the two oscillators per note, in cents.
        hiss: Level of the noise layer 0–1.
        variation: Per-stab variation in level and filter opening 0–1.
        amplitude: Peak amplitude (0–1).
        seed: Optional RNG seed for reproducible output.
        stereo: Send the two detuned oscillators to opposite sides.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    if voicing not in CHORD_VOICINGS:
        raise ValueError(f"Unknown voicing: {voicing!r}")
    if rhythm not in DUB_RHYTHMS:
        raise ValueError(f"Unknown dub rhythm: {rhythm!r}")
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    hit_n = max(_CONTROL_BLOCK, int(6.0 * decay * sample_rate))
    t = np.arange(hit_n) / sample_rate

    notes = CHORD_VOICINGS[voicing]
    phases = rng.uniform(0.0, 1.0, (2, len(notes)))
    noise = rng.uniform(-1.0, 1.0, (2, hit_n))
    sides = np.zeros((2, hit_n))
    for side, cents in enumerate((-detune / 2.0, detune / 2.0)):
        for index, semitones in enumerate(notes):
            step = freq * 2.0 ** (semitones / 12.0 + cents / 1200.0) / sample_rate
            cycles = step * np.arange(hit_n) + phases[side, index]
            sides[side] += _blep_saw(cycles, step)
        sides[side] = sides[side] / len(notes) + 0.5 * hiss * noise[side]
    layers = sides if stereo else sides.sum(axis=0, keepdims=True)

    amp = np.minimum(t / 0.003, 1.0) * np.exp(-t / decay)
    # Fade the last stretch so the truncated tail ends at exactly zero.
    amp *= np.minimum((hit_n - np.arange(hit_n)) / (0.2 * hit_n), 1.0)
    block_t = np.arange(0, hit_n, _CONTROL_BLOCK) / sample_rate

    if rhythm == "single":
        onsets = np.zeros(1, dtype=int)
    else:
        grid = _step_onsets(num_samples, sample_rate, bpm)
        steps = np.arange(len(grid)) % _STEPS_PER_BAR
        onsets = grid[np.isin(steps, _DUB_STEPS[rhythm])]

    # A round-robin of variants, like a sampler, keeps long loops cheap.
    levels = 1.0 - 0.5 * variation * rng.uniform(0.0, 1.0, _DUB_VARIANTS)
    openings = env * (1.0 - variation * rng.uniform(0.0, 0.7, _DUB_VARIANTS))
    buffer = _new_buffer(num_samples, stereo)
    place = _add_event if rhythm == "single" else _add_wrapped
    for variant in range(min(_DUB_VARIANTS, len(onsets))):
        cutoffs = cutoff * 2.0 ** (openings[variant] * np.exp(-block_t / (0.6 * decay)))
        q = np.full(len(cutoffs), resonance)
        for layer_index, layer in enumerate(layers):
            hit = levels[variant] * amp * _sweep_lowpass(layer, cutoffs, q, sample_rate)
            pan = 0.7 * (2 * layer_index - 1) if stereo else 0.0
            for onset in onsets[variant::_DUB_VARIANTS]:
                place(buffer, int(onset), hit, pan)
    return _normalize(buffer, amplitude)


def generate_acid(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    freq: float = 55.0,
    bpm: float = 122.0,
    density: float = 0.7,
    slide: float = 0.25,
    accent: float = 0.3,
    cutoff: float = 300.0,
    resonance: float = 8.0,
    env: float = 2.5,
    decay: float = 0.2,
    motion: float = 0.3,
    square: float = 0.0,
    amplitude: float = 0.8,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate a seeded one-bar acid bassline with slides and accents.

    The seed picks the pattern, which repeats every bar while the filter
    drifts once around the whole clip. Stereo duplicates the mono line.

    Args:
        duration_seconds: Length of the audio in seconds.
        sample_rate: Sample rate in Hz.
        freq: Root note in Hz.
        bpm: Tempo in beats per minute.
        density: Chance that a step plays 0–1; the first always does.
        slide: Chance that a step glides into the next one 0–1.
        accent: Chance that a step is accented 0–1.
        cutoff: Resting filter cutoff in Hz.
        resonance: Filter Q.
        env: Filter envelope depth in octaves.
        decay: Filter envelope time constant in seconds.
        motion: Depth of the clip-long filter drift 0–1.
        square: Blend from saw (0) to square (1).
        amplitude: Peak amplitude (0–1).
        seed: Optional RNG seed for the pattern.
        stereo: Duplicate the line on both channels.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    # Uniform draws compared with the controls, so turning one knob adds or
    # removes steps instead of rerolling the whole pattern.
    play_draw, slide_draw, accent_draw = rng.uniform(0.0, 1.0, (3, _STEPS_PER_BAR))
    note_draw = rng.integers(0, len(_ACID_NOTES), _STEPS_PER_BAR)
    drift_phase = rng.uniform(0.0, 2.0 * np.pi)
    play_draw[0] = -1.0
    note_draw[0] = 0

    onsets = _step_onsets(num_samples, sample_rate, bpm)
    count = len(onsets)
    steps = np.arange(count) % _STEPS_PER_BAR
    plays = play_draw[steps] < density
    plays[0] = True
    pitches = np.array(_ACID_NOTES, dtype=float)[note_draw[steps]]
    accents = accent_draw[steps] < accent
    # A slide needs a note to land on.
    slides = (slide_draw[steps] < slide) & plays & np.roll(plays, -1)
    tied = np.roll(slides, 1)

    lengths = np.diff(np.append(onsets, num_samples))
    step_of = np.repeat(np.arange(count), lengths)
    age = (np.arange(num_samples) - onsets[step_of]) / sample_rate
    glide = np.where(tied, np.roll(pitches, 1) - pitches, 0.0)
    semitones = pitches[step_of] + glide[step_of] * np.exp(-age / 0.025)
    increments = freq * 2.0 ** (semitones / 12.0) / sample_rate
    # Nudge the tuning so the oscillator completes whole cycles per clip.
    total = float(np.sum(increments))
    increments *= max(1.0, round(total)) / total
    cycles = np.cumsum(increments)
    saw = _blep_saw(cycles, increments)
    # The difference of two saws half a cycle apart is a square.
    pulse = saw - _blep_saw(cycles + 0.5, increments)
    wave = (1.0 - square) * saw + square * pulse

    step_seconds = 15.0 / bpm
    held = slides[step_of] | (age < 0.6 * step_seconds)
    level = np.where(accents, 1.0, 0.65)
    gate = (plays[step_of] & held) * level[step_of]

    # Tied steps keep the filter envelope of the note they slid from. Two
    # laps let a tie on the first step reach back into the last one.
    trigger = 0
    trigger_starts = np.zeros(2 * count, dtype=int)
    for index in range(2 * count):
        if plays[index % count] and not tied[index % count]:
            trigger = onsets[index % count] + num_samples * (index // count)
        trigger_starts[index] = trigger
    # Run in on the clip's own tail so the filter state closes the loop.
    lead = min(num_samples, sample_rate // 2)
    blocks = np.arange(-lead, num_samples, _CONTROL_BLOCK) % num_samples
    block_steps = step_of[blocks]
    since = (blocks + num_samples - trigger_starts[count + block_steps]) / sample_rate
    emphasis = accents[block_steps]
    drift = 1.5 * motion * np.sin(2.0 * np.pi * blocks / num_samples + drift_phase)
    opening = env * np.exp(-since / decay) * np.where(emphasis, 1.3, 1.0)
    settled = _sweep_lowpass(
        np.concatenate((wave[num_samples - lead :], wave)),
        cutoff * 2.0 ** (opening + drift),
        resonance * np.where(emphasis, 1.4, 1.0),
        sample_rate,
    )[lead:]
    line = settled * _smooth_loop(gate, int(0.004 * sample_rate))
    line = np.tanh(1.5 * line)
    mono = _normalize(line, amplitude)
    return np.column_stack((mono, mono)) if stereo else mono


def generate_rumble(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    bpm: float = 128.0,
    tune: float = 0.0,
    kick: float = 1.0,
    rumble: float = 0.6,
    decay: float = 0.4,
    tone: float = 110.0,
    drive: float = 0.4,
    groove: float = 0.4,
    amplitude: float = 0.9,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate a four-on-the-floor kick with a rolling low rumble.

    The rumble is synthesised directly, without a reverb: 16th-note pulses
    of tuned sine and low noise, ducked under each kick, saturated, and
    lowpassed. It stays mono, and stereo duplicates it.

    Args:
        duration_seconds: Length of the audio in seconds.
        sample_rate: Sample rate in Hz.
        bpm: Tempo in beats per minute.
        tune: Pitch offset in semitones for kick and rumble.
        kick: Kick level 0–1; 0 leaves the rumble alone for layering.
        rumble: Rumble level 0–1.
        decay: Kick tail and rumble pulse length 0–1.
        tone: Rumble lowpass corner in Hz.
        drive: Rumble saturation 0–1.
        groove: Level variation between the 16th-note pulses 0–1.
        amplitude: Peak amplitude (0–1).
        seed: Optional RNG seed for reproducible output.
        stereo: Duplicate the mono result on both channels.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    kick_seed = int(rng.integers(0, 2**31))
    accents = 1.0 - groove * rng.uniform(0.0, 0.8, _STEPS_PER_BAR)
    phases = rng.uniform(0.0, 2.0 * np.pi, num_samples // 2 + 1)
    onsets = _step_onsets(num_samples, sample_rate, bpm)

    freqs = np.fft.rfftfreq(num_samples, 1.0 / sample_rate)
    lowpass = 1.0 / (1.0 + (freqs / tone) ** 6)
    band = lowpass * (freqs >= 25.0)
    noise = np.fft.irfft(band * np.exp(1j * phases), n=num_samples)
    noise /= max(float(np.max(np.abs(noise))), 1e-12)

    pulse_n = max(8, int((0.08 + 0.25 * decay) * 4.0 * sample_rate))
    t = np.arange(pulse_n) / sample_rate
    envelope = np.minimum(t / 0.012, 1.0) * np.exp(-t / (0.08 + 0.25 * decay))
    body_freq = 50.0 * 2.0 ** (tune / 12.0)
    sine = envelope * np.sin(2.0 * np.pi * body_freq * t)
    tail = np.zeros(num_samples)
    swell = np.zeros(num_samples)
    for index, onset in enumerate(onsets):
        if index % 4 == 0:
            continue  # the kick owns the beat
        level = accents[index % _STEPS_PER_BAR]
        _add_wrapped(tail, int(onset), level * sine)
        _add_wrapped(swell, int(onset), level * envelope)
    tail += swell * noise
    gain = 1.0 + 6.0 * drive
    tail = np.tanh(gain * tail) / np.tanh(gain)

    beats = onsets[::4]
    duck = np.ones(num_samples)
    since = np.arange(num_samples) - np.repeat(
        beats, np.diff(np.append(beats, num_samples))
    )
    duck -= np.exp(-((since / (0.09 * sample_rate)) ** 2))
    # Filtering last removes the harmonics the saturation added.
    tail = np.fft.irfft(np.fft.rfft(tail * duck) * band, n=num_samples)
    peak = float(np.max(np.abs(tail)))
    out = 0.8 * rumble * tail / peak if peak > 0 else tail

    if kick > 0:
        hit = generate_drum(
            min(1.0, max(0.05, duration_seconds)),
            sample_rate,
            drum_type="kick",
            tune=tune,
            decay=decay,
            amplitude=1.0,
            seed=kick_seed,
        ).astype(np.float64)
        fade = np.minimum((len(hit) - np.arange(len(hit))) / (0.1 * len(hit)), 1.0)
        for onset in beats:
            _add_wrapped(out, int(onset), kick * hit * fade)
    mono = _normalize(out, amplitude)
    return np.column_stack((mono, mono)) if stereo else mono


def _euclidean(hits: int, steps: int = _STEPS_PER_BAR) -> np.ndarray:
    """Spread ``hits`` as evenly as possible over ``steps``, starting on 0."""
    return (np.arange(steps) * hits) % steps < hits


def generate_euclid(
    duration_seconds: float,
    sample_rate: int = 44100,
    *,
    kit: str = "wood",
    bpm: float = 122.0,
    density: float = 0.5,
    swing: float = 0.2,
    evolve: float = 0.3,
    humanize: float = 0.4,
    tune: float = 0.0,
    decay: float = 0.3,
    amplitude: float = 0.8,
    seed: int | None = None,
    stereo: bool = False,
) -> np.ndarray:
    """Generate a euclidean percussion loop from the drum and modal voices.

    Each kit has four layers, and each layer spreads its hits evenly over the
    bar from its own starting point. Between bars, layers may rotate by a step
    or drop a hit. The layer that anchors the kit never changes.

    Args:
        duration_seconds: Length of the audio in seconds.
        sample_rate: Sample rate in Hz.
        kit: One of PERC_KITS.
        bpm: Tempo in beats per minute.
        density: How busy the pattern is 0–1; 0.5 is the kit as designed.
        swing: Delay of every second 16th 0–1 (1 = half a step late).
        evolve: Chance per bar that a layer changes 0–1.
        humanize: Random variation in hit level 0–1.
        tune: Pitch offset in semitones.
        decay: Ring time of the hits 0–1.
        amplitude: Peak amplitude (0–1).
        seed: Optional RNG seed for reproducible output.
        stereo: Pan the layers across the field.

    Returns:
        Float32 array of samples in [-1, 1], shape (n,) or (n, 2).
    """
    if kit not in PERC_KITS:
        raise ValueError(f"Unknown percussion kit: {kit!r}")
    num_samples = int(duration_seconds * sample_rate)
    rng = np.random.default_rng(seed)
    onsets = _step_onsets(num_samples, sample_rate, bpm)
    bars = int(np.ceil(len(onsets) / _STEPS_PER_BAR))
    late = swing * 0.5 * 15.0 / bpm * sample_rate
    buffer = _new_buffer(num_samples, stereo)

    for index, layer in enumerate(_KIT_LAYERS[kit]):
        sound, pitch, base_hits, rotation, pan, gain = layer
        voice_seed = int(rng.integers(0, 2**31))
        change = rng.uniform(0.0, 1.0, bars)
        action = rng.integers(0, 3, bars)
        dropped = rng.integers(0, _STEPS_PER_BAR, bars)
        velocity = 1.0 - humanize * rng.uniform(0.0, 0.7, len(onsets))

        if sound in ("kick", "snare", "hihat"):
            hit = generate_drum(
                1.0,
                sample_rate,
                drum_type=sound,
                tune=tune + pitch,
                decay=decay,
                amplitude=1.0,
                seed=voice_seed,
            )
        else:
            hit = generate_modal(
                1.5,
                sample_rate,
                freq=pitch * 2.0 ** (tune / 12.0),
                material=sound,
                decay=decay,
                amplitude=1.0,
                seed=voice_seed,
            )
        fade = np.minimum((len(hit) - np.arange(len(hit))) / (0.1 * len(hit)), 1.0)
        hit = hit * fade

        anchor = index == 0
        hits = (
            base_hits if anchor and kit == "drums" else round(2 * density * base_hits)
        )
        pattern = _euclidean(min(max(hits, 1), _STEPS_PER_BAR))
        for bar in range(bars):
            shift = rotation
            bar_pattern = pattern
            if not anchor and change[bar] < evolve:
                if action[bar] == 2:
                    bar_pattern = pattern.copy()
                    struck = np.flatnonzero(pattern)
                    bar_pattern[struck[dropped[bar] % len(struck)]] = False
                else:
                    shift += 1 if action[bar] == 0 else -1
            for step in np.flatnonzero(np.roll(bar_pattern, shift)):
                position = bar * _STEPS_PER_BAR + int(step)
                if position >= len(onsets):
                    break
                start = int(onsets[position] + (late if step % 2 else 0.0))
                _add_wrapped(buffer, start, gain * velocity[position] * hit, pan)
    return _normalize(buffer, amplitude)
