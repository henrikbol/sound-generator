"""Tests for the tempo-locked generators."""

from functools import partial

import numpy as np
import pytest

import sound_generator as generate
from tests.helpers import spectral_centroid, spectrum

SAMPLE_RATE = 16000
BPM = 120.0
STEP = int(15.0 / BPM * SAMPLE_RATE)  # samples per 16th
BAR = 2.0  # seconds at 120 BPM


def step_levels(samples: np.ndarray) -> np.ndarray:
    """Return the RMS of each 16th-note step."""
    steps = samples[: len(samples) // STEP * STEP].reshape(-1, STEP)
    return np.sqrt(np.mean(steps.astype(np.float64) ** 2, axis=1))


def test_dub_offbeat_hits_land_between_beats() -> None:
    samples = generate.generate_dub(
        BAR, SAMPLE_RATE, bpm=BPM, rhythm="offbeat", decay=0.05, variation=0, seed=1
    )
    levels = step_levels(samples)
    assert np.all(levels[2::4] > 5.0 * levels[1::4])


def test_dub_tail_wraps_but_one_shot_does_not() -> None:
    dub = partial(generate.generate_dub, bpm=BPM, decay=0.3, seed=1)
    looped = dub(BAR, SAMPLE_RATE, rhythm="offbeat")
    single = dub(0.3, SAMPLE_RATE, rhythm="single")
    assert np.max(np.abs(looped[:STEP])) > 0.05
    assert abs(single[0]) < 0.01


def test_acid_pattern_repeats_each_bar() -> None:
    samples = generate.generate_acid(2 * BAR, SAMPLE_RATE, bpm=BPM, motion=0, seed=3)
    levels = step_levels(samples)
    assert levels[:16] == pytest.approx(levels[16:], rel=0.15, abs=0.02)


def test_acid_density_adds_notes() -> None:
    sparse, full = (
        step_levels(
            generate.generate_acid(BAR, SAMPLE_RATE, bpm=BPM, density=d, seed=1)
        )
        for d in (0.0, 1.0)
    )
    assert np.count_nonzero(sparse > 0.05) == 1
    assert np.count_nonzero(full > 0.05) == 16


@pytest.mark.parametrize("seed", range(5))
def test_acid_loops_without_a_seam(seed: int) -> None:
    samples = generate.generate_acid(
        BAR, SAMPLE_RATE, bpm=BPM, slide=1.0, density=1.0, seed=seed
    ).astype(np.float64)
    assert abs(samples[0] - samples[-1]) <= np.max(np.abs(np.diff(samples)))


def test_rumble_fills_between_kicks_and_stays_low() -> None:
    samples = generate.generate_rumble(BAR, SAMPLE_RATE, bpm=BPM, kick=0.0, seed=1)
    levels = step_levels(samples)
    # The kick's step is ducked; the offbeat after it rolls.
    assert np.all(levels[2::4] > 1.5 * levels[0::4])
    freqs, mag = spectrum(samples, SAMPLE_RATE)
    power = mag**2
    assert power[freqs < 150].sum() > 0.98 * power.sum()


def test_euclid_drums_keep_a_steady_kick() -> None:
    samples = generate.generate_euclid(
        2 * BAR, SAMPLE_RATE, kit="drums", bpm=BPM, evolve=1.0, humanize=0, seed=1
    )
    beats = samples.reshape(-1, 4 * STEP)
    starts = np.max(np.abs(beats[:, : STEP // 2]), axis=1)
    assert starts.min() > 0.6 * starts.max()


def test_euclid_evolve_changes_later_bars() -> None:
    def bars(evolve: float) -> np.ndarray:
        samples = generate.generate_euclid(
            8 * BAR,
            SAMPLE_RATE,
            bpm=BPM,
            evolve=evolve,
            humanize=0,
            decay=0,
            seed=1,
        )
        return samples.reshape(8, -1)

    steady, evolving = bars(0.0), bars(1.0)
    assert np.allclose(steady[1], steady[5], atol=1e-3)
    assert not np.allclose(evolving[1], evolving[5], atol=1e-2)


def test_bowed_modal_sustains() -> None:
    struck, bowed = (
        generate.generate_modal(3.0, SAMPLE_RATE, decay=0.2, bow=bow, seed=1)
        for bow in (0.0, 1.0)
    )
    third = len(struck) // 3

    def late_ratio(samples: np.ndarray) -> float:
        return float(np.std(samples[-third:]) / np.std(samples[:third]))

    assert late_ratio(struck) < 0.05
    assert late_ratio(bowed) > 0.3


def test_dub_envelope_opens_the_filter() -> None:
    closed, opened = (
        spectral_centroid(
            generate.generate_dub(BAR, SAMPLE_RATE, env=env, hiss=0, seed=1),
            SAMPLE_RATE,
        )
        for env in (0.0, 4.0)
    )
    assert opened > 1.3 * closed


def test_unknown_choices_are_rejected() -> None:
    with pytest.raises(ValueError, match="voicing"):
        generate.generate_dub(0.5, SAMPLE_RATE, voicing="cluster")
    with pytest.raises(ValueError, match="rhythm"):
        generate.generate_dub(0.5, SAMPLE_RATE, rhythm="waltz")
    with pytest.raises(ValueError, match="kit"):
        generate.generate_euclid(0.5, SAMPLE_RATE, kit="plastic")
