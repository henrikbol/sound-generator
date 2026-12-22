"""Tests for the looping ambient beds."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

import sound_generator as generate
from tests.helpers import spectral_centroid, spectrum

SAMPLE_RATE = 16000

BEDS = [
    pytest.param(generate.generate_drone, id="drone"),
    pytest.param(generate.generate_room, id="room"),
    pytest.param(partial(generate.generate_weather, kind="rain"), id="rain"),
    pytest.param(partial(generate.generate_weather, kind="wind"), id="wind"),
    pytest.param(partial(generate.generate_weather, kind="water"), id="water"),
    pytest.param(partial(generate.generate_modal, bow=1.0), id="bowed"),
]


@pytest.mark.parametrize("gen", BEDS)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bed_loops_without_a_seam(gen: Callable[..., np.ndarray], seed: int) -> None:
    samples = gen(3.0, SAMPLE_RATE, seed=seed).astype(np.float64)
    wrapped = np.abs(np.diff(np.concatenate((samples[-3:], samples[:3])), 2))
    assert wrapped.max() <= np.max(np.abs(np.diff(samples, 2)))
    jump = abs(samples[0] - samples[-1])
    assert jump <= np.percentile(np.abs(np.diff(samples)), 99.9) * 1.5


def test_drone_plays_the_chord() -> None:
    samples = generate.generate_drone(
        4.0, SAMPLE_RATE, freq=110.0, voicing="fifth", width=3.0, sub=0, air=0, seed=1
    )
    freqs, mag = spectrum(samples, SAMPLE_RATE)
    for semitones in generate.CHORD_VOICINGS["fifth"]:
        note = 110.0 * 2 ** (semitones / 12)
        near = mag[np.abs(freqs - note) < 3.0].max()
        between = mag[np.abs(freqs - note * 1.12) < 3.0].max()
        assert near > 20.0 * between


def test_drone_brightness_opens_the_spectrum() -> None:
    dark, bright = (
        spectral_centroid(
            generate.generate_drone(2.0, SAMPLE_RATE, brightness=b, seed=1), SAMPLE_RATE
        )
        for b in (0.0, 1.0)
    )
    assert bright > 1.5 * dark


def test_drone_bass_survives_mono() -> None:
    stereo = generate.generate_drone(4.0, SAMPLE_RATE, seed=1, stereo=True)
    spectra = np.fft.rfft(stereo, axis=0)
    freqs = np.fft.rfftfreq(len(stereo), 1 / SAMPLE_RATE)
    low = spectra[(freqs > 30) & (freqs < 80)]
    kept = np.sum(np.abs(low.mean(axis=1)) ** 2) / np.mean(np.sum(np.abs(low) ** 2, 0))
    assert kept > 0.95


def test_freeze_keeps_and_transposes_pitch() -> None:
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    source = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    for transpose, expected in ((0.0, 440.0), (-12.0, 220.0)):
        samples = generate.generate_freeze(
            2.0,
            SAMPLE_RATE,
            source=source,
            source_rate=SAMPLE_RATE,
            transpose=transpose,
            seed=1,
        )
        freqs, mag = spectrum(samples, SAMPLE_RATE)
        assert freqs[np.argmax(mag)] == pytest.approx(expected, abs=5.0)


def test_freeze_position_picks_the_moment() -> None:
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    source = np.concatenate([np.sin(2 * np.pi * f * t) for f in (300.0, 900.0)])
    peaks = []
    for position in (0.0, 1.0):
        samples = generate.generate_freeze(
            1.0,
            SAMPLE_RATE,
            source=source,
            source_rate=SAMPLE_RATE,
            position=position,
            seed=1,
        )
        freqs, mag = spectrum(samples, SAMPLE_RATE)
        peaks.append(freqs[np.argmax(mag)])
    assert peaks == pytest.approx([300.0, 900.0], abs=8.0)


def test_freeze_survives_silence_and_rejects_empty() -> None:
    silent = generate.generate_freeze(0.5, SAMPLE_RATE, source=np.zeros(4000), seed=1)
    assert np.all(silent == 0.0)
    with pytest.raises(ValueError, match="too short"):
        generate.generate_freeze(0.5, SAMPLE_RATE, source=np.zeros(3))


@pytest.mark.parametrize("hum_freq", [50.0, 60.0])
def test_room_hum_sits_on_the_mains(hum_freq: float) -> None:
    samples = generate.generate_room(
        4.0, SAMPLE_RATE, hiss=0, rumble=0, wow=0, hum=1, hum_freq=hum_freq, seed=1
    )
    freqs, mag = spectrum(samples, SAMPLE_RATE)
    assert freqs[np.argmax(mag)] == pytest.approx(2 * hum_freq, abs=0.5)


@pytest.mark.parametrize("kind", generate.WEATHER_KINDS)
def test_weather_tone_brightens(kind: str) -> None:
    dark, bright = (
        spectral_centroid(
            generate.generate_weather(2.0, SAMPLE_RATE, kind=kind, tone=tone, seed=1),
            SAMPLE_RATE,
        )
        for tone in (0.0, 1.0)
    )
    assert bright > dark


def test_unknown_choices_are_rejected() -> None:
    with pytest.raises(ValueError, match="voicing"):
        generate.generate_drone(0.5, SAMPLE_RATE, voicing="cluster")
    with pytest.raises(ValueError, match="weather"):
        generate.generate_weather(0.5, SAMPLE_RATE, kind="snow")
