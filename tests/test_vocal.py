"""Tests for the vocal generators: glottal source and formant synthesis."""

import numpy as np
import pytest

import sound_generator as generate
from sound_generator.dsp import VOWEL_FORMANTS
from sound_generator.vocal import _box_smooth, _syllables
from tests.helpers import spectrum

SAMPLE_RATE = 8000


def _peak_in(samples: np.ndarray, low: float, high: float) -> float:
    freqs, mag = spectrum(samples, SAMPLE_RATE)
    window = (freqs >= low) & (freqs <= high)
    return float(freqs[window][np.argmax(mag[window])])


def _band_energy(samples: np.ndarray, low: float, high: float) -> float:
    freqs, mag = spectrum(samples, SAMPLE_RATE)
    return float(np.sum(mag[(freqs >= low) & (freqs <= high)] ** 2))


def _zero_crossing_rate(samples: np.ndarray) -> float:
    return float(np.mean(np.diff(np.sign(samples)) != 0))


@pytest.mark.parametrize("vowel", ["a", "e", "i", "o", "u"])
def test_formants_land_on_the_table(vowel: str) -> None:
    # A noise source has a continuous spectrum, so the formant envelope shows
    # up directly as peaks; a voiced source only has energy at harmonics.
    samples = generate.generate_vocal(
        2.0, SAMPLE_RATE, vowels=vowel, breath=1.0, seed=1
    )
    f1, f2 = (formant[0] for formant in VOWEL_FORMANTS["tenor"][vowel][:2])
    split = (f1 + f2) / 2.0
    # Formants are broad resonances, not partials — allow a wide window.
    assert _peak_in(samples, 150.0, split) == pytest.approx(f1, rel=0.15)
    assert _peak_in(samples, split, 2400.0) == pytest.approx(f2, rel=0.2)


def test_vowels_are_spectrally_distinct() -> None:
    def f2_energy(vowel: str) -> float:
        samples = generate.generate_vocal(
            1.0, SAMPLE_RATE, vowels=vowel, breath=1.0, seed=1
        )
        return _band_energy(samples, 1500.0, 2200.0) / _band_energy(
            samples, 400.0, 900.0
        )

    # "i" has a high F2 and "u" a very low one — the classic vowel extremes.
    assert f2_energy("i") > 10.0 * f2_energy("u")


def test_formant_shift_scales_the_tract() -> None:
    def f1(shift: float) -> float:
        samples = generate.generate_vocal(
            2.0, SAMPLE_RATE, vowels="o", breath=1.0, formant_shift=shift, seed=1
        )
        return _peak_in(samples, 100.0, 1400.0)

    assert f1(12.0) == pytest.approx(2.0 * f1(0.0), rel=0.15)
    assert f1(-12.0) == pytest.approx(0.5 * f1(0.0), rel=0.15)


def test_vowel_sequence_morphs_across_the_clip() -> None:
    samples = generate.generate_vocal(
        2.0, SAMPLE_RATE, vowels="i u", breath=1.0, seed=1
    )
    quarter = len(samples) // 4
    # F2 falls from ~1870 Hz ("i") to ~600 Hz ("u") across the clip, so the
    # high band empties out while the low band fills up.
    assert _peak_in(samples[:quarter], 900.0, 2400.0) > 1500.0
    assert _peak_in(samples[-quarter:], 400.0, 900.0) < 800.0
    assert _band_energy(samples[:quarter], 1500.0, 2200.0) > 10.0 * _band_energy(
        samples[-quarter:], 1500.0, 2200.0
    )


def test_single_vowel_holds_steady() -> None:
    samples = generate.generate_vocal(2.0, SAMPLE_RATE, vowels="a", breath=1.0, seed=1)
    quarter = len(samples) // 4
    assert _peak_in(samples[:quarter], 150.0, 900.0) == pytest.approx(
        _peak_in(samples[-quarter:], 150.0, 900.0), rel=0.15
    )


def test_breath_replaces_voice_with_hiss() -> None:
    voiced = generate.generate_vocal(1.0, SAMPLE_RATE, breath=0.0, jitter=0.0, seed=1)
    whisper = generate.generate_vocal(1.0, SAMPLE_RATE, breath=1.0, jitter=0.0, seed=1)
    assert _zero_crossing_rate(whisper) > 2.0 * _zero_crossing_rate(voiced)


def test_vibrato_smears_the_fundamental() -> None:
    def peak_sharpness(depth: float) -> float:
        samples = generate.generate_vocal(
            2.0,
            SAMPLE_RATE,
            freq=200.0,
            vowels="a",
            vibrato_depth=depth,
            jitter=0.0,
            breath=0.0,
            seed=1,
        )
        _, mag = spectrum(samples, SAMPLE_RATE)
        return float(np.max(mag) / np.sum(mag))

    assert peak_sharpness(2.0) < peak_sharpness(0.0)


def test_unison_voices_thicken_without_clipping() -> None:
    stacked = generate.generate_vocal(1.0, SAMPLE_RATE, voices=6, detune=40.0, seed=1)
    single = generate.generate_vocal(1.0, SAMPLE_RATE, voices=1, seed=1)
    assert not np.array_equal(stacked, single)
    assert float(np.max(np.abs(stacked))) <= 1.0


def test_skips_formants_above_nyquist() -> None:
    # Soprano's F5 sits at 4950 Hz, well above Nyquist at this sample rate.
    samples = generate.generate_vocal(0.5, SAMPLE_RATE, voice="soprano", seed=1)
    assert samples.shape == (int(0.5 * SAMPLE_RATE),)
    assert np.all(np.isfinite(samples))
    assert float(np.max(np.abs(samples))) <= 1.0


def test_rejects_unknown_vowel() -> None:
    with pytest.raises(ValueError, match="vowel"):
        generate.generate_vocal(0.5, SAMPLE_RATE, vowels="a x")


def test_rejects_empty_vowel_sequence() -> None:
    with pytest.raises(ValueError, match="vowel"):
        generate.generate_vocal(0.5, SAMPLE_RATE, vowels="   ")


def test_rejects_unknown_voice_type() -> None:
    with pytest.raises(ValueError, match="voice type"):
        generate.generate_vocal(0.5, SAMPLE_RATE, voice="baritone")


@pytest.mark.parametrize("vowel", ["a", "e", "i", "o", "u"])
def test_choir_formants_land_on_the_table(vowel: str) -> None:
    samples = generate.generate_choir(
        2.0, SAMPLE_RATE, vowels=vowel, breath=1.0, seed=1
    )
    f1, f2 = (formant[0] for formant in VOWEL_FORMANTS["alto"][vowel][:2])
    split = (f1 + f2) / 2.0
    assert _peak_in(samples, 150.0, split) == pytest.approx(f1, rel=0.15)
    assert _peak_in(samples, split, 2600.0) == pytest.approx(f2, rel=0.2)


def test_choir_vowel_sequence_morphs() -> None:
    samples = generate.generate_choir(2.0, SAMPLE_RATE, vowels="i u", seed=1)
    quarter = len(samples) // 4
    assert _band_energy(samples[:quarter], 1400.0, 2000.0) > 10.0 * _band_energy(
        samples[-quarter:], 1400.0, 2000.0
    )


def test_choir_drift_detunes_the_stack() -> None:
    straight = generate.generate_choir(1.0, SAMPLE_RATE, drift=0.0, seed=1)
    wandering = generate.generate_choir(1.0, SAMPLE_RATE, drift=1.0, seed=1)
    assert not np.array_equal(straight, wandering)


def test_choir_narrow_bandwidth_rings_longer() -> None:
    def sustain(bandwidth: float) -> float:
        samples = generate.generate_choir(
            1.0, SAMPLE_RATE, freq=60.0, bandwidth=bandwidth, breath=0.0, seed=1
        )
        # Between widely spaced glottal pulses, a narrow formant is still
        # ringing where a wide one has already died away.
        return float(np.mean(np.abs(samples)))

    assert sustain(0.5) > sustain(2.0)


def test_choir_cost_is_independent_of_stack_size() -> None:
    small = generate.generate_choir(0.5, SAMPLE_RATE, voices=2, seed=1)
    large = generate.generate_choir(0.5, SAMPLE_RATE, voices=16, seed=1)
    assert not np.array_equal(small, large)
    assert float(np.max(np.abs(large))) <= 1.0


def test_choir_breath_replaces_pitch_with_hiss() -> None:
    def harmonic_comb(breath: float) -> float:
        samples = generate.generate_choir(
            1.0,
            SAMPLE_RATE,
            freq=200.0,  # lands on exact 1 Hz FFT bins over a 1 s window
            voices=2,
            detune=0.0,
            drift=0.0,
            breath=breath,
            seed=1,
        )
        mag = np.abs(np.fft.rfft(samples))
        harmonics = np.arange(200, 3600, 200)
        return float(np.mean(mag[harmonics]) / np.mean(mag[harmonics + 100]))

    # Glottal pulses build a harmonic comb; hiss fills the gaps between the
    # teeth. Brightness is the wrong measure here — the noise goes through
    # the same formant grains, so both layers share a spectral envelope.
    assert harmonic_comb(0.0) > 5.0
    assert harmonic_comb(1.0) < 3.0


def test_choir_skips_formants_above_nyquist() -> None:
    samples = generate.generate_choir(0.5, SAMPLE_RATE, voice="soprano", seed=1)
    assert samples.shape == (int(0.5 * SAMPLE_RATE),)
    assert np.all(np.isfinite(samples))
    assert float(np.max(np.abs(samples))) <= 1.0


def test_choir_rejects_unknown_vowel() -> None:
    with pytest.raises(ValueError, match="vowel"):
        generate.generate_choir(0.5, SAMPLE_RATE, vowels="ah")


def test_choir_rejects_unknown_voice_type() -> None:
    with pytest.raises(ValueError, match="voice type"):
        generate.generate_choir(0.5, SAMPLE_RATE, voice="baritone")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ba", (("plosive", "a", None),)),
        ("as", ((None, "a", "fricative"),)),
        ("moon", (("nasal", "o", "nasal"),)),  # a vowel run is one nucleus
        ("HELLO!", (("fricative", "e", None), ("liquid", "o", None))),
    ],
)
def test_syllable_split(text: str, expected: tuple[object, ...]) -> None:
    spoken = tuple(s for s in _syllables(text) if s[1] is not None)
    assert spoken == expected


def test_syllables_end_with_a_word_gap() -> None:
    assert _syllables("hi there")[-1] == (None, None, None)


def test_talk_rejects_text_without_vowels() -> None:
    with pytest.raises(ValueError, match="pronounceable"):
        generate.generate_talk(0.5, SAMPLE_RATE, text="hmm shh!")


def test_talk_rejects_unknown_voice_type() -> None:
    with pytest.raises(ValueError, match="voice type"):
        generate.generate_talk(0.5, SAMPLE_RATE, voice="baritone")


def _syllable_onsets(samples: np.ndarray) -> int:
    envelope = _box_smooth(np.abs(samples), 200)
    loud = envelope > envelope.mean()
    return int(np.sum(np.diff(loud.astype(np.int8)) > 0))


def test_talk_rate_sets_the_syllable_count() -> None:
    def onsets(rate: float) -> int:
        return _syllable_onsets(
            generate.generate_talk(4.0, SAMPLE_RATE, text="ba da ga", rate=rate, seed=1)
        )

    assert onsets(2.0) < onsets(4.0) < onsets(8.0)


def test_talk_text_changes_the_babble() -> None:
    one = generate.generate_talk(2.0, SAMPLE_RATE, text="hello world", seed=1)
    other = generate.generate_talk(2.0, SAMPLE_RATE, text="sassafras", seed=1)
    assert not np.array_equal(one, other)


def test_talk_consonants_add_noise_and_silence() -> None:
    # Bare vowels are continuously voiced; consonants punch gaps (plosive
    # closures) and hiss (fricatives) into the stream.
    vowels_only = generate.generate_talk(
        3.0, SAMPLE_RATE, text="pasta fest", consonants=0.0, seed=1
    )
    spoken = generate.generate_talk(
        3.0, SAMPLE_RATE, text="pasta fest", consonants=1.0, seed=1
    )

    def quiet(samples: np.ndarray) -> float:
        return float(np.mean(np.abs(samples) < 0.02))

    assert quiet(spoken) > quiet(vowels_only)


def test_talk_contour_bends_the_pitch() -> None:
    def drift(contour: float) -> float:
        samples = generate.generate_talk(
            2.0,
            SAMPLE_RATE,
            text="lalala",
            consonants=0.0,
            jitter=0.0,
            contour=contour,
            seed=1,
        )
        third = len(samples) // 3
        return _peak_in(samples[-third:], 60.0, 400.0) - _peak_in(
            samples[:third], 60.0, 400.0
        )

    assert drift(12.0) < 0.0  # a statement falls
    assert drift(-12.0) > 0.0  # a question rises


def test_talk_skips_formants_above_nyquist() -> None:
    samples = generate.generate_talk(0.5, SAMPLE_RATE, voice="soprano", seed=1)
    assert samples.shape == (int(0.5 * SAMPLE_RATE),)
    assert np.all(np.isfinite(samples))
    assert float(np.max(np.abs(samples))) <= 1.0
