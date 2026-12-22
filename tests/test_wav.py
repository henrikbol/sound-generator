"""Tests for WAV file writing."""

import wave

import numpy as np
import pytest

import sound_generator as generate

SAMPLE_RATE = 8000


def test_write_wav_round_trip(tmp_path) -> None:
    samples = generate.generate_fm(0.5, SAMPLE_RATE)
    path = tmp_path / "out.wav"
    generate.write_wav(str(path), samples, SAMPLE_RATE)
    with wave.open(str(path)) as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 3
        assert wav_file.getframerate() == SAMPLE_RATE
        assert wav_file.getnframes() == len(samples)


def test_write_wav_stereo_round_trip(tmp_path) -> None:
    samples = generate.generate_fm(0.5, SAMPLE_RATE, stereo=True)
    path = tmp_path / "stereo.wav"
    generate.write_wav(str(path), samples, SAMPLE_RATE)
    with wave.open(str(path)) as wav_file:
        assert wav_file.getnchannels() == 2
        assert wav_file.getframerate() == SAMPLE_RATE
        assert wav_file.getnframes() == len(samples)
    interleaved, _ = generate.read_wav(str(path))
    assert not np.array_equal(interleaved[:, 0], interleaved[:, 1])


@pytest.mark.parametrize("stereo", [False, True])
def test_read_wav_recovers_24_bit_precision(tmp_path, stereo: bool) -> None:
    samples = generate.generate_fm(0.25, SAMPLE_RATE, stereo=stereo)
    path = tmp_path / "out.wav"
    generate.write_wav(str(path), samples, SAMPLE_RATE)
    loaded, sample_rate = generate.read_wav(str(path))
    assert sample_rate == SAMPLE_RATE
    assert loaded.shape == samples.shape
    assert np.max(np.abs(loaded - samples)) < 1e-6


def test_read_wav_accepts_16_bit(tmp_path) -> None:
    path = tmp_path / "old.wav"
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(np.array([0, 16384, -32768], dtype="<i2").tobytes())
    loaded, _ = generate.read_wav(str(path))
    assert loaded.tolist() == [0.0, 0.5, -1.0]


def test_read_wav_rejects_garbage(tmp_path) -> None:
    path = tmp_path / "bad.wav"
    path.write_bytes(b"not a wav")
    with pytest.raises(ValueError, match="WAV"):
        generate.read_wav(str(path))
