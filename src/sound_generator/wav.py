"""Encode float sample buffers as 24-bit WAV, and read PCM WAV files back."""

import wave
from io import BytesIO
from pathlib import Path

import numpy as np


def wav_bytes(samples: np.ndarray, sample_rate: int = 44100) -> bytes:
    """Encode a float array in [-1, 1] as 24-bit WAV bytes.

    Channel count is inferred from the array shape: (n,) encodes mono,
    (n, 2) encodes interleaved stereo.

    Args:
        samples: Float audio samples; values outside [-1, 1] are clipped.
        sample_rate: Sample rate in Hz.

    Returns:
        The complete WAV file contents.
    """
    scaled = np.round(np.clip(samples, -1.0, 1.0).astype(np.float64) * 8388607)
    # Little-endian int32 with the top byte dropped is little-endian int24.
    packed = scaled.astype("<i4").reshape(-1, 1).view(np.uint8)[:, :3]
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(2 if samples.ndim == 2 else 1)
        wav_file.setsampwidth(3)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(packed.tobytes())
    return buffer.getvalue()


def write_wav(filename: str, samples: np.ndarray, sample_rate: int = 44100) -> None:
    """Write a float array in [-1, 1] to a 24-bit WAV file.

    Args:
        filename: Output file path.
        samples: Float audio samples, shape (n,) or (n, 2).
        sample_rate: Sample rate in Hz.
    """
    Path(filename).write_bytes(wav_bytes(samples, sample_rate))


def read_wav(filename: str) -> tuple[np.ndarray, int]:
    """Read a 16-, 24-, or 32-bit PCM WAV file.

    Args:
        filename: Input file path.

    Returns:
        Float32 samples in [-1, 1], shape (n,) or (n, channels), and the
        sample rate in Hz.

    Raises:
        ValueError: If the file is not PCM or has an unsupported bit depth.
    """
    try:
        with wave.open(filename, "rb") as wav_file:
            channels = wav_file.getnchannels()
            width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            raw = wav_file.readframes(wav_file.getnframes())
    except (wave.Error, EOFError) as error:
        raise ValueError(f"Not a readable PCM WAV file: {error}") from error
    if width not in (2, 3, 4):
        raise ValueError(f"Unsupported WAV bit depth: {width * 8}")
    data = np.frombuffer(raw, dtype=np.uint8)
    data = data[: len(data) // width * width].reshape(-1, width)
    # Left-justify in 32 bits so every width shares one sign and scale.
    padded = np.zeros((len(data), 4), dtype=np.uint8)
    padded[:, 4 - width :] = data
    samples = (padded.view("<i4")[:, 0] / 2147483648.0).astype(np.float32)
    if channels > 1:
        samples = samples[: len(samples) // channels * channels].reshape(-1, channels)
    return samples, sample_rate
