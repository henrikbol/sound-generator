"""Tests for the tempo and loop-mode options of the generate CLI."""

from pathlib import Path

import pytest

import sound_generator as generate
from sound_generator import cli


def run(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    """Invoke the CLI with the given arguments."""
    monkeypatch.setattr("sys.argv", ["generate", "--sample-rate", "8000", *args])
    cli.main()


@pytest.mark.parametrize("mode", [m for m in generate.LOOP_MODES if m != "freeze"])
def test_loop_mode_writes_whole_bars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    path = tmp_path / "out.wav"
    run(monkeypatch, "--bars", "1", "--bpm", "120", f"--{mode}", "--output", str(path))
    samples, _ = generate.read_wav(str(path))
    assert len(samples) == 16000


def test_freeze_reads_a_wav(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source, path = tmp_path / "in.wav", tmp_path / "out.wav"
    generate.write_wav(str(source), generate.generate_fm(0.5, 8000), 8000)
    run(monkeypatch, "1", "--freeze", "--fz-source", str(source), "--output", str(path))
    assert len(generate.read_wav(str(path))[0]) == 8000


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--acid"], id="no-length"),
        pytest.param(["2", "--bars", "1"], id="two-lengths"),
        pytest.param(["2", "--freeze"], id="no-source"),
        pytest.param(["2", "--freeze", "--fz-source", "nope.wav"], id="missing-source"),
    ],
)
def test_bad_arguments_exit(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    with pytest.raises(SystemExit):
        run(monkeypatch, *args)
