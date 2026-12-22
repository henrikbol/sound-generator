"""FastAPI backend for the local sound-generator web UI."""

import re
import secrets
import subprocess
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import sound_generator as generate
from sound_generator import databend, vocal

_REPO_ROOT = Path(__file__).resolve().parent.parent
CLIPS_DIR = _REPO_ROOT / "clips"
# Long enough for 32 bars at 60 BPM.
MAX_DURATION = 128.0
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Databend upload state — module globals read at call time so tests can monkeypatch.
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_UPLOADS = 8
DATABEND_UPLOADS: OrderedDict[str, tuple[str, bytes]] = OrderedDict()
DEMO_IMAGE_PATH = STATIC_DIR / "databend-demo.jpg"

_FILENAME_RE = re.compile(r"^[a-z0-9-]+\.wav$")

app = FastAPI(title="Sound Generator")

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class AdsrEnvelope(BaseModel):
    """ADSR envelope settings whose defaults form an identity envelope."""

    attack: float = Field(default=0.0, ge=0.0)
    decay: float = Field(default=0.0, ge=0.0)
    sustain: float = Field(default=1.0, ge=0.0, le=1.0)
    release: float = Field(default=0.0, ge=0.0)


class EffectsParams(BaseModel):
    """Effects-chain settings whose defaults are an exact no-op."""

    drive: float = Field(default=0.0, ge=0.0, le=1.0)
    fold: float = Field(default=0.0, ge=0.0, le=4.0)
    crush_bits: int = Field(default=16, ge=1, le=16)
    crush_rate: float = Field(default=0.0, ge=0.0, le=96000.0)
    filter_type: Literal["off", "lowpass", "bandpass", "highpass"] = "off"
    cutoff: float = Field(default=1000.0, ge=10.0, le=20000.0)
    resonance: float = Field(default=0.707, ge=0.5, le=20.0)
    cutoff_end: float = Field(default=0.0, ge=0.0, le=20000.0)
    formant: Literal["off", "a", "e", "i", "o", "u"] = "off"
    formant_amount: float = Field(default=1.0, ge=0.0, le=1.0)
    formant_shift: float = Field(default=0.0, ge=-24.0, le=24.0)


class RandomParams(BaseModel):
    """Parameters for noise generation."""

    color: Literal["white", "pink", "brown"] = "white"
    seed: int | None = None


class BytebeatParams(BaseModel):
    """Parameters for bytebeat generation."""

    a: int = Field(default=8, ge=0, le=31)
    b: int = Field(default=5, ge=1)
    c: int = Field(default=3, ge=0, le=31)
    d: int = Field(default=128, ge=0, le=255)


class FmParams(BaseModel):
    """Parameters for FM synthesis."""

    carrier: float = Field(default=220.0, gt=0.0)
    ratio: float = Field(default=2.0, gt=0.0)
    index: float = Field(default=5.0, ge=0.0)


class HarmonicsParams(BaseModel):
    """Parameters for layered-harmonic synthesis."""

    freq: float = Field(default=110.0, gt=0.0)
    count: int = Field(default=8, ge=1, le=128)
    decay: float = Field(default=1.0)
    stretch: float = Field(default=0.0, ge=0.0, le=0.05)
    odd_only: bool = False
    drift: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int | None = None


class SwarmParams(BaseModel):
    """Parameters for drone-swarm synthesis."""

    freq: float = Field(default=110.0, gt=0.0, le=2000.0)
    voices: int = Field(default=7, ge=1, le=16)
    wave: Literal["saw", "sine", "square", "triangle"] = "saw"
    detune: float = Field(default=25.0, ge=0.0, le=100.0)
    drift: float = Field(default=0.2, ge=0.0, le=1.0)
    seed: int | None = None


class GrainCloudParams(BaseModel):
    """Parameters for granular-cloud synthesis."""

    density: float = Field(default=40.0, gt=0.0, le=500.0)
    grain_ms: float = Field(default=60.0, ge=5.0, le=500.0)
    pitch: float = Field(default=440.0, gt=0.0, le=8000.0)
    spread: float = Field(default=12.0, ge=0.0, le=48.0)
    source: Literal["sine", "noise"] = "sine"
    seed: int | None = None


class CrackleParams(BaseModel):
    """Parameters for crackle/dust synthesis."""

    density: float = Field(default=30.0, gt=0.0, le=1000.0)
    tone: float = Field(default=2500.0, gt=0.0, le=12000.0)
    decay_ms: float = Field(default=6.0, gt=0.0, le=100.0)
    seed: int | None = None


class PluckParams(BaseModel):
    """Parameters for Karplus-Strong pluck synthesis."""

    freq: float = Field(default=220.0, ge=20.0, le=2000.0)
    decay: float = Field(default=0.6, ge=0.0, le=1.0)
    interval: float = Field(default=0.5, ge=0.0, le=10.0)
    seed: int | None = None


class RiserParams(BaseModel):
    """Parameters for riser/transition-FX synthesis."""

    freq: float = Field(default=110.0, ge=20.0, le=2000.0)
    octaves: float = Field(default=2.0, ge=0.0, le=6.0)
    voices: int = Field(default=3, ge=1, le=8)
    detune: float = Field(default=18.0, ge=0.0, le=100.0)
    noise_mix: float = Field(default=0.5, ge=0.0, le=1.0)
    curve: float = Field(default=2.0, ge=0.25, le=6.0)
    direction: Literal["up", "down"] = "up"
    seed: int | None = None


class DrumParams(BaseModel):
    """Parameters for drum one-shot synthesis."""

    drum_type: Literal["kick", "snare", "hihat", "sub"] = "kick"
    tune: float = Field(default=0.0, ge=-12.0, le=12.0)
    decay: float = Field(default=0.5, ge=0.0, le=1.0)
    tone: float = Field(default=0.5, ge=0.0, le=1.0)
    seed: int | None = None


class ModalParams(BaseModel):
    """Parameters for modal struck-resonator synthesis."""

    freq: float = Field(default=220.0, ge=20.0, le=4000.0)
    material: Literal["bar", "bell", "bowl", "glass", "wood"] = "bell"
    decay: float = Field(default=0.6, ge=0.0, le=1.0)
    brightness: float = Field(default=0.75, ge=0.0, le=1.0)
    interval: float = Field(default=0.0, ge=0.0, le=10.0)
    bow: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int | None = None


class VocalParams(BaseModel):
    """Parameters for formant vowel synthesis."""

    freq: float = Field(default=130.0, ge=40.0, le=1200.0)
    vowels: str = Field(default="a e i o u", min_length=1, max_length=64)
    voice: Literal["bass", "tenor", "alto", "soprano"] = "tenor"
    formant_shift: float = Field(default=0.0, ge=-24.0, le=24.0)
    vibrato_rate: float = Field(default=5.5, ge=0.0, le=12.0)
    vibrato_depth: float = Field(default=0.3, ge=0.0, le=3.0)
    jitter: float = Field(default=0.02, ge=0.0, le=1.0)
    breath: float = Field(default=0.15, ge=0.0, le=1.0)
    voices: int = Field(default=1, ge=1, le=8)
    detune: float = Field(default=15.0, ge=0.0, le=60.0)
    seed: int | None = None

    @field_validator("vowels")
    @classmethod
    def _check_vowels(cls, value: str) -> str:
        """Reject unknown vowels here so bad input is a 422, not a 500."""
        vocal._parse_vowels(value)
        return value


class ChoirParams(BaseModel):
    """Parameters for FOF granular choir synthesis."""

    freq: float = Field(default=140.0, ge=40.0, le=1200.0)
    vowels: str = Field(default="a", min_length=1, max_length=64)
    voice: Literal["bass", "tenor", "alto", "soprano"] = "alto"
    formant_shift: float = Field(default=0.0, ge=-24.0, le=24.0)
    voices: int = Field(default=6, ge=2, le=16)
    detune: float = Field(default=25.0, ge=0.0, le=80.0)
    drift: float = Field(default=0.3, ge=0.0, le=1.0)
    breath: float = Field(default=0.2, ge=0.0, le=1.0)
    bandwidth: float = Field(default=1.0, ge=0.5, le=2.0)
    skirt: float = Field(default=0.5, ge=0.0, le=1.0)
    spread: float = Field(default=0.8, ge=0.0, le=1.0)
    seed: int | None = None

    @field_validator("vowels")
    @classmethod
    def _check_vowels(cls, value: str) -> str:
        """Reject unknown vowels here so bad input is a 422, not a 500."""
        vocal._parse_vowels(value)
        return value


class TalkParams(BaseModel):
    """Parameters for text-driven babble."""

    freq: float = Field(default=110.0, ge=40.0, le=800.0)
    text: str = Field(default="hello world", min_length=1, max_length=200)
    rate: float = Field(default=3.5, ge=0.5, le=12.0)
    consonants: float = Field(default=0.8, ge=0.0, le=1.0)
    contour: float = Field(default=4.0, ge=-12.0, le=12.0)
    voice: Literal["bass", "tenor", "alto", "soprano"] = "tenor"
    formant_shift: float = Field(default=0.0, ge=-24.0, le=24.0)
    breath: float = Field(default=0.1, ge=0.0, le=1.0)
    jitter: float = Field(default=0.05, ge=0.0, le=1.0)
    seed: int | None = None

    @field_validator("text")
    @classmethod
    def _check_text(cls, value: str) -> str:
        """Reject unpronounceable text here so it is a 422, not a 500."""
        vocal._syllables(value)
        return value


class DroneParams(BaseModel):
    """Parameters for drone synthesis."""

    freq: float = Field(default=55.0, ge=20.0, le=1000.0)
    voicing: Literal[
        "root", "fifth", "minor", "sus2", "sus4", "min7", "min9", "min11", "maj7"
    ] = "fifth"
    width: float = Field(default=20.0, ge=0.0, le=100.0)
    brightness: float = Field(default=0.3, ge=0.0, le=1.0)
    motion: float = Field(default=0.5, ge=0.0, le=1.0)
    sub: float = Field(default=0.3, ge=0.0, le=1.0)
    air: float = Field(default=0.1, ge=0.0, le=1.0)
    seed: int | None = None


class FreezeParams(BaseModel):
    """Parameters for spectral freeze of a saved clip."""

    source: str = Field(default="", max_length=200)
    position: float = Field(default=0.3, ge=0.0, le=1.0)
    window: float = Field(default=0.5, ge=0.05, le=4.0)
    transpose: float = Field(default=0.0, ge=-24.0, le=24.0)
    smear: float = Field(default=10.0, ge=0.0, le=200.0)
    motion: float = Field(default=0.3, ge=0.0, le=1.0)
    seed: int | None = None


class DubParams(BaseModel):
    """Parameters for dub-chord synthesis."""

    freq: float = Field(default=110.0, ge=20.0, le=1000.0)
    voicing: Literal[
        "root", "fifth", "minor", "sus2", "sus4", "min7", "min9", "min11", "maj7"
    ] = "min9"
    rhythm: Literal["single", "offbeat", "dub", "push", "sparse"] = "offbeat"
    bpm: float = Field(default=122.0, ge=30.0, le=300.0)
    cutoff: float = Field(default=500.0, ge=50.0, le=8000.0)
    env: float = Field(default=2.0, ge=0.0, le=5.0)
    resonance: float = Field(default=1.5, ge=0.5, le=12.0)
    decay: float = Field(default=0.25, ge=0.03, le=2.0)
    detune: float = Field(default=12.0, ge=0.0, le=60.0)
    hiss: float = Field(default=0.1, ge=0.0, le=1.0)
    variation: float = Field(default=0.4, ge=0.0, le=1.0)
    seed: int | None = None


class AcidParams(BaseModel):
    """Parameters for acid-bassline synthesis."""

    freq: float = Field(default=55.0, ge=20.0, le=440.0)
    bpm: float = Field(default=122.0, ge=30.0, le=300.0)
    density: float = Field(default=0.7, ge=0.0, le=1.0)
    slide: float = Field(default=0.25, ge=0.0, le=1.0)
    accent: float = Field(default=0.3, ge=0.0, le=1.0)
    cutoff: float = Field(default=300.0, ge=50.0, le=5000.0)
    resonance: float = Field(default=8.0, ge=0.5, le=14.0)
    env: float = Field(default=2.5, ge=0.0, le=5.0)
    decay: float = Field(default=0.2, ge=0.02, le=2.0)
    motion: float = Field(default=0.3, ge=0.0, le=1.0)
    square: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int | None = None


class RumbleParams(BaseModel):
    """Parameters for rumble-kick synthesis."""

    bpm: float = Field(default=122.0, ge=30.0, le=300.0)
    tune: float = Field(default=0.0, ge=-12.0, le=12.0)
    kick: float = Field(default=1.0, ge=0.0, le=1.0)
    rumble: float = Field(default=0.6, ge=0.0, le=1.0)
    decay: float = Field(default=0.4, ge=0.0, le=1.0)
    tone: float = Field(default=110.0, ge=40.0, le=400.0)
    drive: float = Field(default=0.4, ge=0.0, le=1.0)
    groove: float = Field(default=0.4, ge=0.0, le=1.0)
    seed: int | None = None


class EuclidParams(BaseModel):
    """Parameters for euclidean percussion."""

    kit: Literal["drums", "wood", "metal", "glass"] = "wood"
    bpm: float = Field(default=122.0, ge=30.0, le=300.0)
    density: float = Field(default=0.5, ge=0.0, le=1.0)
    swing: float = Field(default=0.2, ge=0.0, le=1.0)
    evolve: float = Field(default=0.3, ge=0.0, le=1.0)
    humanize: float = Field(default=0.4, ge=0.0, le=1.0)
    tune: float = Field(default=0.0, ge=-24.0, le=24.0)
    decay: float = Field(default=0.3, ge=0.0, le=1.0)
    seed: int | None = None


class RoomParams(BaseModel):
    """Parameters for tape and room beds."""

    hiss: float = Field(default=0.4, ge=0.0, le=1.0)
    hum: float = Field(default=0.3, ge=0.0, le=1.0)
    hum_freq: float = Field(default=50.0, ge=30.0, le=120.0)
    rumble: float = Field(default=0.4, ge=0.0, le=1.0)
    wow: float = Field(default=0.3, ge=0.0, le=1.0)
    seed: int | None = None


class WeatherParams(BaseModel):
    """Parameters for rain, wind, and water."""

    kind: Literal["rain", "wind", "water"] = "rain"
    intensity: float = Field(default=0.5, ge=0.0, le=1.0)
    tone: float = Field(default=0.5, ge=0.0, le=1.0)
    motion: float = Field(default=0.5, ge=0.0, le=1.0)
    seed: int | None = None


class DatabendParams(BaseModel):
    """Parameters for databend (binary-file sonification)."""

    bend: Literal["audify", "scale", "granular"] = "granular"
    source: str = Field(default="demo", pattern=r"^(demo|[0-9a-f]{16})$")
    sample_rate: int = Field(default=44100, ge=8000, le=96000)  # audify playback rate
    scale: Literal[
        "chromatic",
        "major",
        "minor",
        "pentatonic",
        "phrygian",
        "lydian",
        "blues",
        "wholetone",
    ] = "pentatonic"
    bpm: float = Field(default=120.0, ge=30.0, le=300.0)
    divisions: Literal[1, 2, 4, 8] = 4
    grain_ms: float = Field(default=20.0, ge=5.0, le=200.0)
    density: float = Field(default=2.0, ge=0.5, le=8.0)
    seed: int | None = None  # granular only; None -> 42 (CLI parity)


class _RenderBase(BaseModel):
    duration: float = Field(ge=0.05, le=MAX_DURATION)
    sample_rate: int = Field(default=44100, ge=8000, le=96000)
    stereo: bool = False
    effects: EffectsParams = Field(default_factory=EffectsParams)
    adsr: AdsrEnvelope = Field(default_factory=AdsrEnvelope)


class RandomRender(_RenderBase):
    """Render request for noise mode."""

    mode: Literal["random"]
    params: RandomParams = Field(default_factory=RandomParams)


class BytebeatRender(_RenderBase):
    """Render request for bytebeat mode."""

    mode: Literal["bytebeat"]
    params: BytebeatParams = Field(default_factory=BytebeatParams)


class FmRender(_RenderBase):
    """Render request for FM mode."""

    mode: Literal["fm"]
    params: FmParams = Field(default_factory=FmParams)


class HarmonicsRender(_RenderBase):
    """Render request for harmonics mode."""

    mode: Literal["harmonics"]
    params: HarmonicsParams = Field(default_factory=HarmonicsParams)


class SwarmRender(_RenderBase):
    """Render request for swarm mode."""

    mode: Literal["swarm"]
    params: SwarmParams = Field(default_factory=SwarmParams)


class GrainCloudRender(_RenderBase):
    """Render request for grain-cloud mode."""

    mode: Literal["graincloud"]
    params: GrainCloudParams = Field(default_factory=GrainCloudParams)


class CrackleRender(_RenderBase):
    """Render request for crackle mode."""

    mode: Literal["crackle"]
    params: CrackleParams = Field(default_factory=CrackleParams)


class PluckRender(_RenderBase):
    """Render request for pluck mode."""

    mode: Literal["pluck"]
    params: PluckParams = Field(default_factory=PluckParams)


class RiserRender(_RenderBase):
    """Render request for riser mode."""

    mode: Literal["riser"]
    params: RiserParams = Field(default_factory=RiserParams)


class DrumRender(_RenderBase):
    """Render request for drum mode."""

    mode: Literal["drum"]
    params: DrumParams = Field(default_factory=DrumParams)


class ModalRender(_RenderBase):
    """Render request for modal mode."""

    mode: Literal["modal"]
    params: ModalParams = Field(default_factory=ModalParams)


class VocalRender(_RenderBase):
    """Render request for vocal mode."""

    mode: Literal["vocal"]
    params: VocalParams = Field(default_factory=VocalParams)


class ChoirRender(_RenderBase):
    """Render request for choir mode."""

    mode: Literal["choir"]
    params: ChoirParams = Field(default_factory=ChoirParams)


class TalkRender(_RenderBase):
    """Render request for talk mode."""

    mode: Literal["talk"]
    params: TalkParams = Field(default_factory=TalkParams)


class DroneRender(_RenderBase):
    """Render request for drone mode."""

    mode: Literal["drone"]
    params: DroneParams = Field(default_factory=DroneParams)


class FreezeRender(_RenderBase):
    """Render request for freeze mode."""

    mode: Literal["freeze"]
    params: FreezeParams = Field(default_factory=FreezeParams)


class DubRender(_RenderBase):
    """Render request for dub mode."""

    mode: Literal["dub"]
    params: DubParams = Field(default_factory=DubParams)


class AcidRender(_RenderBase):
    """Render request for acid mode."""

    mode: Literal["acid"]
    params: AcidParams = Field(default_factory=AcidParams)


class RumbleRender(_RenderBase):
    """Render request for rumble mode."""

    mode: Literal["rumble"]
    params: RumbleParams = Field(default_factory=RumbleParams)


class EuclidRender(_RenderBase):
    """Render request for euclid mode."""

    mode: Literal["euclid"]
    params: EuclidParams = Field(default_factory=EuclidParams)


class RoomRender(_RenderBase):
    """Render request for room mode."""

    mode: Literal["room"]
    params: RoomParams = Field(default_factory=RoomParams)


class WeatherRender(_RenderBase):
    """Render request for weather mode."""

    mode: Literal["weather"]
    params: WeatherParams = Field(default_factory=WeatherParams)


class DatabendRender(BaseModel):
    """Render request for databend mode (duration acts as a max-length cap)."""

    mode: Literal["databend"]
    duration: float = Field(ge=0.05, le=MAX_DURATION)
    params: DatabendParams = Field(default_factory=DatabendParams)
    effects: EffectsParams = Field(default_factory=EffectsParams)
    adsr: AdsrEnvelope = Field(default_factory=AdsrEnvelope)


RenderModel = (
    RandomRender
    | BytebeatRender
    | FmRender
    | HarmonicsRender
    | SwarmRender
    | GrainCloudRender
    | CrackleRender
    | PluckRender
    | RiserRender
    | DrumRender
    | ModalRender
    | VocalRender
    | ChoirRender
    | TalkRender
    | DroneRender
    | FreezeRender
    | DubRender
    | AcidRender
    | RumbleRender
    | EuclidRender
    | RoomRender
    | WeatherRender
    | DatabendRender
)
RenderRequest = Annotated[RenderModel, Field(discriminator="mode")]


class _NamedMixin(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class RandomClip(RandomRender, _NamedMixin):
    """Save request for noise mode."""


class BytebeatClip(BytebeatRender, _NamedMixin):
    """Save request for bytebeat mode."""


class FmClip(FmRender, _NamedMixin):
    """Save request for FM mode."""


class HarmonicsClip(HarmonicsRender, _NamedMixin):
    """Save request for harmonics mode."""


class SwarmClip(SwarmRender, _NamedMixin):
    """Save request for swarm mode."""


class GrainCloudClip(GrainCloudRender, _NamedMixin):
    """Save request for grain-cloud mode."""


class CrackleClip(CrackleRender, _NamedMixin):
    """Save request for crackle mode."""


class PluckClip(PluckRender, _NamedMixin):
    """Save request for pluck mode."""


class RiserClip(RiserRender, _NamedMixin):
    """Save request for riser mode."""


class DrumClip(DrumRender, _NamedMixin):
    """Save request for drum mode."""


class ModalClip(ModalRender, _NamedMixin):
    """Save request for modal mode."""


class VocalClip(VocalRender, _NamedMixin):
    """Save request for vocal mode."""


class ChoirClip(ChoirRender, _NamedMixin):
    """Save request for choir mode."""


class TalkClip(TalkRender, _NamedMixin):
    """Save request for talk mode."""


class DroneClip(DroneRender, _NamedMixin):
    """Save request for drone mode."""


class FreezeClip(FreezeRender, _NamedMixin):
    """Save request for freeze mode."""


class DubClip(DubRender, _NamedMixin):
    """Save request for dub mode."""


class AcidClip(AcidRender, _NamedMixin):
    """Save request for acid mode."""


class RumbleClip(RumbleRender, _NamedMixin):
    """Save request for rumble mode."""


class EuclidClip(EuclidRender, _NamedMixin):
    """Save request for euclid mode."""


class RoomClip(RoomRender, _NamedMixin):
    """Save request for room mode."""


class WeatherClip(WeatherRender, _NamedMixin):
    """Save request for weather mode."""


class DatabendClip(DatabendRender, _NamedMixin):
    """Save request for databend mode."""


ClipSaveRequest = Annotated[
    RandomClip
    | BytebeatClip
    | FmClip
    | HarmonicsClip
    | SwarmClip
    | GrainCloudClip
    | CrackleClip
    | PluckClip
    | RiserClip
    | DrumClip
    | ModalClip
    | VocalClip
    | ChoirClip
    | TalkClip
    | DroneClip
    | FreezeClip
    | DubClip
    | AcidClip
    | RumbleClip
    | EuclidClip
    | RoomClip
    | WeatherClip
    | DatabendClip,
    Field(discriminator="mode"),
]


class ClipInfo(BaseModel):
    """Metadata for a saved clip."""

    filename: str
    url: str
    duration_seconds: float
    size_bytes: int


class ClipListResponse(BaseModel):
    """Response wrapper for the clip listing."""

    clips: list[ClipInfo]


class DatabendUploadInfo(BaseModel):
    """Metadata for an in-memory databend upload."""

    source: str  # 16-char hex token, valid in DatabendParams.source
    filename: str  # as supplied by the client, display only
    size_bytes: int


class RevealRequest(BaseModel):
    """Request to reveal a clip (or the clips folder) in Finder."""

    filename: str | None = None


def _resolve_databend_source(source: str) -> bytes:
    """Return the bytes behind a databend source id, or raise 404."""
    if source == "demo":
        demo_path = DEMO_IMAGE_PATH
        if not demo_path.is_file():
            raise HTTPException(status_code=404, detail="Demo image missing on server")
        return demo_path.read_bytes()
    if source not in DATABEND_UPLOADS:
        raise HTTPException(
            status_code=404, detail="Unknown or expired source — upload the file again"
        )
    DATABEND_UPLOADS.move_to_end(source)
    return DATABEND_UPLOADS[source][1]


def _synthesize_databend(request: DatabendRender) -> tuple[np.ndarray, int]:
    """Slice the source to the duration cap's byte budget and run the bend mode."""
    p = request.params
    data = _resolve_databend_source(p.source)
    if p.bend == "audify":
        sample_rate = p.sample_rate
        budget = max(4, int(request.duration * sample_rate) * 4)  # 4 bytes/sample
        samples = databend.mode_audify(data[:budget], sample_rate)
    elif p.bend == "scale":
        sample_rate = 44100  # forced by mode_scale
        budget = max(
            1, int(request.duration * p.bpm * p.divisions / 60.0)
        )  # 1 byte/note
        samples = databend.mode_scale(data[:budget], p.scale, p.bpm, p.divisions)
    else:  # granular
        sample_rate = 44100  # forced by mode_granular
        budget = max(
            1, int(request.duration * p.density * 44100)
        )  # bytes ≈ s·density·sr
        samples = databend.mode_granular(
            data[:budget],
            p.grain_ms,
            p.density,
            seed=42 if p.seed is None else p.seed,
        )
    return samples, sample_rate


def _load_freeze_source(filename: str) -> tuple[np.ndarray, int]:
    """Read the saved clip a freeze request points at."""
    if not filename:
        raise HTTPException(status_code=422, detail="Pick a saved clip to freeze")
    path = _validated_clip_path(filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"No such clip: {filename}")
    try:
        samples, sample_rate = generate.read_wav(str(path))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if len(samples) < 16:
        raise HTTPException(status_code=422, detail="Clip is too short to freeze")
    return samples, sample_rate


def _synthesize(request: RenderModel) -> tuple[np.ndarray, int]:
    """Generate samples for a render request and apply its effects and ADSR envelope."""
    if isinstance(request, DatabendRender):
        samples, sample_rate = _synthesize_databend(request)
    else:
        sample_rate = request.sample_rate
        if isinstance(request, RandomRender):
            samples = generate.generate_random_audio(
                request.duration,
                request.sample_rate,
                color=request.params.color,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, BytebeatRender):
            samples = generate.generate_bytebeat(
                request.duration,
                request.sample_rate,
                a=request.params.a,
                b=request.params.b,
                c=request.params.c,
                d=request.params.d,
                stereo=request.stereo,
            )
        elif isinstance(request, FmRender):
            samples = generate.generate_fm(
                request.duration,
                request.sample_rate,
                carrier=request.params.carrier,
                ratio=request.params.ratio,
                index=request.params.index,
                stereo=request.stereo,
            )
        elif isinstance(request, HarmonicsRender):
            samples = generate.generate_harmonics(
                request.duration,
                request.sample_rate,
                freq=request.params.freq,
                count=request.params.count,
                decay=request.params.decay,
                stretch=request.params.stretch,
                odd_only=request.params.odd_only,
                drift=request.params.drift,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, SwarmRender):
            samples = generate.generate_swarm(
                request.duration,
                request.sample_rate,
                freq=request.params.freq,
                voices=request.params.voices,
                wave_shape=request.params.wave,
                detune=request.params.detune,
                drift=request.params.drift,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, GrainCloudRender):
            samples = generate.generate_graincloud(
                request.duration,
                request.sample_rate,
                density=request.params.density,
                grain_ms=request.params.grain_ms,
                pitch=request.params.pitch,
                spread=request.params.spread,
                source=request.params.source,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, CrackleRender):
            samples = generate.generate_crackle(
                request.duration,
                request.sample_rate,
                density=request.params.density,
                tone=request.params.tone,
                decay_ms=request.params.decay_ms,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, RiserRender):
            samples = generate.generate_riser(
                request.duration,
                request.sample_rate,
                freq=request.params.freq,
                octaves=request.params.octaves,
                voices=request.params.voices,
                detune=request.params.detune,
                noise_mix=request.params.noise_mix,
                curve=request.params.curve,
                direction=request.params.direction,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, DrumRender):
            samples = generate.generate_drum(
                request.duration,
                request.sample_rate,
                drum_type=request.params.drum_type,
                tune=request.params.tune,
                decay=request.params.decay,
                tone=request.params.tone,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, ModalRender):
            samples = generate.generate_modal(
                request.duration,
                request.sample_rate,
                freq=request.params.freq,
                material=request.params.material,
                decay=request.params.decay,
                brightness=request.params.brightness,
                interval=request.params.interval,
                bow=request.params.bow,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, VocalRender):
            samples = generate.generate_vocal(
                request.duration,
                request.sample_rate,
                freq=request.params.freq,
                vowels=request.params.vowels,
                voice=request.params.voice,
                formant_shift=request.params.formant_shift,
                vibrato_rate=request.params.vibrato_rate,
                vibrato_depth=request.params.vibrato_depth,
                jitter=request.params.jitter,
                breath=request.params.breath,
                voices=request.params.voices,
                detune=request.params.detune,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, ChoirRender):
            samples = generate.generate_choir(
                request.duration,
                request.sample_rate,
                freq=request.params.freq,
                vowels=request.params.vowels,
                voice=request.params.voice,
                formant_shift=request.params.formant_shift,
                voices=request.params.voices,
                detune=request.params.detune,
                drift=request.params.drift,
                breath=request.params.breath,
                bandwidth=request.params.bandwidth,
                skirt=request.params.skirt,
                spread=request.params.spread,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, TalkRender):
            samples = generate.generate_talk(
                request.duration,
                request.sample_rate,
                freq=request.params.freq,
                text=request.params.text,
                rate=request.params.rate,
                consonants=request.params.consonants,
                contour=request.params.contour,
                voice=request.params.voice,
                formant_shift=request.params.formant_shift,
                breath=request.params.breath,
                jitter=request.params.jitter,
                seed=request.params.seed,
                stereo=request.stereo,
            )
        elif isinstance(request, DroneRender):
            samples = generate.generate_drone(
                request.duration,
                request.sample_rate,
                **request.params.model_dump(),
                stereo=request.stereo,
            )
        elif isinstance(request, FreezeRender):
            source, source_rate = _load_freeze_source(request.params.source)
            samples = generate.generate_freeze(
                request.duration,
                request.sample_rate,
                source=source,
                source_rate=source_rate,
                **request.params.model_dump(exclude={"source"}),
                stereo=request.stereo,
            )
        elif isinstance(request, DubRender):
            samples = generate.generate_dub(
                request.duration,
                request.sample_rate,
                **request.params.model_dump(),
                stereo=request.stereo,
            )
        elif isinstance(request, AcidRender):
            samples = generate.generate_acid(
                request.duration,
                request.sample_rate,
                **request.params.model_dump(),
                stereo=request.stereo,
            )
        elif isinstance(request, RumbleRender):
            samples = generate.generate_rumble(
                request.duration,
                request.sample_rate,
                **request.params.model_dump(),
                stereo=request.stereo,
            )
        elif isinstance(request, EuclidRender):
            samples = generate.generate_euclid(
                request.duration,
                request.sample_rate,
                **request.params.model_dump(),
                stereo=request.stereo,
            )
        elif isinstance(request, RoomRender):
            samples = generate.generate_room(
                request.duration,
                request.sample_rate,
                **request.params.model_dump(),
                stereo=request.stereo,
            )
        elif isinstance(request, WeatherRender):
            samples = generate.generate_weather(
                request.duration,
                request.sample_rate,
                **request.params.model_dump(),
                stereo=request.stereo,
            )
        else:
            samples = generate.generate_pluck(
                request.duration,
                request.sample_rate,
                freq=request.params.freq,
                decay=request.params.decay,
                interval=request.params.interval,
                seed=request.params.seed,
                stereo=request.stereo,
            )
    samples = generate.apply_effects(
        samples,
        sample_rate,
        drive=request.effects.drive,
        fold=request.effects.fold,
        crush_bits=request.effects.crush_bits,
        crush_rate=request.effects.crush_rate,
        filter_type=request.effects.filter_type,
        cutoff=request.effects.cutoff,
        resonance=request.effects.resonance,
        cutoff_end=request.effects.cutoff_end,
        formant=request.effects.formant,
        formant_amount=request.effects.formant_amount,
        formant_shift=request.effects.formant_shift,
        loop=request.mode in generate.LOOP_MODES
        or (isinstance(request, ModalRender) and request.params.bow > 0),
    )
    samples = generate.apply_adsr(
        samples,
        sample_rate,
        attack=request.adsr.attack,
        decay=request.adsr.decay,
        sustain=request.adsr.sustain,
        release=request.adsr.release,
    )
    return samples, sample_rate


def _slugify(name: str) -> str:
    """Reduce a clip name to a [a-z0-9-]{1,64} slug, defaulting to "clip"."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:64].strip("-")
    return slug or "clip"


def _unique_clip_path(clips_dir: Path, slug: str) -> Path:
    """Return a path for the slug in clips_dir, suffixing -2, -3, ... on collisions."""
    candidate = clips_dir / f"{slug}.wav"
    counter = 2
    while candidate.exists():
        candidate = clips_dir / f"{slug}-{counter}.wav"
        counter += 1
    return candidate


def _validated_clip_path(filename: str) -> Path:
    """Validate a clip filename and return its path inside CLIPS_DIR."""
    if not _FILENAME_RE.fullmatch(filename):
        raise HTTPException(
            status_code=400, detail=f"Invalid clip filename: {filename!r}"
        )
    return CLIPS_DIR / filename


def _clip_info(path: Path) -> ClipInfo:
    """Build clip metadata by reading the WAV header of a saved file."""
    with wave.open(str(path), "rb") as wav_file:
        duration = wav_file.getnframes() / wav_file.getframerate()
    return ClipInfo(
        filename=path.name,
        url=f"/clips/{path.name}",
        duration_seconds=duration,
        size_bytes=path.stat().st_size,
    )


@app.post("/api/render")
def render_audio(request: RenderRequest) -> Response:
    """Render the requested audio and return it as WAV bytes."""
    samples, sample_rate = _synthesize(request)
    return Response(
        content=generate.wav_bytes(samples, sample_rate), media_type="audio/wav"
    )


@app.post("/api/databend/upload")
async def upload_databend_source(
    request: Request, filename: str = "upload"
) -> DatabendUploadInfo:
    """Store raw file bytes in memory and return a source token for renders."""
    data = await request.body()
    if not data:
        raise HTTPException(status_code=422, detail="Empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail=f"File too large (limit {MAX_UPLOAD_BYTES} bytes)"
        )
    while len(DATABEND_UPLOADS) >= MAX_UPLOADS:
        DATABEND_UPLOADS.popitem(last=False)  # LRU eviction
    source = secrets.token_hex(8)
    DATABEND_UPLOADS[source] = (filename, data)
    return DatabendUploadInfo(source=source, filename=filename, size_bytes=len(data))


@app.post("/api/clips")
def save_clip(request: ClipSaveRequest) -> ClipInfo:
    """Render the requested audio and save it as a named clip."""
    samples, sample_rate = _synthesize(request)
    data = generate.wav_bytes(samples, sample_rate)
    clips_dir = CLIPS_DIR
    clips_dir.mkdir(parents=True, exist_ok=True)
    path = _unique_clip_path(clips_dir, _slugify(request.name))
    path.write_bytes(data)
    return _clip_info(path)


@app.get("/api/clips")
def list_clips() -> ClipListResponse:
    """List saved clips, newest first."""
    clips_dir = CLIPS_DIR
    if not clips_dir.is_dir():
        return ClipListResponse(clips=[])
    paths = sorted(
        clips_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    clips = []
    for path in paths:
        try:
            clips.append(_clip_info(path))
        except (wave.Error, EOFError):
            continue
    return ClipListResponse(clips=clips)


@app.delete("/api/clips/{filename}", status_code=204)
def delete_clip(filename: str) -> Response:
    """Delete a saved clip."""
    path = _validated_clip_path(filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"No such clip: {filename}")
    path.unlink()
    return Response(status_code=204)


@app.get("/clips/{filename}")
def serve_clip(filename: str) -> FileResponse:
    """Serve a saved clip as a WAV download."""
    path = _validated_clip_path(filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"No such clip: {filename}")
    return FileResponse(path, media_type="audio/wav", filename=filename)


@app.post("/api/reveal", status_code=204)
def reveal_clip(request: RevealRequest | None = None) -> Response:
    """Reveal a clip in Finder, or open the clips folder when no name is given."""
    filename = request.filename if request is not None else None
    if filename:
        path = _validated_clip_path(filename)
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"No such clip: {filename}")
        command = ["open", "-R", str(path)]
    else:
        CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        command = ["open", str(CLIPS_DIR)]
    subprocess.run(command, check=False, timeout=10)
    return Response(status_code=204)


@app.get("/")
def index() -> Response:
    """Serve the web UI entry point, or a 503 hint while it is missing."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        return JSONResponse(
            status_code=503,
            content={"detail": "UI not built yet: ui/static/index.html is missing"},
        )
    return FileResponse(index_path, media_type="text/html")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
