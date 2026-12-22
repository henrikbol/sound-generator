"""Command-line interface: parse arguments, synthesize, and write a WAV."""

import argparse

from sound_generator.dsp import (
    DRUM_TYPES,
    FILTER_TYPES,
    GRAIN_SOURCES,
    MODAL_MATERIALS,
    NOISE_COLORS,
    RISER_DIRECTIONS,
    VOICE_TYPES,
    VOWELS,
    WAVEFORMS,
)
from sound_generator.effects import apply_adsr, apply_effects
from sound_generator.percussion import generate_drum, generate_modal
from sound_generator.textures import (
    generate_crackle,
    generate_graincloud,
    generate_pluck,
    generate_riser,
    generate_swarm,
)
from sound_generator.tones import (
    generate_bytebeat,
    generate_fm,
    generate_harmonics,
    generate_random_audio,
)
from sound_generator.vocal import generate_choir, generate_talk, generate_vocal
from sound_generator.wav import write_wav


def main() -> None:
    """Parse arguments, generate the requested audio, and write the WAV file."""
    parser = argparse.ArgumentParser(description="Generate a sound file.")
    parser.add_argument("duration", type=float, help="Length of the audio in seconds")
    parser.add_argument(
        "--output", default="output.wav", help="Output filename (default: output.wav)"
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=44100,
        help="Sample rate in Hz (default: 44100)",
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--random", action="store_true", help="Use random noise (default)"
    )
    mode.add_argument("--bytebeat", action="store_true", help="Use bytebeat algorithm")
    mode.add_argument("--fm", action="store_true", help="Use FM synthesis")
    mode.add_argument("--harmonics", action="store_true", help="Use layered harmonics")
    mode.add_argument("--swarm", action="store_true", help="Use detuned drone swarm")
    mode.add_argument("--graincloud", action="store_true", help="Use granular cloud")
    mode.add_argument(
        "--crackle", action="store_true", help="Use crackle/dust impulses"
    )
    mode.add_argument("--pluck", action="store_true", help="Use Karplus-Strong plucks")
    mode.add_argument("--riser", action="store_true", help="Use riser/transition FX")
    mode.add_argument("--drum", action="store_true", help="Use drum one-shot")
    mode.add_argument("--modal", action="store_true", help="Use modal struck resonator")
    mode.add_argument("--vocal", action="store_true", help="Use formant vowel synth")
    mode.add_argument("--choir", action="store_true", help="Use FOF granular choir")
    mode.add_argument("--talk", action="store_true", help="Use text-driven babble")

    parser.add_argument("--stereo", action="store_true", help="Render stereo output")

    # Noise parameters
    parser.add_argument(
        "--noise-color",
        choices=NOISE_COLORS,
        default="white",
        help="Noise color for random mode (default: white)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="RNG seed for reproducible noise"
    )

    # Bytebeat parameters
    parser.add_argument(
        "--bb-a",
        type=int,
        default=8,
        metavar="A",
        help="Bytebeat param a: primary right-shift (default: 8)",
    )
    parser.add_argument(
        "--bb-b",
        type=int,
        default=5,
        metavar="B",
        help="Bytebeat param b: integer divisor (default: 5)",
    )
    parser.add_argument(
        "--bb-c",
        type=int,
        default=3,
        metavar="C",
        help="Bytebeat param c: secondary right-shift (default: 3)",
    )
    parser.add_argument(
        "--bb-d",
        type=int,
        default=128,
        metavar="D",
        help="Bytebeat param d: AND/XOR mask 0-255 (default: 128)",
    )

    # FM parameters
    parser.add_argument(
        "--fm-freq",
        type=float,
        default=220.0,
        metavar="HZ",
        help="FM carrier frequency in Hz (default: 220)",
    )
    parser.add_argument(
        "--fm-ratio",
        type=float,
        default=2.0,
        metavar="R",
        help="FM modulator/carrier ratio (default: 2.0)",
    )
    parser.add_argument(
        "--fm-index",
        type=float,
        default=5.0,
        metavar="I",
        help="FM modulation index/depth (default: 5.0)",
    )

    # Harmonics parameters
    parser.add_argument(
        "--harm-freq",
        type=float,
        default=110.0,
        metavar="HZ",
        help="Harmonics base frequency in Hz (default: 110)",
    )
    parser.add_argument(
        "--harm-count",
        type=int,
        default=8,
        metavar="N",
        help="Number of harmonics to stack (default: 8)",
    )
    parser.add_argument(
        "--harm-decay",
        type=float,
        default=1.0,
        metavar="P",
        help="Harmonic amplitude rolloff exponent (default: 1.0)",
    )
    parser.add_argument(
        "--harm-stretch",
        type=float,
        default=0.0,
        metavar="S",
        help="Harmonic inharmonicity/stretch coefficient (default: 0)",
    )
    parser.add_argument(
        "--harm-odd",
        action="store_true",
        help="Use odd partials only (hollow, square-like)",
    )
    parser.add_argument(
        "--harm-drift",
        type=float,
        default=0.0,
        metavar="D",
        help="Per-partial amplitude-LFO depth 0-1 (default: 0)",
    )

    # Swarm parameters
    parser.add_argument(
        "--swarm-freq",
        type=float,
        default=110.0,
        metavar="HZ",
        help="Swarm base frequency in Hz (default: 110)",
    )
    parser.add_argument(
        "--swarm-voices",
        type=int,
        default=7,
        metavar="N",
        help="Number of swarm voices (default: 7)",
    )
    parser.add_argument(
        "--swarm-wave",
        choices=WAVEFORMS,
        default="saw",
        help="Swarm oscillator waveform (default: saw)",
    )
    parser.add_argument(
        "--swarm-detune",
        type=float,
        default=25.0,
        metavar="CENTS",
        help="Swarm detune spread in cents (default: 25)",
    )
    parser.add_argument(
        "--swarm-drift",
        type=float,
        default=0.2,
        metavar="D",
        help="Swarm pitch-drift depth 0-1 (default: 0.2)",
    )

    # Grain cloud parameters
    parser.add_argument(
        "--gc-density",
        type=float,
        default=40.0,
        metavar="N",
        help="Grain cloud grains per second (default: 40)",
    )
    parser.add_argument(
        "--gc-grain-ms",
        type=float,
        default=60.0,
        metavar="MS",
        help="Grain length in milliseconds (default: 60)",
    )
    parser.add_argument(
        "--gc-pitch",
        type=float,
        default=440.0,
        metavar="HZ",
        help="Grain cloud centre pitch in Hz (default: 440)",
    )
    parser.add_argument(
        "--gc-spread",
        type=float,
        default=12.0,
        metavar="SEMI",
        help="Grain pitch spread in semitones (default: 12)",
    )
    parser.add_argument(
        "--gc-source",
        choices=GRAIN_SOURCES,
        default="sine",
        help="Grain source material (default: sine)",
    )

    # Crackle parameters
    parser.add_argument(
        "--ck-density",
        type=float,
        default=30.0,
        metavar="N",
        help="Crackle events per second (default: 30)",
    )
    parser.add_argument(
        "--ck-tone",
        type=float,
        default=2500.0,
        metavar="HZ",
        help="Crackle centre resonance in Hz (default: 2500)",
    )
    parser.add_argument(
        "--ck-decay-ms",
        type=float,
        default=6.0,
        metavar="MS",
        help="Crackle tail time-constant in milliseconds (default: 6)",
    )

    # Pluck parameters
    parser.add_argument(
        "--pk-freq",
        type=float,
        default=220.0,
        metavar="HZ",
        help="Pluck string frequency in Hz (default: 220)",
    )
    parser.add_argument(
        "--pk-decay",
        type=float,
        default=0.6,
        metavar="D",
        help="Pluck ring length 0-1 (default: 0.6)",
    )
    parser.add_argument(
        "--pk-interval",
        type=float,
        default=0.5,
        metavar="S",
        help="Seconds between plucks; 0 = single pluck (default: 0.5)",
    )

    # Riser parameters
    parser.add_argument(
        "--rs-freq",
        type=float,
        default=110.0,
        metavar="HZ",
        help="Riser start pitch in Hz (default: 110)",
    )
    parser.add_argument(
        "--rs-octaves",
        type=float,
        default=2.0,
        metavar="O",
        help="Riser pitch-sweep span in octaves (default: 2.0)",
    )
    parser.add_argument(
        "--rs-voices",
        type=int,
        default=3,
        metavar="N",
        help="Riser detuned saw voices (default: 3)",
    )
    parser.add_argument(
        "--rs-detune",
        type=float,
        default=18.0,
        metavar="CENTS",
        help="Riser detune spread in cents (default: 18)",
    )
    parser.add_argument(
        "--rs-noise",
        type=float,
        default=0.5,
        metavar="M",
        help="Riser noise mix 0-1; 0 = pure tone, 1 = pure noise (default: 0.5)",
    )
    parser.add_argument(
        "--rs-curve",
        type=float,
        default=2.0,
        metavar="C",
        help="Riser volume-ramp exponent; 1 = linear (default: 2.0)",
    )
    parser.add_argument(
        "--rs-direction",
        choices=RISER_DIRECTIONS,
        default="up",
        help="Riser direction: up = riser, down = downlifter (default: up)",
    )

    # Drum parameters
    parser.add_argument(
        "--dr-type",
        choices=DRUM_TYPES,
        default="kick",
        help="Drum one-shot type (default: kick)",
    )
    parser.add_argument(
        "--dr-tune",
        type=float,
        default=0.0,
        metavar="SEMI",
        help="Drum pitch offset in semitones (default: 0)",
    )
    parser.add_argument(
        "--dr-decay",
        type=float,
        default=0.5,
        metavar="D",
        help="Drum tail length 0-1 (default: 0.5)",
    )
    parser.add_argument(
        "--dr-tone",
        type=float,
        default=0.5,
        metavar="T",
        help="Drum brightness 0-1 (default: 0.5)",
    )

    # Modal parameters
    parser.add_argument(
        "--md-freq",
        type=float,
        default=220.0,
        metavar="HZ",
        help="Modal fundamental frequency in Hz (default: 220)",
    )
    parser.add_argument(
        "--md-material",
        choices=tuple(MODAL_MATERIALS),
        default="bell",
        help="Modal material preset (default: bell)",
    )
    parser.add_argument(
        "--md-decay",
        type=float,
        default=0.6,
        metavar="D",
        help="Modal ring time 0-1 (default: 0.6)",
    )
    parser.add_argument(
        "--md-brightness",
        type=float,
        default=0.75,
        metavar="B",
        help="Modal high-mode weighting 0-1 (default: 0.75)",
    )
    parser.add_argument(
        "--md-interval",
        type=float,
        default=0.0,
        metavar="S",
        help="Seconds between strikes; 0 = single strike (default: 0)",
    )

    # Vocal parameters
    parser.add_argument(
        "--vo-freq",
        type=float,
        default=130.0,
        metavar="HZ",
        help="Vocal fundamental frequency in Hz (default: 130)",
    )
    parser.add_argument(
        "--vo-vowels",
        default="a e i o u",
        metavar="SEQ",
        help='Vowel sequence glided through, e.g. "i u" (default: "a e i o u")',
    )
    parser.add_argument(
        "--vo-voice",
        choices=VOICE_TYPES,
        default="tenor",
        help="Vocal formant table (default: tenor)",
    )
    parser.add_argument(
        "--vo-formant-shift",
        type=float,
        default=0.0,
        metavar="SEMI",
        help="Vocal tract scaling in semitones; + shrinks, - grows (default: 0)",
    )
    parser.add_argument(
        "--vo-vibrato-rate",
        type=float,
        default=5.5,
        metavar="HZ",
        help="Vocal vibrato rate in Hz (default: 5.5)",
    )
    parser.add_argument(
        "--vo-vibrato-depth",
        type=float,
        default=0.3,
        metavar="SEMI",
        help="Vocal vibrato depth in semitones (default: 0.3)",
    )
    parser.add_argument(
        "--vo-jitter",
        type=float,
        default=0.02,
        metavar="J",
        help="Vocal per-period pitch and level irregularity 0-1 (default: 0.02)",
    )
    parser.add_argument(
        "--vo-breath",
        type=float,
        default=0.15,
        metavar="B",
        help="Vocal voiced-to-hiss balance 0-1; 1 = whisper (default: 0.15)",
    )
    parser.add_argument(
        "--vo-voices",
        type=int,
        default=1,
        metavar="N",
        help="Vocal unison voice count (default: 1)",
    )
    parser.add_argument(
        "--vo-detune",
        type=float,
        default=15.0,
        metavar="CENTS",
        help="Vocal unison detune spread in cents (default: 15)",
    )

    # Choir parameters
    parser.add_argument(
        "--ch-freq",
        type=float,
        default=140.0,
        metavar="HZ",
        help="Choir fundamental frequency in Hz (default: 140)",
    )
    parser.add_argument(
        "--ch-vowels",
        default="a",
        metavar="SEQ",
        help='Choir vowel sequence glided through, e.g. "o u" (default: "a")',
    )
    parser.add_argument(
        "--ch-voice",
        choices=VOICE_TYPES,
        default="alto",
        help="Choir formant table (default: alto)",
    )
    parser.add_argument(
        "--ch-formant-shift",
        type=float,
        default=0.0,
        metavar="SEMI",
        help="Choir vocal tract scaling in semitones (default: 0)",
    )
    parser.add_argument(
        "--ch-voices",
        type=int,
        default=6,
        metavar="N",
        help="Choir singer count (default: 6)",
    )
    parser.add_argument(
        "--ch-detune",
        type=float,
        default=25.0,
        metavar="CENTS",
        help="Choir detune spread across the stack in cents (default: 25)",
    )
    parser.add_argument(
        "--ch-drift",
        type=float,
        default=0.3,
        metavar="D",
        help="Choir slow per-voice pitch wander 0-1 (default: 0.3)",
    )
    parser.add_argument(
        "--ch-breath",
        type=float,
        default=0.2,
        metavar="B",
        help="Choir pulse-to-hiss balance 0-1 (default: 0.2)",
    )
    parser.add_argument(
        "--ch-bandwidth",
        type=float,
        default=1.0,
        metavar="W",
        help="Choir formant bandwidth scaling; below 1 rings tighter (default: 1)",
    )
    parser.add_argument(
        "--ch-skirt",
        type=float,
        default=0.5,
        metavar="K",
        help="Choir grain attack 0-1; 0 clean and hollow, 1 buzzy (default: 0.5)",
    )
    parser.add_argument(
        "--ch-spread",
        type=float,
        default=0.8,
        metavar="S",
        help="Choir stereo width of the stack 0-1 (default: 0.8)",
    )

    # Talk parameters
    parser.add_argument(
        "--tk-freq",
        type=float,
        default=110.0,
        metavar="HZ",
        help="Talk fundamental frequency in Hz (default: 110)",
    )
    parser.add_argument(
        "--tk-text",
        default="hello world",
        metavar="TEXT",
        help='Words to babble (default: "hello world")',
    )
    parser.add_argument(
        "--tk-rate",
        type=float,
        default=3.5,
        metavar="N",
        help="Talk syllables per second (default: 3.5)",
    )
    parser.add_argument(
        "--tk-consonants",
        type=float,
        default=0.8,
        metavar="C",
        help="Talk consonant strength 0-1; 0 = bare vowels (default: 0.8)",
    )
    parser.add_argument(
        "--tk-contour",
        type=float,
        default=4.0,
        metavar="SEMI",
        help="Talk pitch fall per phrase in semitones; negative rises (default: 4)",
    )
    parser.add_argument(
        "--tk-voice",
        choices=VOICE_TYPES,
        default="tenor",
        help="Talk formant table (default: tenor)",
    )
    parser.add_argument(
        "--tk-formant-shift",
        type=float,
        default=0.0,
        metavar="SEMI",
        help="Talk vocal tract scaling in semitones (default: 0)",
    )
    parser.add_argument(
        "--tk-breath",
        type=float,
        default=0.1,
        metavar="B",
        help="Talk hiss under the voiced segments 0-1 (default: 0.1)",
    )
    parser.add_argument(
        "--tk-jitter",
        type=float,
        default=0.05,
        metavar="J",
        help="Talk per-period pitch and level irregularity 0-1 (default: 0.05)",
    )

    # Effects chain (applies to any mode; defaults are a no-op)
    parser.add_argument(
        "--drive",
        type=float,
        default=0.0,
        metavar="D",
        help="Saturation amount 0-1 (default: 0)",
    )
    parser.add_argument(
        "--fold",
        type=float,
        default=0.0,
        metavar="F",
        help="Wavefolder amount 0-4 (default: 0)",
    )
    parser.add_argument(
        "--crush-bits",
        type=int,
        default=16,
        metavar="B",
        help="Bitcrusher bit depth 1-16; 16 = off (default: 16)",
    )
    parser.add_argument(
        "--crush-rate",
        type=float,
        default=0.0,
        metavar="HZ",
        help="Sample-hold rate in Hz; 0 = off (default: 0)",
    )
    parser.add_argument(
        "--filter",
        choices=FILTER_TYPES,
        default="off",
        help="Resonant filter type; off = bypass (default: off)",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=1000.0,
        metavar="HZ",
        help="Filter cutoff in Hz (default: 1000)",
    )
    parser.add_argument(
        "--resonance",
        type=float,
        default=0.707,
        metavar="Q",
        help="Filter resonance Q 0.5-20 (default: 0.707)",
    )
    parser.add_argument(
        "--cutoff-end",
        type=float,
        default=0.0,
        metavar="HZ",
        help="Filter sweep target in Hz; 0 = static (default: 0)",
    )
    parser.add_argument(
        "--formant",
        choices=("off", *VOWELS),
        default="off",
        help="Impose a sung vowel on any mode; off = bypass (default: off)",
    )
    parser.add_argument(
        "--formant-amount",
        type=float,
        default=1.0,
        metavar="M",
        help="Formant dry/wet mix 0-1 (default: 1)",
    )
    parser.add_argument(
        "--formant-shift",
        type=float,
        default=0.0,
        metavar="SEMI",
        help="Formant vocal-tract scaling in semitones (default: 0)",
    )

    # ADSR envelope (applies to any mode; defaults are a no-op)
    parser.add_argument(
        "--attack",
        type=float,
        default=0.0,
        metavar="S",
        help="Envelope attack time in seconds (default: 0)",
    )
    parser.add_argument(
        "--decay",
        type=float,
        default=0.0,
        metavar="S",
        help="Envelope decay time in seconds (default: 0)",
    )
    parser.add_argument(
        "--sustain",
        type=float,
        default=1.0,
        metavar="L",
        help="Envelope sustain level 0-1 (default: 1.0)",
    )
    parser.add_argument(
        "--release",
        type=float,
        default=0.0,
        metavar="S",
        help="Envelope release time in seconds (default: 0)",
    )

    args = parser.parse_args()

    if args.bytebeat:
        print(
            f"Generating {args.duration}s bytebeat (a={args.bb_a} b={args.bb_b} "
            f"c={args.bb_c} d={args.bb_d}) at {args.sample_rate} Hz..."
        )
        samples = generate_bytebeat(
            args.duration,
            args.sample_rate,
            a=args.bb_a,
            b=args.bb_b,
            c=args.bb_c,
            d=args.bb_d,
            stereo=args.stereo,
        )
    elif args.fm:
        print(
            f"Generating {args.duration}s FM (carrier={args.fm_freq} Hz "
            f"ratio={args.fm_ratio} index={args.fm_index}) at {args.sample_rate} Hz..."
        )
        samples = generate_fm(
            args.duration,
            args.sample_rate,
            carrier=args.fm_freq,
            ratio=args.fm_ratio,
            index=args.fm_index,
            stereo=args.stereo,
        )
    elif args.harmonics:
        print(
            f"Generating {args.duration}s harmonics (base={args.harm_freq} Hz "
            f"count={args.harm_count} decay={args.harm_decay}) at {args.sample_rate} Hz..."
        )
        samples = generate_harmonics(
            args.duration,
            args.sample_rate,
            freq=args.harm_freq,
            count=args.harm_count,
            decay=args.harm_decay,
            stretch=args.harm_stretch,
            odd_only=args.harm_odd,
            drift=args.harm_drift,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.swarm:
        print(
            f"Generating {args.duration}s swarm (freq={args.swarm_freq} Hz "
            f"voices={args.swarm_voices} wave={args.swarm_wave} "
            f"detune={args.swarm_detune}c drift={args.swarm_drift}) "
            f"at {args.sample_rate} Hz..."
        )
        samples = generate_swarm(
            args.duration,
            args.sample_rate,
            freq=args.swarm_freq,
            voices=args.swarm_voices,
            wave_shape=args.swarm_wave,
            detune=args.swarm_detune,
            drift=args.swarm_drift,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.graincloud:
        print(
            f"Generating {args.duration}s grain cloud (density={args.gc_density}/s "
            f"grain={args.gc_grain_ms}ms pitch={args.gc_pitch} Hz "
            f"spread=±{args.gc_spread} source={args.gc_source}) "
            f"at {args.sample_rate} Hz..."
        )
        samples = generate_graincloud(
            args.duration,
            args.sample_rate,
            density=args.gc_density,
            grain_ms=args.gc_grain_ms,
            pitch=args.gc_pitch,
            spread=args.gc_spread,
            source=args.gc_source,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.crackle:
        print(
            f"Generating {args.duration}s crackle (density={args.ck_density}/s "
            f"tone={args.ck_tone} Hz decay={args.ck_decay_ms}ms) "
            f"at {args.sample_rate} Hz..."
        )
        samples = generate_crackle(
            args.duration,
            args.sample_rate,
            density=args.ck_density,
            tone=args.ck_tone,
            decay_ms=args.ck_decay_ms,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.pluck:
        print(
            f"Generating {args.duration}s plucks (freq={args.pk_freq} Hz "
            f"decay={args.pk_decay} interval={args.pk_interval}s) "
            f"at {args.sample_rate} Hz..."
        )
        samples = generate_pluck(
            args.duration,
            args.sample_rate,
            freq=args.pk_freq,
            decay=args.pk_decay,
            interval=args.pk_interval,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.riser:
        print(
            f"Generating {args.duration}s riser ({args.rs_direction} "
            f"freq={args.rs_freq} Hz octaves={args.rs_octaves} "
            f"voices={args.rs_voices} noise={args.rs_noise}) "
            f"at {args.sample_rate} Hz..."
        )
        samples = generate_riser(
            args.duration,
            args.sample_rate,
            freq=args.rs_freq,
            octaves=args.rs_octaves,
            voices=args.rs_voices,
            detune=args.rs_detune,
            noise_mix=args.rs_noise,
            curve=args.rs_curve,
            direction=args.rs_direction,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.drum:
        print(
            f"Generating {args.duration}s {args.dr_type} drum "
            f"(tune={args.dr_tune} decay={args.dr_decay} tone={args.dr_tone}) "
            f"at {args.sample_rate} Hz..."
        )
        samples = generate_drum(
            args.duration,
            args.sample_rate,
            drum_type=args.dr_type,
            tune=args.dr_tune,
            decay=args.dr_decay,
            tone=args.dr_tone,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.modal:
        print(
            f"Generating {args.duration}s modal {args.md_material} "
            f"(freq={args.md_freq} Hz decay={args.md_decay} "
            f"brightness={args.md_brightness} interval={args.md_interval}s) "
            f"at {args.sample_rate} Hz..."
        )
        samples = generate_modal(
            args.duration,
            args.sample_rate,
            freq=args.md_freq,
            material=args.md_material,
            decay=args.md_decay,
            brightness=args.md_brightness,
            interval=args.md_interval,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.vocal:
        print(
            f"Generating {args.duration}s vocal {args.vo_voice} "
            f'"{args.vo_vowels}" (freq={args.vo_freq} Hz '
            f"shift={args.vo_formant_shift} breath={args.vo_breath} "
            f"voices={args.vo_voices}) at {args.sample_rate} Hz..."
        )
        samples = generate_vocal(
            args.duration,
            args.sample_rate,
            freq=args.vo_freq,
            vowels=args.vo_vowels,
            voice=args.vo_voice,
            formant_shift=args.vo_formant_shift,
            vibrato_rate=args.vo_vibrato_rate,
            vibrato_depth=args.vo_vibrato_depth,
            jitter=args.vo_jitter,
            breath=args.vo_breath,
            voices=args.vo_voices,
            detune=args.vo_detune,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.choir:
        print(
            f"Generating {args.duration}s choir {args.ch_voice} "
            f'"{args.ch_vowels}" (freq={args.ch_freq} Hz '
            f"voices={args.ch_voices} drift={args.ch_drift} "
            f"skirt={args.ch_skirt}) at {args.sample_rate} Hz..."
        )
        samples = generate_choir(
            args.duration,
            args.sample_rate,
            freq=args.ch_freq,
            vowels=args.ch_vowels,
            voice=args.ch_voice,
            formant_shift=args.ch_formant_shift,
            voices=args.ch_voices,
            detune=args.ch_detune,
            drift=args.ch_drift,
            breath=args.ch_breath,
            bandwidth=args.ch_bandwidth,
            skirt=args.ch_skirt,
            spread=args.ch_spread,
            seed=args.seed,
            stereo=args.stereo,
        )
    elif args.talk:
        print(
            f"Generating {args.duration}s talk {args.tk_voice} "
            f'"{args.tk_text}" (freq={args.tk_freq} Hz '
            f"rate={args.tk_rate}/s consonants={args.tk_consonants} "
            f"contour={args.tk_contour}) at {args.sample_rate} Hz..."
        )
        samples = generate_talk(
            args.duration,
            args.sample_rate,
            freq=args.tk_freq,
            text=args.tk_text,
            rate=args.tk_rate,
            consonants=args.tk_consonants,
            contour=args.tk_contour,
            voice=args.tk_voice,
            formant_shift=args.tk_formant_shift,
            breath=args.tk_breath,
            jitter=args.tk_jitter,
            seed=args.seed,
            stereo=args.stereo,
        )
    else:
        print(
            f"Generating {args.duration}s of {args.noise_color} noise at {args.sample_rate} Hz..."
        )
        samples = generate_random_audio(
            args.duration,
            args.sample_rate,
            color=args.noise_color,
            seed=args.seed,
            stereo=args.stereo,
        )

    samples = apply_effects(
        samples,
        args.sample_rate,
        drive=args.drive,
        fold=args.fold,
        crush_bits=args.crush_bits,
        crush_rate=args.crush_rate,
        filter_type=args.filter,
        cutoff=args.cutoff,
        resonance=args.resonance,
        cutoff_end=args.cutoff_end,
        formant=args.formant,
        formant_amount=args.formant_amount,
        formant_shift=args.formant_shift,
    )
    samples = apply_adsr(
        samples,
        args.sample_rate,
        attack=args.attack,
        decay=args.decay,
        sustain=args.sustain,
        release=args.release,
    )

    write_wav(args.output, samples, args.sample_rate)
    print(f"Written to {args.output}")
