# sound-generator

Pure-Python audio toy: synthesize WAV clips from formulas (the `generate` CLI), sonify binary files (`databend`), and drive it all from a local web UI (`ui/`). Output targets DAW use (Ableton) — clips, textures, granulation fodder.

## Layout

- `src/sound_generator/` — the synthesis package (installed editable via uv; `[project.scripts]` exposes `generate` and `databend`):
  - `dsp.py` — shared helpers (`_pan_gains`, `_new_buffer`, `_add_event`, `_normalize`, `_waveform`) + constants (`NOISE_COLORS`, `WAVEFORMS`, `GRAIN_SOURCES`, `FILTER_TYPES`, `DRUM_TYPES`, `RISER_DIRECTIONS`, `MODAL_MATERIALS`, `VOWELS`, `VOICE_TYPES`, `VOWEL_FORMANTS`, `CHORD_VOICINGS`, `DUB_RHYTHMS`, `PERC_KITS`, `WEATHER_KINDS`, `LOOP_MODES`) + `_formant_coeffs`, and the loop/tempo helpers `_add_wrapped`, `_step_onsets`, `_blep_saw`. Root of the import DAG — imports nothing from the package.
  - `tones.py` — random (white/pink/brown noise), bytebeat, fm, harmonics.
  - `textures.py` — swarm, graincloud, crackle, pluck, riser.
  - `percussion.py` — drum one-shots (kick/snare/hihat/sub) and modal resonators, struck or bowed (lazy `scipy.signal` import).
  - `ambient.py` — looping beds built on the clip's own FFT grid: drone (PADsynth), freeze (spectral freeze of a recording), room (tape/hum/rumble), weather (rain/wind/water).
  - `sequence.py` — tempo-locked patterns on a 16th grid: dub chords, acid line, rumble kick, euclidean percussion. Builds on `percussion.py`; lazy `scipy.signal` import.
  - `vocal.py` — vocal synthesis (lazy `scipy.signal` import). `generate_vocal` filters a Rosenberg glottal source through a time-varying formant bank; `generate_choir` does the same physics by FOF granular synthesis (one formant grain per pitch period, segment-wise `fftconvolve`); `generate_talk` drives the same bank from a text-derived phoneme timeline. Shared: `_parse_vowels`, `_vowel_track`, `_voice_layout`, `_phase_and_periods`, `_glottal_source`, `_formant_bank`.
  - `effects.py` — `apply_effects` (drive/fold/crush/static vowel formant filter/resonant sweep filter), `apply_adsr`.
  - `wav.py` — `wav_bytes` / `write_wav` (24-bit) and `read_wav` (16/24/32-bit PCM).
  - `cli.py` — argparse + mode dispatch (`generate` entry point).
  - `databend.py` — standalone binary-file sonifier (audify/scale/granular modes; `databend` entry point). Independent of the rest of the package.
  - `__init__.py` — public API re-exports (generators, effects, `write_wav`, constants).
- `ui/server.py` — FastAPI backend; `import sound_generator as generate`. `ui/static/` — vanilla-JS frontend (no build step, no CDN).
- `tests/` — pytest suites mirroring the package: `test_contract.py` (cross-mode sample-contract invariants + parametrized generator lists), `test_tones.py`, `test_textures.py`, `test_percussion.py`, `test_ambient.py`, `test_sequence.py`, `test_cli.py`, `test_vocal.py`, `test_effects.py`, `test_wav.py`, `test_server.py`, with shared spectral helpers in `tests/helpers.py`.
- `clips/` — WAVs saved from the web UI (gitignored, created on demand).

## Commands

```bash
uv run generate 5 --swarm --stereo             # CLI synthesis
uv run generate --bars 8 --bpm 122 --drone --stereo  # tempo-locked loop
uv run uvicorn ui.server:app --port 8765       # web UI at http://localhost:8765
uv run ruff format . && uv run ruff check .    # format + lint
uv run ty check                                # type check
uv run pytest -q                               # full test suite
```

Run all four gates after every non-trivial change (see global workflow).

## Architecture invariants

- **Sample contract**: every generator returns float32, values in [-1, 1], shape `(n,)` mono or `(n, 2)` stereo (`stereo=True` kwarg). Channel count in WAV writers is inferred from `ndim` — never from a parameter.
- **Signal chain**: generator → `apply_effects` → `apply_adsr` → WAV. Effects and envelope default to exact no-ops.
- **Loop contract**: every mode in `LOOP_MODES` (and `modal` with `bow > 0`) must join end to start without a click. Beds get there by using only whole cycles per clip; sequences by mixing tails with `_add_wrapped`. `apply_effects(loop=True)` runs static filters twice and keeps the second pass so filter state matches at the seam. Filter sweeps and ADSR fades cannot loop.
- **Dry output**: no reverb or delay in the generators or effects chain — those are added in Ableton.
- **Seed discipline**: stochastic generators take `seed`; RNG draws happen in a fixed order regardless of channel count, so a pinned seed gives the same performance in mono and stereo. Never use global `np.random` — always `np.random.default_rng(seed)`.
- **Adding a synthesis mode touches three layers**, each with a single extension point:
  1. `src/sound_generator/`: `generate_<mode>()` in `tones.py`, `textures.py`, `percussion.py`, `vocal.py`, `ambient.py`, or `sequence.py`, re-export in `__init__.py`, mutually-exclusive CLI flag + prefixed params (`--xx-*`) in `cli.py` (loop modes are a data entry in `_LOOP_MODE_SPECS`, not hand-written argparse). Tests go in the matching `tests/test_*.py` plus the parametrized lists in `tests/test_contract.py`.
  2. `ui/server.py`: `<X>Params` model, `<X>Render`/`<X>Clip` in both discriminated unions, one `isinstance` branch in `_synthesize`.
  3. `ui/static/app.js`: `state.params.<mode>` defaults, `PARAM_DEFS` entries, `suggestName()` case; tab + pane in `index.html`.
- Frontend/backend API field names must match exactly (snake_case, e.g. `crush_bits`); the swarm API field `wave` maps to the `wave_shape` kwarg in dispatch.
- The frontend rolls a client-side seed when none is pinned and reuses it for Save, so a saved clip is identical to the last preview. Reroll happens only on the Generate button (and Randomize, which also draws fresh values for the active mode's params + effects — never the ADSR).
- Frontend controls are built once from `PARAM_DEFS`; any programmatic state change (e.g. Randomize) must call `syncControls()` to refresh the DOM. Parameter hints live ONLY in `title`-attribute tooltips — no inline hint elements (they caused layout shift on hover).

## Gotchas

- Karplus-Strong (`generate_pluck`): excitation noise must be mean-subtracted (the loop filter has unity DC gain) and the loop adds half a sample of delay — effective pitch is `sr / (period + 0.5)`.
- scipy stays off the package's default import path — `scipy.signal.lfilter` is imported lazily inside the filter branch of `apply_effects`, inside `generate_modal`, inside `sequence._sweep_lowpass`, and inside `vocal._formant_bank`. Keep it that way (server startup and most tests never pay the import).
- Effects chain order is drive → fold → crush → formant → resonant filter. The resonant filter stays LAST. Both the formant stage and the resonant filter are gated on their `"off"` value — when off neither may touch a single sample (the no-op contract is bit-exact, and tests lock it).
- The effects-panel formant filter is static (one vowel, no morph) and always uses the tenor table, with `formant_shift` standing in for voice type. Morphing belongs to the generators in `vocal.py`, which own the time-varying bank.
- Drum one-shots put one hit at t=0 and pad shorter hits with silence; the filter's per-block denormal flush exists because those silent pads would otherwise stall `lfilter`.
- `generate_modal` draws its per-mode pans for the FULL material table before Nyquist skipping, so the RNG draw order is independent of freq, sample rate, and channel count.
- Frontend Randomize: `LOG_RANDOM_KEYS` matches by param key — a 0–1 param whose key collides with a Hz-param key (drum's `tone` vs crackle's `tone`) needs a `RANDOM_OVERRIDES` entry or it randomizes wrongly.
- `generate_talk` is a thin layer over the Phase-1 machinery: text → `_syllables` → `_talk_timeline` → per-block formant targets + sample-rate source gates → `_formant_bank`. The `_box_smooth` pass over the targets IS the coarticulation — without it the tract jumps between phonemes and it stops sounding like a mouth.
- `generate_choir` convolves per 0.5 s segment per formant, so its cost is independent of `voices` — a 16-singer stack renders as fast as a 2-singer one. Don't rewrite it as a per-grain loop.
- `generate_vocal`'s glottal source has **no Python loop over pitch periods** — integrating instantaneous frequency gives a phase whose integer part is the sample-to-period map, and indexing the per-period jitter arrays with it sample-and-holds them. Keep it vectorised; a per-period loop blows the perf budget at 30 s.
- The glottal pulse train is differentiated before the formant bank (lip radiation). Without that +6 dB/octave tilt the source's rolloff buries the formants under the fundamental and every vowel sounds the same. The breath-noise layer is deliberately *not* differentiated — it is already flat.
- Choir `breath` is not a brightness control: its noise goes through the same formant grains as the pulses, so voiced and hissy share an envelope. The thing that changes is periodicity — test it with the harmonic comb, not ZCR or centroid.
- Formant placement can only be measured with a noise source (`breath=1.0`); a voiced source only has energy at harmonics, so its spectral peak is the nearest harmonic, not the formant. `tests/test_vocal.py` does it this way.
- `_formant_coeffs` returns `None` for formants at/above Nyquist rather than dropping them, so `_formant_bank` can hold one filter state per table slot even as a formant crosses Nyquist mid-morph.
- `VOWEL_FORMANTS` is wrapped in `# fmt: off` so it stays a scannable data table against the published source. Don't remove the pragma.
- Frontend `PARAM_DEFS` supports `type: "text"`; text defs have no min/max, so `randomizePatch()` skips them unless they have a `RANDOM_OVERRIDES` entry.
- Tempo is global: the UI keeps it in `state.length.bpm` and injects `bpm` into the params of `TEMPO_MODES`; the CLI uses `--bpm`. Opening a tempo mode switches clip length to bars, because patterns only loop on whole bars.
- Whole-bar clip lengths often have a large prime factor, which makes a full-length FFT several times slower. Count full-length transforms in `ambient.py` before adding more; `_scatter` mixes events directly for this reason.
- `generate_acid` nudges its tuning so the oscillator completes whole cycles per clip — that is what closes the loop, so don't "fix" the pitch.
- Freeze sources are saved clips, looked up by filename in `CLIPS_DIR`; the UI's clip select is hand-written and refilled by `refreshFreezeSources`.
- Spectral tests on windowed/granular material need wide tolerances (a 60 ms Hanning grain has a ~±30 Hz main lobe).
- `tests/test_server.py` monkeypatches `server.CLIPS_DIR` — server code must resolve it at call time via the module global.
- A user-level ruff config flags shebang lines in non-executable files — don't add shebangs.
- Perf budget: any 30 s / 44.1 kHz stereo render should stay well under 1 s (auto-render UX in the web UI).
- Browser drag-out (`DownloadURL`) is a macOS file promise: Finder accepts it, Ableton does not (it needs real file paths, which web pages can't put on a drag). The supported Ableton workflow is adding `clips/` to Live's Places sidebar — don't chase direct browser-to-Ableton drags.
