# hexapod_twin.audio: sound for TwinForge

UI sounds, surface-dependent footsteps, robot events, a load-dependent servo loop and looping
world ambiences. Every sound is **procedurally synthesised** with numpy/scipy; there are no samples
and no downloads. Everything is simulation audio.

## API (SPEC_V2 section 9.3)

```python
from hexapod_twin.audio import AudioEngine, SURFACES, AMBIENTS, pre_init
pre_init()                      # optional, before pygame.init(): 44.1 kHz / 512-sample buffer
pygame.init()
audio = AudioEngine(settings)   # never raises; silent no-op without a device or with settings.sound False
audio.ui("select")              # move select back toggle_on toggle_off error start screenshot record_start record_stop slider
audio.footstep("grass", strength=0.8, pan=-0.3)   # returns True if it actually played (rate-limited)
audio.bump("wood")              # obstacle material, e.g. WorldSpec.geom_surface(name); unknown -> "rock"
audio.servos(tel.servo_current_a, moving)          # every frame
audio.set_ambient(world.ambient)                   # crossfades (2 s); None / "none" = silence
audio.event("arm")              # arm disarm mode_auto mode_manual ir_detect estop pid_off pid_on warning failure chirp
audio.set_volumes(master=.8, sfx=1, ambient=.6); audio.pause_all(); audio.resume_all()
audio.update(dt)                # every frame: settings sync, crossfades, background loads
audio.close()
```

How the engine stays forgiving:

- **Names.** Unknown names log one warning and fall back. Aliases work: `boulder`→rock,
  `tree`/`crate`/`log`→wood, `mud`→wet_sand, `grassland`→meadow, `mountain`→alpine, and so on
  (`catalog.py`).
- **One mixer.** Every `AudioEngine` shares one refcounted backend. The menu and the simulator can
  each create one, and the mixer closes with the last handle. `get_audio(settings)` returns a shared
  handle.
- **Live settings.** `update()` re-reads `settings.sound`, `master_volume`, `sfx_volume` and
  `ambient_volume` (attribute or dict; defaults True/0.8/1.0/0.6). Switching sound on later starts
  the mixer and the requested ambience.
- **Mixer setup.** 44.1 kHz, 16-bit stereo, 512-sample buffer, 32 channels:
  - channels 0-1 are reserved for the ambience crossfade;
  - channels 2-4 are reserved for the three servo layers.
- **Voice limits.** step 6, bump 3, ui 3, event 4; the oldest voice fades out first.
- **Cooldowns.** move 35 ms, slider 30 ms, other UI 60 ms, ir_detect 350 ms, warning 1 s,
  failure 2.5 s, bumps 120 ms.
- **Footstep limiter.** At most 3 touchdowns per 120 ms window (one tripod), layered at
  0 / −3 / −5 dB when within 12 ms of each other. A token bucket allows a sustained 9 steps/s with
  a burst of 6. A real tripod gait (one tripod every 0.6 s) is never throttled.
- **Pan.** Panning uses `Channel.set_volume(l, r)`, set before `play()` on an idle channel. The
  pan law gives (1, 1) at the centre and constant power towards the sides. A capture with the SDL
  disk driver confirmed that a hard-right step has a silent left channel.
- **Missing WAVs.** A missing WAV is regenerated into `cache_dir()/audio` (falling back to
  `%LOCALAPPDATA%/TwinForge/cache/audio`). Ambiences load in a background thread.

## Files

| file | content |
|---|---|
| `catalog.py` | names, aliases, loudness targets, cooldowns, voice limits (no numpy/pygame) |
| `dsp.py` | filters, envelopes, circular (loop-safe) noise/LFO/reverb, K-weighted loudness, WAV I/O |
| `recipes.py` | one recipe per sound + `render(key)` (DC removal, fades, loudness normalisation) |
| `bank.py` | asset/cache lookup, on-demand generation, `build_all()` + `manifest.json` |
| `engine.py` | `AudioEngine`, `NullAudioEngine`, `get_audio`, `pre_init` |

Rebuild the bank, which writes 168 WAVs plus the manifest and CREDITS (~18 s, 48.7 MB):
`.venv\Scripts\python.exe scripts\build_sounds.py`. Add `--analyze DIR` to get metrics.json and
waveform/spectrogram PNGs.

To audition every sound: `.venv\Scripts\python.exe scripts\sound_board.py` (keyboard or gamepad,
with a walk preview).

## Sound design notes

**Scale.** The robot weighs 2.75 kg and walks on six rubber-tipped legs, so every footstep is a
soft, short event (60-190 ms), never a boot. All footsteps share a "rubber tip": a pitch-dropping
damped sine at 85-240 Hz (rising from ×1.4-1.9) with a soft 1.2 ms attack, plus a muffled click.
Each surface adds its own texture. There are 6 variations per surface: each one re-draws its
filter corners, resonance frequencies, grain counts, timings and durations.

| surface | made of |
|---|---|
| grass | granular high-band noise swish (1.8-9 kHz, 4th-order LP 8.5 kHz) + spring-back swish + blade ticks + gentle body |
| leaves | 45-90 crisp band-passed crackle grains (2-10 kHz, gamma-timed) + low crunch grains + rustle |
| moss | low-passed (450-800 Hz) pat + 85-115 Hz thump, nearly no highs |
| dirt | 85-125 Hz thud + LP noise + sparse fine grit (2.8-7.5 kHz) |
| sand | dense granular "shff" (350 Hz-3.8 kHz, 10-22 ms attack) + low-passed crunch |
| wet_sand | squelch: noise through a resonator sweeping 1.2 kHz → 400 Hz, damp pat, lift-off suction blip, plips |
| gravel | 7-16 pebble micro-impacts, each 3 modes at 1.8-5.5 kHz (2-6 ms) + thud |
| rock | hard tap + short inharmonic modal ring (0.9-1.6 kHz × 1/2.3/3.9/5.5) |
| snow | compressing crunch: 60-120 grains with rising density, a faint "squeak" resonance, then stop |
| concrete | clean band-passed tap + 3 early reflections (6-24 ms) + a 0.18 s room tail |
| wood | hollow knock: plank modes at 260-420 Hz × 1/2.6/4.1/6 + 150-200 Hz cavity |
| metal | light clink: free-bar modes (×1/2.76/5.40/8.93) from 1.6-2.5 kHz, 35-60 ms decay, rubber-softened |
| regolith | coarse, darker granular crunch (LP about 2 kHz), dry, more thud |
| water | band-passed splash + 3-7 rising bubbles (van den Doel model) + later droplets |
| cactus | soft thud + leathery 0.4-1.4 kHz body + a few needle ticks (5-10 kHz) |

- **Bumps (3 per surface).** The surface recipe runs at about 1.9× intensity (longer, with more
  grains and lower modes). On top sits a 3D-printed-shell knock (modes at 380-620 Hz) and a
  65-85 Hz body-weight thud. Bumps are 5 dB louder than footsteps.
- **Servo loop.** It models 18 × MG995 and has three seamless 6 s layers, crossfaded by the total
  servo current. Each layer has an 80 ms attack and a 300 ms release, and the level follows
  sqrt(level) × 0.55. The layers come in by current:
  - `idle` comes in above about 0.3 A;
  - `walk` takes over from 2 to 9 A while moving;
  - `strain` takes over from 9 to 15 A.

  The rising pitch (520 → 820 → 1180 Hz) gives a "pitch follows load" impression without
  resampling. Each layer is made of:
  - a 50 Hz PWM hold buzz: 18 slightly detuned pulse trains of soft 1.2 ms grains through
    gearbox/case resonances at 0.9, 1.9 and 3.1 kHz;
  - a geared motor whine: 6 detuned voices with harmonics, a slower gear stage and slow random
    speed wobble;
  - gear-mesh grit.

  A 3.8 kHz 2nd-order low-pass ("inside the shell") keeps it from getting shrill.
- **Remote buzzer events.** These copy `RemoteController.ino`: `mode_auto` = 3000 Hz for 200 ms,
  `mode_manual` = 2000 Hz for 60 ms, `arm` = 3200 Hz for 150 ms after a 170 → 880 Hz power-up
  sweep, `disarm` = 1500 Hz for 150 ms then an 820 → 150 Hz power-down, `chirp` = the boot
  double-beep at 2500 Hz (80 ms, 120 ms gap). The piezo is softened into a near-sine (2nd/3rd
  harmonics at −20/−28 dB) plus a warm sub-octave, with 5 ms attack, 30 ms release and a small room.
- **Other events.**
  - `ir_detect`: a soft 1.3 kHz falling blip.
  - `estop`: a 4-pulse 880/660 Hz rounded-square alert.
  - `pid_on`/`pid_off`: G5↔D6 bells.
  - `warning`: a gentle F#5 → C#5 two-tone.
  - `failure` (2.2 s): a pop, then sparks with a decaying rate, hiss and a 100 Hz arc buzz, then
    the rail powering down.
- **UI.** `move`/`slider` are tiny 2.1/3 kHz ticks. `select` is a soft mallet fifth, `back` a
  falling pop, `toggle_on`/`toggle_off` rising/falling C6-G6 pairs and `error` a low double
  "bonk". `start` is an E-major arpeggio with a whoosh and a low swell. `screenshot` is a two-click
  shutter with a spring whir, and `record_start`/`record_stop` are 3- and 2-note motifs.
- **Ambiences.** Stereo, 30 s each (the menu is 40 s). They are built only from *circular*
  operations, so they loop seamlessly by construction:
  - FFT-filtered noise;
  - periodic random LFOs;
  - events added with wrap-around;
  - circular-convolution reverb;
  - oscillators quantised to whole cycles per loop.

| ambience | layers |
|---|---|
| menu | warm D-major pad (Dmaj9 → Bm9 → Gmaj9 → Aadd9, 10 s each, 3 s crossfades), detuned additive voices with a slow brightness sweep, soft sub, sparse pentatonic shimmer, 2.8 s reverb |
| lab | low room tone + HVAC airflow + 118 Hz fan blade tone + faint 100 Hz mains hum (−5 dB trim) |
| meadow | breeze with gusts (brighter when stronger) + skylark-like warbling, two-note tits, sparrow chips (FM-chirp syllables, random pitch/tempo/count), a passing bee, distant crickets |
| forest | low wind in the trees + gusty granular leaf rustle + thrush phrases (repeated, song-thrush style), tits, a distant dove and woodpecker drumming, 1.6 s forest reverb, soft bubbling creek off to the left |
| alpine | strongly gusty wind + a narrow whistle that rises with the gusts + low rumble + a distant hawk cry with cliff echoes |
| beach | 4 wave swells per loop (approach roar → crash → wash → foam fizz), surf floor, breeze, 2 gull call series |
| desert | dry gusty wind + wind-blown sand hiss (granular, 3.5-14 kHz, lagged L/R gusts) |
| mars | thin low-passed wind (< 320 Hz, slow gusts) + a subtle detuned 110/165/220 Hz drone with a faint high partial in a 3.5 s reverb |

**Levels.** Loudness is BS.1770 K-weighted ("LUFS-ish"). One-shots are measured on their loudest
200 ms window, loops on gated integrated loudness. Every file hits its target within ±0.3 dB, and
none needed peak limiting.

| category | target | max true peak |
|---|---|---|
| footsteps | −27 | −3.4 dBFS |
| bumps | −22 | −1.8 dBFS |
| UI | −23 (move/slider −28) | −2.5 dBFS |
| events | −20 (ir_detect −25, failure/estop −17) | −8.1 dBFS |
| servo layers | −26 | −9.1 dBFS |
| ambiences | −26 (then × ambient_volume 0.6 and a per-world trim) | −10.6 dBFS |

**Checks.** `build_sounds.py --analyze` verifies:
- sample peak < −1 dBFS and true peak (4× oversampled) < −1 dBFS;
- DC < 1e-3;
- faded edges;
- footstep durations of 40-200 ms;
- loop seams: the step across each loop point must not be larger than the largest step among the
  neighbouring ±2 ms of samples (worst ratio 0.80, amb:menu).

Surface distinguishability: a leave-one-out nearest-centroid classifier using only 1/3-octave
spectra identifies the surface of **90 %** of the 90 footsteps. The confusions are acoustically
adjacent pairs (snow/water, dirt/cactus).

**Live mix check.** An SDL `disk`-driver capture of the real mixer output was taken at the final
levels, with default settings (master 0.8, ambient 0.6). The scene was a meadow walk with a tripod
every 0.6 s, servo current 7.6-13.6 A, arm/IR/mode events and a bump. Results: peak −4.3 dBFS,
0 clipped samples, about −25.6 LUFS integrated.
