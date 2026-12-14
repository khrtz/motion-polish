<h1 align="center">motion-polish</h1>

<h3 align="center">A pipeline that retargets motion capture, generated motion, video pose estimates and library clips onto a game character's skeleton and cleans them into clips a game can use as they are.</h3>

<p align="center">
  <a href="README.md">日本語</a> ・ English
</p>

<p align="center">
  <img alt="license MIT" src="https://img.shields.io/badge/license-MIT-f47230?style=flat-square">
  <img alt="Python 3.10 to 3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-666666?style=flat-square">
  <img alt="deps: numpy and scipy" src="https://img.shields.io/badge/deps-numpy%20%2B%20scipy-666666?style=flat-square">
</p>

<p align="center">
  <img src="docs/images/hero.gif" alt="Two Quaternius UAL mannequins doing the same walk. Left: only retargeted. Right: through motion-polish. Orange dots on the floor mark the ball of the foot on frames detected as planted: on the left they spread (the foot slides), on the right there is one dot per step." width="900">
</p>

<p align="center"><sub>One CMU 35_01 walk cycle with slide, jitter, twist flips, sinking and an open seam added on purpose, played for three cycles. Left: plain transfer. Right: motion-polish. Orange dots: the ball of the foot on planted frames (a sliding foot spreads them). Rendered with Blender <code>-b</code> (<a href="scripts/render_hero.py">scripts/render_hero.py</a>). Still: <a href="docs/images/hero.png">hero.png</a>.</sub></p>

**motion-polish** takes motion from anywhere through a fixed set of stages and turns it into usable clips
on a game skeleton. Inputs: BVH, glTF / GLB / VRM, CMU ASF / AMC, SMPL-family arrays, joint-position-only
arrays, and FBX through Blender. Stages: retargeting (bone name maps, A-pose vs T-pose, bone roll, leg
length), jitter removal, foot locking, floor penetration, single-frame rotation flips, loop extraction
and seams, matching the game's movement speed, per-chain lag (follow-through), and anticipation /
overshoot.

Every clip is measured with [motion-audit](https://github.com/khrtz/motion-audit) before and after.
When a check is worse than in the plain transfer ("before"), the report names the stage it got worse at
and the exit code says so. One config file declares inputs, target skeleton, stages, thresholds and
outputs; batch runs have a per-stage cache, failure isolation and a JSON summary, so CI can call it
directly.

## What it solves

Put library clips or mocap on a game character and the same problems come back every time. Right after
retargeting the feet slide and sink into the floor, loops jump at the seam, twists flip in one frame.
Fixed one clip at a time in a DCC or the engine, the only way to know a fix worked is to look at it,
and with many clips nobody keeps track.

| | By hand in a DCC | Runtime IK in the engine | motion-polish |
|---|---|---|---|
| Where it is fixed | Each clip by hand | Every frame at runtime (the clip still slides) | In one batch before export; the output clips themselves are fixed |
| Did it work? | Look at it | Look at it | motion-audit numbers before and after; regressions reported with the stage name |
| Same input, same result | Depends on the person | — | Config and version are hashed into the outputs; the same config gives the same bytes (tested) |
| Many clips | Time grows with the count | — | Parallel, per-stage cache, one failure does not stop the run |
| CI | No | No | Exit code and `summary.json` |

## Install

```bash
pip install git+https://github.com/khrtz/motion-polish
pip install "motion-polish[yaml] @ git+https://github.com/khrtz/motion-polish"     # YAML configs too
```

The core depends on numpy, scipy and motion-audit only (plus tomli on Python 3.10). Reading FBX calls
Blender in the background (`-b`): pass `--blender`, set `MOTION_POLISH_BLENDER`, or put it on PATH.
Regenerating the figures needs `[figures]` (matplotlib, Pillow).

## Usage

### Command line

```bash
motion-polish init polish.toml        # write an example config
motion-polish stages                  # every stage's settings and defaults (pastes into a config as TOML)
motion-polish run polish.toml -j 4    # batch run
motion-polish inspect clip.glb        # can it be read, bone map, motion-audit values
```

Config file (TOML or YAML; paths relative to the file):

```toml
[run]
name = "locomotion"
cache_dir = ".motion-polish-cache"
jobs = 4

[[inputs]]
path = "mocap/*.bvh"            # glob; for glTF, animation = "Walk*" picks animations
bone_map = "auto"               # mixamo | ual | cmu | cmu_bvh | smpl | vrm | auto | {role = "joint"}
[inputs.stages.loop]            # per-input stage overrides
enabled = true
[inputs.stages.retime]
enabled = true
speed = 1.4                     # how fast the game moves this character (m/s)

[target]
skeleton = "characters/hero.glb"
bone_map = "auto"

[stages.smooth]
cutoff_hz = 6.0

[output]
dir = "out"
formats = ["glb", "bvh"]
glb = "template"                # write the character file with the new clips in it

[audit]
fail_on = "regression"          # regression | gate | never
```

Unknown keys are errors (exit code 3), so a misspelt setting is never silently ignored.

### Python

```python
import motion_polish as mp
from motion_polish.stages.loop import LoopSettings

clip = mp.load("data/cmu/35_01.amc")                     # finds the .asf next to it; CMU bone map
ual = mp.load_skeleton("demo/assets/quaternius_ual/UAL1_Standard.glb")

settings = mp.PolishSettings()
settings.enable("loop", LoopSettings(min_s=0.8, max_s=1.6))
result = mp.polish(clip, settings, target=ual)

cmp = result.comparison()                                # plain transfer vs result (motion-audit)
print(cmp.regressions, result.warnings)                  # [] []
for name in ("foot_slide_total", "floor_penetration", "loop_seam"):
    print(name, cmp.before[name]["value"], "->", cmp.after[name]["value"])
# foot_slide_total 0.194 -> 2.4e-15
# floor_penetration 11.5 -> 3.1e-13
# loop_seam None -> 8.0e-13        (the plain transfer is not a loop, hence None)
mp.write_glb(result.motion, "walk_loop.glb", template="demo/assets/quaternius_ual/UAL1_Standard.glb")
```

Batch runs: `mp.run("polish.toml", jobs=4)` returns a `Summary` with counts, failures and the exit code.

### API at a glance

| Name | What |
|---|---|
| `load(path, **kw)` / `load_skeleton(path)` | Read by extension (.bvh, .glb/.gltf/.vrm, .amc, .npz/.npy, .fbx) |
| `Motion` | Local joint rotations `(F, J, 4)` (w, x, y, z) and local translations `(F, J, 3)`, Y up, metres. `fk()`, `sample()`, `resample()`, `trim()` |
| `Skeleton`, `BONE_MAPS`, `ROLES` | Skeleton, and role (hips, upper_leg_l, ...) to bone name maps |
| `polish(motion, settings, target)` → `Result` | One clip through all stages. `Result.comparison()`, `.warnings`, `.attribution` (regressed check → stage it got worse at) |
| `PolishSettings`, `STAGES`, `StageSpec` | Stage order and settings. `settings.enable("loop", LoopSettings(...))` |
| `run(config, jobs, only, use_cache)` → `Summary` | Batch run of a config file |
| `load_config(path)` | Validate and read a config file |
| `write_glb(motions, path, template=None, extras=None)`, `write_bvh(motion, path)` | Writers |
| `io.arrays.from_positions(...)`, `io.arrays.from_smpl(...)` | `Motion` from joint positions only (e.g. video pose estimates) and from SMPL-family arrays |
| `synthetic`, `degrade` | Formula-made walk and arm swing; damage on purpose (jitter, slide, seam, flips, sinking) |

## Stages

<p align="center">
  <img src="docs/images/pipeline.png" alt="Pipeline diagram. From left: read (BVH, glTF, ASF/AMC, SMPL, FBX), transfer (in_place, twist, resample, retarget), clean up (smooth, retime, loop), weight (overlap, accents, rom), contacts (footlock, floor, root_motion), write (GLB, BVH, reports, summary.json and exit code). Below: every clip's plain transfer and result are compared with motion-audit; overlap and accents are retried at half strength while a check gets worse." width="900">
</p>

| Stage | Default | What it does |
|---|---|---|
| `in_place` | on | For clips that walk on the spot (common in game libraries), adds the travel estimated from the planted feet. Foot locking and speed matching need the real travel |
| `twist` | on | Makes quaternion signs continuous and bridges single-frame jumps above a threshold (90°, at 30 fps) by interpolating the poses around them. Runs at the source frame rate, before resampling |
| `resample` | on | To the output frame rate (30 fps by default) |
| `retarget` | on | Transfers rotations between frames built from bone direction and body forward, so A / T pose and roll differences drop out. Scales travel by the leg length ratio, aligns facing, puts the clip on the floor. Feet and toes are matched so a standing foot is flat on the floor (`feet = "stance"`) |
| `smooth` | on | Jitter removal: Butterworth 6 Hz, run forwards and backwards (no phase shift). Ankle paths are filtered as positions and the legs re-solved with IK (filtering rotations alone sinks the swing foot) |
| `retime` | off | Matches the game's movement speed: time scaling first (0.8 to 1.25), the rest through stride (±15 %). Planted feet do not slide when scaled |
| `loop` | off | Finds the loop range by a pose and velocity distance, blends the seam with a smoothstep, makes the last frame equal the first |
| `overlap` | off | Spine → neck → head and shoulder → elbow → wrist move slightly after their parents (follow-through), capped by a maximum angle |
| `accents` | off | A small counter-move before fast moves and an overshoot after (the idea of the cartoon animation filter, Wang et al. 2006), at most 10° |
| `rom` | on | Knees and elbows bend at most 160° |
| `footlock` | on | Contact detection (height, speed, hysteresis); planted feet held at one point; two-bone IK with a stable knee direction. Lowers the hips when a leg cannot reach |
| `floor` | on | Lifts feet below the floor with IK |
| `root_motion` | on | How travel is stored: `keep` (the hips move), `in_place` (velocity in the report), `root_bone` (moved onto the root bone) |

`overlap` and `accents` are cosmetic, so when they make motion-audit's pose checks worse (twist, knees,
range of motion, floor, seam) they are retried at half strength, and skipped with a warning after three
tries (`guard_reduced` / `guard_skipped`). The other stages cannot be left out; if the final comparison
shows a regression the clip is `audit_failed`, and the stage it first got worse at is written to
`warnings` and to `audit.worse_from_stage` in `report.json`.

## Workflow integration

```
source (mocap, generation, pose estimation, libraries)
  → motion-polish run polish.toml   … out/<clip>.glb, .bvh, .report.json/.md, summary.json
  → audit (before / after per clip, failure list in summary.json)
  → engine import (Godot / Unity / Unreal)
```

- **Same config, same result.** The output GLB's `asset.extras` and the reports carry the version
  (`motion_polish`), the config hash, the code hash and the output key. Tests check that two runs, and a
  serial and a parallel run, write the same bytes.
- **Cache and resume.** Each stage's result is stored under `cache_dir`, keyed by the input file hash, the
  stage settings (chained through the stages before it) and the code hash. Changing a later stage's settings
  resumes from that stage. Outputs that are current are reported `up_to_date` and left alone. `--no-cache` skips the cache.
- **One failure does not stop the run.** An unreadable file or an exception marks only that clip `error`;
  `summary.json` lists clip, stage and exception under `failures`.
- **Exit codes.** 0: all ok. 1: a clip failed the audit policy (`fail_on`). 2: a clip errored. 3: config error.
- **Logs.** One line per clip on stderr, everything in `<output dir>/run.log`; `--json` also prints the summary to stdout.

In CI (GitHub Actions):

```yaml
- run: pip install git+https://github.com/khrtz/motion-polish
- run: motion-polish run animation/polish.toml --jobs 4 --json > polish-summary.json
- uses: actions/upload-artifact@v4
  if: always()
  with: { name: polished, path: animation/out }
```

A non-zero exit code fails the job, so a sliding clip or a broken file is caught when it is added.

Engine import:

- **Godot 4**: put the `glb = "template"` GLB in `res://` as it is. Loop clips are written with a `_loop`
  suffix, so Godot imports them as loops (Godot loops animations whose names start or end with `loop` or
  `cycle`); the last key equals the first. The report's `godot` section gives the name, loop flag, root
  motion mode and the velocity of in-place clips.
- **Unity**: the GLB through a glTF importer (glTFast, for example), or the BVH (`formats = ["bvh"]`)
  through a DCC. With `root_motion = "root_bone"` the travel is on the root bone and works as Root Motion.
- **Unreal**: the GLB through the engine's glTF import, or converted to FBX in a DCC first (this library does not write FBX).

## Measured

All numbers come from running the configs in `examples/` (`out/*/summary.json` and each `report.json`;
`scripts/fetch_cmu.py` and `scripts/make_degraded.py` recreate the data). "Before" is the plain
transfer (`in_place`, `resample`, `retarget` only), "after" is all stages, both on the UAL mannequin's
skeleton with motion-audit's default thresholds.

### A damaged walk (one CMU 35_01 cycle)

`scripts/make_degraded.py` cuts one cycle (30 fps, 35 frames) out of the CMU 35_01 walk and damages it
one way at a time with `degrade` (`everything`: all of them). `examples/degraded.toml` puts them on UAL.

| Clip | Damage added | Foot slide total (m) | Floor penetration (mm) | Loop seam (mm) | Largest turn per frame (°) | Jitter (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| walk_clean | none | 0.087 → 0 | 10.3 → 0 | 5.7 → 0 | 37.7 → 23.2 | 8.4 → 5.7 |
| walk_jitter | 1.0° rotation and 3 mm hips noise | 0.120 → 0 | 16.1 → 0 | 5.7 → 0 | 38.2 → 24.2 | 43.5 → 9.2 |
| walk_slide | body travels 75 % of what the legs walk (planted feet skate) | 0.108 → 0 | 18.1 → 0 | 5.7 → 0 | 37.7 → 23.2 | 8.4 → 5.2 |
| walk_seam | 10° and 15 mm step at the seam | 0.124 → 0 | 12.0 → 0 | 132 → 0 | 37.7 → 23.2 | 8.5 → 6.6 |
| walk_twist | 170° flips for 2 frames | 0.087 → 0 | 10.3 → 0 | 5.7 → 0 | 171 → 23.2 | 11.0 → 5.7 |
| walk_sink | whole clip 25 mm lower | 0.087 → 0 | 10.3 → 0 | 5.7 → 0 | 37.7 → 23.2 | 8.4 → 5.7 |
| walk_everything | all of the above | 0.007 → 0 | 16.7 → 0 | 126 → 0 | 179 → 24.7 | 66.0 → 11.7 |

"0" is below 1e-12. Jitter is the mean acceleration of the major joints (head, hands, feet, elbows,
knees) relative to the hips; motion-audit has no jitter check, so this library measures it
(`audit.jitter`). walk_everything's small "before" slide is because the noise keeps the feet from
staying under the detection height (1.2 cm), not because they stand still (the foot paths are below).

### CMU clips and library clips

`examples/cmu_to_ual.toml`. The two walks become loops matched to 1.4 m/s, the two runs become loops,
the punch and sword clips have `overlap` and `accents` on (the sword clip is cut at 16 s: from 16.6 s
the capture breaks down and the hips keep spinning in place). The two UAL clips are already on the UAL
skeleton and only get cleaned and made in-place. All 8 ok, exit code 0.

| Clip | Foot slide total (m) | Floor penetration (mm) | Largest turn per frame (°) | Foot speed ratio* | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|
| walk_35_01 (loop, 1.4 m/s) | 0.194 → 0 | 11.5 → 0 | 48.7 → 27.6 | 0.44 → 1.00 | 8.3 → 6.4 |
| walk_02_01 (loop, 1.4 m/s, root bone) | 0.123 → 0 | 10.5 → 0 | 21.7 → 19.1 | 0.13 → 1.00 | 9.9 → 11.1 |
| run_35_17 (loop) | 0.037 → 0 | 28.9 → 0 | 34.1 → 24.0 | 1.00 → n/a | 16.0 → 13.0 |
| run_09_01 (loop) | 0.081 → 0 | 32.8 → 0 | 40.7 → 30.8 | 1.00 → n/a | 19.6 → 15.9 |
| punch_02_05 (15 s) | 2.53 → 0.21 | 17.0 → 0 | 30.5 → 13.7 | n/a | 7.9 → 4.3 |
| sword_02_07 (16 s) | 1.18 → 0.12 | 44.9 → 0 | 40.2 → 31.9 | n/a | 17.6 → 9.2 |
| ual_Walk_Loop | 0.061 → 0 | 32.9 → 0 | 18.4 → 18.2 | 0.00 → 1.00 | 4.4 → 4.1 |
| ual_Jog_Fwd_Loop | 0.010 → 0 | 0.007 → 0 | 40.3 → 34.8 | 1.00 → 1.00 | 29.4 → 25.2 |

\* Share of stance frames where the planted foot's ground speed matches the body's travel speed
(motion-audit's `foot_speed_ratio`, 1.00 is best). The runs read n/a after because their looped stances
are short and motion-audit skips the check. Matching 1.4 m/s scaled time by 1.14 (walk_35_01) and 1.21
(walk_02_01); the speeds reached are 1.397 and 1.407 m/s. walk_02_01's jitter grows slightly (playing the
same motion faster raises its accelerations). For the punch and sword clips, `accents` at full strength
made "largest turn per frame" worse, so its strength went down to 0.25 and 0.5.

<p align="center">
  <img src="docs/images/audit_before_after.png" alt="Horizontal bars for 15 clips: foot slide total, floor penetration, loop seam and largest turn per frame, plain transfer in grey and motion-polish in orange. The orange bars are zero or shorter than the grey ones almost everywhere." width="900">
</p>

<p align="center">
  <img src="docs/images/feet_before_after.png" alt="Top: walk_everything's ball-of-foot paths seen from above over three cycles. Left (plain transfer): the planted points scatter at every step. Right (motion-polish): one point per step. Bottom: the left ball's height and horizontal speed; on the right the speed is zero and the height constant during contacts (grey bands)." width="900">
</p>

### Smoothing filters compared

`scripts/bench_filters.py` (a synthetic walk and a fast arm swing; noise averaged over three seeds; full
table in [docs/filters.md](docs/filters.md)). The default is the lowest position error among settings
that keep at least 95 % of a fast move's peak angular speed.

| Filter | Position error, light noise (mm) | Heavy noise (mm) | Contacts right (light / heavy) | Fast move kept |
|---|---:|---:|---|---:|
| none | 12.0 | 35.2 | 0.95 / 0.89 | 1.00 |
| Savitzky–Golay 0.2 s, order 3 | 7.2 | 20.5 | 0.94 / 0.93 | 0.98 |
| **Butterworth 6 Hz (default)** | 7.2 | 20.6 | 0.94 / 0.93 | 0.97 |
| Butterworth 4 Hz | 6.6 | 17.2 | 0.94 / 0.95 | 0.84 |
| Gaussian σ 25 ms | 8.0 | 22.1 | 0.94 / 0.93 | 0.94 |
| One Euro (both ways, 1.5 Hz, β 0.5) | 23.1 | 26.2 | 0.90 / 0.93 | 0.70 |

Savitzky–Golay 0.2 s and Butterworth 6 Hz are 0.1 mm apart; the default stays Butterworth, chosen on an
earlier run. Stronger settings (4 Hz, long windows) have lower error but blunt fast moves (punches and
sword swings get slower).

### Overlap, anticipation and overshoot

<p align="center">
  <img src="docs/images/weight.png" alt="Left: world angular speed of the upper arm, forearm and hand in a synthetic fast arm lift; after overlap (orange) the hand's peak is 33 ms later. Right: upper arm lift angle; after accents the arm dips 10° before the move and overshoots by 10° before settling." width="900">
</p>

`synthetic.swing()` (the arm lifted 110° in 0.2 s, 30 fps) with default settings. `overlap` moves the
hand's peak angular speed 33 ms (one frame) later and leaves the upper arm and forearm peaks where they
were. `accents` adds a 10° wind-up before the lift and a 10° overshoot (the cap) where it stops.

## Design decisions and things tried and dropped

- **"Before" is the plain transfer.** The source is on another skeleton, so the smallest comparable
  conversion (in-place handling, resampling, retargeting) is the baseline. That separates retargeting
  error from what the cleanup does.
- **Retarget through bone frames.** Copying local bone rotations twists arms when rest poses or rolls
  differ. Moving world rotations between frames built from bone direction and body forward takes the
  rest pose out of the equation.
- **Foot locking as an offset field.** A planted foot is held at its horizontal median; its height is
  flattened only within a band above the floor; between contacts the offset is blended smoothly. IK
  targets are fixed before the hips are lowered (fixed after, the knees locked straight and things got worse).
- **Knee direction.** Mirroring backwards knees to the front made them jump sideways from frame to frame
  where the bend passed sideways. It is now a continuous limit that compresses directions beyond 60° from
  the front, with a reference that blends the foot's heading and the body's forward. When the body is on
  its side or upside down (cartwheels, rolls) the hip line gives no forward, so there the reference is not
  used and the clip's own knee plane is kept. On CMU 02_07 at 14.7 s (spinning in the air) this was what
  took "largest turn per frame" from 40° to 67° in an earlier version.
- **A cap on contact growth.** Frames next to a contact that skim the floor after the correction joined
  the contact; each one was then pinned down, which lowered the next. On the synthetic walk the contacts
  grew from 64 % to 80 % of the frames and the swing foot was pulled back 19 cm. Growth now takes only
  slow frames, at most 0.07 s per side, and a foot leaving fast is lifted slightly off the floor instead of held.
- **Feet that go high are left alone.** Between contacts the offset fades to zero when the foot rises
  above 35 to 60 % of the leg length (kicks, jumps and rolls keep their own foot path). Walk and run
  swings stay below that.
- **Smoothing and IK.** Filtering rotations alone lowered the swing foot's peak from 6 cm to 2 cm. Ankle
  paths are filtered as positions and the legs re-solved. Pulling the knee toward a reference direction in
  that step moved the knee 45 mm off the truth on the synthetic walk (13.8 mm overall error); keeping the
  filtered leg's plane gives 7.2 mm.
- **Repair twists before resampling.** At 120 fps, real fast turns (38° per frame in a sword swing) and
  capture glitches are easier to tell apart.
- **One Euro was not made the default.** The real-time adaptive filter, run both ways, still had 23.1 mm
  error on light noise (Butterworth: 7.2 mm) and kept 70 % of a fast move (table).

## Limitations and known issues

- **Long capture glitches are not repaired.** `twist` bridges jumps up to 0.25 s. A breakdown like CMU
  02_07 after 16.6 s, where the hips keep spinning, can only be trimmed off (`trim`).
- **motion-audit misreadings.** Early in a swing the foot points down and slightly back, and a knee bent
  forward can be counted as reversed (why `knee_reversal` tolerates 2 frames). On very noisy data the feet
  do not stay under the detection height, so slide reads low (walk_everything above).
- **Only the feet are kept above the floor.** `floor` lifts feet by default. Moves with hands or knees on
  the floor (rolls, crawling) can lift the whole body with `body = true`, but hands are not pinned.
- **Slide in punches and sword moves.** In steps taken while the body turns, contact detection does not
  fully separate where the foot may move from where it must stay; 0.12 to 0.21 m of slide remains.
- **SMPL models are not included.** `from_smpl` needs the rest joint positions (`rest_joints`) or the
  per-pose joint positions (`joints`). The SMPL / SMPL-X models are distributed under their own license.
- **FBX is read only.** Blender converts it to glTF in the background; FBX is not written.

## License

Code: MIT ([LICENSE](LICENSE)).

| What | Used for | License |
|---|---|---|
| numpy | core | BSD-3-Clause |
| scipy | core (filters, rotations) | BSD-3-Clause |
| [motion-audit](https://github.com/khrtz/motion-audit) | core (before / after measurements) | MIT |
| tomli | reading TOML on Python 3.10 | MIT |
| PyYAML | `[yaml]`, YAML configs | MIT |
| matplotlib | `[figures]`, figures | Matplotlib License (PSF-based) |
| Pillow | `[figures]`, hero labels and GIF | MIT-CMU |
| pytest | `[test]` | MIT |
| Blender | reading FBX and rendering the hero (called as a separate process, not bundled) | GPL-2.0-or-later |
| Quaternius Universal Animation Library (`demo/assets/quaternius_ual/UAL1_Standard.glb`) | demo target skeleton and library clips | CC0 1.0 |
| CMU Graphics Lab Motion Capture Database | demo input (fetched by `scripts/fetch_cmu.py`, not in the repository) | see below |

The CMU data's terms, as stated by its source (http://mocap.cs.cmu.edu): "This data is free for use in
research projects. You may include this data in commercially-sold products, but you may not resell this
data directly, even in converted form." The site asks for this acknowledgement: "The data used in this
project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."
