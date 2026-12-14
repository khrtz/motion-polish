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
  <img src="docs/images/hero.gif" alt="Two Quaternius UAL mannequins doing the same walk. Left: the walk damaged on purpose. Right: the same walk through motion-polish. Orange dots on the floor mark the ball of the foot on frames detected as planted: on the left they spread (the foot slides) and an arm flips for an instant; on the right there is one dot per step." width="900">
</p>

<p align="center"><sub>UAL's own Walk_Loop (made for this skeleton, so no retargeting is involved) with slide, jitter, twist flips, sinking and an open seam added on purpose, played for three cycles. Left: the damaged walk. Right: motion-polish. Orange dots: the ball of the foot on planted frames (a sliding foot spreads them). Rendered with Blender <code>-b</code> (<a href="scripts/render_hero.py">scripts/render_hero.py</a>). Still: <a href="docs/images/hero.png">hero.png</a>. CMU walks moved onto UAL: see <a href="#checking-the-transfer">Checking the transfer</a>.</sub></p>

**motion-polish** takes motion from anywhere through a fixed set of stages and turns it into usable clips
on a game skeleton. Inputs: BVH, glTF / GLB / VRM, CMU ASF / AMC, SMPL-family arrays, joint-position-only
arrays, and FBX through Blender. Stages: retargeting (bone name maps, A-pose vs T-pose, bone roll, leg
length), jitter removal, foot locking, floor penetration, single-frame rotation flips, loop extraction
and seams, matching the game's movement speed, per-chain lag (follow-through), and anticipation /
overshoot.

Every clip is measured before and after with [motion-audit](https://github.com/khrtz/motion-audit) and with
this library's pose checks (knees caving in, legs crossing, crouching, toe direction, whether the legs straighten).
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
# foot_slide_total 0.202 -> 2.4e-15
# floor_penetration 11.6 -> 0.00022
# loop_seam None -> 8.0e-13        (the plain transfer is not a loop, hence None)
print(result.pose["after"]["knee_inward_mm"], result.pose["regressions"])   # 14.7 []
mp.write_glb(result.motion, "walk_loop.glb", template="demo/assets/quaternius_ual/UAL1_Standard.glb")
```

Batch runs: `mp.run("polish.toml", jobs=4)` returns a `Summary` with counts, failures and the exit code.

### API at a glance

| Name | What |
|---|---|
| `load(path, **kw)` / `load_skeleton(path)` | Read by extension (.bvh, .glb/.gltf/.vrm, .amc, .npz/.npy, .fbx) |
| `Motion` | Local joint rotations `(F, J, 4)` (w, x, y, z) and local translations `(F, J, 3)`, Y up, metres. `fk()`, `sample()`, `resample()`, `trim()` |
| `Skeleton`, `BONE_MAPS`, `ROLES` | Skeleton, and role (hips, upper_leg_l, ...) to bone name maps |
| `polish(motion, settings, target)` → `Result` | One clip through all stages. `Result.comparison()`, `.warnings`, `.attribution` (regressed check → stage it got worse at), `.pose` (pose checks before and after, and which got worse) |
| `audit.pose(motion)`, `audit.pose_regressions(before, after)` | The pose checks ([below](#pose-checks)) |
| `audit.bone_directions(source, result)` | How many degrees each retargeted bone points away from the source bone (mean, p95, max over all frames) |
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
| `retarget` | on | Transfers rotations between frames built from bone direction and body forward, so A / T pose and roll differences drop out. Scales travel by the leg length ratio, aligns facing, puts the clip on the floor. Feet and toes are matched so a standing foot is flat on the floor (`feet = "stance"`). Legs are re-solved with IK so the ankle sits where the source's ankle sits relative to the hip joint (`legs = "match"`), with the knee bending over the foot (`knees = "over_feet"`). Joints without a role (fingers, ...) take the rotation of the source joint with the same name, if there is one |
| `smooth` | on | Jitter removal: Butterworth 6 Hz, run forwards and backwards (no phase shift). Ankle paths are filtered as positions and the legs re-solved with IK (filtering rotations alone sinks the swing foot) |
| `retime` | off | Matches the game's movement speed: time scaling first (0.8 to 1.25), the rest through stride (±15 %). Planted feet do not slide when scaled |
| `loop` | off | Finds the loop range by a pose and velocity distance, blends the seam with a smoothstep, makes the last frame equal the first |
| `overlap` | off | Spine → neck → head and shoulder → elbow → wrist move slightly after their parents (follow-through), capped by a maximum angle |
| `accents` | off | A small counter-move before fast moves and an overshoot after (the idea of the cartoon animation filter, Wang et al. 2006), at most 10° |
| `rom` | on | Knees and elbows bend at most 160° |
| `footlock` | on | Moves the whole clip up or down so the feet's low point is on the floor (`settle`); contact detection (height, speed, hysteresis); planted feet held at one point; two-bone IK with a stable knee direction. Contacts too close to the body's midline are moved out sideways (`min_foot_gap`). Lowers the hips when a leg cannot reach (at most 15 mm) |
| `floor` | on | Toes stuck into the floor bend up at the ball; ankles and balls below the floor are lifted with IK |
| `root_motion` | on | How travel is stored: `keep` (the hips move), `in_place` (velocity in the report), `root_bone` (moved onto the root bone) |

`overlap` and `accents` are cosmetic, so when they make motion-audit's pose checks worse (twist, knees,
range of motion, floor, seam) they are retried at half strength, and skipped with a warning after three
tries (`guard_reduced` / `guard_skipped`). The other stages cannot be left out; if the final comparison
shows a regression the clip is `audit_failed`, and the stage it first got worse at is written to
`warnings` and to `audit.worse_from_stage` in `report.json`. A worse pose check also makes the clip
`audit_failed`; `pose` in `report.json` holds the values before and after and the checks that got worse.

## Pose checks

motion-audit measures foot slide, floor, seams and rotation jumps, but not poses that look broken while
those numbers are good: knees caving in, legs crossing, hips dropping into a crouch. In the previous
version the README hero (a CMU walk moved onto UAL) improved on every motion-audit check and still walked
with the knees in and the hips low. So this library measures the following itself and counts a change
beyond the tolerance against the plain transfer as a regression (`audit.pose`, `audit.pose_regressions`).

| Check | Measures | Counted as worse at |
|---|---|---|
| `knee_inward_mm` | how far the knee sits toward the body's midline from the hip-ankle line (p95 over frames and legs) | +15 mm, or 10 % of the value before if larger |
| `feet_cross_mm` | how far an ankle crosses the body's midline to the other side (p95) | same |
| `hip_height_leg` | hip-joint height above the lowest foot point (median, in leg lengths) | 2 % of the leg length lower (crouch) |
| `toe_out_deg` | heading of each planted foot against the body's forward (outward positive, mean of both feet) | 8° change |
| `knee_bend_p10_deg` | 10th percentile of the knee bend (do the legs straighten) | 10° more (never straightens: a crouch) |

UAL's own walk (Walk_Loop): knees 0.6 mm, crossing 0, hips 1.08, toes 1.1°, knee bend 17.5°. The raw CMU
35_01 motion has the knees 37 mm in (CMU's hip joints are 19 cm apart and its legs stand slanted inward).
All of these would fit in motion-audit itself; for now they live in motion-polish (moving the same
formulas into motion-audit as checks is the natural next step).

### Checking the transfer

`audit.bone_directions(source, result)` measures, over all frames, how many degrees each bone (parent joint
→ child joint) of the retargeted clip points away from the same bone of the source. `scripts/check_poses.py`
writes the source (a stick figure of its joints), the plain transfer and the polished clip from the same
camera at the same frames (stick figures from the front and the side; the UAL mannequin from the front,
the side and three-quarter, rendered by Blender `-b`) and prints the pose checks after every stage.

CMU → UAL (`tests/test_integration.py` checks 35_01, 02_01, 35_17 and 02_07):

| Bones | Rotations only (`legs = "rotations"`, `feet = "rest"`) | Default (legs re-solved) |
|---|---:|---:|
| arms and shoulders (6 bones) | 0.0° | 0.0° |
| hips → head line | 1.7 to 2.2° (the spines have different joint counts: CMU 5, UAL 3) | same |
| thighs and shins | 0.0° | 3 to 8° (taking up the different hip-joint spacing) |
| foot → toes | 0.0° | 4 to 11° (making a standing foot flat on the floor) |

(p95, for 35_01 and 02_01.)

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
| walk_clean | none | 0.104 → 0.0018 | 10.4 → 0.016 | 6.3 → 0 | 37.7 → 22.9 | 8.6 → 6.3 |
| walk_jitter | 1.0° rotation and 3 mm hips noise | 0.206 → 0.0006 | 16.1 → 0.045 | 6.1 → 0 | 38.2 → 23.8 | 44.1 → 9.7 |
| walk_slide | body travels 75 % of what the legs walk (planted feet skate) | 0.210 → 0.0040 | 18.2 → 0.068 | 6.2 → 0 | 37.7 → 22.6 | 8.6 → 6.0 |
| walk_seam | 10° and 15 mm step at the seam | 0.154 → 0.0004 | 11.9 → 0.014 | 132 → 0 | 37.7 → 23.0 | 8.5 → 7.1 |
| walk_twist | 170° flips for 2 frames | 0.104 → 0.0018 | 10.4 → 0.016 | 6.3 → 0 | 171 → 22.9 | 11.2 → 6.3 |
| walk_sink | whole clip 25 mm lower | 0.104 → 0.0018 | 10.4 → 0.016 | 6.3 → 0 | 37.7 → 22.9 | 8.6 → 6.3 |
| walk_everything | all of the above | 0.068 → 0 | 23.0 → 0.001 | 126 → 0 | 179 → 24.5 | 66.6 → 12.2 |

"0" is below 1e-12. Jitter is the mean acceleration of the major joints (head, hands, feet, elbows,
knees) relative to the hips; motion-audit has no jitter check, so this library measures it
(`audit.jitter`). walk_everything's small "before" slide is because the noise keeps the feet from
staying under the detection height (1.2 cm), not because they stand still (the foot paths are below).
walk_sink equals walk_clean because the transfer puts the clip back on the floor (sinking is fixed in the
hero clip, which has no transfer). The 2 to 4 mm of slide left after is where the hips may not come down
further than 15 mm and the foot is let go of a little at the end of push-off ([limitations](#limitations-and-known-issues)).

### CMU clips and library clips

`examples/cmu_to_ual.toml`. The two walks become loops matched to 1.4 m/s, the two runs become loops,
the punch and sword clips have `overlap` and `accents` on (the sword clip is cut at 16 s: from 16.6 s
the capture breaks down and the hips keep spinning in place). The two UAL clips are already on the UAL
skeleton and only get cleaned and made in-place. All 8 ok, exit code 0.

| Clip | Foot slide total (m) | Floor penetration (mm) | Largest turn per frame (°) | Foot speed ratio* | Jitter (m/s²) |
|---|---:|---:|---:|---:|---:|
| walk_35_01 (loop, 1.4 m/s) | 0.202 → 0.0033 | 11.6 → 0.0001 | 48.7 → 27.4 | 0.44 → 1.00 | 8.6 → 7.0 |
| walk_02_01 (loop, 1.4 m/s, root bone) | 0.095 → 0.0041 | 10.9 → 0.003 | 21.7 → 19.3 | 1.00 → 1.00 | 10.1 → 11.5 |
| run_35_17 (loop) | 0.086 → 0 | 40.6 → 0.03 | 34.1 → 26.2 | 0.50 → n/a | 16.5 → 12.6 |
| run_09_01 (loop) | 0.098 → 0 | 32.6 → 0 | 40.7 → 30.8 | 1.00 → n/a | 19.6 → 15.8 |
| punch_02_05 (15 s) | 2.35 → 0.058 | 18.0 → 0.007 | 30.5 → 13.7 | n/a | 8.1 → 4.7 |
| sword_02_07 (16 s) | 1.17 → 0.0013 | 46.0 → 0.07 | 40.2 → 40.6 | 0.00 → 1.00 | 18.0 → 10.1 |
| ual_Walk_Loop | 0.061 → 0.0097 | 32.9 → 0.003 | 18.4 → 18.2 | 0.00 → 1.00 | 4.4 → 4.6 |
| ual_Jog_Fwd_Loop | 0.010 → 0 | 0.007 → 0 | 40.3 → 33.2 | 1.00 → n/a | 29.4 → 26.0 |

\* Share of stance frames where the planted foot's ground speed matches the body's travel speed
(motion-audit's `foot_speed_ratio`, 1.00 is best). The runs read n/a after because their looped stances
are short and motion-audit skips the check. Matching 1.4 m/s scaled time by 1.14 (walk_35_01) and 1.21
(walk_02_01); the speeds reached are 1.397 and 1.407 m/s. walk_02_01's jitter grows slightly (playing the
same motion faster raises its accelerations). For the punch, `accents` at full strength made "largest
turn per frame" worse, so its strength went down to 0.25. The sword clip's 40.2° is real motion in the
capture (14.7 s, spinning in the air); `floor` lifting a leg there makes it 40.6° (inside the 5 % tolerance).

Pose checks (plain transfer → motion-polish):

| Clip | Knee inward (mm) | Feet crossing (mm) | Hip height (leg lengths) | Toe direction (°) | Knee bend p10 (°) |
|---|---:|---:|---:|---:|---:|
| walk_35_01 | 18 → 15 | 0 → 0 | 1.048 → 1.053 | −4.5 → −3.9 | 21.0 → 15.2 |
| walk_02_01 | 18 → 6 | 33 → 0 | 1.053 → 1.054 | −1.7 → −3.6 | 16.1 → 9.6 |
| run_35_17 | 19 → 18 | 44 → 29 | 1.023 → 1.013 | 12.8 → 11.1 | 26.8 → 24.8 |
| run_09_01 | 34 → 33 | 73 → 67 | 1.036 → 1.031 | 2.7 → 4.9 | 18.5 → 17.9 |
| punch_02_05 | 28 → 31 | 130 → 72 | 1.057 → 1.062 | −11.8 → −13.6 | 17.7 → 13.0 |
| sword_02_07 | 37 → 36 | 357 → 376 | 1.063 → 1.073 | −3.7 → −5.8 | 21.7 → 12.4 |
| ual_Walk_Loop | 3 → 3 | 0 → 0 | 1.051 → 1.044 | −0.1 → −0.3 | 16.9 → 5.2 |
| ual_Jog_Fwd_Loop | 1 → 2 | 0 → 0 | 0.871 → 0.862 | 1.7 → 1.8 | 20.8 → 15.0 |

No regressions in any of the 15 clips. The runs' crossing (29 to 67 mm) is close to the capture's own
(35_17: 44 mm); runners land near the midline. The sword clip crosses in steps taken while turning.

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

### Why the previous hero looked wrong

The previous hero (CMU 35_01 moved onto UAL) improved on every motion-audit check and still walked with
the knees in, the legs crossing and the hips low. The transfer itself was checked first:
`audit.bone_directions` gave 0.0° on every arm and leg bone over all frames (rest poses, roll, ASF axes and
sides are right), and the bones Blender reads from the written GLB matched our own FK to 0.0 mm. What broke
was the pose that skeleton differences and the later stages made out of correctly copied rotations. With
the pose checks after every stage and `scripts/check_poses.py` images over a whole cycle, these were fixed:

| What looked wrong | Cause | Fix | Before → now (CMU 35_01, polished) |
|---|---|---|---|
| knees in | CMU's hip joints are 19 cm apart and the legs stand slanted inward (37 mm in the source); copied rotations keep that angle on UAL | ankles re-placed from the hip joints and legs re-solved with IK, knees bending over the feet (`legs = "match"`, `knees = "over_feet"`) | knee inward 30 → 15 mm |
| crouch | CMU toes dive 58 to 82° into the floor at push-off; `floor` lifted the whole leg for them, bending the knee | toes bend up at the ball; legs are lifted only for the ankle and the ball | knee bend p10 29.9 → 15.6°, hips 1.027 → 1.053 |
| heels sunk, hips low | the foot lock pinned the ball at heel strike, pushing the heel 4 to 5 cm into the floor; `floor` then bent the knee to lift it | the foot's low point (ball or heel, whichever is lower) is pinned to the floor | hips lowered 44 mm → at most 15 mm |
| one foot floating | 35_01's right leg is 15 mm longer, 02_01's planted ankles are 49 / 65 mm high; one foot floated and the foot lock lowered the hips | the left-right difference in planted height is taken up when the legs are re-placed | (in the line above) |
| legs crossing | the pelvis sways 9 cm over the planted foot and the feet land under the midline; on the broad-legged UAL that read as crossing | contacts closer than 0.25 hip widths to the midline are moved out sideways, per contact | crossing 4.4 → 0 mm on walk_everything |
| hips dropping in runs | the hips came down 8 cm to reach held feet | the hips come down at most 15 mm; past that the foot is let go of a little at the end of push-off | — |
| face looking up | UAL's head has no child joint, so the neck line (11° forward) stood in for the head's direction; CMU's head points straight up | the head's frame is the world's up on both skeletons | head pitch: source −5.9°, transfer −18.6 → −5.9° (02_01) |
| open hands | joints without a role (fingers) stayed at rest; a UAL clip run onto UAL lost its closed fists | joints the source has by the same name take its rotation | — |
| a jump at the loop seam | a contact running over the seam was held as two contacts at two places; the last frame jumped 13 mm | on loops a contact over the seam is one contact | walk_02_01 slide 0.021 → 0.004 m |
| knees bent on sunk clips | a clip sunk into the floor as a whole (no transfer to put it back) had only its feet lifted | the whole clip is first moved so the feet's low point is on the floor (`settle`) | knee bend p10 23.1 → 15.1° on the hero (damaged UAL walk) |

The hero is now UAL's own walk damaged on purpose, which involves no transfer (how a CMU walk looks after
the fixes: `scripts/check_poses.py data/cmu/35_01.amc`).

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
- **Slide in the punch.** In steps taken while the body turns, contact detection does not fully separate
  where the foot may move from where it must stay; 0.058 m of slide remains in the punch (02_05).
- **The hips come down at most 15 mm.** When the source strides further than the target's legs reach,
  the foot is let go of that much at the end of push-off (2 to 10 mm per walk clip). Uncapped, runs
  dropped the hips 8 cm and looked crouched.
- **Legs can straighten fully.** Holding the feet straightens the knee on some frames (ual_Walk_Loop knee
  bend p10 16.9 → 5.2°). That is the opposite of a crouch and normal at heel strike in a walk, but it
  differs from the source's style.
- **Narrow gaits get widened.** `min_foot_gap` (0.25 hip widths) also widens walks that place the feet on
  one line (a catwalk walk). `min_foot_gap = 0` turns it off.
- **The pose check tolerances come from measurements.** They are set on this README's 15 clips and the
  synthetic walk so that changes that looked broken are caught and changes that did not are not; other
  skeletons and moves may need other values.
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
| Blender | reading FBX, rendering the hero and the pose check images (called as a separate process, not bundled) | GPL-2.0-or-later |
| Quaternius Universal Animation Library (`demo/assets/quaternius_ual/UAL1_Standard.glb`) | demo target skeleton, library clips and the hero's walk | CC0 1.0 |
| CMU Graphics Lab Motion Capture Database | demo input (fetched by `scripts/fetch_cmu.py`, not in the repository) | see below |

The CMU data's terms, as stated by its source (http://mocap.cs.cmu.edu): "This data is free for use in
research projects. You may include this data in commercially-sold products, but you may not resell this
data directly, even in converted form." The site asks for this acknowledgement: "The data used in this
project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."
