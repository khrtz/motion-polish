<h1 align="center">motion-polish</h1>

<h3 align="center">A pipeline that retargets motion capture, generated motion, video pose estimates and library clips onto a game character's skeleton and cleans them into clips a game can use as they are.</h3>

<p align="center">
  <a href="README.md">日本語</a> ・ English
</p>

> Status: work in progress — phase 1 (stages, config file, batch runs, tests; figures and measured tables in progress)

## What it does

Reads BVH, glTF / GLB, CMU ASF / AMC, SMPL-family arrays, joint-position arrays and (through Blender)
FBX; retargets onto a target skeleton; fixes foot sliding, jitter, floor penetration, twist flips and
loop seams; retimes to the game's movement speed, adds per-chain overlap and anticipation / overshoot;
writes glTF / BVH. Every clip is measured with [motion-audit](https://github.com/khrtz/motion-audit)
before and after, and checks that got worse are reported.

```bash
pip install git+https://github.com/khrtz/motion-polish
motion-polish init polish.toml      # example config
motion-polish run polish.toml       # batch run: out/summary.json and an exit code
```

## License

MIT ([LICENSE](LICENSE)). The demo's target skeleton `demo/assets/quaternius_ual/UAL1_Standard.glb` is CC0 by Quaternius.
