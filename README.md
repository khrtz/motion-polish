<h1 align="center">motion-polish</h1>

<h3 align="center">モーションキャプチャ、生成モデルの出力、動画からの推定、素材集のクリップを、ゲームのキャラクターの骨格へ移し替えて、そのまま使えるクリップに整えるパイプライン。</h3>

<p align="center">
  日本語 ・ <a href="README.en.md">English</a>
</p>

<p align="center">
  <img alt="license MIT" src="https://img.shields.io/badge/license-MIT-f47230?style=flat-square">
  <img alt="Python 3.10〜3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-666666?style=flat-square">
  <img alt="依存は numpy と scipy" src="https://img.shields.io/badge/deps-numpy%20%2B%20scipy-666666?style=flat-square">
</p>

<p align="center">
  <img src="docs/images/hero.gif" alt="Quaternius UAL のマネキン 2 体が同じ歩きをする。左はわざと壊した歩き、右はそれを motion-polish に通したもの。床のオレンジの点は、接地と判定したコマの足の付け根の位置。左は点が広がり（足が滑っている）、腕が一瞬裏返る。右は 1 歩に 1 点。" width="900">
</p>

<p align="center"><sub>UAL 自身の Walk_Loop（この骨格のために作られた歩き。移し替えは通らない）に、滑り・震え・ねじれの裏返り・沈み込み・開いた継ぎ目をわざと足したものを 3 周期再生。左：壊した歩き。右：motion-polish。オレンジの点は接地中の足の付け根（滑ると点が広がる）。Blender の <code>-b</code> で描画（<a href="scripts/render_hero.py">scripts/render_hero.py</a>）。静止画は <a href="docs/images/hero.png">hero.png</a>。CMU の歩きを UAL へ移したものは<a href="#移し替えの確かめ方">移し替えの確かめ方</a>に。</sub></p>

**motion-polish** は、どこから来たモーションでも、決まった工程を通してゲームの骨格の上の使えるクリップに
します。入力は BVH、glTF / GLB / VRM、CMU の ASF / AMC、SMPL 系の配列、関節位置だけの配列、
Blender 経由の FBX。工程は、骨格への移し替え（ボーン名の対応、A ポーズと T ポーズの差、骨のロール、
脚の長さ）、震えの除去、接地した足の固定、床へのめり込み、1 コマで裏返る回転、ループの切り出しと継ぎ目、
ゲームの移動速度への合わせ込み、部位ごとの遅れ（フォロースルー）、溜めと行き過ぎ。

工程の前後を [motion-audit](https://github.com/khrtz/motion-audit) と、このライブラリの姿勢の検査（膝の内側への
入り込み、脚の交差、しゃがみ込み、足先の向き、膝が伸びるか）で測り、移し替えただけのもの（before）より
悪くなった検査があれば、どの工程から悪くなったかを報告し、終了コードで知らせます。
1 つの設定ファイルで入力・対象の骨格・工程・閾値・出力を決め、一括処理・工程ごとのキャッシュ・
失敗の隔離・JSON の要約があるので、CI からもそのまま呼べます。

## 何が解けるのか

素材集やモーションキャプチャをゲームのキャラクターに当てると、たいてい同じ問題が出ます。骨格へ
移し替えた直後の足は滑り、床に沈み、ループは継ぎ目で跳ね、ねじれは 1 コマで裏返ります。DCC やエンジンで
1 本ずつ手で直すと、直ったかどうかは目で見るしかなく、本数が増えると追えません。

| | DCC で手作業 | エンジンの実行時 IK | motion-polish |
|---|---|---|---|
| 直す場所 | クリップごとに手で | 実行時に毎フレーム（元のクリップは滑ったまま） | 書き出し前に一括。出力のクリップ自体が直っている |
| 直ったかの確かめ | 目で見る | 目で見る | motion-audit で前後を数値で比べる。悪化は工程名つきで報告 |
| 同じ入力で同じ結果 | 人による | — | 設定と版がハッシュで出力に記録される。同じ設定から同じバイト列（テスト済み） |
| 本数が増えたとき | 時間が比例して増える | — | 並列・工程ごとのキャッシュ・1 本の失敗で止まらない |
| CI | 不可 | 不可 | 終了コードと `summary.json` |

## インストール

```bash
pip install git+https://github.com/khrtz/motion-polish
pip install "motion-polish[yaml] @ git+https://github.com/khrtz/motion-polish"     # YAML の設定ファイルも使う
```

本体の依存は numpy、scipy、motion-audit（と Python 3.10 では tomli）だけです。FBX を読むときだけ
Blender（`--blender`、環境変数 `MOTION_POLISH_BLENDER`、または PATH）を裏で（`-b`）呼びます。
図を作り直すときは `[figures]`（matplotlib、Pillow）を足します。

## 使い方

### コマンドライン

```bash
motion-polish init polish.toml        # 設定の雛形を書く
motion-polish stages                  # 全工程の設定と既定値（TOML のまま設定に貼れる）
motion-polish run polish.toml -j 4    # 一括処理
motion-polish inspect clip.glb        # 読めるか、骨の対応、motion-audit の値
```

設定ファイル（TOML か YAML。パスは設定ファイルからの相対）:

```toml
[run]
name = "locomotion"
cache_dir = ".motion-polish-cache"
jobs = 4

[[inputs]]
path = "mocap/*.bvh"            # glob。glTF なら animation = "Walk*" でアニメーションを選ぶ
bone_map = "auto"               # mixamo | ual | cmu | cmu_bvh | smpl | vrm | auto | {role = "joint"}
[inputs.stages.loop]            # 入力ごとに工程の設定を上書き
enabled = true
[inputs.stages.retime]
enabled = true
speed = 1.4                     # ゲームがこのキャラクターを動かす速さ (m/s)

[target]
skeleton = "characters/hero.glb"
bone_map = "auto"

[stages.smooth]
cutoff_hz = 6.0

[output]
dir = "out"
formats = ["glb", "bvh"]
glb = "template"                # キャラクターのファイルに新しいクリップを入れて書く

[audit]
fail_on = "regression"          # regression | gate | never
```

知らない鍵は誤り（終了コード 3）にするので、綴りの間違いが黙って無視されることはありません。

### Python

```python
import motion_polish as mp
from motion_polish.stages.loop import LoopSettings

clip = mp.load("data/cmu/35_01.amc")                     # 隣の .asf を探す。CMU の骨の対応
ual = mp.load_skeleton("demo/assets/quaternius_ual/UAL1_Standard.glb")

settings = mp.PolishSettings()
settings.enable("loop", LoopSettings(min_s=0.8, max_s=1.6))
result = mp.polish(clip, settings, target=ual)

cmp = result.comparison()                                # 移し替えただけ vs 結果（motion-audit）
print(cmp.regressions, result.warnings)                  # [] []
for name in ("foot_slide_total", "floor_penetration", "loop_seam"):
    print(name, cmp.before[name]["value"], "->", cmp.after[name]["value"])
# foot_slide_total 0.202 -> 2.4e-15
# floor_penetration 11.6 -> 0.00022
# loop_seam None -> 8.0e-13        （移し替えただけのものはループではないので None）
print(result.pose["after"]["knee_inward_mm"], result.pose["regressions"])   # 14.7 []
mp.write_glb(result.motion, "walk_loop.glb", template="demo/assets/quaternius_ual/UAL1_Standard.glb")
```

一括処理は `mp.run("polish.toml", jobs=4)` で、戻り値の `Summary` に件数・失敗・終了コードが入ります。

### API の要点

| 名前 | 中身 |
|---|---|
| `load(path, **kw)` / `load_skeleton(path)` | 拡張子で読み分ける（.bvh、.glb/.gltf/.vrm、.amc、.npz/.npy、.fbx） |
| `Motion` | 関節ごとの局所回転 `(F, J, 4)`（w, x, y, z）と局所の移動 `(F, J, 3)`、Y 上・メートル。`fk()`、`sample()`、`resample()`、`trim()` |
| `Skeleton`、`BONE_MAPS`、`ROLES` | 骨格と、役割（hips、upper_leg_l…）からボーン名への対応 |
| `polish(motion, settings, target)` → `Result` | 1 本を全工程に通す。`Result.comparison()`、`.warnings`、`.attribution`（悪化した検査 → 悪化が始まった工程）、`.pose`（姿勢の検査の前後と悪化） |
| `audit.pose(motion)`、`audit.pose_regressions(before, after)` | 姿勢の検査（[下](#姿勢の検査)） |
| `audit.bone_directions(source, result)` | 移し替え後の各骨が元の骨と何度ずれているか（全コマの平均・p95・最大） |
| `PolishSettings`、`STAGES`、`StageSpec` | 工程の並びと設定。`settings.enable("loop", LoopSettings(...))` |
| `run(config, jobs, only, use_cache)` → `Summary` | 設定ファイルの一括処理 |
| `load_config(path)` | 設定ファイルの検証と読み込み |
| `write_glb(motions, path, template=None, extras=None)`、`write_bvh(motion, path)` | 書き出し |
| `io.arrays.from_positions(...)`、`io.arrays.from_smpl(...)` | 関節位置だけの配列（動画からの推定など）と SMPL 系の配列から `Motion` を作る |
| `synthetic`、`degrade` | 式で作る歩きと腕振り、わざと壊す関数（震え、滑り、継ぎ目、裏返り、沈み込み） |

## 工程

<p align="center">
  <img src="docs/images/pipeline.png" alt="工程の図。左から read（BVH、glTF、ASF/AMC、SMPL、FBX）、transfer（in_place、twist、resample、retarget）、clean up（smooth、retime、loop）、weight（overlap、accents、rom）、contacts（footlock、floor、root_motion）、write（GLB、BVH、レポート、summary.json と終了コード）。下に、全クリップで移し替えただけのものと結果を motion-audit で比べ、overlap と accents は検査が悪くなる間は強さを半分にして試し直す、という注記。" width="900">
</p>

| 工程 | 既定 | すること |
|---|---|---|
| `in_place` | 有効 | その場で足踏みする素材（ゲーム用の素材集に多い）に、接地した足から推定した移動を足す。足の固定と速さの合わせ込みには本当の移動が要る |
| `twist` | 有効 | 四元数の符号をそろえ、閾値（90°、30 fps 換算）を超える 1 コマの回転の跳びを前後の姿勢の補間で埋める。元のフレームレートのまま、間引く前に行う |
| `resample` | 有効 | 出力のフレームレート（既定 30 fps）へ |
| `retarget` | 有効 | 骨の向き（骨の方向と体の前）で作った座標系どうしで回転を移すので、A / T ポーズの差と骨のロールの差が消える。脚の長さの比で移動を縮め、向きをそろえ、床に置く。足とつま先は、立っている足が床に平らになるよう合わせる（`feet = "stance"`）。脚は、股関節から見た足首の位置を元に合わせて IK で解き直し（`legs = "match"`）、膝は足の向きの上で曲げる（`knees = "over_feet"`）。役割のない関節（指など）は、元に同じ名前の関節があればその回転を移す |
| `smooth` | 有効 | 震えの除去。Butterworth 6 Hz（前後に掛けて位相ずれなし）。足首の通り道は位置として別に平滑化し、脚を IK で解き直す（回転だけを平滑化すると振り出した足が沈むため） |
| `retime` | 無効 | ゲームの移動速度に合わせる。まず時間の伸縮（0.8〜1.25 倍）、足りない分は歩幅（±15 %）。接地中の足は伸縮しても滑らない |
| `loop` | 無効 | 姿勢と速度の距離でループの区間を探し、継ぎ目を smoothstep で混ぜ、最後のコマを最初のコマと一致させる |
| `overlap` | 無効 | 背骨→首→頭、肩→肘→手首の順に、親より少し遅れて動かす（フォロースルー）。最大角で上限 |
| `accents` | 無効 | 速い動きの前に逆向きの溜め、後に行き過ぎ（cartoon animation filter、Wang ほか 2006 の考え方）。最大 10° |
| `rom` | 有効 | 膝と肘の曲がりを 160° までに |
| `footlock` | 有効 | 全体を上下に動かして足の低い所を床へ（`settle`）、接地の判定（高さ・速さ・ヒステリシス）、接地中の足を 1 点に固定し、2 ボーン IK で膝の向きを安定させて解く。足が体の中心線に寄りすぎた接地は横へ広げる（`min_foot_gap`）。足が届かないときは腰を下げる（最大 15 mm） |
| `floor` | 有効 | 床に刺さるつま先は付け根で上へ曲げ、床より下の足首と付け根は IK で持ち上げる |
| `root_motion` | 有効 | 移動の持たせ方：`keep`（腰が動く）、`in_place`（その場。速度はレポートへ）、`root_bone`（ルートの骨に移す） |

`overlap` と `accents` は見た目の工程なので、motion-audit の姿勢の検査（ねじれ、膝、可動域、床、継ぎ目）が
悪くなるときは強さを半分にして試し直し、3 回で駄目なら飛ばして警告します（`guard_reduced` /
`guard_skipped`）。ほかの工程は外せないので、悪化したら最後の比較で `audit_failed` にし、どの工程から
悪くなったかを `warnings` と `report.json` の `audit.worse_from_stage` に書きます。姿勢の検査の悪化も
同じく `audit_failed` になり、`report.json` の `pose` に前後の値と悪化した検査が入ります。

## 姿勢の検査

motion-audit は足の滑り・床・継ぎ目・回転の跳びを測りますが、「膝が内に入る」「脚が交差する」「腰が落ちて
しゃがむ」のような、数値は良いのに見た目が崩れる姿勢は捉えません。前の版では、CMU の歩きを UAL へ移した hero の
GIF が、監査の数値はすべて改善しているのに、膝が内に入り、腰が落ちた歩きになっていました。そこでこの
ライブラリの中で次を測り、移し替えただけのものより許容を超えて悪くなったら悪化として扱います（`audit.pose`、
`audit.pose_regressions`）。

| 検査 | 測るもの | 悪化とみなす差 |
|---|---|---|
| `knee_inward_mm` | 膝が、股関節と足首を結ぶ線より体の中心側へ入る量（全コマ・両脚の p95） | +15 mm、または前の値の 10 % の大きい方 |
| `feet_cross_mm` | 足首が体の中心線を越えて反対側へ入る量（p95） | 同上 |
| `hip_height_leg` | 股関節の高さ（足の最も低い点から、中央値、脚の長さで割る） | 脚の長さの 2 % 下がる（しゃがみ込み） |
| `toe_out_deg` | 接地中の足の向きと体の前の角度（外向きが正、両足の平均） | 8° 変わる |
| `knee_bend_p10_deg` | 膝の曲がりの 10 パーセンタイル（脚が伸びるか） | 10° 増える（伸び切らない＝しゃがみ） |

UAL 自身の歩き（Walk_Loop）の値は、膝 0.6 mm、交差 0、腰 1.08、足先 1.1°、膝 17.5°。CMU 35_01 の元の動きは
膝 37 mm（CMU の股関節は 19 cm 離れていて、脚が内へ傾いて立つ）。どれも motion-audit 本体に入れてよい検査で、
今は motion-polish の中にあります（同じ式を motion-audit の検査に移すのが自然です）。

### 移し替えの確かめ方

`audit.bone_directions(source, result)` は、元と移し替え後で各骨（親の関節 → 子の関節）の世界での向きが
何度ずれているかを全コマで測ります。`scripts/check_poses.py` は、元の動き（関節の点と線の棒人間）、
移し替えただけのもの、整形後を同じカメラ・同じコマで並べた画像（棒人間を正面と横、UAL のマネキンを正面・
横・斜め、Blender の `-b`）を書き、姿勢の検査の値を工程ごとに表にします。

CMU → UAL（`tests/test_integration.py` で 35_01、02_01、35_17、02_07 を確かめる）：

| 骨 | 回転だけを移す（`legs = "rotations"`、`feet = "rest"`） | 既定（脚を合わせ直す） |
|---|---:|---:|
| 腕・肩（6 本） | 0.0° | 0.0° |
| 腰 → 頭の線 | 1.7〜2.2°（背骨の関節の数が違う：CMU 5、UAL 3） | 同じ |
| 太もも・すね | 0.0° | 3〜8°（股関節の間隔の差を吸収する分） |
| 足 → つま先 | 0.0° | 4〜11°（立っている足を床に平らにする分） |

（p95。35_01 と 02_01 の値。）

## ワークフローへの組み込み

```
取得（モーションキャプチャ・生成・推定・素材集）
  → motion-polish run polish.toml   … out/<clip>.glb、.bvh、.report.json/.md、summary.json
  → 監査（各クリップの before / after、summary.json の失敗の一覧）
  → エンジンへ取り込み（Godot / Unity / Unreal）
```

- **同じ設定なら同じ結果。** 出力の GLB の `asset.extras` とレポートに、版（`motion_polish`）、設定のハッシュ、
  コードのハッシュ、出力の鍵が入ります。同じ設定で 2 回、また並列で回しても同じバイト列になることをテストで確かめています。
- **キャッシュと再開。** 工程ごとの結果を `cache_dir` に保存し、鍵には入力ファイルのハッシュ・工程の設定・
  コードのハッシュを使います。設定を後ろの工程だけ変えたときは、その工程から再開します。出力が最新なら
  `up_to_date` として何もしません。`--no-cache` で使わずに回します。
- **1 本の失敗で止まらない。** 読めないファイルや例外は、そのクリップだけ `error` にして続けます。
  `summary.json` の `failures` に、クリップ・工程・例外が入ります。
- **終了コード。** 0：すべて ok。1：監査の方針（`fail_on`）で落ちたクリップがある。2：エラーのクリップがある。
  3：設定の誤り。
- **ログ。** 進み具合は標準エラーに 1 本 1 行、全体は `<出力先>/run.log` に。`--json` で要約を標準出力にも出します。

CI での例（GitHub Actions）:

```yaml
- run: pip install git+https://github.com/khrtz/motion-polish
- run: motion-polish run animation/polish.toml --jobs 4 --json > polish-summary.json
- uses: actions/upload-artifact@v4
  if: always()
  with: { name: polished, path: animation/out }
```

終了コードが 0 以外なら job が落ちるので、足が滑るクリップや壊れたファイルが混ざった時点で気づけます。

エンジンへの取り込み:

- **Godot 4**：`glb = "template"` の GLB をそのまま `res://` に置きます。ループのクリップは名前に `_loop` を付けて
  書くので、Godot の取り込みでループとして読まれます（Godot は名前が `loop` / `cycle` で始まるか終わる
  アニメーションをループにします）。最後のキーは最初のキーと同じです。レポートの `godot` 欄に名前・ループ・
  移動の持たせ方・その場のクリップの速度を書きます。
- **Unity**：GLB を glTF の取り込み（glTFast など）で、または `formats = ["bvh"]` の BVH を DCC 経由で。
  `root_motion = "root_bone"` にすると移動がルートの骨に入るので、Root Motion として使えます。
- **Unreal**：GLB をエンジンの glTF の取り込みで、または DCC で FBX にしてから取り込みます（このライブラリは FBX を書き出しません）。

## 実測

すべて `examples/` の設定を実際に回した結果です（`out/*/summary.json` と各 `report.json`。データは
`scripts/fetch_cmu.py` と `scripts/make_degraded.py` で作り直せます）。before は「移し替えただけ」
（`in_place`・`resample`・`retarget` だけ）、after は全工程。どちらも UAL のマネキンの骨格の上で
motion-audit の既定の閾値で測っています。

### わざと壊した歩き（CMU 35_01 の 1 周期）

`scripts/make_degraded.py` が CMU 35_01 の歩きから 1 周期（30 fps、35 コマ）を切り出し、`degrade` で 1 種類ずつ
壊したものです（`everything` は全部）。`examples/degraded.toml` で UAL へ。

| クリップ | 足した壊れ | 滑りの合計 (m) | 床へのめり込み (mm) | ループの継ぎ目 (mm) | 1 コマの最大の回転 (°) | 震え (m/s²) |
|---|---|---:|---:|---:|---:|---:|
| walk_clean | なし | 0.104 → 0.0018 | 10.4 → 0.016 | 6.3 → 0 | 37.7 → 22.9 | 8.6 → 6.3 |
| walk_jitter | 回転 1.0°、腰 3 mm の震え | 0.206 → 0.0006 | 16.1 → 0.045 | 6.1 → 0 | 38.2 → 23.8 | 44.1 → 9.7 |
| walk_slide | 体の移動を脚の歩幅の 75 % に（接地した足が滑る） | 0.210 → 0.0040 | 18.2 → 0.068 | 6.2 → 0 | 37.7 → 22.6 | 8.6 → 6.0 |
| walk_seam | 継ぎ目に 10° と 15 mm の段差 | 0.154 → 0.0004 | 11.9 → 0.014 | 132 → 0 | 37.7 → 23.0 | 8.5 → 7.1 |
| walk_twist | 2 コマで 170° の裏返り | 0.104 → 0.0018 | 10.4 → 0.016 | 6.3 → 0 | 171 → 22.9 | 11.2 → 6.3 |
| walk_sink | 全体を 25 mm 沈める | 0.104 → 0.0018 | 10.4 → 0.016 | 6.3 → 0 | 37.7 → 22.9 | 8.6 → 6.3 |
| walk_everything | 上の全部 | 0.068 → 0 | 23.0 → 0.001 | 126 → 0 | 179 → 24.5 | 66.6 → 12.2 |

「0」は 1e-12 未満。震えは、腰からの相対位置で測った主要な関節（頭、手、足、肘、膝）の加速度の平均で、
motion-audit には無いのでこのライブラリで測っています（`audit.jitter`）。walk_everything の before の滑りが
小さいのは、震えで足が判定の高さ（1.2 cm）より下に留まらないためで、滑っていないからではありません
（足の軌跡は下の図）。walk_sink が walk_clean と同じなのは、移し替えの最後に床へ置き直すためです（沈み込みは
移し替えのない hero のクリップで直しています）。after に残る 2〜4 mm の滑りは、腰を下げる量の上限（15 mm）で
届かない分、蹴り出しの終わりに足を少し放すためです（[制限](#制限既知の課題)）。

### CMU のクリップと素材集のクリップ

`examples/cmu_to_ual.toml`。歩き 2 本はループにしてゲームの速さ 1.4 m/s に合わせ、走り 2 本はループに、
突きと剣は `overlap` と `accents` を有効にしています（剣は 16 秒で切る。16.6 秒から先は収録が乱れ、
腰がその場で回り続けるため）。UAL の 2 本は元から UAL の骨格の素材で、整形とその場化だけ。8 本とも ok、終了コード 0。

| クリップ | 滑りの合計 (m) | 床へのめり込み (mm) | 1 コマの最大の回転 (°) | 足の速さの比* | 震え (m/s²) |
|---|---:|---:|---:|---:|---:|
| walk_35_01（ループ、1.4 m/s） | 0.202 → 0.0033 | 11.6 → 0.0001 | 48.7 → 27.4 | 0.44 → 1.00 | 8.6 → 7.0 |
| walk_02_01（ループ、1.4 m/s、ルートの骨） | 0.095 → 0.0041 | 10.9 → 0.003 | 21.7 → 19.3 | 1.00 → 1.00 | 10.1 → 11.5 |
| run_35_17（ループ） | 0.086 → 0 | 40.6 → 0.03 | 34.1 → 26.2 | 0.50 → n/a | 16.5 → 12.6 |
| run_09_01（ループ） | 0.098 → 0 | 32.6 → 0 | 40.7 → 30.8 | 1.00 → n/a | 19.6 → 15.8 |
| punch_02_05（15 秒） | 2.35 → 0.058 | 18.0 → 0.007 | 30.5 → 13.7 | n/a | 8.1 → 4.7 |
| sword_02_07（16 秒） | 1.17 → 0.0013 | 46.0 → 0.07 | 40.2 → 40.6 | 0.00 → 1.00 | 18.0 → 10.1 |
| ual_Walk_Loop | 0.061 → 0.0097 | 32.9 → 0.003 | 18.4 → 18.2 | 0.00 → 1.00 | 4.4 → 4.6 |
| ual_Jog_Fwd_Loop | 0.010 → 0 | 0.007 → 0 | 40.3 → 33.2 | 1.00 → n/a | 29.4 → 26.0 |

\* 接地中の足の地面に対する速さが、体の移動の速さと合っているコマの割合（motion-audit の `foot_speed_ratio`、
1.00 が最良）。走りの after が n/a なのは、ループにした走りの接地が短く、motion-audit がこの検査を飛ばすため。
walk_35_01 は 1.4 m/s への合わせ込みで時間を 1.14 倍、walk_02_01 は 1.21 倍にし、到達した速さはそれぞれ
1.397 m/s と 1.407 m/s。walk_02_01 は震えが少し増えています（時間を縮めた分、同じ動きの加速度が大きくなる）。
突きの `accents` は、全力だと「1 コマの最大の回転」が悪化したので、強さが 0.25 に下がっています。剣の
「1 コマの最大の回転」40.2° は元の収録にある本物の動き（14.7 秒、宙で回る所）で、`floor` が脚を持ち上げる分
40.6° になります（許容の 5 % の内）。

姿勢の検査（移し替えただけ → motion-polish）：

| クリップ | 膝の入り込み (mm) | 足の交差 (mm) | 腰の高さ（脚の長さ） | 足先の向き (°) | 膝の曲がり p10 (°) |
|---|---:|---:|---:|---:|---:|
| walk_35_01 | 18 → 15 | 0 → 0 | 1.048 → 1.053 | −4.5 → −3.9 | 21.0 → 15.2 |
| walk_02_01 | 18 → 6 | 33 → 0 | 1.053 → 1.054 | −1.7 → −3.6 | 16.1 → 9.6 |
| run_35_17 | 19 → 18 | 44 → 29 | 1.023 → 1.013 | 12.8 → 11.1 | 26.8 → 24.8 |
| run_09_01 | 34 → 33 | 73 → 67 | 1.036 → 1.031 | 2.7 → 4.9 | 18.5 → 17.9 |
| punch_02_05 | 28 → 31 | 130 → 72 | 1.057 → 1.062 | −11.8 → −13.6 | 17.7 → 13.0 |
| sword_02_07 | 37 → 36 | 357 → 376 | 1.063 → 1.073 | −3.7 → −5.8 | 21.7 → 12.4 |
| ual_Walk_Loop | 3 → 3 | 0 → 0 | 1.051 → 1.044 | −0.1 → −0.3 | 16.9 → 5.2 |
| ual_Jog_Fwd_Loop | 1 → 2 | 0 → 0 | 0.871 → 0.862 | 1.7 → 1.8 | 20.8 → 15.0 |

15 本とも悪化なし。走りの交差（29〜67 mm）は元の収録の値（35_17：44 mm）に近く、走りは足を中心線の近くに
着くのが普通です。剣の交差は体を回しながらの踏み込みです。

<p align="center">
  <img src="docs/images/audit_before_after.png" alt="15 本のクリップについて、移し替えただけ（灰）と motion-polish（オレンジ）の、滑りの合計、床へのめり込み、ループの継ぎ目、1 コマの最大の回転の横棒グラフ。オレンジはほぼすべて 0 か灰より短い。" width="900">
</p>

<p align="center">
  <img src="docs/images/feet_before_after.png" alt="上段：walk_everything の足の付け根の軌跡を真上から 3 周期分。左（移し替えただけ）は接地の点が 1 歩ごとに散らばり、右（motion-polish）は 1 歩 1 点。下段：左足の付け根の高さと水平の速さ。右では接地中（灰の帯）に速さが 0、高さが一定。" width="900">
</p>

### 平滑化の方式の比較

`scripts/bench_filters.py`（合成の歩きと速い腕の振り上げ、震えは乱数の種 3 つの平均。全表は
[docs/filters.md](docs/filters.md)）。速い動きの最大の角速度を 95 % 以上残すものの中で、位置の誤差が小さいものを既定にしています。

| 方式 | 位置の誤差：軽い震え (mm) | 強い震え (mm) | 接地の判定が合う割合（軽い / 強い） | 速い動きの残り |
|---|---:|---:|---|---:|
| なし | 12.0 | 35.2 | 0.95 / 0.89 | 1.00 |
| Savitzky–Golay 0.2 s、3 次 | 7.2 | 20.5 | 0.94 / 0.93 | 0.98 |
| **Butterworth 6 Hz（既定）** | 7.2 | 20.6 | 0.94 / 0.93 | 0.97 |
| Butterworth 4 Hz | 6.6 | 17.2 | 0.94 / 0.95 | 0.84 |
| Gaussian σ 25 ms | 8.0 | 22.1 | 0.94 / 0.93 | 0.94 |
| One Euro（前後、1.5 Hz、β 0.5） | 23.1 | 26.2 | 0.90 / 0.93 | 0.70 |

Savitzky–Golay 0.2 s と Butterworth 6 Hz の差は 0.1 mm で、既定は先に選んでいた Butterworth のままにしています。
強く掛けるもの（4 Hz、長い窓）は誤差が小さくても速い動きを鈍らせます（突きや剣の振りが遅くなる）。

### 部位ごとの遅れと、溜めと行き過ぎ

<p align="center">
  <img src="docs/images/weight.png" alt="左：腕を速く振り上げる合成のクリップで、上腕・前腕・手の世界での角速度。overlap の後（オレンジ）は手の最大が 33 ms 遅れる。右：上腕の持ち上げの角度。accents の後は動き出しの前に 10° 下がり、止まる所で 10° 行き過ぎてから戻る。" width="900">
</p>

`synthetic.swing()`（0.2 秒で腕を 110° 振り上げる、30 fps）に既定の設定で掛けたもの。`overlap` で手の角速度の
最大が 33 ms（1 コマ）遅れ、上腕と前腕は変わりません。`accents` は振り上げの前に 10° の溜め、止まる所で
10° の行き過ぎ（上限の 10°）を足します。

## 設計の判断と、試して捨てたもの

### 前の版の hero が不自然だった理由

前の版の hero（CMU 35_01 の歩きを UAL へ移したもの）は、motion-audit の数値はすべて良くなっていたのに、膝が内に入り、
脚が交差し、腰が落ちた歩きに見えました。まず移し替えそのものを疑い、`audit.bone_directions` で元と移し替え後の
骨の向きを全コマ比べると、腕と脚はすべて 0.0°（休止姿勢・ロール・ASF の軸・左右は正しい）、Blender に読み込んだ
骨の位置も自前の FK と 0.0 mm で一致しました。崩れていたのは「回転を正しく写したうえで、骨格の違いと後ろの工程が
作る姿勢」でした。工程ごとに姿勢の検査を取り、`scripts/check_poses.py` の画像を 1 周期分のコマで見比べて、次を直しています。

| 崩れ | 原因 | 直し方 | 前の版 → 今（CMU 35_01、整形後） |
|---|---|---|---|
| 膝が内に入る | CMU の股関節は 19 cm 離れ、脚が内へ傾いて立つ（元で膝 37 mm）。回転だけ写すと UAL でもその角度のまま | 足首の位置を股関節から合わせ直して IK で解き、膝は足の向きの上で曲げる（`legs = "match"`、`knees = "over_feet"`） | 膝の入り込み 30 → 15 mm |
| しゃがむ | CMU のつま先は蹴り出しで床へ 58〜82° 刺さる。`floor` がそれを脚ごと持ち上げ、膝を曲げていた | つま先を付け根で上へ曲げ、脚は足首と付け根の分だけ持ち上げる | 膝の曲がり p10 29.9 → 15.6°、腰 1.027 → 1.053 |
| 踵が沈み腰が落ちる | 足の固定が踵の接地でも付け根を床に押さえ、踵が 4〜5 cm 床に入り、`floor` が膝を曲げて戻していた | 足の低い点（付け根か踵の低い方）を床に固定する | 腰の下がり 44 mm → 15 mm 以下 |
| 片足が浮く | 35_01 は右脚が 15 mm 長く、02_01 は左右の接地の高さが 49 / 65 mm。片足が浮き、足の固定が腰を下げた | 左右の接地の高さの差を脚の合わせ直しで吸収する | （上の腰の下がりに含む） |
| 脚が交差する | 骨盤が接地した足の上へ 9 cm 揺れ、足が体の中心線の下に着く。脚の太い UAL では交差に見えた | 中心線から股関節の間隔の 0.25 倍より内に着いた接地を、接地ごと横へ広げる | walk_everything で交差 4.4 → 0 mm |
| 走りで腰が落ちる | 届かない足を固定するため腰を 8 cm 下げていた | 腰を下げるのは 15 mm まで。残りは蹴り出しの終わりに足を少し放す | — |
| 顔が上を向く | UAL の頭は子の関節が無く、首の線（前へ 11°）を頭の向きとしていた。CMU の頭は真上 | 頭は両方とも世界の上を骨の向きにする | 頭の傾き：元 −5.9° に対し −18.6 → −5.9°（02_01） |
| 手が開く | 役割のない関節（指）は休止姿勢のまま。UAL の歩きを UAL に通しても握った手が開いた | 元に同じ名前の関節があれば、その回転を移す | — |
| ループの継ぎ目で足が跳ぶ | 継ぎ目をまたぐ接地を 2 つの接地として別々の位置に固定し、最後のコマで 13 mm 跳んでいた | ループでは継ぎ目をまたぐ接地を 1 つとして扱う | walk_02_01 の滑り 0.021 → 0.004 m |
| 沈んだクリップで膝が曲がる | 全体が床に沈んだクリップ（移し替えのない素材）で、足だけを持ち上げていた | 先に全体を上下に動かし、足の低い点を床へ（`settle`） | hero（UAL の歩きを壊したもの）で膝の曲がり p10 23.1 → 15.1° |

hero は、移し替えの無い UAL 自身の歩きをわざと壊したものに替えました（直った CMU の歩きの見た目は
`scripts/check_poses.py data/cmu/35_01.amc` で確かめられます）。

- **基準は「移し替えただけ」。** 元のクリップと比べると骨格が違うので、比べられる最小の変換（その場化・
  間引き・移し替え）を before にしました。これで「移し替えの誤差」と「整形の効果」が分かれます。
- **骨の座標系で移し替える。** ボーンの局所回転をそのまま写す方式は、A / T ポーズやロールが違うと腕がねじれます。
  骨の向きと体の前から作った座標系で世界の回転を移すと、休止姿勢の違いが式から消えます。
- **足の固定は「ずらし」で。** 接地中の足をその水平の中央値に固定し、高さは床から決まった幅の中だけ平らにし、
  接地と接地の間はずらしを滑らかにつなぎます。IK の目標は腰を下げる前に決めます（後に決めると膝が伸び切って悪化した）。
- **膝の向き。** 膝が後ろ向きのクリップを鏡のように前へ返す方式は、横を通る所でコマごとに左右へ跳びました。
  前から 60° を超えた分だけ圧縮する連続な制限に変え、基準には足の向きと体の前を混ぜたものを使います。
  体が横倒し・逆さのとき（側転や受け身）は腰の線から前が決まらないので、そこは基準を使わずクリップ自身の膝の面を保ちます。
  CMU 02_07 の 14.7 秒（宙で回る所）では、前の版でこれが原因で「1 コマの最大の回転」が 40° → 67° と悪化していました。
- **接地の延長に上限。** 補正後に床をかすめる隣のコマを接地に足す処理は、足したコマが床に押さえられて次のコマも
  低くなる、という連鎖で伸び続け、合成の歩きで接地が 64 % → 80 % のコマに広がり、振り出した足が 19 cm 引き戻されて
  いました。延長は遅いコマだけ・片側 0.07 秒までにし、速く離れる足は押さえずに床から少し持ち上げます。
- **高く上がった足は追わない。** 接地と接地の間のずらしは、足が脚の長さの 35〜60 % より高く上がると 0 へ消えます
  （蹴り・跳び・転がりでは元の足の通り道を守る）。歩きと走りの振り出しはこの高さより下です。
- **平滑化と IK。** 回転だけを平滑化すると、振り出した足の頂点が 6 cm → 2 cm に下がりました。足首の通り道を
  位置で平滑化し、脚を IK で解き直します。このとき膝を基準方向へ寄せると、合成の歩きで膝が正解から 45 mm
  ずれたので（誤差の合計 13.8 mm）、寄せずに平滑化した脚の面のまま解きます（7.2 mm）。
- **ねじれの修理は間引く前に。** 120 fps のまま閾値を超える跳びを探すと、本物の速い回転（剣の振りで 1 コマ 38°）と
  収録の乱れを分けやすくなります。
- **One Euro は既定にしなかった。** 実時間向けの適応フィルタで、前後に掛けても軽い震えで位置の誤差が
  23.1 mm（Butterworth は 7.2 mm）、速い動きは 70 % に鈍りました（表）。

## 制限・既知の課題

- **長い収録の乱れは直せません。** `twist` が埋めるのは 0.25 秒までの跳びです。CMU 02_07 の 16.6 秒以降のように
  腰が回り続ける乱れは、切り捨てる（`trim`）しかありません。
- **motion-audit の読み違い。** 振り出しの初めに足先が下を向いて少し後ろを指すと、前に曲がった膝が「逆向き」と
  数えられることがあります（`knee_reversal` の許容を 2 コマにしている理由）。震えの強いデータでは、足が判定の高さより
  下に留まらないので滑りが小さく読まれます（上の walk_everything）。
- **床は足だけ。** `floor` は既定で足だけを床の上に上げます。手や膝が床に着く動き（受け身、四つ這い）は
  `body = true` で体ごと持ち上げますが、手を床に固定することはしません。
- **突きの滑り。** 体の向きを変えながら踏み込む動きでは、接地の判定が足を動かしてよい所と止める所を分け切れず、
  突き（02_05）で 0.058 m の滑りが残ります。
- **腰を下げるのは 15 mm まで。** 元の歩幅が骨格の脚より大きいと、蹴り出しの終わりに足が届かず、その分だけ足を
  放します（歩きで 1 本 2〜10 mm）。上限を外すと走りで腰が 8 cm 落ちてしゃがんで見えました。
- **脚が伸び切ることがある。** 足を固定すると、元より膝が伸びるコマが出ます（ual_Walk_Loop の膝の曲がり p10
  16.9 → 5.2°）。しゃがみとは逆向きで、歩きの踵の接地では自然な範囲ですが、元の癖とは変わります。
- **狭い足運びは広げられます。** `min_foot_gap`（股関節の間隔の 0.25 倍）は、一直線に足を運ぶ歩き方（モデル歩き
  など）も広げます。`min_foot_gap = 0` で広げなくなります。
- **姿勢の検査の許容は実測から決めた値です。** この README の 15 本と合成の歩きで、目で見て崩れた変化を捉え、
  崩れていない変化を捉えない値にしています。別の骨格や動きでは合わないことがあります。
- **SMPL のモデルは含みません。** `from_smpl` には、休止姿勢の関節位置（`rest_joints`）か姿勢ごとの関節位置
  （`joints`）を渡す必要があります。SMPL / SMPL-X のモデルは別のライセンスで配布されています。
- **FBX は読むだけ。** Blender を裏で呼んで glTF にしてから読みます。FBX の書き出しはしません。

## ライセンス

コードは MIT（[LICENSE](LICENSE)）。

| もの | 用途 | ライセンス |
|---|---|---|
| numpy | 本体 | BSD-3-Clause |
| scipy | 本体（フィルタ、回転） | BSD-3-Clause |
| [motion-audit](https://github.com/khrtz/motion-audit) | 本体（前後の測定） | MIT |
| tomli | Python 3.10 で TOML を読む | MIT |
| PyYAML | `[yaml]`、YAML の設定 | MIT |
| matplotlib | `[figures]`、図 | Matplotlib License（PSF 型） |
| Pillow | `[figures]`、hero の合成と GIF | MIT-CMU |
| pytest | `[test]` | MIT |
| Blender | FBX の読み込み、hero と姿勢の確かめの描画（別プロセスとして呼ぶ。同梱しない） | GPL-2.0-or-later |
| Quaternius Universal Animation Library（`demo/assets/quaternius_ual/UAL1_Standard.glb`） | デモの対象骨格と素材集のクリップ、hero の素材 | CC0 1.0 |
| CMU Graphics Lab Motion Capture Database | デモの入力（`scripts/fetch_cmu.py` で取得。リポジトリには含まない） | 下記 |

CMU のデータについて、配布元（http://mocap.cs.cmu.edu）の記載：「This data is free for use in research projects.
You may include this data in commercially-sold products, but you may not resell this data directly, even in
converted form.」。また次の謝辞を求めています：「The data used in this project was obtained from mocap.cs.cmu.edu.
The database was created with funding from NSF EIA-0196217.」
