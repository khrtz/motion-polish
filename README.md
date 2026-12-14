<h1 align="center">motion-polish</h1>

<h3 align="center">モーションキャプチャ、生成モデルの出力、動画からの推定、素材集のクリップを、ゲームのキャラクターの骨格へ移し替えて、そのまま使えるクリップに整えるパイプライン。</h3>

<p align="center">
  日本語 ・ <a href="README.en.md">English</a>
</p>

> Status: work in progress — phase 1（工程・設定ファイル・一括処理・テストまで。図と実測の表は作成中）

## 何をするか

入力（BVH、glTF / GLB、CMU の ASF / AMC、SMPL 系の配列、関節位置だけの配列、Blender 経由の FBX）を、
対象の骨格へ移し替え、足の滑り・震え・床へのめり込み・ねじれの裏返り・ループの継ぎ目を直し、
ゲームの移動速度への時間の伸縮、部位ごとの遅れ、溜めと行き過ぎを足して、glTF / BVH に書き出します。
整形の前後を [motion-audit](https://github.com/khrtz/motion-audit) で測り、悪化した項目があれば知らせます。

```bash
pip install git+https://github.com/khrtz/motion-polish
motion-polish init polish.toml      # 設定の雛形
motion-polish run polish.toml       # 一括処理。out/summary.json と終了コード
```

## ライセンス

MIT（[LICENSE](LICENSE)）。デモの対象骨格 `demo/assets/quaternius_ual/UAL1_Standard.glb` は Quaternius の CC0。
