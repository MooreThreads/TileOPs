# Non-Q3 implemented Op performance rerun

Updated: `2026-08-28T06:43:51.235221+00:00`

- Expected: `12`
- Completed: `12`
- Remaining: `0`
- `meets_80`: `12`

| Op                 | Device | Status     | Rows |  Median |           Range |
| ------------------ | -----: | ---------- | ---: | ------: | --------------: |
| `AlibiFwdOp`       |      1 | `meets_80` |    4 |  3.345x |    3.263–3.423x |
| `BatchNormBwdOp`   |      1 | `meets_80` |    5 |  0.826x |    0.813–2.119x |
| `BitwiseNotFwdOp`  |      1 | `meets_80` |    3 |  0.822x |    0.709–0.885x |
| `Expm1FwdOp`       |      1 | `meets_80` |    5 |  2.387x |    1.617–6.119x |
| `FloorDivideFwdOp` |      1 | `meets_80` |    6 |  2.439x |    1.665–3.174x |
| `IsfiniteFwdOp`    |      1 | `meets_80` |    5 | 29.600x | 24.467–323.937x |
| `Log1pFwdOp`       |      1 | `meets_80` |    5 |  1.820x |    1.189–3.208x |
| `MHCPostOp`        |      1 | `meets_80` |    3 |  1.060x |    1.040–1.455x |
| `MaxPool3dFwdOp`   |      1 | `meets_80` |    3 |  1.300x |    1.061–2.584x |
| `PowFwdOp`         |      1 | `meets_80` |    6 |  1.139x |    0.776–1.651x |
| `PreluFwdOp`       |      1 | `meets_80` |    4 |  0.828x |    0.701–0.901x |
| `SoftplusFwdOp`    |      1 | `meets_80` |    4 |  0.849x |    0.749–0.946x |
