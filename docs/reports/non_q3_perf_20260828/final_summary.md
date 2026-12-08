# 119 个非 Q3 implemented Op 性能重测

## 结论

在当前分支 `q3-musa-50op-profile-20260824`、HEAD
`c04a9856631a42dc743782a482b1f2f1d00d1e05` 上，119 个此前未纳入 Q3
性能表的 implemented Op 已全部尝试重测。

- 纯计时门有 16 个 Op 达到：代表 workload 中位
  `reference_device_busy_ms / tileops_device_busy_ms >= 0.80x`，且最低行不低于
  `0.60x`。
- 对这 16 个候选追加 PyTorch oracle 定向正确性后，12 个通过，4 个被数值或
  后端校验否决。
- 12 个正确性通过项随后在空闲物理 GPU1 上顺序复测，`12/12` 再次达到性能门。
- 因此本轮 119 个 Op 中，正式新增达标为 **12 个**。
- 加上既有 Q3 组合快照的 `23/49`，169 个 implemented Op 中当前可计为性能达标
  的是 **35 个（20.7%）**。

这里的 35 不是一次统一全量重跑：23 个来自既有 Q3 可审计组合快照，本轮只新测
另外 119 个。不能把 35/169 描述为同一时间、同一进程完成的全仓 benchmark。

## 本轮 119-op 结果

| 分类                                            | Op 数 |
| ----------------------------------------------- | ----: |
| 性能门通过且定向正确性通过                      |    12 |
| 纯计时达到 80%，但正确性失败                    |     4 |
| benchmark 完整执行但低于 80%                    |    64 |
| benchmark 编译、接口或运行失败                  |    37 |
| 部分或全部 shape 有明确 skip reason，矩阵不完整 |     2 |
| 合计                                            |   119 |

119-op benchmark 在精确 skip 复测覆盖后记录为 `401 passed / 223 failed / 14 skipped`
pytest 行。81 个 Op
至少产生一行计时，所有有效计时均为 `musa-events`；没有 Op 超时。四个 worker
分别绑定物理 GPU 1–4，每个 Op 在进程内只看到 device 0，candidate 与 reference
在同一进程、同一设备以对称顺序计时。完整跑批墙钟约 995 秒。

## 新增正式达标的 12 个 Op

| Op                 | 可比行 | 中位加速比 |  最低行 | 定向正确性 |
| ------------------ | -----: | ---------: | ------: | ---------: |
| `AlibiFwdOp`       |      4 |     3.355x |  3.285x |   2 passed |
| `BatchNormBwdOp`   |      5 |     0.876x |  0.744x |   7 passed |
| `BitwiseNotFwdOp`  |      3 |     0.813x |  0.709x |   9 passed |
| `Expm1FwdOp`       |      5 |     2.431x |  1.589x |   4 passed |
| `FloorDivideFwdOp` |      6 |     2.352x |  1.644x |   6 passed |
| `IsfiniteFwdOp`    |      5 |    29.625x | 27.426x |   4 passed |
| `Log1pFwdOp`       |      5 |     1.803x |  1.177x |   4 passed |
| `MHCPostOp`        |      3 |     1.107x |  1.023x |   3 passed |
| `MaxPool3dFwdOp`   |      3 |     1.333x |  1.058x |   7 passed |
| `PowFwdOp`         |      6 |     1.144x |  0.782x |   8 passed |
| `PreluFwdOp`       |      4 |     0.822x |  0.688x |   5 passed |
| `SoftplusFwdOp`    |      4 |     0.848x |  0.702x |   3 passed |

### 空闲 GPU1 顺序复测

| Op                 | 首轮中位 | 复测中位 | 复测最低行 |
| ------------------ | -------: | -------: | ---------: |
| `AlibiFwdOp`       |   3.355x |   3.345x |     3.263x |
| `BatchNormBwdOp`   |   0.876x |   0.826x |     0.813x |
| `BitwiseNotFwdOp`  |   0.813x |   0.822x |     0.709x |
| `Expm1FwdOp`       |   2.431x |   2.387x |     1.617x |
| `FloorDivideFwdOp` |   2.352x |   2.440x |     1.665x |
| `IsfiniteFwdOp`    |  29.625x |  29.600x |    24.467x |
| `Log1pFwdOp`       |   1.803x |   1.820x |     1.189x |
| `MHCPostOp`        |   1.107x |   1.060x |     1.040x |
| `MaxPool3dFwdOp`   |   1.333x |   1.300x |     1.061x |
| `PowFwdOp`         |   1.144x |   1.140x |     0.776x |
| `PreluFwdOp`       |   0.822x |   0.828x |     0.701x |
| `SoftplusFwdOp`    |   0.848x |   0.849x |     0.749x |

复测墙钟约 366 秒；所有行仍使用 `musa-events`。接近门槛的 BatchNorm backward、
BitwiseNot、PReLU 和 Softplus 均保持中位 `>=0.80x`，因此没有因复测噪声进一步
扣减达标数。

`IsfiniteFwdOp` 的高比值不是录入错误：五行均有同设备 torch 基线，且四个现有
数值/边界用例通过。但本轮没有做 MCU 或独立 reference 实现复核，所以只把它记为
通过当前仓库验收口径，不外推为通用 29.6x 性能结论。

## 纯计时达标但被正确性否决

| Op                     | 中位加速比 |           正确性结果 | 否决原因                                        |
| ---------------------- | ---------: | -------------------: | ----------------------------------------------- |
| `SinusoidalFwdOp`      |     2.411x |  1 passed / 1 failed | bf16 约 1.9% 元素超过现有容差                   |
| `RemainderFwdOp`       |     1.933x |  7 passed / 1 failed | broadcast case 数值错误                         |
| `MHCPreOp`             |     4.303x |  0 passed / 3 failed | cosine 约 0.39–0.79，且编译器报告潜在 data race |
| `MoePermuteAlignFwdOp` |     2.027x | 0 passed / 15 failed | kernel 仍断言输入必须是 CUDA tensor             |

这些 Op 即使计时很快也不能计入性能达标数。

## 明确跳过但保留缺口的 2 个 Op

- `GatedDeltaNetDecodeOp`：fresh cache 下 8 个 manifest shape 全部 skip。其中 6 个
  fresh JIT 行被 MTCC 的 `PH1S TME BLK imm_offset must be 16-byte aligned` 拒绝；
  `B=8,H=48/64,DK=DV=128,bf16` 两行保留运行期 out-of-bound reason。旧缓存曾让前
  6 行产生计时，但不能代替当前 fresh-JIT 可复现性，因此该 Op 记为 incomplete。
- `LogSumExpFwdOp`：3 passed / 3 skipped。三个 skip 行明确记录 2048-column tile、
  `block_m=16` 超出 MP31 49152-byte shared-memory budget；其余三行仍保留有效
  `musa-events` 计时，但中位比值约 `0.202x`，不达 80%。

skip 只是让跑批继续并保留原因，不表示 shape 已支持，也不把 incomplete Op 计入
达标数。

## 37 个 benchmark 失败的主因

| 主因                                            | Op 数 |
| ----------------------------------------------- | ----: |
| CUDA-only tensor 校验或 CUDA backend allocation |    17 |
| dtype/调用元数据未提交，运行时仍为 `None`       |     7 |
| Attention forward API 参数漂移                  |     4 |
| Attention decode `T.copy` tile 越界             |     4 |
| layout / autotune / 特殊 GEMM 后端失败          |     4 |
| 运行期 assertion                                |     1 |

失败是适配/编译/运行证据，不是低于 80% 的性能测量；37 个失败 Op 不并入
“64 个已测未达标”。上述两个带 skip 的 Op 单列为 incomplete，也不并入失败或达标。

## 证据边界与文件

- `summary.json` / `summary.md`：添加 skip 前的 119-op 原始分类与逐 Op 比值。
- `skip_rerun_results.json`：精确 skip 后的覆盖结果；最终汇总以此覆盖两个旧结果。
- `repeat_idle_gpu1/summary.json` / `summary.md`：12 个正式候选的空闲单卡顺序复测。
- `run_manifest.json`：119-op 精确清单、benchmark 函数映射、设备和门槛。
- `run_non_q3_perf.py`：可断点续跑的跑批脚本。

逐 Op pytest 日志、JUnit、Markdown profile、mudump 和 correctness JUnit
保留为本地运行证据，不提交到 Git；仓库只保留上述结构化汇总和复现脚本。

本轮定向正确性使用仓库已有测试覆盖 dtype、边界或代表 shape；它不是 119 个 Op
所有 manifest workload 的逐元素全矩阵证明。没有 MCU、物理 DDR 计数、端到端模型
或全仓统一时刻复测，因此本结果用于回答 80% 达标数量和定位后续缺口，不用于 SOL
或生产默认 dispatch 认证。
