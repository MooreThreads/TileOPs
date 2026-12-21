# MUSA 评测命令

以下命令均在仓库根目录执行。依赖安装见 [MUSA 环境安装](../setup.md)。

## 一键全量评测：`run_evaluation.py`

```bash
python3 musa_dev/build_site/run_evaluation.py --versions-only
python3 musa_dev/build_site/run_evaluation.py --devices 0,1,2,3,4,5
```

- 先检查安装文档列出的系统组件、Python 软件包及 MATE 包装包，再依次运行 `collect.py`、全量 `evaluate.py` 和 `build_site.py`。不预先清空结果，也不覆盖缓存或临时目录配置。
- `--versions-only` 仅检查版本，不收集用例、不修改评测结果。版本只检查最低要求；MCCL 和 setuptools 仅显示版本。可用 `--allow-version-mismatch` 放行低于最低要求的版本，但缺失依赖或 Triton 发行包冲突仍会阻止评测。
- `--devices` 指定物理卡号；可用 `--timeout-per-case S` 覆盖评测预算。即使有算子失败，脚本仍会生成网页，并返回评测的非零退出码。

## 收集用例：`collect.py`

```bash
python3 musa_dev/build_site/collect.py
python3 musa_dev/build_site/collect.py --files tests/ops/test_activation.py benchmarks/ops/bench_elementwise.py
```

- 默认全量收集，写入 `~/.tileops/collect.json`。可用第一个位置参数指定输出文件。
- `--files`：基于已有映射，只更新所列文件的用例归属，并列出应重测的算子。删除文件时传入旧路径；重命名时同时传入新旧路径。算子清单或共享收集逻辑变化时，重新全量收集。
- `--workers N`：指定收集进程数，默认 `8`。
- `--real`：使用真实框架导入。`--dynamic`：尝试在运行时确定未能解析的测试归属。

## 运行评测：`evaluate.py`

```bash
# 单算子：算子类名和物理卡号
python3 musa_dev/build_site/evaluate.py SoftplusFwdOp 0

# 批量：不传 --operators 时，评测所有已收集用例的算子
python3 musa_dev/build_site/evaluate.py --batch --devices 0,1 --operators SoftplusFwdOp,RMSNormFwdOp

# 按算子类别：不传 --devices 时使用 0 号卡
python3 musa_dev/build_site/evaluate.py --family elementwise --devices 0,1
```

MUSA 评测插件会为已审核的 W4A8、gated decode 公共数值、参数校验和编译契约测试及 TopK duplicate-tail 公共测试
临时增加 `mp31` 覆盖。上游的 `sm90` 标记保留，CUDA Graph、权重布局和实现细节
测试不在此扩展范围；直接检查 CUDA mHC projection ring 的测试在该入口下限定 SM90。
标记规则全部位于 `case_markers.py`，不修改共享测试源码、输入和断言。

ReLUIndexScores 的 wide-offset 测试在 MUSA 上、输出元素数达到 `2**31` 时，
由评测插件临时启用 `src/tileops/musa/fallback/relu_index_scores.py` 中的分块参考计算。
FP32 score 块预算为 1 GiB（65536 个 key 时每块 4096 个 query），mask 保持每 64 行处理。
完整输入、算子内核及逐元素校验不变，测试结束恢复原参考方法；其他设备和小尺寸走原方法。
直接调用 pytest 时需加 `-p musa_dev.build_site.evaluate --tileops-device=musa` 才会加载此适配。

默认读取 `~/.tileops/collect.json`，逐算子写入 `~/.tileops/YYYYMMDD/<算子名>.json`。如需使用其他路径，可同时提供两个位置参数：`<映射文件> <结果目录>`。`--family` 不与 `--operators` 同用。

- `--timeout-per-case S`：每个用例的预算，默认 `30` 秒；算子总超时为测试与 benchmark 的用例总数乘以该预算。`--timeout S` 可改用固定的算子总超时，二者互斥。
- `--fail-fast`：首次失败或超时后停止当前算子的剩余用例，保留已完成的结果；批量评测继续处理其他算子。
- `--isolate-bench` / `--no-isolate-bench`：指定 benchmark 用例单独启动进程或共用同一算子的进程。默认根据上一轮结果决定。

### 对比内核版本

```bash
python3 musa_dev/build_site/evaluate.py --compare HEAD --operators SoftplusFwdOp --devices 0
python3 musa_dev/build_site/evaluate.py --compare HEAD --family elementwise --devices 0,1
```

将 `HEAD` 换成要对比的提交哈希。必须指定 `--operators` 或 `--family`，默认使用 0 号卡。两轮都使用当前评测代码及默认用例映射，对同一个算子使用同一张卡；历史版本只替换 `src/tileops/musa/kernels/`。

命令输出 Min、Sum、GeoMean 的旧值、新值及相对变化；没有相同的可比用例集合时不计算变化，返回非零。此命令不切换工作区，不覆盖正式结果。

### 重置评测结果

```bash
python3 musa_dev/build_site/evaluate.py --clear
python3 musa_dev/build_site/evaluate.py --clear ~/.tileops/collect.json ./results
```

将映射内的所有算子结果覆盖为 Failed 占位记录。不执行用例，不使用 GPU；未指定路径时只覆盖当天的结果。

## 生成网页文件：`build_site.py`

```bash
python3 musa_dev/build_site/build_site.py
python3 musa_dev/build_site/build_site.py ~/.tileops/collect.json ./results \
  ./dist/site/evaluation/2026-12-07.html --overlay ./extra-results --index ./dist/site/index.html
```

- 默认读取 `~/.tileops/collect.json` 和 `~/.tileops/` 下各日期的评测结果，在 `dist/site/` 生成 `evaluation/`、`roofline/`、`change/` 和 `index.html`。只有相邻两天均有评测页时才生成对应的 `change/` 页面。
- 三个位置参数依次为映射文件、结果目录和评测页输出路径。显式提供结果目录时，只读取该目录及指定的 `--overlay`。
- `--overlay` 可重复指定；同一算子的结果以最后指定的目录为准。`--index` 指定首页输出路径；每日 HTML 使用 `YYYY-MM-DD.html` 命名。
