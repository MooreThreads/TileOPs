upstream: 6b0dc46e3e1c0636630e2d4c755b1edcccd84c8e

# 上游差异清单

首行 `upstream:` 指定上游基准的完整 Git 提交哈希。下表仅列出该提交中已存在、与当前工作区有差异的文件，以磁盘上的实际内容、类型和 Git 可跟踪的权限为准，不要求先暂存。本分支新增的文件不列入；重命名按旧路径删除和新路径新增分别处理，只列出旧路径。

每个文件仅列一次，使用反引号包裹仓库相对路径。状态为「修改」「删除」或「类型变更」。执行 `python musa_dev/check_diff.py` 校验表格是否与实际差异一致；漏列、多列或状态不符均返回非零退出码。

| 文件                                   | 状态 | 主要差异                                                                                                    |
| -------------------------------------- | ---- | ----------------------------------------------------------------------------------------------------------- |
| `.pre-commit-config.yaml`              | 修改 | 允许原生源文件位于 `src/tileops/musa/csrc/`。                                                               |
| `benchmarks/api.py`                    | 修改 | 从 manifest 提取输入形状并写入 TileOPs 的基准测试结果。                                                     |
| `benchmarks/baselines.py`              | 修改 | 增加 MUSA 编译参考项和 vLLM vendor 查找；适配 MUSA 发行包及 FLA、TileKernels、DeepGEMM 和 FlagGems 的导入。 |
| `benchmarks/timing.py`                 | 修改 | 增加 MUPTI 活动计时及相关设备同步；保留 CUDA 的 CUPTI 和其他设备的 Events 计时。                            |
| `conftest.py`                          | 修改 | 注册 `--tileops-collect-only`，允许仅登记 benchmark 归属而不运行用例。                                      |
| `pyproject.toml`                       | 修改 | 注册 MUSA 后端入口和 `mp31` pytest 标记，解除开发依赖 `transformers` 的精确版本约束。                       |
| `scripts/lint/tilelang_idioms_lint.py` | 修改 | 识别 MUSA Gelu 和显式舍入乘法外部函数；允许 vendored 基线保留其上游环境配置，其他检查照常执行。             |
| `scripts/nightly/window.py` | 修改 | 按当前加速器读取设备型号。 |
| `scripts/nightly/sol.py` | 修改 | 允许从 MUPTI 计时结果计算 SOL。 |
| `src/tileops/_csrc.py`                 | 修改 | MUSA 优先解析其专用原生头文件，同时将实际使用的头文件及递归引入内容纳入编译摘要。                           |
| `src/tileops/_ops/op_base.py`          | 修改 | 内置模式可按设备选择已注册的整算子实现，保留输入布局及子算子阶段记录。                                      |
| `src/tileops/_perf/profile.py`         | 修改 | Roofline 标定数据除内置目录外，也从厂商 profile 目录读取。                                                  |
| `src/tileops/_utils/utils.py`          | 修改 | 非 CUDA 加速器从已注册后端读取设备信息和标定参数，保留新增延迟字段；CUDA 保留原缓存路径。                                     |
| `src/tileops/backend/_dispatch.py`     | 修改 | 查询指定算子和设备的内置整算子构建器。                                                                      |
| `src/tileops/backend/_registry.py`     | 修改 | 注册内置整算子构建器时，可指定其服务的设备；将新增表纳入注册事务的快照和恢复。                                                                |
| `src/tileops/manifest/_workload.py`    | 修改 | MUSA 上的 FP16/BF16 随机输入直接按目标 dtype 采样，不再先生成默认精度再转换。                               |
| `tests/conftest.py`                    | 修改 | 支持 MUSA MP31 架构标记；允许内置实现检查同时声明 CUDA 专用，避免将 MUSA 内置后端等同于 CUDA。                                   |
| `tests/ops/test_compile_boundary.py`   | 修改 | GQA dense with LSE、MLA dense backward、MLA varlen backward 三个用例在 `sm90` 之外增加 `mp31`。             |
| `tests/ops/test_mla_bwd.py`            | 修改 | 模块架构标记增加 `mp31`，保留原有 `sm90`。                                                                  |
| `tests/ops/test_concat.py` | 修改 | 为 CUDA 调度与生成代码断言标记 CUDA 专用；保留跨设备的结果正确性测试。 |
| `tests/test_cuda_only_marks.py` | 修改 | 验证内置后端与 CUDA 限制标记可组合，MUSA 只排除 CUDA 专用检查。 |
