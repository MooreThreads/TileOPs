# MUSA 算子开发规范

本规范适用于 `src/tileops/musa/` 下的生产算子，以及使用 TileFoundry 优化这些算子的工作。开发环境的配置要求参见[环境安装](setup.md)，正式评测的执行方式参见[评测用法](build_site/README.md)。

## 生产实现与 C++ 使用规范

- **实现语言。** 生产内核必须使用 TileLang 实现。仅在复杂数据搬运等底层操作难以直接用 TileLang 表达时，方可使用 C++ 辅助实现；调度、流水线及算子主体仍须以 TileLang 表达。采用 C++ 的理由和对应的实测收益须在评审中说明。
- **文件归属。** MUSA 专用 C++ 代码必须置于 `src/tileops/musa/csrc/`；仅由多个后端实际共用的代码可置于 `src/tileops/csrc/`。不得将生产 C++ 代码嵌入 Python 字符串，也不得将其置于 `kernels/`、实验目录或评测目录。
- **命名空间。** TileOPs 自有的 C++ 声明和定义，包括类型别名、设备函数及内建函数的封装，均须置于 `namespace tileops { ... }` 内。`#include` 指令应置于命名空间之外；确有必要定义自有宏时，须使用 `TILEOPS_` 前缀。不得向全局命名空间或 `namespace tl` 添加自有符号，也不得以 `tileops_` 函数名前缀代替命名空间。
- **调用方式。** 从 TileLang 调用 C++ 函数时，通过 `tileops._csrc.csrc_include("头文件名.h", backend="musa")` 提供编译选项，并在 `T.call_extern` 中使用限定名称 `tileops::函数名`。

提交前须检查改动涉及的头文件。由于 C++ 命名检查默认仅扫描共享目录，执行时必须显式指定检查范围：

```bash
find src/tileops/musa/csrc src/tileops/csrc -type f \( -name '*.h' -o -name '*.cuh' -o -name '*.hpp' \) \
  -exec python3 scripts/lint/csrc_names_lint.py {} +
```

## 内核分派规范

- **禁止针对评测用例硬编码分派。** 不得依据评测用例编号、模型名称、指定的输入形状或相应的白名单选择实现。若维度乘积、取值区间或一组等式仅用于识别已有评测用例，同样不得作为分派条件。实验 HIR 可以固定目标工作负载的维度，但不得据此限定生产优化路径的适用范围。
- **分离算法选择与实现配置。** 首先依据算子语义、数据布局、数据类型、架构能力及资源约束确定可用算法；随后依据对齐要求、尾部块开销、CTA 数量及硬件并行度等通用规则，选择分块尺寸、线程数和流水级数。允许预设分块尺寸的候选集合，不得预设特定输入形状与候选项之间的映射表。
- **说明分派依据及回退路径。** 优化路径的每项条件均须说明其作用：是保证正确性的必要条件，还是用于性能选择；同时须明确条件不成立时采用的现有通用路径。例如，可依据向量化搬运的要求检查对齐，或依据预计的 CTA 数量决定是否拆分任务，不得以 `shape == (2, 2048, 32, 128)` 之类的形状匹配代替上述依据。静态评审须说明维度相近的其他合法输入将采用何种路径。正确性与性能回归使用现有用例，不为验证分派额外扩充测试集。

## TileFoundry 优化流程

应使用 MUSA 版 TileFoundry，其安装方式和设备模型见 `targets/mthreads/README.md`。分析所选目标须与实测设备一致，例如 `mthreads.s5000`。开始优化前，应查阅 `tilefoundry tutorial`、`tilefoundry spec` 和当前版本的子命令帮助，并记录 TileFoundry 版本、提交、目标设备及工作负载。

### 1. 确定优化对象并分析基准调度

依据 Evaluation 页面和正式评测 JSON 确定不达标的现有用例，记录 `<算子名> <case_id>`、输入形状、数据类型、当前耗时、最快可比基准及性能档位。仅当数学语义与校验口径一致时，方可将其纳入基准比较。通过基准实现的源代码、生成代码或反汇编结果，确认 CTA 划分、数据存放位置、搬运方式、流水级数和同步关系，并记录依据。无法直接证实的细节须标注为推断。

### 2. 建立根 HIR 并校验数学语义

在 `tf/<算子名>/hir_root.py` 中描述数学运算、形状、数据类型和输出语义。在相同输入下，使用 `tilefoundry check ... --expected ...` 将各项输出与参考结果逐一比较。容差须依据数据类型和舍入路径确定，不得因个别用例失败而放宽。数学运算、形状或输出语义发生变化后，须重新校验。

根文件顶部须标明 `Parent: 无（数学根）`。每个派生的 `hir_*.py` 文件均须在顶部注明父文件及相对于父版本施加的调度变换，确保调度演进可追溯。

### 3. 检查同步并比较调度候选

每个 HIR 均须执行 `tilefoundry analyze ... --sync` 并保存结果。同步问题须在进入后续阶段前解决。应将计算量、数据流量和存储分析报告与独立计算结果相互核对，明确 Roofline 耗时下限、CTA 批次、资源约束及预测耗时。

至少比较两种工作划分与映射方案（placement），例如当前实现与基准调度。通过 `schedule candidates` 获取工具提供的候选，并记录所选调度及其依据。若模型未预测到收益，仅在能够明确指出模型未覆盖的性能因素并提出验证方法时，方可继续实现。

### 4. 表达调度并落实生产实现

使用 `tf.schedule` 等接口在派生 HIR 中显式表达所选调度。例如，通过 `tf.tile` 与支持 `buffers=` 的搬运操作表达循环和缓冲，不得以逐阶段手动展开代替对流水线的显式描述。使用 `schedule finalize` 将已表达的调度转换为 TIR；该命令不负责选择调度方案。

TileLang 生产实现须落实调度中的关键指令、数据布局、数据存放位置、缓冲深度、预取距离和等待关系。如实际实现存在差异，须说明差异及原因，不得将流水关系不同的实现报告为已对齐。

### 5. 校验生产内核并测量性能

使用 `runtime.module` 关联 HIR，并用 `runtime.func` 封装实际生产内核。执行 `tilefoundry check` 时不指定 `--expected`，以 HIR 求值器的结果为参考，逐项核对输出。随后使用现有用例对算子及受影响的共享内核执行正式正确性与性能评测，并保存评测 JSON。

须在同一设备、相同工作负载及一致的基准口径下比较优化前后的设备耗时。结果接近档位边界或测量波动明显时，应重复测量，保留各轮数据并报告中位数。报告中须区分理论下限、模型预测与目标设备实测。三者差异显著时，应结合生成代码或汇编，核对数据流量、指令、资源占用和同步行为，再决定是否修订调度或实现。

### 6. 归档验证材料并更新评测页面

正式验收仅以 MUSA 评测结果为准。优化不得损害正确性、减少用例覆盖或丢失可比基准，且不得导致性能档位回退。须保存 HIR、同步检查与数值校验报告、调度候选、TIR、实际执行的命令和原始结果，并在 `tf/<算子名>/review.md` 中以中文说明改动内容、预测与实测结果、TileFoundry 在优化中的具体作用、现有工具缺口及是否需要修复。

发现工具问题时，须保留最小复现、执行命令、预期结果及实际输出。未完成的阶段须如实记录，不得以预测结果代替实测结果。验收通过后，使用正式评测 JSON 更新本地 Evaluation 和 Roofline 页面，并复核页面展示。

### 命令示例

以下命令均从仓库根目录执行，且以已准备输入、参考输出及报告目录为前提。`Operator`、`OperatorTwin`、`MyOp` 和设备编号均为示例值。对于多输出算子，应使用 `output[0]`、`output[1]` 等分别指定比较规则。示例中的 `equal` 仅适用于必须精确相等的输出。

```bash
tilefoundry --version
tilefoundry check tf/MyOp/hir_root.py:Operator \
  --inputs files:tf/MyOp/input.pt --expected tf/MyOp/reference.pt \
  --out output --fn equal --json tf/MyOp/reference-check.json
tilefoundry analyze tf/MyOp/hir_root.py:Operator tf/MyOp/root.sync.json --sync --json
tilefoundry analyze tf/MyOp/hir_root.py:Operator tf/MyOp/root.analysis.txt \
  --compute-cost --memory --roofline --performance
tilefoundry schedule candidates tf/MyOp/hir_root.py:Operator tf/MyOp/candidates.txt
tilefoundry analyze tf/MyOp/hir_scheduled.py:Operator tf/MyOp/scheduled.sync.json --sync --json
tilefoundry analyze tf/MyOp/hir_scheduled.py:Operator tf/MyOp/scheduled.analysis.txt \
  --compute-cost --memory --roofline --performance
tilefoundry schedule finalize tf/MyOp/hir_scheduled.py:Operator tf/MyOp/scheduled.tir
tilefoundry check tf/MyOp/runtime_twin.py:OperatorTwin \
  --inputs files:tf/MyOp/input.pt --out output --fn equal --json tf/MyOp/twin-check.json
python3 musa_dev/build_site/evaluate.py MyOp 1 "$HOME/.tileops/collect.json" tf/MyOp/evaluation \
  --timeout-per-case 30
```

若 HIR 含未绑定维度，应在相关命令中使用 `--dim 名称=值` 指定取值，确保各阶段对应同一工作负载。

## 正式评测环境与结果管理

正式评测须使用项目默认的 MUSA 环境，不得覆盖缓存目录或临时目录配置。示例输出应先保存在算子实验目录，通过验收后方可更新网页使用的正式结果。
