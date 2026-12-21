# 评测基线

下表使用 [TileOPs 上游 benchmark](https://github.com/tile-ai/TileOPs/tree/main/benchmarks/ops) 的结果标签，而非软件包名。

除 `vllm(musa)`、`原标签(fallback-ref)` / `原标签(fallback-compile)`、`mublaslt-best`、`torch-ref(musa)` / `torch-compile(musa)` 等额外标签外，均沿用上游标签。

| 上游基线标签 | MUSA 支持方式 |
| --- | --- |
| `torch`、`torch-*`、`fla`、`flaggems`、`tilekernels`、`transformers`、`triton` | 大多数基线可在 MUSA 上直接运行；少数缺少原生支持的操作由 TileOPs 的 `compat` 层适配。 |
| `flash-attn`、`fa3`、`flashinfer`、`flashinfer-*`、`flashmla`、`deepgemm` | 使用 MATE 包装包提供的等价接口；`flash-attn` 由 TileOPs 提供轻量二次封装，以适配上游接口。没有等价实现时回退。 |
| `vllm`、`vllm-*` | 移植代码置于 `musa/vendor/`。优先移植上游 vLLM `v0.34.0` 的算子核心，沿用上游标签；其次从 vLLM MUSA 的 GitHub 仓库移植最新版本的算子核心，标记为 `vllm(musa)`。两者均无法提供等价实现时回退。 |
| `marlin-fp32` | INT4 W4A16 使用 vLLM 的等价 Triton 路径，标记为 `vllm`。 |
| `marlin-fp16`、`quack`、`fast-hadamard-transform`、`hadacore`、`deepspeed`、`cudnn` | 通过 `musa/fallback/` 自动回退，仅替换上游已为用例选中的基线。 |
| `cublaslt-best` | 依赖的 `nvmath` 不支持 MUSA，按已经选择该基线的 GEMM 用例回退，保留 `torch-cublas` 等其他基线。 |
| `staged`、`moe-grouped-gemm-fp8` | 内部对照。 |

FlashInfer RMSNorm 的 MATE 包装在二维输入超过 2 GiB 时按完整行分批执行，计时包含全部批次，仍使用 `flashinfer` 标签。如果整行权重及归约工作区无法放入设备共享内存，该基线按原用例回退。DeepGEMM 的压缩 logits 接口按关键字传入 `max_seqlen_k`，保留上游用例的压缩布局。

## vLLM 源码移植

MUSA 评测只加载已登记的算子，不安装或导入 vLLM 运行时。移植保留上游算子计算、输入输出约定和评测标签；不把 TileOPs 的参考实现标记为 `vllm`。仅经由 vLLM 导入的 FA3 和 FlashMLA 仍按其原基线标签处理，不计入 vLLM 移植。

来自 vLLM MUSA 的移植使用 `vllm_musa_*.py` 命名，结果标记为 `vllm(musa)`。移植范围包括 RMSNorm、门控 SiLU、静态及动态 INT8 量化、普通 RoPE、分页 KV 写入、MLA 写入及融合旋转、非分组 MoE 路由、Mamba-1 Selective Scan 和稀疏索引 TopK。组合 MoE 中，若路由采用该非分组 MUSA 实现，vLLM 基线标记为 `vllm(musa)`；只使用上游实现的分组路径保留原标签。

源码版本为上游 [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/v0.34.0)、[vLLM MUSA 的初始移植版本](https://github.com/MooreThreads/vllm-musa/tree/4191986845371897641aa04fdb98096d524f4b69)以及[补充普通 RoPE 计算核心的版本](https://github.com/MooreThreads/vllm-musa/tree/4bf6bb9994e19a8ccbc3453c971a5627ed5ed50b)。对应许可见 [`THIRD_PARTY_NOTICES`](../THIRD_PARTY_NOTICES)。

稀疏索引 TopK 使用 vLLM MUSA 的 `csrc/musa/attention/deepseek_v4_sparse_indexer_topk.mu` 中的阶段式基数选择核心，由设备编译器按评测卡架构编译，不依赖 vLLM 扩展。

该基线保留单个 `.mu`，通过 `torch_musa.utils.musa_extension.load` 编译。加载器仅对
该扩展调整头文件优先级，使 Torch MUSA 转换后的头文件排在原生 Torch include 前面，
避免 `CPATH` 抢先引入 CUDA 版 `Half.h`。不修改安装包、全局环境或算子算法，结果仍
标记为 `vllm(musa)`。回归测试见 [test_topk_extension.py](tests/test_topk_extension.py)。

MLA KV 缓存写入中，融合入口要求位置表和 key 的类型一致。FP32 位置表使用独立的 vLLM RoPE 与 vLLM MUSA 缓存写入，不降低位置表精度：先将旋转结果写回 key 的原类型，再按缓存比例量化。两次设备调用都计时，基线标记为 `vllm(musa)`。

| 算子类别 | `v0.34.0` 源码入口 |
| --- | --- |
| 一维因果卷积、FP8 分组及分块量化、INT8 逐 token 及分组量化、INT8 W8A8 GEMM | `model_executor/layers/mamba/ops/causal_conv1d.py`、`model_executor/layers/quantization/utils/`、`utils/deep_gemm.py`、`model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py` |
| INT4 W4A16 GEMM | `model_executor/kernels/linear/mixed_precision/triton_w4a16.py` |
| Mamba-2 SSD 分段与组合流水线、Triton 状态更新 | `model_executor/layers/mamba/ops/ssd_*.py`、`model_executor/layers/mamba/ops/mamba_ssm.py` |
| 采样掩码、Gumbel 采样、推测采样验证 | `v1/sample/ops/`、`v1/worker/gpu/sample/`、`v1/worker/gpu/spec_decode/` |
| 注意力状态合并、多模态 RoPE、嵌入合并 | `v1/attention/ops/triton_merge_attn_states.py`、`model_executor/layers/rotary_embedding/mrope.py`、`model_executor/models/utils.py` |
| 分页 KV 聚集、MoE 路由对齐、排列和未量化专家 | `csrc/cache_kernels.cu`、`csrc/moe/moe_align_sum_kernels.cu`、`csrc/moe/permute_unpermute_kernels/`、`model_executor/layers/fused_moe/fused_moe.py` |
| GDN、KDA、门控 RMSNorm、Gemma RMSNorm | `third_party/flash_linear_attention/ops/`、`models/kimi_k3/{nvidia,amd}/ops/third_party/kda/`、`model_executor/layers/layernorm.py`、`ir/ops/layernorm.py` |
| mHC、分组专家路由 | `model_executor/kernels/mhc/`、`model_executor/layers/fused_moe/router/grouped_topk_router.py` |

按入口区分同一库的实现。Kimi KDA 的 packed decode 使用上游 Triton 内核；FlashKDA prefill 的 CUDA 扩展接口则转接上游 Kimi Triton chunk 内核，不安装 CUDA 扩展。INT8 的 Triton 逐 token 量化与 `scaled_int8_quant` 不共用实现；W8A8 GEMM 将 CUTLASS 入口转接至 vLLM 自有的 Triton INT8 核心。

Fused QK Norm + RoPE 移植 vLLM `csrc/fused_qknorm_rope_kernel.cu` 的单头归一化及旋转核心。全宽 NeoX 和交错旋转均在 FP32 中完成计算，写回时才舍入；仅写回 Q 和 K。部分 NeoX 不采用上游多头调度，因为该调度对这一布局的旋转结果不正确。

GDN 的 Triton prefill 输出内核在 MUSA 上只调优 2 或 4 warps；8 warps 候选在重复计时时可触发设备非法访存。此限制只改变编译调度，不改变上游计算核心或基线标签。

MXFP4 分组 GEMM 的 `vllm-triton` 使用 vLLM `v0.34.0` 固定的 Triton `v3.5.1` `triton_kernels/matmul_ogs_details/_matmul_ogs.py`。移植采用普通布局的 BF16 × E2M1 路径，保留 E8M0 微缩放、FP32 累加和逐专家的行归属，不依赖原包仅支持 CUDA/HIP 的调度器。不可比的内部 FP8 对照若明确不支持用例的布局，仅不记录该对照；MXFP4 算子和其余基线照常校验和计时。

紧凑专家布局的 MXFP4 PyTorch 参考按实际使用的专家解包权重，不同时展开所有专家的权重。若 PyTorch Inductor 无法编译依赖专家行偏移值的切片，不记录该用例的 `torch-compile`，保留 eager `torch` 对照。

W4A8 GEMM、MXFP4 分组 GEMM 的 Marlin，以及未覆盖布局和类型的非多模态 Fused QK Norm + RoPE，缺少等价的可运行入口时分别沿用原标签回退。W4A8 的 vLLM 基线在点积前将分组缩放后的 INT4 权重舍入至 E4M3；vLLM MUSA 专家路径使用 BF16 分组缩放值并在分组点积后缩放，不能互换。回退不会扩大上游的形状适用范围。

若 W4A8 GEMM 的输入不满足上游 CUTLASS 的适用条件，且该用例没有其他基线，单独计时 PyTorch 参考实现，不记录为 vLLM。

INT4 W4A16 的 FP32 归约基线采用 vLLM 自有的 Triton 内核。由于该内核不使用 Marlin，结果标记为 `vllm`，不沿用 `marlin-fp32`。上游 Triton 及其 vLLM MUSA 变体均不提供 Marlin 的低精度归约，`marlin-fp16` 仍回退。

Mamba-2 SSD 的分块耦合矩阵沿用上游 Triton 实现。默认矩阵指令调度若不能通过输出校验，则以同一算子的一档上游分块和 FP32 标量累加重试。仅在原校验通过后记录该调度的实际计时；若仍不通过，则只回退该用例的 `vllm` 基线。其他 SSD 阶段不切换调度。

## 回退（Fallback）

回退基线复用原用例的 `case.reference`。优先使用经数值验证的 `torch.compile` 版本，标记为 `原标签(fallback-compile)`；若无法编译或数值验证不通过，则直接运行参考实现，标记为 `原标签(fallback-ref)`。

对 MATE 包装包，按用例实际调用的入口判断是否回退。导出了其他接口不代表该入口可用。入口缺失、明确拒绝当前输入或输出契约不兼容时，只替换对应基线，不移除同一用例中仍可运行的其他基线，也不放宽 TileOPs 的数值校验。评测使用默认 MATE 缓存，FA3 所需的 FlashAttention MUBIN 若无法下载，不重复请求，按基线不可用处理。

## 1215 上游新增算子

BlockIndexPrepare、ReLUIndexScores、HyperConnectionPostPre 和四个 gated decode
算子的 MUSA benchmark 使用 `torch-ref(musa)` 与 `torch-compile(musa)`，分别表示
Torch eager 与保留精度转换的全图 Inductor 实现。每个实现都先经过原有正确性校验。
BlockIndexPrepare 和 FusedGatedDeltaNetDecode 的两种基线分别持有可写输入副本，
在每轮计时前恢复；恢复操作不计入算子时间。

当前 vendored vLLM MUSA 仅有 mHC pre/post，没有 fused post/pre 入口；该算子的
MUSA benchmark 因此报告上述 Torch 基线，不记录为 vLLM，也不与 CUDA TF32
基线直接计算比值。CUDA benchmark 保留原有基线。

适配位于 `src/tileops/musa/fallback/decoder_benchmarks.py`，由已有的
`musa_dev.build_site.evaluate` 插件按用例临时安装并恢复。本轮不修改共享的
`benchmarks/ops/`、`benchmarks/baselines.py` 或共享 benchmark 测试。
直接用 pytest 复现时需加 `-p musa_dev.build_site.evaluate`；通过正式评测脚本
启动时会自动加载该插件。

计时仍使用 MUPTI，L2 准备方式为 `torch-max-2x-l2-drained`，无需 MUSA Graph。
基线隔离及输入恢复的回归测试见 [test_decoder_benchmarks.py](tests/test_decoder_benchmarks.py)。

## TileKernels SwiGLU

新增的 BF16/FP32 SiLU 基线沿用 TileKernels 的计算。MUSA 编译前仅移除不兼容的
CUDA PTX 预取提示，结果标记为 `tilekernels(musa-no-prefetch)`；不能将该成绩当作
原 CUDA 预取调度的速度，也不是 Torch fallback。量化输出和 backward 不在此次
适配范围。回归测试见 [test_tilekernels_swiglu.py](tests/test_tilekernels_swiglu.py)。
