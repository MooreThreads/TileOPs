# MUSA 兼容层

MUSA 后端通过 `compat/__init__.py` 统一安装已启用的兼容补丁。

新增兼容补丁须基于默认环境中的独立复现，并保留上游用例语义和数值校验。基线命名与适用规则见 [评测基线](../../../../musa_dev/baselines.md)。

## 修复范围

兼容补丁只修复 TileOPs 实际调用中已复现的问题，并限定在必要的设备、数据类型和参数形式内。即使发现其他显而易见的缺陷，也不得将补丁扩展到 TileOPs 未触发的调用路径。

## 命名规则

兼容补丁的安装函数采用 `<原函数名>_<触发条件>` 的命名格式。先写发生问题的原函数名，再写触发问题的参数、数据类型或其他具体条件。涉及参数时，按 `<参数名>_<条件值>` 表达。

## PyTorch

`call_fp64_reference`：MUSA 5.3 的 FP64 矩阵乘法和三角求解在参考计算成功后可能遗留错误码 36，令后续无关操作误报驱动 API 不支持。仅在 MUSA eager 参考路径、前两个参数均为 FP64 张量且调用前无错误时，验证同步成功后清除这个确定的遗留状态；真实同步错误、其他错误码、编译路径和被测内核保持原样。

`getitem_wide_float16_row_index`：MUSA 的连续二维 FP16 表在列宽超过 `2**31` 时，单个 int64 张量按行进行高级索引会卡在设备同步。对该调用改用 `index_select(0, ...)`，保留索引形状和负索引语义；CPU 和其他索引形式不变。

`tensor_single_musa_int64_scalar`：`torch.tensor` 从仅含一个 MUSA int64 标量张量的列表构造张量时可能误把标量当作序列。仅在原调用出现该错误时提取标量并重试，保留默认设备与原值。

`where_contiguous_2d_float64`：`torch.where` 无法选择同形状的 MUSA 连续二维 FP64 张量。对无梯度的普通调用使用等宽整数按位选择，保留 NaN、符号零和其他 FP64 位模式，不改变 CPU 路径。

该兼容路径也覆盖同样参数形式的 `Tensor.where`，用于融合 GEMM 的参考校验。

`truediv_same_shape_2d_float32`：FP8 查询校验中的同形状二维 FP32 张量除法，会将精确的二次幂商算偏一个 ULP。仅对 MUSA 无梯度的该参数形式，先升为 FP64 相除再转回 FP32；保留原有严格校验。

MUSA 的 `float8_e8m0fnu` 索引缺少实现，按 uint8 存储编码索引后恢复 dtype，供带 scales 的 MoE 预排列使用。

`softmax_2d_last_dim_special_values`：MUSA 二维末维 softmax 的大张量修正按完整行分块，避免整矩阵 FP64 临时分配。无梯度的 eager 路径只对原输出含零的块执行原 FP64 修正；非有限行仍按原规则置 NaN，编译和图捕获路径保留逐块修正，CPU、FP16 和梯度路径不变。

`einsum_dtype_float32_abcd_dbe`：MUSA FP32 的 `abcd,dbe->abce` 收缩可能把全掩码行中的 NaN 传播到其他行。仅对不涉及广播的调用使用等价的转置批量矩阵乘法，保留原有的 NaN 行，不改动参考计算的掩码逻辑。

`cat_dim_neg2_dtype_bfloat16_large`：共享专家评测的 BF16 三维权重拼接在单个输入超过 `2^31` 个元素时产生错误值。兼容路径仍返回独立的单个 MUSA 张量，沿专家维分块复制，保留原有顺序与 dtype。

`clone_large_contiguous_3d_dtype_half`：共享专家评测的三维 FP16、BF16 大权重快照占用显存，导致原输入保真校验无法完成。仅将这些快照的原生 `clone` 分配到 PyTorch MUSA 的局部统一内存池；结果仍为独立的同设备张量，原校验、负对照和默认分配器不变。

MXFP4 分组 GEMM 对照计算用到的 `float8_e8m0fnu` 转换和复制在 MUSA 上缺少原生支持。`Tensor.float()` 和 Inductor 发出的 FP32 目标 `Tensor.copy_()` 在设备上按指数编码转换，保留最小有限值和 NaN。同类型 `Tensor.copy_()` 在数值校验恢复输入时按字节原样复制；不改变 CPU 的行为或其他源数据类型。

## MATE 包装包

在 MP31 上，导入 MATE 包装包可能连带加载不会执行的 MP32 attention 反向实现。若 TileLang 不再提供 `TL_ENABLE_FMA_CONTRACTION`，兼容层仅在导入期间临时提供该键，并从该 MP32 实现的编译配置中移除它。FlashInfer 的 `bmm_fp8` 在 MUSA 上将上游传入的 `backend="cudnn"` 转接为 `backend="mudnn"`；不改变其他算子或 CUDA 的调用。

## TileKernels

TileKernels 的配置及量化模块通过 `torch.musa` 查询设备属性，不修改全局 `torch.cuda`。逐 token FP4 E2M1 和 FP8 E4M3 量化的非原地入口使用 MUSA 编译目标；计算 BF16 逆缩放因子时复用 FP32 路径再转换为 BF16，避免将 32 位移位结果重解释为 16 位。该适配不改变其他量化格式的编译目标。

## 数值边界参考兼容

以下问题已通过 CPU、原生 PyTorch MUSA 和 TileOPs 三方对照复现；TileOPs 的输出与 CPU 一致。修正在 MUSA 无梯度参考路径生效，保留用例原有的严格校验。

- `log_1d_float32_subnormal`：一维 FP32 的正次正规数被原生 `torch.log` 当作零。仅替换这些元素，用 FP64 对数计算后转换回 FP32；其他元素保留原输出。
- `logsumexp_2d_last_dim_infinite`：二维 FP32 末维归约的全负无穷行返回 NaN。按该行最大值修复无穷结果，含 NaN 的行仍传播 NaN。
- `max_pool2d_indices_float32_negative_infinity`：四维 FP32 带索引池化将全负无穷窗口返回为最小有限值。按输出索引读取对应输入值，恢复负无穷；保留原索引。

## Triton 编译器

`install_fpclass_compat`：将 MUSA 编译器无法处理的标量和向量 `llvm.is.fpclass.f32` 转为 IEEE 位分类，保留正负零、次正规数、无穷以及两类 NaN 的语义。

`install_sdk_toolchain_compat`：针对 `3.6.0+musa5.3.0` Triton 与 LLVM 14 SDK 的组合，在 MP31/MP32 默认使用 SDK 的 llc 和 ld.lld，避免自带 LLVM 20 生成 SDK 未提供的 `__mt_div_prec_f32`。选项在编译缓存键形成前生效；显式指定的编译器路径优先。

## Argmin 的 NaN 首索引

当前 Torch MUSA 的 FP16/BF16 `torch.argmin` 在同一归约中存在多个 NaN 时可能返回
最后一个 NaN；CPU Torch 和 TileOPs 返回第一个。已有的 `torch.argmin` 兼容包装
现覆盖 FP16、BF16、FP32，支持任意维度、`dim=None`、`keepdim` 和 `out`。修正使用
独立的 Torch NaN 掩码、整数索引和 `amin`，不调用 TileOPs 算子；无 NaN 的归约保留
原结果，CPU/CUDA 调用不变。FP32 `torch.argmax` 的已有首 NaN 修正也扩展到任意维度。

`tests/kernels/test_musa_reference_edges.py::test_argmin_first_nan_matches_cpu` 用 CPU
Torch 作独立预期，同时校验兼容参考与生产算子，保持严格索引相等。

## TileKernels SwiGLU 预取适配

BF16/FP32 `quant.swiglu_forward` 的 TIR 在 MUSA 编译前移除可选的 CUDA PTX L2
预取 helper 及调用，计算和原始 builder/source 不变。基线标记为
`tilekernels(musa-no-prefetch)`，明确记录预取提示已关闭；未用 Torch 替代，也未
宣称量化 forward、backward 或 CUDA PDL 已适配。回归测试见
[test_tilekernels_swiglu.py](../../../../musa_dev/tests/test_tilekernels_swiglu.py)。
