# MUSA 环境安装

本文说明如何在 Linux x86_64 上为 MTT S5000（MP31）安装 TileOPs。Python 软件包统一使用系统的 Python 3.12 安装。

正式评测不得覆盖系统默认的缓存目录和临时目录配置。

## 系统要求

安装支持 MTT S5000 的 MUSA 驱动，并使用 `mthreads-gmi` 确认驱动能够识别设备。从操作系统的软件仓库安装 Python 3.12（含开发头文件和 pip）、Git、C/C++ 编译器、CMake 3.26.1 或更新版本及 Ninja。

## TileLang 必要环境

按 [TileLang MUSA 安装指南](https://github.com/tile-ai/tilelang-musa/blob/v0.1.16/docs/musa/guides/installation.md) 准备以下环境：

| 组件 | 版本 | 获取方式 |
| --- | --- | --- |
| MUSA SDK（含 MUSA 编译器 / Toolkit） | 5.3.0 | [MUSA SDK](https://developer.mthreads.com/resources/musa-sdk) |
| PyTorch 与 `torch_musa` | 2.13.0.post1+musa5.2.0 | [torch_musa 安装说明](https://github.com/MooreThreads/torch_musa#installation) |
| TileLang MUSA | v0.1.16（`0.1.16+musa.1`） | [TileLang MUSA 仓库](https://github.com/tile-ai/tilelang-musa/tree/v0.1.16) |
| Apache TVM FFI | 0.1.11.post1（MUSA 构建） | [摩尔线程公开 Python 软件源](https://dl.mthreads.com/repo/api/pypi/pypi/simple) |

## 其余依赖

TileLang 安装指南未涵盖的其余依赖：

| 组件 | 版本 | 获取方式 |
| --- | --- | --- |
| Triton MUSA（CPython 3.12） | 3.6.0 | [MUSA SDK](https://developer.mthreads.com/resources/musa-sdk) |
| MATE 及接口包装包 | 0.3.0 | [MooreThreads/mate](https://github.com/MooreThreads/mate) |
| Torch MUSA DLPack 扩展 | 0.1.5 | 摩尔线程 Python 软件源 |
| Transformers | 5.22.2 | [PyPI](https://pypi.org/simple) |
| Flash Linear Attention / `fla-core` | 0.6.0 / 0.6.0 | [PyPI](https://pypi.org/simple) |
| FlagGems | v5.4.0 | [FlagGems](https://github.com/flagos-ai/FlagGems/tree/v5.4.0) |
| TileKernels | 2.1.0 | [PyPI](https://pypi.org/simple) |
| Mamba SSM | 2.3.2.post1 | [PyPI](https://pypi.org/simple) |

Triton 模块统一由 `triton-musa` 提供，不安装同样提供 `triton` 模块的 PyPI 发行包或 FlagTree。其余依赖的具体版本以 [TileOPs 上游依赖锁](../constraints-runner-lock.txt) 为准。

在 TileOPs 仓库根目录以可编辑模式安装 TileOPs：

```bash
python3 -m pip install --no-deps -e .
```

## 安装验证

使用系统 Python 加载 PyTorch、Torch MUSA、Triton、TileLang 和 TileOPs，并执行一次 MUSA 运算。若导入时报告 `libmccl.so.2` 等共享库缺失，应核对 Toolkit 的组件安装和动态链接器配置，而不是修改 Python 软件包的安装路径。

```bash
python3 - <<'PY'
import sys
from importlib.metadata import version

import tilelang
import tileops
import torch
import torch_musa
import triton
from triton.backends import backends

assert sys.prefix == sys.base_prefix
assert "musa" in backends and triton.__version__ == "3.6.0+musa5.3.0"
assert version("tilelang-musa").startswith("0.1.16+musa.1")
assert torch.musa.is_available()
assert (torch.arange(4, device="musa") + 1).cpu().tolist() == [1, 2, 3, 4]
PY
```

## 全量测试

在仓库根目录执行一键全量评测（版本检查、用例收集、全量评测与网页生成）：

```bash
python3 musa_dev/build_site/run_evaluation.py --devices 0,1,2,3,4,5,6,7
```

评测流程参见[评测用法](build_site/README.md)，基线接入参见 [MUSA 评测基线规范](baselines.md)，算子实现参见 [MUSA 算子开发规范](development.md)。
