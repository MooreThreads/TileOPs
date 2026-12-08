# MUSA 环境安装

本文说明如何在 Linux x86_64 上为 MTT S5000（MP31）安装 TileOPs。Python 软件包统一使用系统的 Python 3.12 安装，以下命令使用 `python3` 调用该解释器。

正式评测不得覆盖系统默认的缓存目录和临时目录配置。

## 系统要求

安装支持 MTT S5000 的 MUSA 驱动，并使用 `mthreads-gmi` 确认驱动能够识别设备。驱动安装不在本文范围内。从操作系统的软件仓库安装 Python 3.12（含开发头文件和 pip）、Git、C/C++ 编译器、CMake 3.26.1 或更新版本及 Ninja。

## MUSA Toolkit

在 MOSS Web 打开 `sh-moss/sw-daily/musa/release_musa_5.3.0/2026-12-05/`，下载下列系统归档。

| 组件 | 归档路径 | 安装目录 |
| --- | --- | --- |
| MUSA Toolkit 和 Runtime 5.3.0 | `musa_toolkits_5.3.0.tar.gz` | 将归档中的 Toolkit 安装至独立目录，例如 `/usr/local/musa-5.3.0`。Toolkit 已包含 Runtime，不另装 `others/musaRuntime.tar.gz`。 |
| MUSA 编译器 5.3.0 | `others/mtcc-x86_64-linux-gnu-ubuntu.tar.gz` | 将 `mtcc/` 的内容合并到 Toolkit 目录。 |
| MUPTI 1.4.0 | `others/mupti_x86_64_release.tar.gz` | 将 `mupti_x86_64_release/usr/local/musa/` 的内容合并到 Toolkit 目录。 |
| muDNN 3.5.0 PH1 | `mudnn.3.5.0.PH1.tar.gz` | 将 `mudnn/` 下的 `bin/`、`include/` 和 `lib/` 合并到 Toolkit 目录。 |
| MCCL 2.5.0 PH1 | `mccl.2.5.0.PH1.tar.gz` | 将头文件和库分别合并到 Toolkit 的 `include/` 和 `lib/`。 |

1. 先安装 Toolkit，再将编译器、MUPTI、muDNN 和 MCCL 安装至同一 Toolkit 目录。安装时保留归档中的符号链接及其目标文件，不向其他版本的 Toolkit 目录复制文件。
2. 将 `/usr/local/musa` 指向该 Toolkit 目录。在登录环境中设置 `MUSA_HOME=/usr/local/musa`，并将 `$MUSA_HOME/bin` 加入 `PATH`。在 `/etc/ld.so.conf.d/` 中登记 `/usr/local/musa/lib`，移除指向其他 Toolkit 版本的链接器配置，再执行 `sudo ldconfig`。若改用 `LD_LIBRARY_PATH`，应由登录环境设置 `$MUSA_HOME/lib`，不要混入其他版本的 Toolkit 库目录。
3. 使用 `mcc --version` 和 `mudnn_version` 核对编译器和 muDNN。安装 Python 软件包后，按“安装验证”一节确认 PyTorch 能够加载所选 Toolkit 的共享库并执行 MUSA 运算。

## Python 软件包

### PyTorch 与 MUSA 扩展

从摩尔线程 Python 软件包索引安装配套的 PyTorch 和 Torch MUSA。公共依赖通过 PyPI 获取。

```bash
PUBLIC_PYPI=https://pypi.org/simple
MUSA_PYPI=https://dl.mthreads.com/repo/api/pypi/pypi/simple
python3 -m pip install --index-url "$MUSA_PYPI" --extra-index-url "$PUBLIC_PYPI" \
  'torch==2.13.0.post1+musa5.2.0' 'torch-musa==2.13.0.post1+musa5.2.0'
```

### Triton、TVM FFI、DLPack 与 MATE

从 MOSS Web 的同一发布目录下载以下归档。`ARTIFACTS` 指向保存归档的目录。

| 软件包 | 归档路径 |
| --- | --- |
| Triton MUSA 3.6.0（CPython 3.12） | `triton_musa_3.6.0.py312.tar.gz` |
| Apache TVM FFI 与 PyTorch DLPack 扩展 | `tvm_release_ph1_py312.tar.gz` |
| MATE 及接口包装包 | `mate.tar.gz`、`mate-wrappers.tar.gz` |

Triton 模块统一由 `triton-musa` 提供，不安装同样提供 `triton` 模块的 PyPI 发行包或 FlagTree。使用 `--no-deps` 安装归档中的 wheel，依赖按本文安装。

```bash
ARTIFACTS="$HOME/Downloads/musa-5.3.0-2026-12-05"
for archive in triton_musa_3.6.0.py312 tvm_release_ph1_py312 mate mate-wrappers; do
  mkdir -p "$ARTIFACTS/$archive"
  tar -xzf "$ARTIFACTS/$archive.tar.gz" -C "$ARTIFACTS/$archive"
done
python3 -m pip install --no-deps \
  "$ARTIFACTS"/triton_musa_3.6.0.py312/bdist_wheel/*.whl \
  "$ARTIFACTS"/tvm_release_ph1_py312/*.whl \
  "$ARTIFACTS"/mate/*.whl "$ARTIFACTS"/mate-wrappers/*.whl
```

### TileLang MUSA

从 [TileLang MUSA GitHub 仓库](https://github.com/tile-ai/tilelang-musa/tree/v0.1.16%2Bmusa.1) 的 `v0.1.16+musa.1` 标签构建 wheel。构建必须使用该标签固定的 TVM 子模块。如果已取得对应的 wheel，可直接安装。

```bash
TILELANG_SRC=../tilelang-musa-v0.1.16
git clone --recurse-submodules --branch v0.1.16+musa.1 \
  https://github.com/tile-ai/tilelang-musa.git "$TILELANG_SRC"
python3 -m pip wheel --index-url "$PUBLIC_PYPI" --no-deps --wheel-dir "$TILELANG_SRC/dist" \
  -C cmake.build-type=Release -C cmake.define.USE_MUSA=ON \
  -C cmake.define.USE_CUDA=OFF -C cmake.define.USE_ROCM=OFF \
  -C cmake.define.USE_ASCEND=OFF "$TILELANG_SRC"
python3 -m pip install --index-url "$PUBLIC_PYPI" \
  "$TILELANG_SRC"/dist/tilelang_musa-0.1.16+musa.1.git299a7d77-*.whl
```

### 其余依赖与 TileOPs

从 PyPI 安装 Transformers `5.22.2`。Flash Linear Attention、`fla-core`、Transformers 和 TileKernels 的版本与 [TileOPs 上游依赖锁](../constraints-runner-lock.txt) 一致。FlagGems 使用 [FlagGems GitHub 仓库](https://github.com/flagos-ai/FlagGems/tree/v5.4.0) 的 `v5.4.0` 标签。安装 TileKernels 时不解析其 CUDA 版 TileLang 依赖；从 PyPI 源码包安装 Mamba 时仅构建 Python 和 Triton 模块，不构建或下载 CUDA 扩展。

在 TileOPs 仓库根目录执行以下命令。TileOPs 以可编辑模式安装，由本文确定依赖，不通过项目默认依赖安装其他 PyTorch 或 TileLang 构建。

```bash
python3 -m pip install --index-url "$PUBLIC_PYPI" \
  'pyyaml==6.0.1' 'pytest>=8.4' einops 'setuptools>=77' wheel 'packaging>=26.0' ninja \
  'click>=8.0.0' jinja2 requests 'flash-linear-attention==0.6.0' \
  'fla-core==0.6.0' 'transformers==5.22.2' \
  'flag-gems @ git+https://github.com/flagos-ai/FlagGems.git@v5.4.0'
python3 -m pip install --index-url "$PUBLIC_PYPI" --no-deps 'tile-kernels==2.1.0'
MAMBA_FORCE_BUILD=TRUE MAMBA_SKIP_CUDA_BUILD=TRUE \
  python3 -m pip install --index-url "$PUBLIC_PYPI" --no-binary mamba-ssm \
  --no-build-isolation --no-deps 'mamba-ssm==2.3.2.post1'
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
assert version("tilelang-musa") == "0.1.16+musa.1.git299a7d77"
assert torch.musa.is_available()
assert (torch.arange(4, device="musa") + 1).cpu().tolist() == [1, 2, 3, 4]
PY
```

评测流程参见[评测用法](build_site/README.md)，基线接入参见 [MUSA 评测基线规范](baselines.md)，算子实现参见 [MUSA 算子开发规范](development.md)。
