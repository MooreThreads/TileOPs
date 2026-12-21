"""Compatibility fixes for PyTorch on MUSA."""

from functools import wraps
from warnings import warn

import torch
from torch.utils._device import _device_constructors
from torch.utils._python_dispatch import TorchDispatchMode


def count_nonzero_dtype_complex() -> None:
    original_count_nonzero = torch.count_nonzero

    @wraps(original_count_nonzero)
    def count_nonzero(input, dim=None):
        if input.device.type == "musa" and input.dtype in (torch.complex64, torch.complex128):
            value = input.conj() if input.is_conj() else input
            real, imag = torch.view_as_real(value).unbind(-1)
            input = (real != 0) | (imag != 0)
        return original_count_nonzero(input, dim=dim)

    torch.count_nonzero = count_nonzero


def _wrap_dim_none(original):
    @wraps(original)
    def reduce(input, *args, **kwargs):
        if input.device.type == "musa" and "dim" in kwargs and kwargs["dim"] is None:
            kwargs["dim"] = tuple(range(input.ndim))
        return original(input, *args, **kwargs)

    return reduce


def all_dim_none() -> None:
    torch.all = _wrap_dim_none(torch.all)


def any_dim_none() -> None:
    torch.any = _wrap_dim_none(torch.any)


def isclose_dtype_complex() -> None:
    original_isclose = torch.isclose

    @wraps(original_isclose)
    def isclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False):
        if input.device.type == "musa" and input.is_complex() and other.is_complex():
            return original_isclose(
                torch.view_as_real(input), torch.view_as_real(other), rtol, atol, equal_nan
            ).all(dim=-1)
        return original_isclose(input, other, rtol=rtol, atol=atol, equal_nan=equal_nan)

    torch.isclose = isclose


def _wrap_argreduce(original, dtypes=(torch.float32,)):
    @wraps(original)
    def argreduce(input, dim=None, keepdim=False, *, out=None):
        if input.device.type == "musa" and input.ndim == 0 and dim == 0:
            return torch.zeros((), dtype=torch.int64, device=input.device, out=out)
        result = original(input, dim=dim, keepdim=keepdim, out=out)
        if input.device.type != "musa" or input.dtype not in dtypes or input.ndim == 0:
            return result
        # The MUSA reduction can select the last NaN. Integer indices and amin
        # restore Torch's first-index rule independently of the TileOPs kernels.
        if dim is None:
            values = input.reshape(-1)
            width = values.numel()
            indices = torch.arange(width, device=input.device)
            first_nan = torch.where(values.isnan(), indices, width).amin().reshape(result.shape)
        else:
            axis = dim % input.ndim
            width = input.size(axis)
            shape = [1] * input.ndim
            shape[axis] = width
            indices = torch.arange(width, device=input.device).reshape(shape)
            first_nan = torch.where(input.isnan(), indices, width).amin(dim=axis, keepdim=keepdim)
        return torch.where(first_nan < width, first_nan, result, out=result)

    return argreduce


def argmax_scalar_or_multiple_nans() -> None:
    torch.argmax = _wrap_argreduce(torch.argmax)


def argmin_scalar_or_multiple_nans() -> None:
    torch.argmin = _wrap_argreduce(torch.argmin, (torch.float16, torch.bfloat16, torch.float32))


def avg_pool2d_divisor_override_neg_1() -> None:
    original_avg_pool2d = torch.nn.functional.avg_pool2d

    @wraps(original_avg_pool2d)
    def avg_pool2d(
        input,
        kernel_size,
        stride=(),
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
        divisor_override=None,
    ):
        args = (input, kernel_size, stride, padding, ceil_mode, count_include_pad)
        if input.device.type == "musa" and divisor_override == -1:
            return -original_avg_pool2d(*args, divisor_override=1)
        return original_avg_pool2d(*args, divisor_override=divisor_override)

    torch.nn.functional.avg_pool2d = avg_pool2d


def batch_norm_training_or_dtype_float64() -> None:
    original_batch_norm = torch.batch_norm

    @wraps(original_batch_norm)
    def batch_norm(
        input, weight, bias, running_mean, running_var, training, momentum, eps, cudnn_enabled
    ):
        if input.device.type == "musa" and training:
            if running_mean is None and running_var is None:
                if weight is None and bias is not None:
                    weight = torch.ones_like(bias)
                elif bias is None and weight is not None:
                    bias = torch.zeros_like(weight)
            elif (
                input.dtype == torch.float64
                and weight is None
                and bias is None
                and running_mean is not None
                and running_var is not None
            ):
                dims = (0, *range(2, input.ndim))
                variance, mean = torch.var_mean(input, dim=dims, correction=0, keepdim=True)
                count = input.numel() // input.size(1)
                with torch.no_grad():
                    running_mean.lerp_(mean.flatten(), momentum)
                    running_var.lerp_(variance.flatten() * (count / (count - 1)), momentum)
                return (input - mean) * (variance + eps).rsqrt()

        return original_batch_norm(
            input, weight, bias, running_mean, running_var, training, momentum, eps, cudnn_enabled
        )

    torch.batch_norm = batch_norm


def scaled_dot_product_attention_large_qk_dim_with_narrow_value() -> None:
    original = torch.nn.functional.scaled_dot_product_attention

    @wraps(original)
    def scaled_dot_product_attention(query, key, value, *args, **kwargs):
        width = query.size(-1)
        value_width = value.size(-1)
        if (
            query.device.type == "musa"
            and query.dtype == torch.float16
            and width > max(512, value_width)
        ):
            value = torch.nn.functional.pad(value, (0, width - value_width))
            return original(query, key, value, *args, **kwargs)[..., :value_width]
        return original(query, key, value, *args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = scaled_dot_product_attention


def isclose_dtype_fp8_exact() -> None:
    original_isclose = torch.isclose

    @wraps(original_isclose)
    def isclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False):
        if input.device.type == other.device.type == "musa" and rtol == atol == 0:
            if input.dtype == other.dtype == torch.float8_e4m3fn:
                input, other = input.float(), other.float()
            elif input.dtype == other.dtype == torch.float8_e8m0fnu:
                lhs, rhs = input.view(torch.uint8), other.view(torch.uint8)
                equal = lhs == rhs
                return equal if equal_nan else equal & (lhs != 255)
        return original_isclose(input, other, rtol=rtol, atol=atol, equal_nan=equal_nan)

    torch.isclose = isclose


def equal_dtype_uint16() -> None:
    original_equal = torch.equal

    @wraps(original_equal)
    def equal(input, other):
        if (
            input.device.type == other.device.type == "musa"
            and input.dtype == other.dtype == torch.uint16
        ):
            return original_equal(input.view(torch.int16), other.view(torch.int16))
        return original_equal(input, other)

    torch.equal = equal


def cumsum_dtype_float64() -> None:
    original_cumsum = torch.Tensor.cumsum

    @wraps(original_cumsum)
    def cumsum(input, dim, *, dtype=None):
        if (
            input.device.type == "musa"
            and input.dtype == torch.float64
            and dtype is None
            and dim in (-1, 2)
        ):
            partial = input.movedim(dim, -1)
            offset = 1
            while offset < partial.size(-1):
                partial = torch.cat(
                    (partial[..., :offset], partial[..., offset:] + partial[..., :-offset]), -1
                )
                offset *= 2
            return partial.movedim(-1, dim)
        return original_cumsum(input, dim, dtype=dtype)

    torch.Tensor.cumsum = cumsum


def setitem_dtype_float8_e4m3fn() -> None:
    original_setitem = torch.Tensor.__setitem__

    @wraps(original_setitem)
    def setitem(input, index, value):
        if (
            input.device.type == "musa"
            and input.dtype == torch.float8_e4m3fn
            and isinstance(index, torch.Tensor)
            and index.ndim == 1
            and index.dtype == torch.int64
            and isinstance(value, torch.Tensor)
            and value.dtype == input.dtype
        ):
            return original_setitem(input.view(torch.uint8), index, value.view(torch.uint8))
        return original_setitem(input, index, value)

    torch.Tensor.__setitem__ = setitem


def to_float8_e8m0fnu() -> None:
    original_to = torch.Tensor.to
    original_float = torch.Tensor.float

    def decode(input):
        exponent = original_to(input.view(torch.uint8), torch.int32)
        bits = torch.where(exponent == 0, 0x00400000, exponent << 23)
        bits = torch.where(exponent == 255, 0x7F800001, bits)
        return bits.view(torch.float32)

    @wraps(original_to)
    def to(input, *args, **kwargs):
        if input.device.type == "musa" and len(args) == 1 and not kwargs:
            dtype = args[0]
            if input.dtype == torch.float32 and dtype is torch.float8_e8m0fnu:
                bits = input.view(torch.int32)
                exponent = (bits >> 23) & 255
                mantissa = bits & 0x7FFFFF
                round_up = (mantissa > 0x400000) | ((mantissa == 0x400000) & (exponent != 0))
                encoded = (exponent + (round_up & (exponent != 255))).to(torch.uint8)
                return encoded.view(torch.float8_e8m0fnu)
            if input.dtype == torch.float8_e8m0fnu and dtype is torch.float64:
                return original_to(decode(input), dtype)
        return original_to(input, *args, **kwargs)

    @wraps(original_float)
    def float(input, *args, **kwargs):
        if input.device.type == "musa" and input.dtype == torch.float8_e8m0fnu:
            return original_float(decode(input), *args, **kwargs)
        return original_float(input, *args, **kwargs)

    torch.Tensor.to = to
    torch.Tensor.float = float


def clone_dtype_float8_e8m0fnu() -> None:
    original_clone = torch.Tensor.clone

    @wraps(original_clone)
    def clone(input, *, memory_format=torch.preserve_format):
        if input.device.type == "musa" and input.dtype == torch.float8_e8m0fnu:
            return original_clone(input.view(torch.uint8), memory_format=memory_format).view(
                input.dtype
            )
        return original_clone(input, memory_format=memory_format)

    torch.Tensor.clone = clone


def copy_dtype_float8_e8m0fnu() -> None:
    original_copy = torch.Tensor.copy_

    @wraps(original_copy)
    def copy_(input, src, non_blocking=False):
        if (
            input.device.type == "musa"
            and isinstance(src, torch.Tensor)
            and src.device.type == "musa"
            and src.dtype == torch.float8_e8m0fnu
        ):
            if input.dtype == torch.float8_e8m0fnu:
                original_copy(input.view(torch.uint8), src.view(torch.uint8), non_blocking)
                return input
            if input.dtype == torch.float32:
                return original_copy(input, src.float(), non_blocking)
        return original_copy(input, src, non_blocking)

    torch.Tensor.copy_ = copy_


def index_add_dim_zero_noncontiguous_indices() -> None:
    original_index_add = torch.Tensor.index_add_

    @wraps(original_index_add)
    def index_add(input, dim, index, source, *, alpha=1):
        if (
            input.device.type == "musa"
            and input.dtype == torch.float32
            and input.ndim == 2
            and dim == 0
        ):
            index = index.contiguous()
        return original_index_add(input, dim, index, source, alpha=alpha)

    torch.Tensor.index_add_ = index_add


def group_norm_single_affine() -> None:
    original_group_norm = torch.nn.functional.group_norm

    @wraps(original_group_norm)
    def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
        if input.device.type == "musa":
            if weight is None and bias is not None:
                weight = torch.ones_like(bias)
            elif bias is None and weight is not None:
                bias = torch.zeros_like(weight)
        return original_group_norm(input, num_groups, weight, bias, eps)

    torch.nn.functional.group_norm = group_norm


def layer_norm_bias_without_weight() -> None:
    original_layer_norm = torch.nn.functional.layer_norm

    @wraps(original_layer_norm)
    def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        if input.device.type == "musa" and weight is None and bias is not None:
            weight = torch.ones_like(bias)
        return original_layer_norm(input, normalized_shape, weight, bias, eps)

    torch.nn.functional.layer_norm = layer_norm


def instance_norm_training_empty_batch_single_affine_or_float64() -> None:
    original_instance_norm = torch.instance_norm

    @wraps(original_instance_norm)
    def instance_norm(
        input,
        weight,
        bias,
        running_mean,
        running_var,
        use_input_stats,
        momentum,
        eps,
        cudnn_enabled,
    ):
        if input.device.type == "musa" and use_input_stats:
            if input.size(0) == 0 and running_mean is not None and running_var is not None:
                with torch.no_grad():
                    running_mean.fill_(float("nan"))
                    running_var.fill_(float("nan"))
                return input.clone()
            if input.dtype == torch.float64:
                dims = tuple(range(2, input.ndim))
                variance, mean = torch.var_mean(input, dim=dims, correction=0, keepdim=True)
                result = (input - mean) * (variance + eps).rsqrt()
                if running_mean is not None and running_var is not None:
                    count = input.flatten(2).size(-1)
                    with torch.no_grad():
                        running_mean.lerp_(mean.flatten(2).mean(0).flatten(), momentum)
                        running_var.lerp_(
                            variance.flatten(2).mean(0).flatten() * (count / (count - 1)), momentum
                        )
                if weight is not None:
                    result = result * weight.view(1, -1, *((1,) * len(dims)))
                if bias is not None:
                    result = result + bias.view(1, -1, *((1,) * len(dims)))
                return result
            if weight is None and bias is not None:
                weight = torch.ones_like(bias)
            elif bias is None and weight is not None:
                bias = torch.zeros_like(weight)
        return original_instance_norm(
            input,
            weight,
            bias,
            running_mean,
            running_var,
            use_input_stats,
            momentum,
            eps,
            cudnn_enabled,
        )

    torch.instance_norm = instance_norm


def masked_fill_dtype_int8_or_uint8_scalar_overflow() -> None:
    original_masked_fill = torch.Tensor.masked_fill

    @wraps(original_masked_fill)
    def masked_fill(input, mask, value):
        if input.device.type == "musa" and isinstance(value, (int, float)):
            if input.dtype == torch.int8 and not -128 <= value <= 127:
                raise RuntimeError("value cannot be converted to type int8_t without overflow")
            if (
                input.dtype == torch.uint8
                and not (0 if isinstance(value, float) else -255) <= value <= 255
            ):
                raise RuntimeError("value cannot be converted to type uint8_t without overflow")
        return original_masked_fill(input, mask, value)

    torch.Tensor.masked_fill = masked_fill


def _wrap_bool_extreme(original, logical):
    @wraps(original)
    def extreme(input, other, *, out=None):
        if (
            input.device.type == other.device.type == "musa"
            and input.dtype == other.dtype == torch.bool
        ):
            return logical(input, other, out=out)
        return original(input, other, out=out)

    return extreme


def maximum_dtype_bool() -> None:
    torch.maximum = _wrap_bool_extreme(torch.maximum, torch.logical_or)


def minimum_dtype_bool() -> None:
    torch.minimum = _wrap_bool_extreme(torch.minimum, torch.logical_and)


def minimum_signed_zero() -> None:
    original_minimum = torch.minimum

    @wraps(original_minimum)
    def minimum(input, other, *, out=None):
        result = original_minimum(input, other, out=out)
        if (
            out is None
            and input.device.type == other.device.type == "musa"
            and input.dtype == other.dtype
            and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            return torch.where((input == 0) & (other == 0), input, result)
        return result

    torch.minimum = minimum


def silu_dtype_float64() -> None:
    original_silu = torch.nn.functional.silu

    @wraps(original_silu)
    def silu(input, inplace=False):
        if input.device.type == "musa" and input.dtype == torch.float64 and not inplace:
            return input / (1 + (-input).exp())
        return original_silu(input, inplace)

    torch.nn.functional.silu = silu


def softplus_dtype_float32_or_float64() -> None:
    original_softplus = torch.nn.functional.softplus

    @wraps(original_softplus)
    def softplus(input, beta=1, threshold=20):
        if (
            input.device.type == "musa"
            and input.dtype in (torch.float32, torch.float64)
            and beta == 1
            and threshold == 20
        ):
            soft = input.double().clamp(max=threshold).exp().log1p().to(input.dtype)
            if input.dtype == torch.float64:
                linear = input > threshold
                return soft.masked_fill(linear, 0) + input.masked_fill(~linear, 0)
            return torch.where(input > threshold, input, soft)
        return original_softplus(input, beta, threshold)

    torch.nn.functional.softplus = softplus


class _BatchMatmulFloat64(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.bmm.default:
            lhs, rhs = args
            if (
                lhs.device.type == rhs.device.type == "musa"
                and lhs.dtype == rhs.dtype == torch.float64
            ):
                return (lhs.unsqueeze(-1) * rhs.unsqueeze(-3)).sum(dim=-2)
        return func(*args, **(kwargs or {}))


def einsum_dtype_float64() -> None:
    original_einsum = torch.einsum

    @wraps(original_einsum)
    def einsum(equation, *operands):
        if (
            isinstance(equation, str)
            and operands
            and all(
                isinstance(operand, torch.Tensor)
                and operand.device.type == "musa"
                and operand.dtype == torch.float64
                for operand in operands
            )
        ):
            with _BatchMatmulFloat64():
                return original_einsum(equation, *operands)
        return original_einsum(equation, *operands)

    torch.einsum = einsum


def einsum_dtype_float32_abcd_dbe() -> None:
    original_einsum = torch.einsum

    @wraps(original_einsum)
    def einsum(equation, *operands):
        if equation == "abcd,dbe->abce" and len(operands) == 2:
            probabilities, values = operands
            if (
                probabilities.device.type == values.device.type == "musa"
                and probabilities.dtype == values.dtype == torch.float32
                and probabilities.ndim == 4
                and values.ndim == 3
                and probabilities.shape[1] == values.shape[1]
                and probabilities.shape[-1] == values.shape[0]
            ):
                tokens, heads, groups, keys = probabilities.shape
                channels = values.shape[-1]
                values_transposed = values.permute(1, 2, 0).contiguous()
                probabilities_transposed = (
                    probabilities.permute(1, 3, 0, 2)
                    .contiguous()
                    .view(heads, keys, tokens * groups)
                )
                result = torch.bmm(values_transposed, probabilities_transposed)
                return (
                    result.transpose(-2, -1)
                    .reshape(heads, tokens, groups, channels)
                    .transpose(0, 1)
                )
        return original_einsum(equation, *operands)

    torch.einsum = einsum


def matmul_batched_dtype_float64() -> None:
    original_matmul = torch.Tensor.__matmul__

    @wraps(original_matmul)
    def matmul(input, other):
        if (
            isinstance(other, torch.Tensor)
            and input.device.type == other.device.type == "musa"
            and input.dtype == other.dtype == torch.float64
            and input.ndim >= 3
            and other.ndim >= 3
        ):
            with _BatchMatmulFloat64():
                return original_matmul(input, other)
        return original_matmul(input, other)

    torch.Tensor.__matmul__ = matmul


def selu_mixed_precision() -> None:
    original_selu = torch.nn.functional.selu

    @wraps(original_selu)
    def selu(input, inplace=False):
        if (
            input.device.type == "musa"
            and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not inplace
        ):
            wide = input.float()
            return torch.where(
                wide > 0, 1.0507009873554805 * wide, 1.7580993408473766 * wide.expm1()
            ).to(input.dtype)
        return original_selu(input, inplace)

    torch.nn.functional.selu = selu


def erf_dtype_float32() -> None:
    original_erf = torch.erf

    @wraps(original_erf)
    def erf(input, *, out=None):
        if input.device.type == "musa" and input.dtype == torch.float32 and out is None:
            return original_erf(input.double()).float()
        return original_erf(input, out=out)

    torch.erf = erf


def softmax_2d_last_dim_special_values() -> None:
    original_softmax = torch.nn.functional.softmax
    block_elements = 1 << 25

    def correct(input, result, *, check_zeros=False):
        row_max = input.amax(-1, keepdim=True)
        if input.dtype != torch.float16 and (not check_zeros or (result == 0).any().item()):
            shifted = input.double() - row_max.double()
            small = shifted.exp() * result.amax(-1, keepdim=True).double()
            result = torch.where(result == 0, small.to(input.dtype), result)
        return torch.where(row_max.isfinite(), result, float("nan"))

    @wraps(original_softmax)
    def softmax(input, dim=None, _stacklevel=3, dtype=None):
        result = original_softmax(input, dim, _stacklevel, dtype)
        if (
            input.device.type == "musa"
            and input.ndim == 2
            and dim == -1
            and dtype is None
            and input.dtype in (torch.float32, torch.bfloat16, torch.float16)
        ):
            if (
                input.dtype == torch.float16
                or result.requires_grad
                or input.numel() <= block_elements
            ):
                return correct(input, result)
            block_rows = max(1, block_elements // input.size(1))
            check_zeros = (
                not torch.compiler.is_compiling() and not torch.musa.is_current_stream_capturing()
            )
            for start in range(0, input.size(0), block_rows):
                stop = min(start + block_rows, input.size(0))
                output = result[start:stop]
                output.copy_(correct(input[start:stop], output, check_zeros=check_zeros))
        return result

    torch.nn.functional.softmax = softmax


def log_softmax_2d_last_dim_float64() -> None:
    original_log_softmax = torch.nn.functional.log_softmax

    @wraps(original_log_softmax)
    def log_softmax(input, dim=None, _stacklevel=3, dtype=None):
        if (
            input.device.type == "musa"
            and input.dtype == torch.float64
            and input.ndim == 2
            and dim == -1
            and dtype is None
        ):
            shifted = input - input.amax(dim, keepdim=True)
            return shifted - shifted.exp().sum(dim, keepdim=True).log()
        return original_log_softmax(input, dim, _stacklevel, dtype)

    torch.nn.functional.log_softmax = log_softmax


def var_scalar_dim_none_correction_1() -> None:
    original_var = torch.var

    @wraps(original_var)
    def var(input, *args, **kwargs):
        if (
            input.device.type == "musa"
            and input.ndim == 0
            and not args
            and kwargs.get("dim") is None
            and kwargs.get("correction") == 1
        ):
            warn(
                "var(): degrees of freedom is <= 0. Correction should be strictly less than the reduction factor (input numel divided by output numel).",
                stacklevel=2,
            )
        return original_var(input, *args, **kwargs)

    torch.var = var


def getitem_wide_float16_row_index() -> None:
    original_getitem = torch.Tensor.__getitem__

    @wraps(original_getitem)
    def getitem(input, index):
        if input.device.type == "musa" and input.dtype == torch.float8_e8m0fnu:
            # Advanced indexing copies scale codes unchanged. Index their byte
            # representation because this torch-musa has no e8m0 Index kernel.
            return original_getitem(input.view(torch.uint8), index).view(input.dtype)
        if (
            input.device.type == "musa"
            and input.dtype == torch.float16
            and input.ndim == 2
            and input.shape[1] > 2**31
            and input.is_contiguous()
            and isinstance(index, torch.Tensor)
            and index.dtype == torch.int64
            and index.device == input.device
        ):
            rows = index.reshape(-1)
            rows = torch.where(rows < 0, rows + input.shape[0], rows)
            return input.index_select(0, rows).view(*index.shape, input.shape[1])
        return original_getitem(input, index)

    torch.Tensor.__getitem__ = getitem


def tensor_single_musa_int64_scalar() -> None:
    original_tensor = torch.tensor
    _device_constructors()

    @wraps(original_tensor)
    def tensor(*args, **kwargs):
        try:
            return original_tensor(*args, **kwargs)
        except TypeError as error:
            if str(error) != "len() of a 0-d tensor" or len(args) != 1 or kwargs:
                raise
            data = args[0]
            if type(data) is not list or len(data) != 1:
                raise
            scalar = data[0]
            if (
                type(scalar) is not torch.Tensor
                or scalar.device.type != "musa"
                or scalar.dtype != torch.int64
                or scalar.ndim != 0
            ):
                raise
            return original_tensor([scalar.item()])

    torch.tensor = tensor


def where_contiguous_2d_float64() -> None:
    original_where = torch.where

    @wraps(original_where)
    def where(*args, **kwargs):
        if len(args) == 3 and not kwargs and all(type(value) is torch.Tensor for value in args):
            condition, input, other = args
            if (
                input.device.type == "musa"
                and input.device == other.device == condition.device
                and input.dtype == other.dtype == torch.float64
                and condition.dtype == torch.bool
                and input.ndim == 2
                and input.shape == other.shape == condition.shape
                and all(value.is_contiguous() for value in args)
                and not (input.requires_grad or other.requires_grad)
                and not (input.is_neg() or other.is_neg())
            ):
                mask = (condition.to(torch.int64) << 63) >> 63
                selected = (input.view(torch.int64) & mask) | (other.view(torch.int64) & ~mask)
                return selected.view(torch.float64)
        return original_where(*args, **kwargs)

    torch.where = where
    original_tensor_where = torch.Tensor.where

    @wraps(original_tensor_where)
    def tensor_where(input, condition, other):
        if input.device.type == "musa" and input.dtype == torch.float64:
            return where(condition, input, other)
        return original_tensor_where(input, condition, other)

    torch.Tensor.where = tensor_where


def clone_large_contiguous_3d_dtype_half() -> None:
    from torch_musa import _MUSAC

    original_clone = torch.Tensor.clone

    @wraps(original_clone)
    def clone(input, *, memory_format=torch.preserve_format):
        if (
            input.device.type == "musa"
            and input.dtype in (torch.bfloat16, torch.float16)
            and input.ndim == 3
            and input.numel() > 1 << 31
            and input.is_contiguous()
            and not input.requires_grad
        ):
            with torch.musa.device(input.device):
                pool = torch.musa.MemPool(_MUSAC._get_musa_unified_allocator())
                with torch.musa.use_mem_pool(pool):
                    return original_clone(input, memory_format=memory_format)
        return original_clone(input, memory_format=memory_format)

    torch.Tensor.clone = clone


def cat_dim_neg2_dtype_bfloat16_large() -> None:
    original_cat = torch.cat

    @wraps(original_cat)
    def cat(tensors, dim=0, **kwargs):
        if dim == -2 and not kwargs and len(tensors) == 2:
            first, second = tensors
            if (
                first.device.type == "musa"
                and first.device == second.device
                and first.dtype == second.dtype == torch.bfloat16
                and first.ndim == 3
                and first.shape == second.shape
                and first.numel() > 1 << 31
                and not (first.requires_grad or second.requires_grad)
            ):
                experts, rows, columns = first.shape
                result = first.new_empty((experts, 2 * rows, columns))
                first_half, second_half = result.chunk(2, dim=-2)
                block_experts = max(1, (1 << 27) // (rows * columns))
                for start in range(0, experts, block_experts):
                    block = slice(start, start + block_experts)
                    first_half[block].copy_(first[block])
                    second_half[block].copy_(second[block])
                return result
        return original_cat(tensors, dim, **kwargs)

    torch.cat = cat


def truediv_same_shape_2d_float32() -> None:
    """Keep exact power-of-two ratios in the FP8 query verifier.

    The MUSA float32 tensor division can miss an exact quotient by one ULP.
    Widen this no-gradient matrix form for division, then round back to float32.
    """
    original = torch.Tensor.__truediv__

    @wraps(original)
    def truediv(input, other):
        if (
            input.device.type == "musa"
            and input.dtype == torch.float32
            and input.ndim == 2
            and isinstance(other, torch.Tensor)
            and other.device == input.device
            and other.dtype == torch.float32
            and other.shape == input.shape
            and not input.requires_grad
            and not other.requires_grad
        ):
            return original(input.double(), other.double()).float()
        return original(input, other)

    torch.Tensor.__truediv__ = truediv


def log_1d_float32_subnormal() -> None:
    original = torch.log

    @wraps(original)
    def log(input, *, out=None):
        result = original(input, out=out)
        if (
            out is None
            and input.device.type == "musa"
            and input.dtype == torch.float32
            and input.ndim == 1
            and not input.requires_grad
        ):
            subnormal = (input > 0) & (input < torch.finfo(torch.float32).tiny)
            result = torch.where(subnormal, original(input.double()).float(), result)
        return result

    torch.log = log


def logsumexp_2d_last_dim_infinite() -> None:
    original = torch.logsumexp

    @wraps(original)
    def logsumexp(input, dim, keepdim=False, *, out=None):
        result = original(input, dim, keepdim=keepdim, out=out)
        if (
            out is None
            and input.device.type == "musa"
            and input.dtype == torch.float32
            and input.ndim == 2
            and dim in (-1, 1)
            and input.shape[1] > 0
            and not input.requires_grad
        ):
            peak = input.amax(dim=dim, keepdim=keepdim)
            result = torch.where(torch.isinf(peak), peak, result)
        return result

    torch.logsumexp = logsumexp


def max_pool2d_indices_float32_negative_infinity() -> None:
    def wrap(original):
        @wraps(original)
        def pool(input, *args, **kwargs):
            result = original(input, *args, **kwargs)
            if (
                isinstance(result, tuple)
                and input.device.type == "musa"
                and input.dtype == torch.float32
                and input.ndim == 4
                and not input.requires_grad
            ):
                values, indices = result
                selected = input.flatten(2).gather(2, indices.flatten(2)).reshape(values.shape)
                values = torch.where(torch.isneginf(selected), selected, values)
                return values, indices
            return result

        return pool

    torch.nn.functional.max_pool2d = wrap(torch.nn.functional.max_pool2d)
    torch.nn.functional.max_pool2d_with_indices = wrap(torch.nn.functional.max_pool2d_with_indices)


def install() -> None:
    count_nonzero_dtype_complex()
    all_dim_none()
    any_dim_none()
    isclose_dtype_complex()
    argmax_scalar_or_multiple_nans()
    argmin_scalar_or_multiple_nans()
    avg_pool2d_divisor_override_neg_1()
    batch_norm_training_or_dtype_float64()
    scaled_dot_product_attention_large_qk_dim_with_narrow_value()
    isclose_dtype_fp8_exact()
    equal_dtype_uint16()
    cumsum_dtype_float64()
    setitem_dtype_float8_e4m3fn()
    to_float8_e8m0fnu()
    clone_dtype_float8_e8m0fnu()
    copy_dtype_float8_e8m0fnu()
    index_add_dim_zero_noncontiguous_indices()
    group_norm_single_affine()
    layer_norm_bias_without_weight()
    instance_norm_training_empty_batch_single_affine_or_float64()
    masked_fill_dtype_int8_or_uint8_scalar_overflow()
    maximum_dtype_bool()
    minimum_dtype_bool()
    minimum_signed_zero()
    silu_dtype_float64()
    softplus_dtype_float32_or_float64()
    einsum_dtype_float64()
    einsum_dtype_float32_abcd_dbe()
    matmul_batched_dtype_float64()
    selu_mixed_precision()
    erf_dtype_float32()
    softmax_2d_last_dim_special_values()
    log_softmax_2d_last_dim_float64()
    var_scalar_dim_none_correction_1()
    getitem_wide_float16_row_index()
    tensor_single_musa_int64_scalar()
    where_contiguous_2d_float64()
    truediv_same_shape_2d_float32()
    log_1d_float32_subnormal()
    logsumexp_2d_last_dim_infinite()
    max_pool2d_indices_float32_negative_infinity()
