"""Compile-time digit permutations for the staged FFT builders."""


def reverse_digits(index, digit_bits: int, digits: int):
    mask = (1 << digit_bits) - 1
    return sum(
        ((index >> (digit_bits * digit)) & mask) << (digit_bits * (digits - 1 - digit))
        for digit in range(digits)
    )
