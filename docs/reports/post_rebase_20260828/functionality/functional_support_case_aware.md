# Post-rebase MUSA functional support

- Scope: all manifest Ops and `tests/ops/**/test_*.py -m smoke`.
- Strict rule: an Op is supported only when every selected mapped smoke case comes from a PASS file and at least one case passed.
- Manifest Ops: `178`
- Collected smoke cases: `2718`
- Collection-isolated files with errors: `0`
- `已支持`: `106`
- `待支持`: `33`
- `部分通过`: `39`

| Family               | Op                                                  | Support    | Selected | Passed | Failed | Skipped | Unknown | Evidence                                 |
| -------------------- | --------------------------------------------------- | ---------- | -------: | -----: | -----: | ------: | ------: | ---------------------------------------- |
| `attention`          | `DeepSeekSparseAttentionDecodeWithKVCacheFwdOp`     | `待支持`   |        1 |      0 |      1 |       0 |       0 | case PASS=0, FAIL=1, SKIP=0, UNKNOWN=0   |
| `attention`          | `GroupedQueryAttentionBwdOp`                        | `待支持`   |        2 |      0 |      2 |       0 |       0 | case PASS=0, FAIL=2, SKIP=0, UNKNOWN=0   |
| `attention`          | `GroupedQueryAttentionDecodePagedWithKVCacheFwdOp`  | `待支持`   |       16 |      0 |     16 |       0 |       0 | case PASS=0, FAIL=16, SKIP=0, UNKNOWN=0  |
| `attention`          | `GroupedQueryAttentionDecodeWithKVCacheFwdOp`       | `部分通过` |       13 |      5 |      8 |       0 |       0 | case PASS=5, FAIL=8, SKIP=0, UNKNOWN=0   |
| `attention`          | `GroupedQueryAttentionFwdOp`                        | `部分通过` |        9 |      4 |      5 |       0 |       0 | case PASS=4, FAIL=5, SKIP=0, UNKNOWN=0   |
| `attention`          | `GroupedQueryAttentionPrefillFwdOp`                 | `部分通过` |       37 |      4 |     28 |       5 |       0 | case PASS=4, FAIL=28, SKIP=5, UNKNOWN=0  |
| `attention`          | `GroupedQueryAttentionPrefillPagedWithKVCacheFwdOp` | `部分通过` |       28 |      1 |     27 |       0 |       0 | case PASS=1, FAIL=27, SKIP=0, UNKNOWN=0  |
| `attention`          | `GroupedQueryAttentionSlidingWindowFwdOp`           | `部分通过` |        7 |      4 |      3 |       0 |       0 | case PASS=4, FAIL=3, SKIP=0, UNKNOWN=0   |
| `attention`          | `GroupedQueryAttentionSlidingWindowVarlenFwdOp`     | `部分通过` |        4 |      2 |      2 |       0 |       0 | case PASS=2, FAIL=2, SKIP=0, UNKNOWN=0   |
| `attention`          | `MultiHeadAttentionBwdOp`                           | `部分通过` |        3 |      1 |      2 |       0 |       0 | case PASS=1, FAIL=2, SKIP=0, UNKNOWN=0   |
| `attention`          | `MultiHeadAttentionDecodePagedWithKVCacheFwdOp`     | `待支持`   |        4 |      0 |      4 |       0 |       0 | case PASS=0, FAIL=4, SKIP=0, UNKNOWN=0   |
| `attention`          | `MultiHeadAttentionDecodeWithKVCacheFwdOp`          | `待支持`   |        2 |      0 |      2 |       0 |       0 | case PASS=0, FAIL=2, SKIP=0, UNKNOWN=0   |
| `attention`          | `MultiHeadAttentionFwdOp`                           | `部分通过` |        7 |      3 |      4 |       0 |       0 | case PASS=3, FAIL=4, SKIP=0, UNKNOWN=0   |
| `attention`          | `MultiHeadLatentAttentionDecodeWithKVCacheFwdOp`    | `待支持`   |        1 |      0 |      1 |       0 |       0 | case PASS=0, FAIL=1, SKIP=0, UNKNOWN=0   |
| `attention_indexing` | `FP8LightningIndexerFwdOp`                          | `待支持`   |        2 |      0 |      2 |       0 |       0 | case PASS=0, FAIL=2, SKIP=0, UNKNOWN=0   |
| `attention_indexing` | `TopkSelectorFwdOp`                                 | `待支持`   |        1 |      0 |      1 |       0 |       0 | case PASS=0, FAIL=1, SKIP=0, UNKNOWN=0   |
| `convolution`        | `Conv1dFwdOp`                                       | `部分通过` |       11 |      7 |      4 |       0 |       0 | case PASS=7, FAIL=4, SKIP=0, UNKNOWN=0   |
| `convolution`        | `Conv2dFwdOp`                                       | `部分通过` |       16 |      8 |      8 |       0 |       0 | case PASS=8, FAIL=8, SKIP=0, UNKNOWN=0   |
| `convolution`        | `Conv3dFwdOp`                                       | `已支持`   |        8 |      8 |      0 |       0 |       0 | case PASS=8, FAIL=0, SKIP=0              |
| `elementwise`        | `AbsFwdOp`                                          | `部分通过` |       22 |     18 |      4 |       0 |       0 | case PASS=18, FAIL=4, SKIP=0, UNKNOWN=0  |
| `elementwise`        | `AddFwdOp`                                          | `已支持`   |       18 |     18 |      0 |       0 |       0 | case PASS=18, FAIL=0, SKIP=0             |
| `elementwise`        | `AlibiFwdOp`                                        | `已支持`   |        2 |      2 |      0 |       0 |       0 | case PASS=2, FAIL=0, SKIP=0              |
| `elementwise`        | `BitwiseAndFwdOp`                                   | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `elementwise`        | `BitwiseNotFwdOp`                                   | `已支持`   |        9 |      9 |      0 |       0 |       0 | case PASS=9, FAIL=0, SKIP=0              |
| `elementwise`        | `BitwiseOrFwdOp`                                    | `已支持`   |        2 |      2 |      0 |       0 |       0 | case PASS=2, FAIL=0, SKIP=0              |
| `elementwise`        | `BitwiseXorFwdOp`                                   | `已支持`   |        2 |      2 |      0 |       0 |       0 | case PASS=2, FAIL=0, SKIP=0              |
| `elementwise`        | `CeilFwdOp`                                         | `已支持`   |       23 |     23 |      0 |       0 |       0 | case PASS=23, FAIL=0, SKIP=0             |
| `elementwise`        | `ClampFwdOp`                                        | `已支持`   |        9 |      9 |      0 |       0 |       0 | case PASS=9, FAIL=0, SKIP=0              |
| `elementwise`        | `ClampScalarFwdOp`                                  | `已支持`   |       16 |     16 |      0 |       0 |       0 | case PASS=16, FAIL=0, SKIP=0             |
| `elementwise`        | `CosFwdOp`                                          | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `DivFwdOp`                                          | `已支持`   |       12 |      6 |      0 |       6 |       0 | case PASS=6, FAIL=0, SKIP=6              |
| `elementwise`        | `EluFwdOp`                                          | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `EqFwdOp`                                           | `已支持`   |       13 |     13 |      0 |       0 |       0 | case PASS=13, FAIL=0, SKIP=0             |
| `elementwise`        | `ErfFwdOp`                                          | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `ExpFwdOp`                                          | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `Expm1FwdOp`                                        | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `FloorDivideFwdOp`                                  | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `FloorFwdOp`                                        | `已支持`   |       23 |     23 |      0 |       0 |       0 | case PASS=23, FAIL=0, SKIP=0             |
| `elementwise`        | `GeFwdOp`                                           | `已支持`   |        5 |      5 |      0 |       0 |       0 | case PASS=5, FAIL=0, SKIP=0              |
| `elementwise`        | `GeluAndMulFwdOp`                                   | `已支持`   |        7 |      7 |      0 |       0 |       0 | case PASS=7, FAIL=0, SKIP=0              |
| `elementwise`        | `GeluFwdOp`                                         | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `elementwise`        | `GeluTanhAndMulFwdOp`                               | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `elementwise`        | `GtFwdOp`                                           | `部分通过` |        6 |      5 |      1 |       0 |       0 | case PASS=5, FAIL=1, SKIP=0, UNKNOWN=0   |
| `elementwise`        | `HardsigmoidFwdOp`                                  | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `HardswishFwdOp`                                    | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `HardtanhFwdOp`                                     | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `IsfiniteFwdOp`                                     | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `IsinfFwdOp`                                        | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `IsnanFwdOp`                                        | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `LeFwdOp`                                           | `已支持`   |        5 |      5 |      0 |       0 |       0 | case PASS=5, FAIL=0, SKIP=0              |
| `elementwise`        | `LeakyReluFwdOp`                                    | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `LerpFwdOp`                                         | `已支持`   |       11 |      6 |      0 |       5 |       0 | case PASS=6, FAIL=0, SKIP=5              |
| `elementwise`        | `LerpTensorFwdOp`                                   | `已支持`   |        7 |      2 |      0 |       5 |       0 | case PASS=2, FAIL=0, SKIP=5              |
| `elementwise`        | `Log1pFwdOp`                                        | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `LogFwdOp`                                          | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `LogicalAndFwdOp`                                   | `已支持`   |       11 |     11 |      0 |       0 |       0 | case PASS=11, FAIL=0, SKIP=0             |
| `elementwise`        | `LogicalNotFwdOp`                                   | `已支持`   |        9 |      9 |      0 |       0 |       0 | case PASS=9, FAIL=0, SKIP=0              |
| `elementwise`        | `LogicalOrFwdOp`                                    | `已支持`   |        9 |      9 |      0 |       0 |       0 | case PASS=9, FAIL=0, SKIP=0              |
| `elementwise`        | `LtFwdOp`                                           | `已支持`   |        5 |      5 |      0 |       0 |       0 | case PASS=5, FAIL=0, SKIP=0              |
| `elementwise`        | `MaskedFillFwdOp`                                   | `部分通过` |       43 |      6 |     37 |       0 |       0 | case PASS=6, FAIL=37, SKIP=0, UNKNOWN=0  |
| `elementwise`        | `MaskedFillScalarFwdOp`                             | `部分通过` |       27 |     26 |      1 |       0 |       0 | case PASS=26, FAIL=1, SKIP=0, UNKNOWN=0  |
| `elementwise`        | `MaximumFwdOp`                                      | `部分通过` |       19 |     10 |      9 |       0 |       0 | case PASS=10, FAIL=9, SKIP=0, UNKNOWN=0  |
| `elementwise`        | `MinimumFwdOp`                                      | `部分通过` |       19 |     10 |      9 |       0 |       0 | case PASS=10, FAIL=9, SKIP=0, UNKNOWN=0  |
| `elementwise`        | `MishFwdOp`                                         | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `MulFwdOp`                                          | `已支持`   |        7 |      7 |      0 |       0 |       0 | case PASS=7, FAIL=0, SKIP=0              |
| `elementwise`        | `NanToNumFwdOp`                                     | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `NeFwdOp`                                           | `部分通过` |        6 |      5 |      1 |       0 |       0 | case PASS=5, FAIL=1, SKIP=0, UNKNOWN=0   |
| `elementwise`        | `NegFwdOp`                                          | `已支持`   |       18 |     18 |      0 |       0 |       0 | case PASS=18, FAIL=0, SKIP=0             |
| `elementwise`        | `PowFwdOp`                                          | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `PreluFwdOp`                                        | `部分通过` |        5 |      1 |      4 |       0 |       0 | case PASS=1, FAIL=4, SKIP=0, UNKNOWN=0   |
| `elementwise`        | `ReciprocalFwdOp`                                   | `部分通过` |       15 |      9 |      6 |       0 |       0 | case PASS=9, FAIL=6, SKIP=0, UNKNOWN=0   |
| `elementwise`        | `ReluFwdOp`                                         | `已支持`   |        7 |      7 |      0 |       0 |       0 | case PASS=7, FAIL=0, SKIP=0              |
| `elementwise`        | `RemainderFwdOp`                                    | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `RoundFwdOp`                                        | `部分通过` |       39 |     38 |      1 |       0 |       0 | case PASS=38, FAIL=1, SKIP=0, UNKNOWN=0  |
| `elementwise`        | `RsqrtFwdOp`                                        | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `SeluFwdOp`                                         | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `SigmoidFwdOp`                                      | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `SignFwdOp`                                         | `已支持`   |       19 |     19 |      0 |       0 |       0 | case PASS=19, FAIL=0, SKIP=0             |
| `elementwise`        | `SiluAndMulFwdOp`                                   | `已支持`   |        9 |      9 |      0 |       0 |       0 | case PASS=9, FAIL=0, SKIP=0              |
| `elementwise`        | `SiluFwdOp`                                         | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `SinFwdOp`                                          | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `SinusoidalFwdOp`                                   | `部分通过` |        2 |      1 |      1 |       0 |       0 | case PASS=1, FAIL=1, SKIP=0, UNKNOWN=0   |
| `elementwise`        | `SoftplusFwdOp`                                     | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `elementwise`        | `SqrtFwdOp`                                         | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `SubFwdOp`                                          | `已支持`   |       13 |     13 |      0 |       0 |       0 | case PASS=13, FAIL=0, SKIP=0             |
| `elementwise`        | `TanhFwdOp`                                         | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `elementwise`        | `TruncFwdOp`                                        | `已支持`   |       23 |     23 |      0 |       0 |       0 | case PASS=23, FAIL=0, SKIP=0             |
| `elementwise`        | `WhereFwdOp`                                        | `已支持`   |        5 |      5 |      0 |       0 |       0 | case PASS=5, FAIL=0, SKIP=0              |
| `gemm`               | `BmmFp8KNFwdOp`                                     | `部分通过` |       13 |      8 |      5 |       0 |       0 | case PASS=8, FAIL=5, SKIP=0, UNKNOWN=0   |
| `gemm`               | `BmmFp8NKFwdOp`                                     | `部分通过` |        3 |      1 |      2 |       0 |       0 | case PASS=1, FAIL=2, SKIP=0, UNKNOWN=0   |
| `gemm`               | `BmmFwdOp`                                          | `部分通过` |       21 |     16 |      5 |       0 |       0 | case PASS=16, FAIL=5, SKIP=0, UNKNOWN=0  |
| `gemm`               | `GemmFp8FwdOp`                                      | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `gemm`               | `GemmFwdOp`                                         | `已支持`   |       16 |     16 |      0 |       0 |       0 | case PASS=16, FAIL=0, SKIP=0             |
| `gemm`               | `GemmW4A16FwdOp`                                    | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `gemm`               | `GroupedGemmFwdOp`                                  | `部分通过` |        7 |      3 |      4 |       0 |       0 | case PASS=3, FAIL=4, SKIP=0, UNKNOWN=0   |
| `linear_attention`   | `DeltaNetBwdOp`                                     | `待支持`   |        3 |      0 |      3 |       0 |       0 | case PASS=0, FAIL=3, SKIP=0, UNKNOWN=0   |
| `linear_attention`   | `DeltaNetDecodeFwdOp`                               | `部分通过` |       18 |     12 |      2 |       4 |       0 | case PASS=12, FAIL=2, SKIP=4, UNKNOWN=0  |
| `linear_attention`   | `DeltaNetFwdOp`                                     | `待支持`   |        3 |      0 |      3 |       0 |       0 | case PASS=0, FAIL=3, SKIP=0, UNKNOWN=0   |
| `linear_attention`   | `GLABwdOp`                                          | `待支持`   |        3 |      0 |      3 |       0 |       0 | case PASS=0, FAIL=3, SKIP=0, UNKNOWN=0   |
| `linear_attention`   | `GLADecodeFwdOp`                                    | `部分通过` |       10 |      1 |      6 |       3 |       0 | case PASS=1, FAIL=6, SKIP=3, UNKNOWN=0   |
| `linear_attention`   | `GLAFwdOp`                                          | `待支持`   |        3 |      0 |      3 |       0 |       0 | case PASS=0, FAIL=3, SKIP=0, UNKNOWN=0   |
| `linear_attention`   | `GatedDeltaNetBHTDFwdOp`                            | `待支持`   |        6 |      0 |      6 |       0 |       0 | case PASS=0, FAIL=6, SKIP=0, UNKNOWN=0   |
| `linear_attention`   | `GatedDeltaNetBTHDFwdOp`                            | `待支持`   |        5 |      0 |      5 |       0 |       0 | case PASS=0, FAIL=5, SKIP=0, UNKNOWN=0   |
| `linear_attention`   | `GatedDeltaNetBwdOp`                                | `待支持`   |        3 |      0 |      3 |       0 |       0 | case PASS=0, FAIL=3, SKIP=0, UNKNOWN=0   |
| `linear_attention`   | `GatedDeltaNetDecodeFwdOp`                          | `部分通过` |        8 |      2 |      6 |       0 |       0 | case PASS=2, FAIL=6, SKIP=0, UNKNOWN=0   |
| `linear_attention`   | `GatedDeltaNetPrefillBHTDFwdOp`                     | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `linear_attention`   | `GatedDeltaNetPrefillBTHDFwdOp`                     | `已支持`   |        3 |      3 |      0 |       0 |       0 | case PASS=3, FAIL=0, SKIP=0              |
| `mamba`              | `CBProducerFwdOp`                                   | `待支持`   |        4 |      0 |      4 |       0 |       0 | case PASS=0, FAIL=4, SKIP=0, UNKNOWN=0   |
| `mamba`              | `DaCumsumFwdOp`                                     | `部分通过` |        7 |      4 |      3 |       0 |       0 | case PASS=4, FAIL=3, SKIP=0, UNKNOWN=0   |
| `mamba`              | `Mamba2FwdOp`                                       | `部分通过` |       10 |      4 |      6 |       0 |       0 | case PASS=4, FAIL=6, SKIP=0, UNKNOWN=0   |
| `mamba`              | `SSDChunkScanFwdOp`                                 | `待支持`   |        2 |      0 |      2 |       0 |       0 | case PASS=0, FAIL=2, SKIP=0, UNKNOWN=0   |
| `mamba`              | `SSDChunkStateFwdOp`                                | `待支持`   |        3 |      0 |      3 |       0 |       0 | case PASS=0, FAIL=3, SKIP=0, UNKNOWN=0   |
| `mamba`              | `SSDDecodeFwdOp`                                    | `待支持`   |        2 |      0 |      2 |       0 |       0 | case PASS=0, FAIL=2, SKIP=0, UNKNOWN=0   |
| `mamba`              | `SSDStatePassingFwdOp`                              | `待支持`   |        8 |      0 |      8 |       0 |       0 | case PASS=0, FAIL=8, SKIP=0, UNKNOWN=0   |
| `moe`                | `FusedMoEExpertsNopadPersistent3WGFwdOp`            | `部分通过` |       13 |      3 |     10 |       0 |       0 | case PASS=3, FAIL=10, SKIP=0, UNKNOWN=0  |
| `moe`                | `FusedMoeFwdOp`                                     | `部分通过` |       16 |      1 |     15 |       0 |       0 | case PASS=1, FAIL=15, SKIP=0, UNKNOWN=0  |
| `moe`                | `MoeGateUpFwdOp`                                    | `待支持`   |        3 |      0 |      2 |       1 |       0 | case PASS=0, FAIL=2, SKIP=1, UNKNOWN=0   |
| `moe`                | `MoeGroupedGemmNopadFwdOp`                          | `待支持`   |        2 |      0 |      2 |       0 |       0 | case PASS=0, FAIL=2, SKIP=0, UNKNOWN=0   |
| `moe`                | `MoePermuteAlignFwdOp`                              | `待支持`   |        4 |      0 |      4 |       0 |       0 | case PASS=0, FAIL=4, SKIP=0, UNKNOWN=0   |
| `moe`                | `MoePermuteNopadFwdOp`                              | `部分通过` |       10 |      8 |      2 |       0 |       0 | case PASS=8, FAIL=2, SKIP=0, UNKNOWN=0   |
| `moe`                | `MoeUnpermuteFwdOp`                                 | `待支持`   |        7 |      0 |      7 |       0 |       0 | case PASS=0, FAIL=7, SKIP=0, UNKNOWN=0   |
| `normalization`      | `AdaLayerNormFwdOp`                                 | `部分通过` |       14 |      5 |      9 |       0 |       0 | case PASS=5, FAIL=9, SKIP=0, UNKNOWN=0   |
| `normalization`      | `AdaLayerNormZeroFwdOp`                             | `已支持`   |       10 |     10 |      0 |       0 |       0 | case PASS=10, FAIL=0, SKIP=0             |
| `normalization`      | `BatchNormBwdOp`                                    | `已支持`   |        5 |      5 |      0 |       0 |       0 | case PASS=5, FAIL=0, SKIP=0              |
| `normalization`      | `BatchNormFwdOp`                                    | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `normalization`      | `FusedAddLayerNormFwdOp`                            | `待支持`   |        9 |      0 |      9 |       0 |       0 | case PASS=0, FAIL=9, SKIP=0, UNKNOWN=0   |
| `normalization`      | `FusedAddRMSNormFwdOp`                              | `待支持`   |        6 |      0 |      6 |       0 |       0 | case PASS=0, FAIL=6, SKIP=0, UNKNOWN=0   |
| `normalization`      | `GroupNormFwdOp`                                    | `部分通过` |       19 |      3 |     13 |       3 |       0 | case PASS=3, FAIL=13, SKIP=3, UNKNOWN=0  |
| `normalization`      | `InstanceNormFwdOp`                                 | `部分通过` |       22 |     10 |     10 |       2 |       0 | case PASS=10, FAIL=10, SKIP=2, UNKNOWN=0 |
| `normalization`      | `LayerNormFwdOp`                                    | `已支持`   |       14 |     14 |      0 |       0 |       0 | case PASS=14, FAIL=0, SKIP=0             |
| `normalization`      | `RMSNormFwdOp`                                      | `待支持`   |       12 |      0 |     10 |       2 |       0 | case PASS=0, FAIL=10, SKIP=2, UNKNOWN=0  |
| `pool`               | `AdaptiveAvgPool2dFwdOp`                            | `已支持`   |        6 |      3 |      0 |       3 |       0 | case PASS=3, FAIL=0, SKIP=3              |
| `pool`               | `AdaptiveMaxPool2dFwdOp`                            | `已支持`   |        4 |      3 |      0 |       1 |       0 | case PASS=3, FAIL=0, SKIP=1              |
| `pool`               | `AdaptiveMaxPool2dIndicesFwdOp`                     | `已支持`   |        5 |      4 |      0 |       1 |       0 | case PASS=4, FAIL=0, SKIP=1              |
| `pool`               | `AvgPool1dFwdOp`                                    | `已支持`   |       50 |     48 |      0 |       2 |       0 | case PASS=48, FAIL=0, SKIP=2             |
| `pool`               | `AvgPool2dFwdOp`                                    | `已支持`   |       61 |     54 |      0 |       7 |       0 | case PASS=54, FAIL=0, SKIP=7             |
| `pool`               | `AvgPool3dFwdOp`                                    | `已支持`   |       50 |     48 |      0 |       2 |       0 | case PASS=48, FAIL=0, SKIP=2             |
| `pool`               | `MaxPool1dFwdOp`                                    | `已支持`   |       26 |     23 |      0 |       3 |       0 | case PASS=23, FAIL=0, SKIP=3             |
| `pool`               | `MaxPool1dIndicesFwdOp`                             | `已支持`   |       22 |     20 |      0 |       2 |       0 | case PASS=20, FAIL=0, SKIP=2             |
| `pool`               | `MaxPool2dFwdOp`                                    | `已支持`   |       31 |     28 |      0 |       3 |       0 | case PASS=28, FAIL=0, SKIP=3             |
| `pool`               | `MaxPool2dIndicesFwdOp`                             | `已支持`   |       30 |     26 |      0 |       4 |       0 | case PASS=26, FAIL=0, SKIP=4             |
| `pool`               | `MaxPool3dFwdOp`                                    | `已支持`   |       25 |     23 |      0 |       2 |       0 | case PASS=23, FAIL=0, SKIP=2             |
| `pool`               | `MaxPool3dIndicesFwdOp`                             | `已支持`   |       22 |     20 |      0 |       2 |       0 | case PASS=20, FAIL=0, SKIP=2             |
| `position_encoding`  | `RopeLlama31FwdOp`                                  | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `position_encoding`  | `RopeLongRopeFwdOp`                                 | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `position_encoding`  | `RopeNeoxFwdOp`                                     | `已支持`   |       14 |     14 |      0 |       0 |       0 | case PASS=14, FAIL=0, SKIP=0             |
| `position_encoding`  | `RopeNeoxPositionIdsFwdOp`                          | `已支持`   |        4 |      4 |      0 |       0 |       0 | case PASS=4, FAIL=0, SKIP=0              |
| `position_encoding`  | `RopeNonNeoxFwdOp`                                  | `已支持`   |        8 |      8 |      0 |       0 |       0 | case PASS=8, FAIL=0, SKIP=0              |
| `position_encoding`  | `RopeYarnFwdOp`                                     | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `quantization`       | `FP8QuantFwdOp`                                     | `待支持`   |        1 |      0 |      1 |       0 |       0 | case PASS=0, FAIL=1, SKIP=0, UNKNOWN=0   |
| `reduction`          | `AllFwdOp`                                          | `已支持`   |       36 |     32 |      0 |       4 |       0 | case PASS=32, FAIL=0, SKIP=4             |
| `reduction`          | `AmaxFwdOp`                                         | `已支持`   |        5 |      5 |      0 |       0 |       0 | case PASS=5, FAIL=0, SKIP=0              |
| `reduction`          | `AminFwdOp`                                         | `已支持`   |        5 |      5 |      0 |       0 |       0 | case PASS=5, FAIL=0, SKIP=0              |
| `reduction`          | `AnyFwdOp`                                          | `已支持`   |       37 |     33 |      0 |       4 |       0 | case PASS=33, FAIL=0, SKIP=4             |
| `reduction`          | `ArgmaxFwdOp`                                       | `已支持`   |       48 |     48 |      0 |       0 |       0 | case PASS=48, FAIL=0, SKIP=0             |
| `reduction`          | `ArgminFwdOp`                                       | `已支持`   |       46 |     46 |      0 |       0 |       0 | case PASS=46, FAIL=0, SKIP=0             |
| `reduction`          | `CountNonzeroFwdOp`                                 | `已支持`   |       30 |     29 |      0 |       1 |       0 | case PASS=29, FAIL=0, SKIP=1             |
| `reduction`          | `InfNormFwdOp`                                      | `已支持`   |       19 |     19 |      0 |       0 |       0 | case PASS=19, FAIL=0, SKIP=0             |
| `reduction`          | `L1NormFwdOp`                                       | `已支持`   |       16 |     16 |      0 |       0 |       0 | case PASS=16, FAIL=0, SKIP=0             |
| `reduction`          | `L2NormFwdOp`                                       | `已支持`   |       16 |     16 |      0 |       0 |       0 | case PASS=16, FAIL=0, SKIP=0             |
| `reduction`          | `LogSoftmaxFwdOp`                                   | `部分通过` |       17 |      1 |     15 |       1 |       0 | case PASS=1, FAIL=15, SKIP=1, UNKNOWN=0  |
| `reduction`          | `LogSumExpFwdOp`                                    | `已支持`   |       12 |     12 |      0 |       0 |       0 | case PASS=12, FAIL=0, SKIP=0             |
| `reduction`          | `MeanFwdOp`                                         | `已支持`   |       12 |     12 |      0 |       0 |       0 | case PASS=12, FAIL=0, SKIP=0             |
| `reduction`          | `ProdFwdOp`                                         | `已支持`   |        6 |      6 |      0 |       0 |       0 | case PASS=6, FAIL=0, SKIP=0              |
| `reduction`          | `SoftmaxFwdOp`                                      | `部分通过` |       31 |      2 |     28 |       1 |       0 | case PASS=2, FAIL=28, SKIP=1, UNKNOWN=0  |
| `reduction`          | `StdFwdOp`                                          | `已支持`   |       11 |     11 |      0 |       0 |       0 | case PASS=11, FAIL=0, SKIP=0             |
| `reduction`          | `SumFwdOp`                                          | `已支持`   |       25 |     25 |      0 |       0 |       0 | case PASS=25, FAIL=0, SKIP=0             |
| `reduction`          | `VarFwdOp`                                          | `已支持`   |       23 |     23 |      0 |       0 |       0 | case PASS=23, FAIL=0, SKIP=0             |
| `reduction`          | `VarMeanFwdOp`                                      | `已支持`   |        7 |      7 |      0 |       0 |       0 | case PASS=7, FAIL=0, SKIP=0              |
| `regularization`     | `DropoutFwdOp`                                      | `已支持`   |       22 |     22 |      0 |       0 |       0 | case PASS=22, FAIL=0, SKIP=0             |
| `scan`               | `CumprodFwdOp`                                      | `已支持`   |       14 |     14 |      0 |       0 |       0 | case PASS=14, FAIL=0, SKIP=0             |
| `scan`               | `CumsumFwdOp`                                       | `已支持`   |       25 |     25 |      0 |       0 |       0 | case PASS=25, FAIL=0, SKIP=0             |
| `sequence_modeling`  | `EngramDecodeFwdOp`                                 | `部分通过` |        3 |      1 |      2 |       0 |       0 | case PASS=1, FAIL=2, SKIP=0, UNKNOWN=0   |
| `sequence_modeling`  | `EngramGateConvBwdOp`                               | `待支持`   |        4 |      0 |      4 |       0 |       0 | case PASS=0, FAIL=4, SKIP=0, UNKNOWN=0   |
| `sequence_modeling`  | `EngramGateConvFwdOp`                               | `待支持`   |        4 |      0 |      4 |       0 |       0 | case PASS=0, FAIL=4, SKIP=0, UNKNOWN=0   |
| `sequence_modeling`  | `MHCPostFwdOp`                                      | `待支持`   |        1 |      0 |      1 |       0 |       0 | case PASS=0, FAIL=1, SKIP=0, UNKNOWN=0   |
| `sequence_modeling`  | `MHCPreFwdOp`                                       | `待支持`   |        1 |      0 |      1 |       0 |       0 | case PASS=0, FAIL=1, SKIP=0, UNKNOWN=0   |
| `spectral`           | `FFTC2CFwdOp`                                       | `待支持`   |        3 |      0 |      3 |       0 |       0 | case PASS=0, FAIL=3, SKIP=0, UNKNOWN=0   |
