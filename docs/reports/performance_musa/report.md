# Q3 测试与性能综合报告

| 依赖       | 版本                      |
| ---------- | ------------------------- |
| tilelang   | 0.1.12+musa.2.git2bf73dc0 |
| torch      | 2.11.0.post2+musa5.2.0    |
| torch musa | 2.11.0.post2+musa5.2.0    |
| fla        | 0.5.2                     |
| flag_gems  | 5.0.2                     |
| triton     | 3.2.0                     |

版本采集：20260911T060931Z（benchmark 运行时记录）。

| 分类                                              | Op 数量 |
| ------------------------------------------------- | ------: |
| test 通过，bench 通过，最小加速比 ≥ 1             |      43 |
| test 通过，bench 通过，最小加速比 ≥ 0.8（包含≥1） |     108 |
| test 通过，bench 通过，最小加速比 < 0.8           |      50 |
| test 通过，bench 未通过                           |       0 |
| test 通过，但 benchmark 无可用对照组              |       1 |
| test 通过，无 benchmark                           |       2 |
| test 未通过                                       |      23 |
| 总计                                              |     184 |

## test 通过，bench 通过，最小加速比 ≥ 1（43 个）

| Op                                       | 最小加速比 | 最大加速比 |   中位数 | 几何平均数 |
| ---------------------------------------- | ---------: | ---------: | -------: | ---------: |
| `AdaptiveAvgPool2dFwdOp`                 |    1.0193× |    2.7104× |  1.2043× |    1.4929× |
| `AdaptiveMaxPool2dFwdOp`                 |    1.1385× |    2.6600× |  2.5720× |    1.9823× |
| `AdaptiveMaxPool2dIndicesFwdOp`          |    2.1882× |    2.4845× |  2.3559× |    2.3397× |
| `BmmFp8KNFwdOp`                          |    4.1899× |    8.5143× |  5.1369× |    5.5913× |
| `BmmFp8NKFwdOp`                          |    5.9082× |   11.0432× |  6.9849× |    7.9167× |
| `CBProducerFwdOp`                        |    5.2871× |    5.5152× |  5.4011× |    5.3999× |
| `DaCumsumFwdOp`                          |    4.7483× |    6.4472× |  4.8720× |    5.3400× |
| `DropoutFwdOp`                           |    1.1701× |    1.5658× |  1.3195× |    1.3421× |
| `EluFwdOp`                               |    1.0104× |    1.0245× |  1.0169× |    1.0171× |
| `EngramGateConvBwdOp`                    |    1.2063× |    3.2193× |  1.3434× |    1.7344× |
| `EngramGateConvFwdOp`                    |    1.8325× |    2.0352× |  2.0166× |    1.9593× |
| `Expm1FwdOp`                             |    1.8053× |    4.9212× |  3.0637× |    3.3023× |
| `FusedAddLayerNormFwdOp`                 |    1.0143× |    1.5064× |  1.0543× |    1.1136× |
| `FusedAddRMSNormFwdOp`                   |    1.1771× |    2.6038× |  1.8479× |    1.6854× |
| `FusedMoEExpertsNopadPersistent3WGFwdOp` |    3.3493× |    9.8237× |  7.3210× |    6.2961× |
| `GatedDeltaNetPrefillBTHDFwdOp`          |    1.2527× |    3.6673× |  2.2242× |    2.2501× |
| `GemmFp8FwdOp`                           |    2.4630× |   10.8487× |  5.1654× |    5.1828× |
| `GroupNormFwdOp`                         |    1.2969× |    1.7555× |  1.4544× |    1.4770× |
| `HardtanhFwdOp`                          |    1.0052× |    1.0169× |  1.0127× |    1.0119× |
| `MHCPostFwdOp`                           |    8.8373× |   10.1842× |  9.8052× |    9.5918× |
| `MaxPool2dIndicesFwdOp`                  |    1.0572× |    1.3351× |  1.2157× |    1.1953× |
| `MaxPool3dFwdOp`                         |    1.0288× |    1.5322× |  1.0311× |    1.1757× |
| `MaxPool3dIndicesFwdOp`                  |    1.0004× |    1.6784× |  1.0755× |    1.2177× |
| `MishFwdOp`                              |    2.3566× |    2.5869× |  2.4608× |    2.4639× |
| `MoePermuteAlignFwdOp`                   |    3.2304× |    7.4350× |  5.0209× |    5.0639× |
| `MoePrePermuteFwdOp`                     |    9.6914× |   12.6335× | 10.8932× |   10.9634× |
| `NSAFwdVarlenOp`                         |    1.4230× |    2.0398× |  1.7314× |    1.7037× |
| `PowFwdOp`                               |    1.4442× |    2.3283× |  1.9959× |    2.0071× |
| `RopeLlama31FwdOp`                       |    1.0006× |    1.2553× |  1.1279× |    1.1207× |
| `RopeLongRopeFwdOp`                      |    1.0007× |    1.2500× |  1.1254× |    1.1184× |
| `RopeNeoxFwdOp`                          |    1.0083× |    1.3556× |  1.1429× |    1.1603× |
| `RopeNeoxPositionIdsFwdOp`               |    1.0005× |    1.0452× |  1.0229× |    1.0226× |
| `SSDChunkStateFwdOp`                     |    5.7578× |    7.8469× |  6.1180× |    6.4866× |
| `SSDDecodeFwdOp`                         |    6.6414× |    8.7531× |  7.7474× |    7.6550× |
| `SeluFwdOp`                              |    1.0174× |    1.0358× |  1.0216× |    1.0241× |
| `SinusoidalFwdOp`                        |    1.9979× |    2.0830× |  2.0412× |    2.0405× |
| `SoftplusFwdOp`                          |    1.9688× |    2.0746× |  2.0244× |    2.0225× |
| `SqrtFwdOp`                              |    1.0129× |    1.0405× |  1.0255× |    1.0240× |
| `StdFwdOp`                               |    1.1641× |    1.7639× |  1.3534× |    1.3903× |
| `SubFwdOp`                               |    1.0004× |    1.0321× |  1.0088× |    1.0120× |
| `TanhFwdOp`                              |    1.0040× |    1.0532× |  1.0170× |    1.0262× |
| `TopkSelectorFwdOp`                      |    5.1315× |    6.3685× |  5.7500× |    5.7167× |
| `VarMeanFwdOp`                           |    1.0366× |    1.2668× |  1.2060× |    1.1753× |

## test 通过，bench 通过，0.8 ≤ 最小加速比 < 1（65 个）

| Op                      | 最小加速比 | 最大加速比 |  中位数 | 几何平均数 |
| ----------------------- | ---------: | ---------: | ------: | ---------: |
| `AbsFwdOp`              |    0.9446× |    1.0007× | 0.9943× |    0.9767× |
| `AddFwdOp`              |    0.9848× |    1.0196× | 1.0111× |    1.0066× |
| `AlibiFwdOp`            |    0.9180× |    1.0224× | 0.9698× |    0.9689× |
| `ArgminFwdOp`           |    0.8594× |    1.7011× | 1.2683× |    1.2088× |
| `AvgPool1dFwdOp`        |    0.9190× |    1.0724× | 0.9199× |    0.9678× |
| `AvgPool3dFwdOp`        |    0.8354× |    1.2857× | 1.0638× |    1.0455× |
| `BitwiseAndFwdOp`       |    0.9763× |    1.1556× | 0.9962× |    1.0179× |
| `BitwiseNotFwdOp`       |    0.9743× |    0.9986× | 0.9956× |    0.9895× |
| `BitwiseOrFwdOp`        |    0.9745× |    1.0638× | 1.0089× |    1.0095× |
| `BitwiseXorFwdOp`       |    0.9754× |    1.1734× | 0.9977× |    1.0241× |
| `CeilFwdOp`             |    0.9360× |    1.0015× | 0.9937× |    0.9745× |
| `ClampFwdOp`            |    0.9626× |    0.9933× | 0.9752× |    0.9768× |
| `ClampScalarFwdOp`      |    0.9689× |    0.9917× | 0.9835× |    0.9817× |
| `CosFwdOp`              |    0.9482× |    1.0028× | 1.0000× |    0.9800× |
| `DivFwdOp`              |    0.9935× |    1.1035× | 1.0252× |    1.0310× |
| `EqFwdOp`               |    0.9815× |    1.0253× | 1.0025× |    1.0031× |
| `ErfFwdOp`              |    0.9962× |    1.0602× | 0.9981× |    1.0211× |
| `ExpFwdOp`              |    0.9370× |    1.0008× | 0.9982× |    0.9743× |
| `FloorDivideFwdOp`      |    0.9772× |    1.0727× | 1.0170× |    1.0211× |
| `FloorFwdOp`            |    0.9376× |    1.0005× | 0.9961× |    0.9745× |
| `GeFwdOp`               |    0.9945× |    1.0146× | 1.0044× |    1.0046× |
| `GeluAndMulFwdOp`       |    0.8750× |    1.0009× | 0.9979× |    0.9561× |
| `GeluTanhAndMulFwdOp`   |    0.9773× |    1.0332× | 1.0321× |    1.0138× |
| `GtFwdOp`               |    0.9950× |    1.0142× | 1.0070× |    1.0072× |
| `HardswishFwdOp`        |    0.9945× |    1.0077× | 1.0072× |    1.0041× |
| `IsfiniteFwdOp`         |    0.9909× |    1.0055× | 1.0014× |    0.9983× |
| `IsinfFwdOp`            |    0.9742× |    1.0025× | 0.9931× |    0.9887× |
| `IsnanFwdOp`            |    0.9912× |    1.0055× | 0.9947× |    0.9963× |
| `LayerNormFwdOp`        |    0.8774× |    1.6537× | 0.9283× |    1.0331× |
| `LeFwdOp`               |    0.9885× |    1.0270× | 1.0112× |    1.0090× |
| `LeakyReluFwdOp`        |    0.9119× |    0.9854× | 0.9503× |    0.9488× |
| `LerpFwdOp`             |    0.9754× |    1.0413× | 1.0241× |    1.0163× |
| `LerpTensorFwdOp`       |    0.9614× |    1.0205× | 0.9798× |    0.9866× |
| `LogFwdOp`              |    0.9877× |    1.1056× | 1.0162× |    1.0427× |
| `LogicalAndFwdOp`       |    0.8862× |    1.0504× | 0.9978× |    0.9798× |
| `LogicalNotFwdOp`       |    0.9912× |    1.0022× | 0.9966× |    0.9967× |
| `LogicalOrFwdOp`        |    0.8899× |    1.0440× | 0.9911× |    0.9833× |
| `LtFwdOp`               |    0.9817× |    1.0238× | 1.0046× |    1.0024× |
| `MaskedFillFwdOp`       |    0.9919× |    1.0599× | 1.0032× |    1.0114× |
| `MaskedFillScalarFwdOp` |    0.9940× |    1.0246× | 1.0097× |    1.0119× |
| `MaximumFwdOp`          |    0.9530× |    1.0202× | 0.9995× |    0.9924× |
| `MeanPoolingFwdOp`      |    0.8953× |    2.2499× | 1.7213× |    1.4207× |
| `MinimumFwdOp`          |    0.9495× |    1.0314× | 0.9975× |    0.9955× |
| `MulFwdOp`              |    0.9706× |    1.1025× | 1.0114× |    1.0133× |
| `NanToNumFwdOp`         |    0.9562× |    0.9902× | 0.9852× |    0.9759× |
| `NeFwdOp`               |    0.9874× |    1.0653× | 1.0110× |    1.0159× |
| `NegFwdOp`              |    0.9379× |    1.0002× | 0.9944× |    0.9753× |
| `PreluFwdOp`            |    0.9788× |    0.9988× | 0.9950× |    0.9919× |
| `ProdFwdOp`             |    0.8770× |    1.0838× | 0.9725× |    0.9741× |
| `RMSNormFwdOp`          |    0.9859× |    1.8611× | 1.0151× |    1.2102× |
| `ReciprocalFwdOp`       |    0.9551× |    0.9976× | 0.9906× |    0.9855× |
| `ReluFwdOp`             |    0.8333× |    0.9707× | 0.9602× |    0.9192× |
| `RemainderFwdOp`        |    0.9941× |    1.1698× | 1.0333× |    1.0545× |
| `RopeYarnFwdOp`         |    0.9988× |    1.2564× | 1.1276× |    1.1203× |
| `RoundFwdOp`            |    0.9955× |    1.0046× | 0.9995× |    0.9996× |
| `RsqrtFwdOp`            |    0.8631× |    0.9802× | 0.9040× |    0.9174× |
| `SSDStatePassingFwdOp`  |    0.9522× |    9.9257× | 1.6495× |    1.9879× |
| `SigmoidFwdOp`          |    0.9957× |    1.0191× | 1.0023× |    1.0061× |
| `SignFwdOp`             |    0.9490× |    1.0027× | 0.9988× |    0.9818× |
| `SiluAndMulFwdOp`       |    0.9651× |    1.0316× | 1.0256× |    1.0070× |
| `SiluFwdOp`             |    0.8171× |    1.0226× | 1.0109× |    0.9453× |
| `SinFwdOp`              |    0.9356× |    1.0015× | 0.9965× |    0.9767× |
| `TruncFwdOp`            |    0.9266× |    0.9993× | 0.9890× |    0.9690× |
| `VarFwdOp`              |    0.9667× |    1.2653× | 1.2058× |    1.1543× |
| `WhereFwdOp`            |    0.9924× |    1.2951× | 1.0099× |    1.0690× |

## test 通过，bench 通过，最小加速比 < 0.8（50 个）

| Op                                                  | 最小加速比 | 最大加速比 |  中位数 | 几何平均数 |
| --------------------------------------------------- | ---------: | ---------: | ------: | ---------: |
| `AdaLayerNormFwdOp`                                 |    0.3568× |    1.0014× | 0.8161× |    0.6340× |
| `AdaLayerNormZeroFwdOp`                             |    0.3741× |    1.0302× | 0.8613× |    0.6666× |
| `AllFwdOp`                                          |    0.4149× |    1.2560× | 0.9008× |    0.7771× |
| `AmaxFwdOp`                                         |    0.5565× |    0.7778× | 0.7276× |    0.6915× |
| `AminFwdOp`                                         |    0.5475× |    0.8249× | 0.7767× |    0.7218× |
| `AnyFwdOp`                                          |    0.3673× |    1.7372× | 0.8235× |    0.8070× |
| `ArgmaxFwdOp`                                       |    0.7576× |    1.7887× | 1.0201× |    1.1266× |
| `AvgPool2dFwdOp`                                    |    0.5491× |    0.9705× | 0.6537× |    0.7036× |
| `BatchNormBwdOp`                                    |    0.4033× |    1.6481× | 0.8138× |    0.8222× |
| `BatchNormFwdOp`                                    |    0.6741× |    1.8710× | 1.5737× |    1.3991× |
| `Conv1dFwdOp`                                       |    0.0938× |    2.4412× | 0.1338× |    0.2461× |
| `Conv2dFwdOp`                                       |    0.2753× |    3.4716× | 1.0367× |    1.0690× |
| `Conv3dFwdOp`                                       |    0.3164× |    1.3188× | 0.4838× |    0.5182× |
| `CountNonzeroFwdOp`                                 |    0.5218× |    0.7234× | 0.6895× |    0.6508× |
| `CumprodFwdOp`                                      |    0.2481× |    0.8379× | 0.2509× |    0.3737× |
| `CumsumFwdOp`                                       |    0.5906× |    1.3425× | 0.6000× |    0.7807× |
| `EngramDecodeFwdOp`                                 |    0.3142× |    0.4900× | 0.4153× |    0.3999× |
| `FFTC2CFwdOp`                                       |    0.0500× |    0.5475× | 0.0713× |    0.1250× |
| `FP8QuantFwdOp`                                     |    0.5681× |    0.6853× | 0.6172× |    0.6217× |
| `GLADecodeFwdOp`                                    |    0.3845× |    0.8355× | 0.5808× |    0.5603× |
| `GatedDeltaNetAutogradOp`                           |    0.1083× |    0.2049× | 0.1537× |    0.1509× |
| `GatedDeltaNetBTHDFwdOp`                            |    0.0295× |    0.2019× | 0.1265× |    0.1159× |
| `GatedDeltaNetDecodeFwdOp`                          |    0.3557× |    1.8880× | 0.4992× |    0.7166× |
| `GatedDeltaNetPrefillBHTDFwdOp`                     |    0.0266× |    0.0568× | 0.0401× |    0.0389× |
| `GeluFwdOp`                                         |    0.6552× |    0.9981× | 0.9969× |    0.8671× |
| `GroupedQueryAttentionPrefillPagedWithKVCacheFwdOp` |    0.2748× |    0.2748× | 0.2748× |    0.2748× |
| `GroupedQueryAttentionPrefillVarlenFwdOp`           |    0.0354× |    0.0607× | 0.0423× |    0.0450× |
| `HardsigmoidFwdOp`                                  |    0.7469× |    0.8590× | 0.8345× |    0.8175× |
| `InfNormFwdOp`                                      |    0.5597× |    1.0871× | 0.5960× |    0.6817× |
| `InstanceNormFwdOp`                                 |    0.6615× |    1.5874× | 1.4722× |    1.2288× |
| `L1NormFwdOp`                                       |    0.5070× |    1.3076× | 0.7071× |    0.7588× |
| `L2NormFwdOp`                                       |    0.5923× |    2.0299× | 0.7533× |    0.9001× |
| `Log1pFwdOp`                                        |    0.6429× |    3.5657× | 2.5522× |    2.1901× |
| `LogSoftmaxFwdOp`                                   |    0.5700× |    1.6366× | 0.7545× |    0.9651× |
| `LogSumExpFwdOp`                                    |    0.4071× |    1.0288× | 0.7890× |    0.7478× |
| `MHCPreFwdOp`                                       |    0.4694× |    0.7598× | 0.5410× |    0.5778× |
| `Mamba2FwdOp`                                       |    0.1882× |    0.1980× | 0.1942× |    0.1938× |
| `MaxPool1dFwdOp`                                    |    0.5323× |    1.0272× | 0.7033× |    0.7272× |
| `MaxPool1dIndicesFwdOp`                             |    0.3441× |    1.1852× | 1.0437× |    0.7522× |
| `MaxPool2dFwdOp`                                    |    0.5625× |    1.3173× | 1.0194× |    0.9463× |
| `MeanFwdOp`                                         |    0.6915× |    0.9737× | 0.9061× |    0.8611× |
| `MoeGateUpFwdOp`                                    |    0.6777× |    1.0108× | 0.8442× |    0.8276× |
| `MoePostPermuteFwdOp`                               |    0.5111× |    0.5409× | 0.5238× |    0.5247× |
| `MultiHeadAttentionDecodePagedWithKVCacheFwdOp`     |    0.0484× |    0.1075× | 0.0939× |    0.0822× |
| `NSACmpFwdVarlenOp`                                 |    0.1375× |    0.1395× | 0.1385× |    0.1385× |
| `NSATopkVarlenOp`                                   |    0.6247× |    0.6307× | 0.6277× |    0.6277× |
| `RopeNonNeoxFwdOp`                                  |    0.5509× |    1.0578× | 0.8044× |    0.7634× |
| `SSDChunkScanFwdOp`                                 |    0.0361× |    0.0393× | 0.0383× |    0.0380× |
| `SoftmaxFwdOp`                                      |    0.5501× |    1.4482× | 0.6467× |    0.8649× |
| `SumFwdOp`                                          |    0.7147× |    1.0743× | 0.9901× |    0.9391× |

## test 通过，bench 未通过（0 个）

无。

## test 通过，但 benchmark 无可用对照组（1 个）

- `FusedTopKOp`

## test 通过，无 benchmark（2 个）

- `MoeExpertMLPFwdOp`
- `MoeGroupedGemmFwdOp`

## test 未通过（23 个）

- `BmmFwdOp`
- `DeepSeekSparseAttentionDecodeWithKVCacheFwdOp`
- `DeltaNetAutogradOp`
- `DeltaNetBwdOp`
- `DeltaNetDecodeFwdOp`
- `DeltaNetFwdOp`
- `FP8LightningIndexerFwdOp`
- `FusedMoeFwdOp`
- `GLABwdOp`
- `GLAFwdOp`
- `GatedDeltaNetBHTDFwdOp`
- `GatedDeltaNetBwdOp`
- `GemmFwdOp`
- `GemmW4A16FwdOp`
- `GroupedGemmFwdOp`
- `GroupedQueryAttentionBwdOp`
- `GroupedQueryAttentionDecodePagedWithKVCacheFwdOp`
- `GroupedQueryAttentionDenseFwdOp`
- `GroupedQueryAttentionSlidingWindowVarlenFwdOp`
- `MoeGroupedGemmNopadFwdOp`
- `MultiHeadAttentionBwdOp`
- `MultiHeadLatentAttentionDecodeWithKVCacheFwdOp`
- `SharedFusedMoE`
