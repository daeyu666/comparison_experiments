# HSI Super-Resolution Comparison Experiments

PaviaU 和 CAVE 论文定性图的推理导出与绘图入口见
[论文可视化说明](PAPER_VISUALIZATION.md)。

论文复杂度实验可运行 `python benchmark_paviau.py --device cuda:0`，
统一汇总 PaviaU 上的 Params、FLOPs 和推理时间；见 [PaviaU 复杂度说明](BENCHMARK_PAVIAU.md)。


## 统一训练 / 测试入口（正式两阶段对比实验）

从本协议起，新增和重跑的对比模型不再要求用户记忆每个
`comparison/<Method>/` 子目录下的训练命令。仓库根目录提供统一入口：

```bash
python train.py --model <Method> --dataset <Dataset> --mode registered
python train.py --model <Method> --dataset <Dataset> --mode mixed

python test.py --model <Method> --dataset <Dataset> --mode registered
python test.py --model <Method> --dataset <Dataset> --mode mixed
```

当前已经接入统一 synthetic x4 训练/测试适配器：

```text
UAFL
EMR-Diff
CLSNet
DRTNet
PSRF-DiffNet
PSRT
MoG-DCN
ESFS
SA-RFM
MoE-PNP
M2DTN
```

模型名大小写不敏感，并支持 `EMR` / `EMRDiff` 等常用别名。
数据集统一支持：

```text
PaviaU / Houston13 / Chikusei / CAVE / Botswana / Augsburg
```

根入口保留 `--device`，EMR-Diff训练入口还支持 `--batch_size`，用于适配
服务器显存。学习率不随batch自动放大，运行命令和模型日志记录实际batch。
其余正式实验超参数集中定义在
`experiment_protocol.py`。新对比方法接入时只需要增加一次模型适配注册，
之后训练和测试仍使用上述根命令。

### PSRF-HIFTool 第三方复现（Registered 和 Mixed）

固定使用 [Caoxuheng/HIFtool 的 PSRFDiff](https://github.com/Caoxuheng/HIFtool/tree/e7c015a6c1b4dfabe75a0a2d852eee59e5b55ce4/Networks/PSRFDiff)。
[上游源码与 MIT 许可证](comparison/PSRF-DiffNet-V2/hiftool_psrf/) 随仓库提供，无需另行下载。
[适配器](comparison/PSRF-DiffNet-V2/psrf_hiftool.py) 使用数据集实际通道数和统一 4× 退化，
训练块仍为 64×64，验证和测试对每个 128×128 样本整块推理，保留 16×16 粗配准网格。Registered 关闭上游随机仿射增强。
保留上游 64 通道、6 个残差块、L1 和 8 步采样（高斯初始状态，后续使用后验均值）。
这是第三方改版，实验中应与原论文实现分开标注。

```bash
python train.py --model PSRF-HIFTool --dataset PaviaU --mode registered --device cuda:0
# 仅中断后使用
python train.py --model PSRF-HIFTool --dataset PaviaU --mode registered --device cuda:0 --resume auto
# 测试验证集最佳权重
python test.py --model PSRF-HIFTool --dataset PaviaU --mode registered --device cuda:0
```

默认 Adam 1e-4、梯度裁剪 1、batch 8、800 epoch，PaviaU 每 20 epoch 验证一次。
默认运行目录为 `comparison/PSRF-HIFTool/hiftool_b8/`，查看其中
`logs/physical/PaviaU/validation_history.csv` 的 `reg_PSNR`。
若训练添加 `--batch_size 4`，续训和测试也要带该参数以选择 `hiftool_b4` 目录。
不加载其他 PSRF 版本的权重。

#### Augsburg 4× 余弦调度实验

```bash
python train.py --model PSRF-HIFTool --dataset Augsburg --mode registered --psrf_width 64 --psrf_schedule cosine --device cuda:0
python test.py --model PSRF-HIFTool --dataset Augsburg --mode registered --psrf_width 64 --psrf_schedule cosine --device cuda:0
```

这是独立的训练配置。保留上游网络、8 步、L1 和后验均值采样，使用偏移 0.008、
β 上限 0.999 的余弦调度，均匀抽取索引 0 至 7。终端累计 α 约为 3.7472e-5。
原线性配置抽取索引 1 至 7。比较时需注明调度和时间步覆盖范围均有变化。
从头训练，默认目录为 `comparison/PSRF-HIFTool/hiftool_cosine_b8/`。
续训、诊断、Mixed 训练和测试均需保留 `--psrf_schedule cosine`。
省略该参数使用原版线性调度。不同调度的权重不可混用。

默认特征宽度为 64。可通过 `--psrf_width 96` 同时加宽 HIFTool 粗配准、精配准和融合分支。
该实验从头训练，默认 batch 8 的运行目录为 `comparison/PSRF-HIFTool/hiftool_w96_b8/`。
续训、诊断、Mixed 训练及测试均需保持相同宽度和 batch。省略宽度参数仍使用原版 64 的目录和权重。

```bash
python train.py --model PSRF-HIFTool --dataset Augsburg --mode registered --psrf_width 96 --device cuda:0
python diagnose_psrf_hiftool.py --dataset Augsburg --psrf_width 96 --device cuda:0
python test.py --model PSRF-HIFTool --dataset Augsburg --mode registered --psrf_width 96 --device cuda:0
```

已有同一数据集、同一 batch 的 HIFTool Registered 最佳权重时，直接运行第二阶段。

```bash
python train.py --model PSRF-HIFTool --dataset PaviaU --mode mixed --device cuda:0
python test.py --model PSRF-HIFTool --dataset PaviaU --mode mixed --device cuda:0
```

Mixed 训练默认 600 epoch，从 Registered 最佳权重初始化并重建 Adam，中断后在 Mixed 训练命令追加 `--resume auto`。
每个样本以 10% 概率保持配准，90% 概率先形变 HR-HSI 再退化，HR-MSI 保持不变。
两阶段均关闭 HIFTool 内部随机仿射，避免叠加形变。按 `warp_PSNR` 选权重，日志位于
`logs/hsi_warp_final/PaviaU/validation_history.csv`。Mixed 测试使用该阶段最佳权重，
测一次 Registered 和 10 个几何种子各 10 个形变，结果见运行目录下 `outputs/multiseed_deformation/PaviaU/` 的 `_full_scene` 子目录。
已有权重可直接复测。旧 best 由分块验证选出，复测不会重新选择历史权重。
形变强度、可视化导出和复杂度测试均对完整样本执行一次粗配准和 8 步扩散。

统一 4× 合成实验支持 `PaviaU`、`Houston13`、`Chikusei`、`CAVE`、`Botswana`、`Augsburg`。
准备好数据及传感器文件后只需更换 `--dataset`，每个数据集独立训练两阶段。此入口不适用于 Augsburg 真实 3×。

### PSRF V4 配准实验（按论文结构复现）

[psrf_v4.py](comparison/PSRF-DiffNet-V2/psrf_v4.py) 依据 Qu 等的
[PSRF-DiffNet 论文](https://doi.org/10.1109/TGRS.2025.3564055) 图 2(c)、图 3 与式（9）至（27）实现。
仅支持 Registered。使用新权重从头训练，保留原有 `PSRF` 和 `PSRF-V3` 入口。

- CRN 以 MSI 作查询、HSI 作键，从注意力矩阵回归仿射参数。
- FRFB 中的两路输入分别通过同一个 AFR，各自在 MSI 的 3×3 邻域匹配。配准后的 HSI 传入下一步，扩散分支按 DDPM 后验更新。只缓存固定的 MSI 条件。
- S²CF 将配准后的两路结果拼接，经 3×3 卷积、残差块和两层线性映射增强光谱特征。空间分支按式（23）计算 Sobel 权重，再通过引导滤波和两个残差块重建。没有额外的输出校正网络。

```bash
python train.py --model PSRF-V4 --dataset PaviaU --mode registered --device cuda:0
# 中断后续训
python train.py --model PSRF-V4 --dataset PaviaU --mode registered --device cuda:0 --resume auto
# 用验证集最佳权重独立测试
python test.py --model PSRF-V4 --dataset PaviaU --mode registered --device cuda:0
```

默认 batch 8、Adam 1e-4、L1、2000 步。若改用 `--batch_size 4`，续训和测试时也要带同一参数。
各批量的运行目录独立，默认在 `comparison/PSRF-DiffNet-V4/paper_b8/`。
以 `logs/physical/PaviaU/validation_history.csv` 的 `reg_PSNR` 比较验证结果。

复现边界：沿用仓库 PaviaU 的划分、退化、最多 800 epoch 和梯度裁剪 1，与论文的 10 万次更新不同。
为避免首步后验分母为零，β 从 1e-4 线性增至 0.02。
局部匹配前向取最大值，反向用 softmax 近似梯度。投影维度、反向采样方式和引导滤波内部实现属于复现选择，
其中引导滤波沿用公开代码的可学习实现和 V3 的确定性 PCA。逐步重采样可能累积错位，需用完整采样验证。
不能将该配置的结果标作原论文报告值。

### PSRF V3 配准实验

使用独立名称 `PSRF-V3`，现阶段仅支持 Registered。`PSRF` 仍指向 V2。
V3 与 V2 共用训练和测试入口，新增实现见 [psrf_v3.py](comparison/PSRF-DiffNet-V2/psrf_v3.py)。

先在 PaviaU 验证集检查 `reg_PSNR`，约 40 dB 是实验目标。选定配置后再进行独立测试。
根目录命令如下。

```bash
python train.py --model PSRF-V3 --dataset PaviaU --mode registered
# 中途停止后续训
python train.py --model PSRF-V3 --dataset PaviaU --mode registered --resume auto
# 评测已选定的验证集最佳权重
python test.py --model PSRF-V3 --dataset PaviaU --mode registered
```

默认 `--psrf_variant dense --batch_size 4`，使用 Adam、学习率 1e-4、L1、梯度裁剪 1、
64×64 训练块、步幅 32、800 轮，每 20 轮验证一次。验证和测试使用 128×128 图像、
完整 2000 步 DDPM，默认 β 终值 0.02。其余数据划分、物理退化、指标沿用统一协议。
PCA 对中心化后的 MSI 特征协方差做特征分解，以绝对值最大的载荷为正来固定方向，
再按原投影形式生成引导图。扩散噪声仍由种子控制。

| --psrf_variant | 设置 |
| --- | --- |
| pca | 保留 V2 的固定逐通道滤波，单独观察 PCA 修改 |
| dense | 在 pca 基础上恢复作者实现的可训练全通道 3×3 滤波，初始权重全 1 |
| noclip | dense 关闭梯度裁剪 |
| beta002 | dense 改用 β 终值 0.002，同时用加噪的双三次上采样 LR-HSI 初始化终态 |
| overlap | dense 在验证和测试时启用 32 像素重叠与 Hann 加权 |

若需要归因，按 V2 batch 1 → pca batch 1 → dense batch 1 → dense batch 4 顺序比较。
同轮数下不同 batch 的优化步数不同。beta002 联合改变噪声调度与初始化，应作为组合对照。
每组独立从头训练。对照命令示例：

```bash
python train.py --model PSRF-V3 --dataset PaviaU --mode registered --psrf_variant pca --batch_size 1
python train.py --model PSRF-V3 --dataset PaviaU --mode registered --psrf_variant dense --batch_size 1
```

训练、续训和测试请传相同的变体与批量参数。测试中的 `--batch_size` 用于定位训练权重，
实际逐图推理。默认路径位于 `comparison/PSRF-DiffNet-V3/dense_b4/`，
对应 `logs/physical/PaviaU/validation_history.csv` 和 `checkpoints/physical/PaviaU/best.pth.tar`。
日志中 `mean_grad_norm` 与 `clip_fraction` 为该轮裁剪前的平均梯度范数与触发裁剪的批次比例。
使用 `--epochs` 时指定包含已完成轮次的总轮数，使用 `--dry_run` 可核对实际路径。

### PSRF-DiffNet V2

`PSRF`、`PSRF-DiffNet` 和 `PSRF-DiffNet-V2` 均调用
[修正版](comparison/PSRF-DiffNet-V2/)。在仓库根目录依次执行

```bash
python train.py --model PSRF --dataset PaviaU --mode registered
python train.py --model PSRF --dataset PaviaU --mode mixed
python test.py --model PSRF --dataset PaviaU --mode registered
python test.py --model PSRF --dataset PaviaU --mode mixed
```

沿用 synthetic ×4 数据划分、物理退化和指标。训练使用 64×64 HR patch，
验证和测试将 128×128 输入拆成 4 个不重叠的块。V2 使用 AFR 采样符号 −1、
线性 β 从 0.0001 到 0.02、x₀ 预测和 L1 损失。每块执行完整 2000 步 DDPM，
验证和多种子测试耗时会显著增加。混合阶段默认测试为 10 个种子，每个种子每块 10 个形变。
可用 `python test.py --model PSRF --dataset PaviaU --mode mixed --dry_run` 检查命令。

V2 的权重、日志和结果分别保存在 `comparison/PSRF-DiffNet-V2/` 下的
`checkpoints`、`logs` 和 `outputs`。旧版保留在 `comparison/PSRF-DiffNet/`，
权重不兼容。首次训练从 registered 开始，mixed 自动读取第一阶段最佳权重。
同阶段续训加 `--resume auto`。此入口不包含真实 Augsburg ×3 实验。

### 主表多随机种子非配准测试（均值 ± 标准差）

使用与 `S2Diff-MH/test_multiseed_deformation.py` 相同的
`multiseed_deformation_protocol.py` 和 `fixed_deformation_protocol.py`。
入口支持通过 `--model` 与 `--dataset` 选择正式模型和数据集：

```bash
# 先检查默认checkpoint路径、协议和输出目录，不启动推理
python test_multiseed_deformation.py --model UAFL --dataset PaviaU --dry_run

# 正式主表测试：10个独立形变seed，每个seed、每个test patch取10个形变case
python test_multiseed_deformation.py --model UAFL --dataset PaviaU --device cuda:0

# 切换模型和数据集
python test_multiseed_deformation.py --model DRTNet --dataset Botswana --device cuda:0
python test_multiseed_deformation.py --model EMR-Diff --dataset Augsburg --device cuda:0
python test_multiseed_deformation.py --model CLSNet --dataset CAVE --device cuda:0
python test_multiseed_deformation.py --model PSRF-DiffNet --dataset PaviaU --device cuda:0
python test_multiseed_deformation.py --model SA-RFM --dataset PaviaU --device cuda:0
python test_multiseed_deformation.py --model PSRT --dataset PaviaU --device cuda:0
```

当前多seed模型适配器包括 `UAFL`、`EMR-Diff`、`CLSNet`、`DRTNet`、`PSRF-DiffNet`、`SA-RFM`、`PSRT`；
数据集支持 `PaviaU`、`Houston13`、`Chikusei`、`CAVE`、`Botswana`、
`Augsburg`。该入口使用各方法的 mixed checkpoint，默认形变seed为
`10001..10010`、每seed每patch 10 cases、重建随机数seed为 `1234`，
并遍历完整test split。不要把 `--max_samples` 大于0的smoke结果写入主表。

统计口径固定为：每个形变seed内先对case取均值，再对完整test split的patch
取均值；最后对10个seed的完整测试集均值计算总体均值和样本标准差
(`ddof=1`)。Registered只评估一次，不报告标准差。结果写入所选模型目录下的
`outputs/multiseed_deformation/<Dataset>/`，其中 `summary.csv` 为主表摘要，
`per_seed.csv` 为逐seed结果，`summary.json` 保存完整协议和明细。支持
`--resume_output` 续跑已完成的seed，以及 `--overwrite_output` 清除同一输出目录
中的旧seed标记后重跑。

### MoG-DCN（TIP 2021）与 ESFS（TGRS 2025）

仅参加已配准组。使用公共 ×4 数据、SRF、验证频率和评价指标。
[MoG-DCN](comparison/MoG-DCN/README.md) 保留学习式退化算子的深度展开；
[ESFS](comparison/ESFS/README.md) 保留空间和频域融合路径。
训练、测试、续训及早停参数见[使用说明](comparison/registered_fusion/README.md)。

### PSRT（TGRS 2023）Pyramid Shuffle-and-Reshuffle Transformer

官方参考结构的 2 组 Pyramid、每组 3 个 W2W Block、8/4/2 三尺度
窗口 Shuffle/Reshuffle 注意力已适配动态 HSI/MSI 通道，支持统一
64x64 训练和 128x128 推理。沿用官方 L1、AdamW 1e-4/1e-4、梯度裁剪10。
详见 [PSRT README](comparison/PSRT/README.md)。

```bash
python comparison/PSRT/smoke_test.py --device cuda:0 --full
python train.py --model PSRT --dataset PaviaU --mode registered --device cuda:0
python train.py --model PSRT --dataset PaviaU --mode mixed --device cuda:0
python test.py --model PSRT --dataset PaviaU --mode registered --device cuda:0
python test.py --model PSRT --dataset PaviaU --mode mixed --device cuda:0
```

注意：此处采用统一数据退化和训练划分，不应直接将输出指标
与作者使用的原始 HDF5 训练测试设置混作同一个实验协议。
真实 Augsburg ×3 见下方统一入口。

### SA-RFM（ICML 2026）结构感知流匹配适配

SA-RFM 已加入统一 registered/mixed 流程，并提供 64x64 前向/反向
smoke test。官方核心模型位于
`comparison/SA-RFM/upstream_sb.py`，独立适配器、实验参数和源码差异
详见 [SA-RFM README](comparison/SA-RFM/README.md)。

```bash
python comparison/SA-RFM/smoke_test.py --device cuda:0 --full
python train.py --model SA-RFM --dataset PaviaU --mode registered --device cuda:0
python train.py --model SA-RFM --dataset PaviaU --mode mixed --device cuda:0
python test.py --model SA-RFM --dataset PaviaU --mode registered --device cuda:0
python test.py --model SA-RFM --dataset PaviaU --mode mixed --device cuda:0
```

该适配器按官方实际生效的 `L_RFM + λ_otd L_OTD` 优化目标、AdamW
(1e-4, 1e-4) 和默认 1 步 Euler ODE 工作。数据划分、SRF/PSF 和形变
协议与其他模型一致。真实 Augsburg ×3 见下方统一入口。

### EMR-Diff synthetic基线的动态输入输出适配

六个synthetic x4数据集默认使用以下网络配置；EMR可通过`--hidden_channels 128`更换骨干宽度：

```text
in_channels = out_channels = HSI bands + MSI bands
model_channels = 64
architecture_id = fixed64_dynamic_io_v2
```

HSI+MSI联合状态、观测条件、多模态残差、加噪与逆扩散均在原始波段空间
计算。只有BAFUNet内部隐藏特征使用所选宽度（默认64），入口卷积接收完整状态，内部
共享1x1残差输出卷积将主输出和多尺度输出映射回完整状态维度。

这属于显式记录的跨数据集网络宽度适配，不应称为未经修改的原版网络，
也不能仅凭不同方法的base_channels相同就认定参数量或计算量相同。
此前fixed34/fixed64外部state-projection版本也在原始波段空间执行扩散；
本次将输出接口收进BAFUNet，并未把latent diffusion改回原空间扩散。

旧的 `model_channels=state_channels`、`fixed34_state_projection_v1` 与
`fixed64_state_projection_v1` synthetic权重不直接兼容新参数命名，需重新
训练，不能用于新结构的stage2初始化、续训或测试。根train.py/test.py用法
及800/600两阶段预算保持不变。真实世界Augsburg center-heldout Wald x3
也直接使用BAFUNet动态输入输出，state=246，hidden 默认64，可单独指定，架构ID为
`dynamic_io_wald_v2`。旧Wald外部head权重需重新训练，不与synthetic权重混用。

### EMR-Diff在24G显存服务器上的训练设置

EMR可选择骨干隐藏宽度128，checkpoint仍放在原来的数据集目录：

```bash
python train.py --model EMR-Diff --dataset PaviaU --mode registered --hidden_channels 128
python train.py --model EMR-Diff --dataset PaviaU --mode mixed --hidden_channels 128
```

配准阶段文件为`comparison/EMR-Diff/checkpoints/physical/PaviaU/best_base128.pth.tar`
和同目录的`last_base128.pth.tar`；混合阶段使用`checkpoints/hsi_warp_final/PaviaU/`
内的同名文件。每轮覆盖last，验证改善时覆盖best，不再生成`model_epoch_*.pth.tar`。
默认64仍使用`best.pth.tar`、`last.pth.tar`。历史编号文件不会被自动删除。
128对应`fixed128_dynamic_io_v2`，状态输入输出仍为HSI+MSI的原始通道数。
不同宽度分别记录日志和协议，不能直接把64权重续训成128；128需要新训。

128实验的续训、主表测试和固定强度测试同样传递宽度：

```bash
python train.py --model EMR-Diff --dataset PaviaU --mode registered --hidden_channels 128 --resume auto --epochs 1600
python test.py --model EMR-Diff --dataset PaviaU --mode mixed --hidden_channels 128
python test_fixed_deformation.py --model EMR-Diff --dataset PaviaU --mode mixed --hidden_channels 128
```

`auto`按所选宽度查找last，mixed初始化按所选宽度查找registered best。
显式传入`--checkpoint`测试时，也能从checkpoint元数据读取宽度并校验。
此项宽度选项用于synthetic `train.py`；真实Wald入口仍使用其独立配置。

Synthetic registered/mixed及real Wald默认batch=2，AdamW lr=1e-5。
其他方法的batch默认值仍为1。单独启动一个EMR训练任务时可以尝试batch=4，
空间充足再试8；多个数据集并发时从2起步。显存占用和加速比需要在目标GPU
测量，不能将batch=1显存直接乘batch来推算峰值。

```bash
python train.py --model EMR-Diff --dataset PaviaU --mode registered --batch_size 4
python train_real.py --model EMR-Diff --batch_size 4
```

batch增大后同epoch的优化更新次数会减少，不保证相同收敛结果。正式结果应
记录实际batch、学习率、训练epoch和优化更新次数；800/600仍是epoch预算。
根入口不会自动缩放学习率，也不会默认打开AMP改变当前数值行为。

CAVE的解码场景缓存在CPU内存中保留全部32个固定场景，按需加载，避免
随机训练patch跨16个场景时反复淘汰、重读31张PNG。启动日志显示
`[CAVE cache] max_scenes=32 location=CPU loading=lazy`。float32立方体缓存中，
16个训练场景加4个验证场景约620MiB，全部32个约992MiB；这是每个进程的
缓存数据量，不含其他CPU内存或GPU显存。像素读取、归一化、增强和数据
划分保持原处理方式。第一次解码场景仍需时间，预热后再测吞吐量；正在
运行的Python进程不会因git pull自动更新，需在新启动的进程中使用。

所有现有及后续新增方法的两个synthetic训练阶段共用以下验证频率：

| Dataset | Validation interval (epochs) |
|---|---:|
| PaviaU | 20 |
| Houston13 | 10 |
| Chikusei | 5 |
| CAVE | 5 |
| Botswana | 20 |
| Augsburg synthetic | 10 |

真实世界Wald仍每5epoch验证，以ref_sam选择best，评估batch=1。

### 两阶段冻结训练协议

#### Stage 1：registered

```text
epochs = 800
LR-HSI = P0(X)
HR-MSI = R0(X)
GT-HSI = X

image_size = 128
train patch = 64
stride = 32
scale = x4

degradation = physical
MTF@Nyquist = 0.2
PSF truncate = 3.0

optimizer = AdamW
lr = 1e-5
weight decay = 5e-5
batch size = 1 (other methods); EMR-Diff default = 2
```

Stage 1固定训练满800 epoch。正式根入口通过极大的early-stop patience避免
原方法自己的默认早停提前终止。best checkpoint仍由独立validation选择。

#### Stage 2：mixed

Stage 2从同一模型、同一数据集Stage 1的 `best.pth.tar` 初始化。
只加载**模型权重**，AdamW重新初始化，训练600 epoch。

每个训练样本按以下固定概率生成LR-HSI观测：

```text
10%:
  identity
  dx = 0
  dy = 0
  rotation = 0
  local = 0
  LR-HSI = P0(X)

90%:
  deformed
  dx, dy ~ U(-4, 4) HR pixels, independently
  rotation ~ U(-2, 2) degrees
  local amplitude proposal ~ U(0, 4) HR pixels
  5x5 control grid
  cubic B-spline dense local field
  min Jacobian >= 0.5
  LR-HSI = P0(W_phi(X))
```

在两种分支中：

```text
GT-HSI = X
HR-MSI = R0(X)
```

即只改变HSI观测几何，HR-MSI始终保持可靠坐标系。local amplitude的
`U(0,4)` 是采样proposal；为满足 `min Jacobian >= 0.5`，
最终接受样本是该proposal在非折叠约束下的条件分布。

Stage 2其余固定设置：

```text
epochs = 600
optimizer = AdamW
lr = 1e-5
weight decay = 5e-5
batch size = 1 (other methods); EMR-Diff default = 2

validation:
  Registered + Warp
  warped validation cases = 5
  best checkpoint monitor = Warp PSNR

final test:
  registered checkpoint -> Registered
  mixed checkpoint -> Registered + Warp
  warped test geometry seeds = 10
  warped cases per patch per geometry seed = 10
  report Warp mean +/- sample std of 10 full-test-set seed means
```

Warp validation/test使用相同的几何范围：
`dx,dy~U(-4,4)`、`rotation~U(-2,2)`、
`local amplitude proposal~U(0,4)`、`min Jacobian>=0.5`。

### 最简运行方式

以Chikusei为例：

```bash
# UAFL
python train.py --model UAFL --dataset Chikusei --mode registered
python train.py --model UAFL --dataset Chikusei --mode mixed
python test.py  --model UAFL --dataset Chikusei --mode registered
python test.py  --model UAFL --dataset Chikusei --mode mixed

# EMR-Diff
python train.py --model EMR-Diff --dataset Chikusei --mode registered
python train.py --model EMR-Diff --dataset Chikusei --mode mixed
python test.py  --model EMR-Diff --dataset Chikusei --mode registered
python test.py  --model EMR-Diff --dataset Chikusei --mode mixed
```

EMR-Diff mixed训练会逐epoch显示进度条、iter/s、平均loss和累计registered占比。
mixed测试中的`REGISTERED`/`WARP`两行使用同一个stage-2混合训练权重；
它们表示两种输入条件，不是两套训练权重。测试会打印checkpoint的训练阶段，
并在JSON中记录实际patch数、权重阶段、形变种子、逐case形变与输入校验信息。

统一测试目前显式使用局部幅度proposal `U(0,4)` HR像素，再施加min Jacobian约束。
S2Diff-MH的`cdrdi_geometry.sample_synthetic_geometry`旧默认是
`U(0.65,1.0)*max_local_px`，当max_local_px=4时为2.6到4 HR像素；
两者不能只凭相同seed和相同最大幅度就视为同一测试。
这次新主表入口已将两个仓库统一为`multiseed_deformation_protocol.py`：
CPU/float32生成10个形变种子，每个种子每个patch独立生成10个case。
旧各模型`test_hsi_deformed.py`仍重置generator并重复同一组case，
只用于复现旧结果；可通过根入口`--legacy_single_seed`调用。
`local_max_hr_px`是局部场的最大位移，不是平移、旋转、局部场合成后的总位移。
RMSE的raw值可直接与[0,1]域结果比较；终端另显示的RMSE_x255只是乘255的数值。
当前SSIM为全局统计简化实现，不能直接与滑动窗口SSIM混用。

换数据集时只修改 `--dataset`；换模型只修改 `--model`；
切换配准/混合训练只修改 `--mode`。

统一入口仍将checkpoint保存在各自方法目录：

```text
Stage 1:
comparison/<Method>/checkpoints/physical/<Dataset>/best.pth.tar

Stage 2:
comparison/<Method>/checkpoints/hsi_warp_final/<Dataset>/best.pth.tar
```

日志与输出也继续保留在各模型自己的 `logs/` 和 `outputs/` 下，
不会把不同模型产物混到仓库根目录。

### UAFL历史结果例外

**现有UAFL mixed checkpoint是在本次10%/90%统一协议确定之前训练完成的。**
旧版 `comparison/UAFL/train_hsi_deformed.py` 实际为deformed-only
stage 2，没有显式的10% identity Bernoulli分支。由于实验时间限制，
这些已经训练完成的UAFL权重本轮不要求重新训练。

必须保持以下标注：

```text
legacy UAFL mixed checkpoint:
  historical exception
  stage-2 training != formal 10% identity / 90% deformed protocol
```

测试脚本会在检测到旧checkpoint缺少 `registered_probability` 字段时
打印警告，且不会把该权重重新标记成10/90训练结果。

**从本次提交之后新训练或重跑的UAFL以及所有后续对比模型，一律使用
根目录统一入口和10% identity / 90% deformed协议。**


高光谱图像超分辨率（HSI-MSI Fusion）公共数据协议与对比实验仓库。所有正式对比方法统一放在 `comparison/` 下，并共享同一套数据、SRF、退化算子、空间划分和评价指标。

## 对比实验目录

```text
comparison/<Method>/
```

所有方法统一直接在 `main` 分支维护，不通过额外分支隔离不同对比实验。

## 新增对比模型的统一接入规范

根目录的统一训练/测试入口通过 `experiment_protocol.py` 中的
`ModelAdapter` 注册表定位模型实现。后续新增一个对比模型时，
训练与配准测试在这里注册，日常训练/测试命令不再改变。
新主表mixed测试与固定强度测试还共用`test_fixed_deformation.MODEL_BUILDERS`，
新增模型需提供一次返回`test_set, predict, degrade, device, metadata`的builder；
几何、遍历和统计逻辑无需复制。

验证周期集中保存在 `DATASET_VALIDATION_INTERVAL`，registered与mixed
均通过 `--validation_interval` 注入。新增方法自动继承六个数据集的周期，
无需增加模型专属分支。两个训练adapter必须接收并实际使用这个参数，
不得在内部用固定20/100epoch覆盖；运行日志应记录最终采用的验证周期。
此规则适用于synthetic x4，真实世界Augsburg Wald保留独立每5epoch验证。

当前适配器字段为：

```python
ModelAdapter(
    canonical="NewModel",
    folder="NewModel",

    # 六个 synthetic x4 数据集
    registered_train="comparison/NewModel/train_registered.py",
    mixed_train="comparison/NewModel/train_mixed.py",
    test_script="comparison/NewModel/test.py",

    # 真实世界 Augsburg-2 center-heldout Wald x3
    real_train="comparison/NewModel/train_augsburg2_wald.py",
    real_infer="comparison/NewModel/infer_augsburg2_wald.py",
)
```

其中 synthetic x4 的3个核心adapter必须分别实现：

```text
registered_train adapter
  -> Stage 1 registered-only training

mixed_train adapter
  -> Stage 2 10% identity / 90% deformed training

test_script adapter
  -> registered checkpoint: Registered test
  -> legacy mixed checkpoint evaluation (optional)

shared MODEL_BUILDERS adapter
  -> mixed checkpoint: Registered once + Warp 10 seeds x 10 cases
  -> fixed-strength robustness test
```

如果该方法还参加真实世界Augsburg实验，再补：

```text
real_train adapter
  -> center-heldout Wald x3 train + reduced-resolution reference test

real_infer adapter
  -> native 10m heldout ROI inference + QNR
```

接入完成后，用户侧仍然只修改模型名、数据集名和训练模式：

```bash
python train.py --model NewModel --dataset Chikusei --mode registered
python train.py --model NewModel --dataset Chikusei --mode mixed
python test.py  --model NewModel --dataset Chikusei --mode mixed
```

真实世界Augsburg则只修改模型名：

```bash
python train_real.py --model NewModel
python test_real.py  --model NewModel
```

模型自己的checkpoint、log和output始终保存在
`comparison/<Method>/` 内，不写到统一入口所在的仓库根目录。

## 真实世界 Augsburg-2 独立统一入口

按 S2Diff-MH 的 Region 2 **中心留出 Wald ×3** 协议，逐个训练、自动发现本地
Wald 权重并批量测试。CNMF、HySure 直接在 CPU 求解；其余方法先训练。

```bash
python train_real.py --model ESFS --device cuda:0
python train_real.py --model EMR-Diff --base_channels 128 --device cuda:0
python test_real.py --model all --device cuda:0
```

批测只在未训练的 144×144 中心 ROI 上计算 QNR / Dlambda / Ds，统一保存
重建 NPY、GeoTIFF 和指标汇总。合成 ×4 的 `train.py/test.py --dataset Augsburg`
是另一套协议。数据准备、模型适配、权重目录与批测参数见
[真实 Augsburg 使用说明](comparison/real_augsburg/README.md)。

## 所有对比实验固定协议

### 1. 超分尺度

```text
scale factor = x4
```

### 2. LR-HSI 双退化模式

#### 常规退化

```text
degradation_mode = gaussian_bicubic
Gaussian kernel = 5x5
sigma = 2.0
bicubic downsampling x4
```

#### 物理退化

```text
degradation_mode = physical
MTF at LR Nyquist = 0.2
MTF -> Gaussian optical PSF
detector pixel-area integration
stride sampling x4
PSF truncate = 3.0
```

所有新增对比方法都必须支持这两个模式，并复用仓库根目录公共实现。

### 3. HR-MSI 传感器协议

| Dataset | MSI simulation | Channels |
|---|---|---:|
| PaviaU | IKONOS Blue / Green / Red / NIR SRF | 4 |
| Houston13 | WorldView-2 all8 SRF | 8 |
| Chikusei | WorldView-2 all8 SRF | 8 |
| CAVE | Nikon D700 RGB SRF | 3 |
| Botswana | EO-1 ALI multispectral SRF (MS-1p/PAN excluded) | 8 |
| Augsburg | Sentinel-2A B2/B3/B4/B8 SRF V4.0 | 4 |

SRF曲线和波长资源与 `S2Diff-MH` 字节级同步，来源记录在
`data/srf/SOURCES.md`。Augsburg 242个EnMAP波长直接读取MDAS的
`band_242_meta_info.hdr`。

### 4. Train / validation / test 数据协议

所有正式对比方法必须与 `S2Diff-MH/data/splits/*.json` 使用完全相同的
split。不同数据集不再强行套用同一个center-128模板：

| Dataset | Train | Validation | Final test |
|---|---|---|---|
| PaviaU | 64x64 / stride32，排除val/test | top-left 128x128 | center 128x128 |
| Houston13 | 64x64 / stride32，排除val/test | top-left 128x128 | center 128x128 |
| Chikusei | center-crop 2304x2048；rows 256:2304，64x64/stride32 | rows 128:256，16个128x128 | rows 0:128，16个128x128 |
| CAVE | 固定16 scenes，64x64/stride32 | 固定4个完整512x512 scenes | 固定12个完整512x512 scenes |
| Botswana | 64x64 / stride32，排除val/test | top-left 128x128 | center 128x128 |
| Augsburg synthetic x4 | MDAS官方deep_train区域，64x64/stride32 | MDAS官方deep_valid区域 | MDAS官方sub_area_1区域 |

公共 `data_loader.py` 已实现以上协议并提供独立
`build_train_val_test_loaders()`。最终test严禁参与best epoch选择、调参或
early stopping。机器可读协议位于 `data/splits/`，两仓库内容保持同步。

### 5. Early stopping 与验证频率

默认早停规则：

```text
monitor = PSNR
min_delta = 0.02 dB
patience = 2 validation evaluations
eval_seed = 1234
```

所有方法的registered和mixed阶段均由根入口注入以下验证周期：

| Dataset | Validation interval | Max additional epochs after best under patience=2 |
|---|---:|---:|
| PaviaU | 20 | 40 |
| Houston13 | 10 | 20 |
| Chikusei | 5 | 10 |
| CAVE | 5 | 10 |
| Botswana | 20 | 40 |
| Augsburg synthetic | 10 | 20 |

这样 PaviaU 这种较小数据集不会在明显收敛后继续空跑很久，Chikusei 这种单 epoch 成本较高的数据集也能在接近收敛后快速触发验证和早停。

新最佳模型统一保存为：

```text
best.pth.tar
```

正式测试优先使用 `best.pth.tar`，而不是训练停止时最后一个 epoch 的权重。

### 6. 评价指标

```text
PSNR / RMSE / SAM / ERGAS / SSIM / CC
```

## 双退化模式实验产物隔离

```text
comparison/<Method>/checkpoints/<degradation_mode>/<Dataset>/
comparison/<Method>/logs/<degradation_mode>/<Dataset>/
comparison/<Method>/outputs/<degradation_mode>/<Dataset>/
```

## MAT文件读取失败的检查

公共读取器支持classic MAT和MATLAB v7.3/HDF5，并递归查找group、struct、
cell中的数值三维数组。v7.3数值数组按MATLAB存储规则恢复全部3个轴，
普通HDF5则保留空间轴顺序。Chikusei读取时核验128个光谱波段。

如果出现 `No valid 3-D HSI array found`，先检查变量元数据：

```bash
python inspect_mat.py data/raw/Chikusei.mat
```

此命令只读变量名、尺寸、类型和MATLAB类型标记，不加载完整高光谱立方体。
读取失败信息也会列出找到的变量尺寸及后端异常；成功时会打印所选变量路径、
存储尺寸和恢复后的HWC尺寸。正式Chikusei原始数据为2517x2335x128，
训练协议中的中心裁剪仍为2304x2048x128。

二维ground-truth标签图、像素展平矩阵及损坏文件不能直接用于训练。
读取器不会猜测二维数组的空间布局并自动reshape；请使用完整高光谱数据文件，
或根据明确的原始尺寸和展平顺序另行转换。这是所有对比方法共享的读取修复，
不改变空间划分、SRF、退化模式或模型训练设置。

## 公共组件

| 文件/目录 | 说明 |
|---|---|
| `config.py` | 公共数据、SRF 与退化模式配置 |
| `data_loader.py` | 公共 HSI 数据读取、train/validation/test 空间划分、patch 构建和观测生成 |
| `inspect_mat.py` | 仅查看MAT/HDF5变量元数据，不加载完整HSI |
| `degradations/` | `gaussian_bicubic` 与 `physical` 公共退化算子 |
| `metrics.py` | PSNR / RMSE / SAM / ERGAS / SSIM / CC |
| `srf_utils.py` | SRF 加载、插值、权重构建和 HSI→MSI |
| `comparison/` | 所有独立对比方法 |

## 扩展原则

- 新增方法放在 `comparison/<Method>/`。
- 所有方法必须支持 `gaussian_bicubic` 与 `physical` 两种 LR-HSI 退化。
- PaviaU固定IKONOS 4通道；Houston13/Chikusei固定WV2 8通道；CAVE固定Nikon D700 3通道；Botswana固定EO-1 ALI 8通道；Augsburg固定S2A B2/B3/B4/B8 4通道。
- 训练 patch 必须避开验证区与最终测试区。
- Early stopping 只能使用独立验证区，禁止使用最终测试指标选择 epoch。
- 同一数据集的对比方法尽量统一使用 PaviaU=20、Houston13=10、Chikusei=5 的验证间隔。
- 正式测试优先采用验证阶段选出的 best checkpoint。


## 新增数据集下载地址与本地目录

- CAVE官方Columbia数据库：
  https://cave.cs.columbia.edu/repository/Multispectral
- Botswana Hyperion（UPV/EHU公开MATLAB数据）：
  http://www.ehu.eus/ccwintco/uploads/7/72/Botswana.mat
- Augsburg MDAS官方数据DOI：
  https://doi.org/10.14459/2022mp1657312
  （landing page: https://mediatum.ub.tum.de/1657312）

推荐本地结构：

```text
data/raw/Botswana.mat
data/raw/CAVE/<32 scene folders>/
data/raw/Augsburg/Augsburg_data_4_publication/
```

CAVE官方16-bit PNG读取需要`Pillow`；Augsburg多波段TIFF读取需要`tifffile`。
原始数据不提交到仓库，SRF/波长/划分manifest已提交并冻结。

## Verified data protocol (2026-09-27)

The audit is executable: `python check_data_protocol.py --data-root /path/to/data/raw --output audit.json`.
Run it in each repository with the same raw data root; add `--compare /path/to/S2Diff-MH-audit.json`
on the comparison run. Install the repository requirements plus `rasterio` for geographic checks.
It reads every CAVE scene, all nine official Augsburg SR TIFFs, all split coordinates,
and every validation/test sample. It checks SRF weights, finite values, shapes, geographic/scene
separation, and compares resource hashes, coordinates and sampled returned tensors across repositories.
Training samples overlap within the training split by design; cross-split overlap is zero.

| Dataset | Raw H x W x bands | Prepared H x W x bands | Train / validation / test samples | MSI channels |
|---|---|---|---|---|
| PaviaU | 610 x 340 x 103 | 608 x 340 x 103 | 110 / 1 / 1 | 4 |
| Houston13 | 349 x 1905 x 144 | 348 x 1904 x 144 | 470 / 1 / 1 | 8 |
| Chikusei | 2517 x 2335 x 128 | 2304 x 2048 x 128 | 3969 / 16 / 16 | 8 |
| CAVE | 32 scenes, each 512 x 512 x 31 | unchanged | 3600 / 4 / 12 (16 / 4 / 12 scenes) | 3 |
| Botswana | 1476 x 256 x 145 | unchanged | 269 / 1 / 1 | 8 |
| Augsburg synthetic x4 | train 540 x 1371 x 242; validation 300 x 639 x 242; test 300 x 360 x 242 | no full-cube crop; fixed tiles | 615 / 8 / 4 | 4 |

Counts use train patch=64, stride=32, evaluation patch=128, scale=4; CAVE evaluates full scenes.
Single-scene center rectangles refer to the scale-trimmed image, using zero-based half-open coordinates:
PaviaU `[240:368,106:234]`, Houston13 `[110:238,888:1016]`, Botswana `[674:802,64:192]`.
Their validation rectangle is `[0:128,0:128]`. Normalization remains the existing full-scene
min/max convention; disjoint samples do not imply training-only normalization statistics.

Chikusei MATLAB v7.3 dimensions are reversed on disk. The loader now restores `(H,W,C)`
using the MATLAB attribute, then center-crops the **raw** scene at origin `(106,143)`.
No preliminary scale trim is performed for Chikusei. Old results from the transposed HDF5
fallback or previous crop are a different protocol and must be rerun for a fair comparison.

CAVE `watercolors` is an official 8-bit RGBA exception: all 31 local PNGs were checked
byte-for-byte against the [Columbia ZIP](https://www.cs.columbia.edu/CAVE/databases/multispectral/zip/watercolors_ms.zip).
RGB components must be identical and alpha opaque; the scalar band is divided by 255.
Other local scenes are 16-bit grayscale and divided by 65535. No color averaging or alpha-as-spectrum is used.

Augsburg's 242-band metadata contains a VNIR/SWIR wavelength overlap (985 -> 905 nm).
For synthetic SRF quadrature, cell widths are computed on sorted unique centres and divided
among duplicate-centre bands, then mapped back to the original cube order. This is an explicit
centre-sampling approximation, not recovery of the complete HySpex-to-Sentinel instrument simulation.
Positive widths and row-sum checks alone are insufficient without this overlap handling.
Bundled sensor paths are resolved relative to the repository rather than the launch directory.

The three official Augsburg footprints are disjoint in EPSG:32632. Existing synthetic x4 evaluation
uses only complete 128 tiles: validation covers 256 x 512 of 300 x 639, and test covers 256 x 256
of 300 x 360 (65,536 / 108,000 pixels). Discarded border pixels are not evaluated. This is **not**
the full-region official MDAS x3 benchmark. See `AUGSBURG_REAL_WORLD_PROTOCOL.md` for the proposed
x3 full-region and real-MSI experiments; those experiments have not been run by the data audit.

Use the same degradation settings explicitly in both repositories: Both repositories and EMR-Diff now default to physical;
older comparison versions defaulted to gaussian_bicubic. Matching splits/SRF does not
make those two different observation operators equivalent. Formal comparisons must pass
`--degradation_mode physical --scale_ratio 4` (or the same explicitly selected alternative) to all methods.
New dataset choices are enabled in generic training entry points; this audit validates data pipelines,
not the memory requirements or accuracy of every model on full 512 x 512 CAVE evaluation images.

Multi-sample evaluation: the S2Diff-MH CDRDI/GIGI training evaluators now aggregate every
held-out sample (macro mean; minimum Jacobian retains the worst case). Previously they silently
used only the first validation/test patch. The legacy standalone CDRDI final-test diagnostic
and HSIFN misalignment visualization now reject multi-sample splits rather than report partial
results as full benchmarks. Model-specific visualization extensions remain separate work.

### 六档固定形变强度测试

运行 `python test_fixed_deformation.py --model EMR-Diff --dataset CAVE --mode mixed`，
对全部test patch分别测试固定的6档平移/旋转和范围内随机局部形变。
默认每张图每档10个局部场，输出逐档JSON及6行指标CSV；也支持UAFL。
完整协议、S2Diff-MH对应命令和参数见 [FIXED_DEFORMATION_TESTS.md](FIXED_DEFORMATION_TESTS.md)。

### 延长训练与续训

根入口新增`--epochs`（总目标轮数）和`--resume`（checkpoint路径或`auto`）。
不传参数时，原registered=800、mixed=600及各数据集验证周期保持原值。

PaviaU的EMR-Diff配准训练完成800轮后，继续到总计1600轮：

```bash
python train.py --model EMR-Diff --dataset PaviaU --mode registered \
  --resume auto --epochs 1600
```

`auto`优先使用对应模型/数据集/阶段目录的`last.pth.tar`；
旧版EMR配准训练没有last文件时，使用编号最大的`model_epoch_*.pth.tar`。
旧版800轮结果即`comparison/EMR-Diff/checkpoints/physical/PaviaU/model_epoch_800.pth.tar`。
也可将`--resume auto`换为这个明确路径。不会自动改用更早的best权重。
`--epochs 1600`表示训练到1600轮，不是再增加1600轮。

EMR配准续训恢复模型、optimizer、已完成epoch和历史best分数；
optimizer中的学习率及动量一起恢复。PaviaU仍每20轮验证，best只在验证改善时更新，
日志继续追加801、802…；每轮覆盖last，验证改善时覆盖best，不再生成编号checkpoint。
新checkpoint还保存早停计数、best epoch、退化配置及随机数状态。
旧checkpoint没有记录随机数状态和早停计数时，恢复其已有内容；
旧随机流不能逐步复现，早停计数从0开始，历史best分数保留。
相同配置下新checkpoint的中断恢复路径已与连续训练逐步更新核对一致。

EMR混合阶段也可通过根入口传递其原有resume功能：

```bash
python train.py --model EMR-Diff --dataset PaviaU --mode mixed \
  --resume auto --epochs 1200
```

这会恢复stage-2自己的模型和optimizer；不能将stage-1权重作为stage-2的resume。
普通新建mixed训练仍通过原来的stage-1初始化逻辑启动。

## CLSNet 对比方法

已接入官方[CLSNet](https://github.com/HengYang01/CLSNet)的适配实现，
代码与说明见[comparison/CLSNet](comparison/CLSNet/README.md)。
沿用共享六数据集synthetic两阶段协议、固定形变测试和真实Augsburg-2 Wald入口。
按数据集设置hidden width/注意力头数：PaviaU=120/4，Houston13=150/5，Chikusei=150/5，
CAVE=62/2，Botswana=150/5，Augsburg synthetic与真实Wald=270/9。
CAVE、Houston13保留官方对应骨干配置；其余为明确记录的跨数据集适配。
最近邻上采样适配为4×/3×。本版结构ID为`clsnet_dataset_profiles_v2`，需使用本版新训练权重。
保留L1损失，优化器采用本仓库共享AdamW配置，batch采用通用默认值1。

```bash
python train.py --model CLSNet --dataset PaviaU --mode registered
python train.py --model CLSNet --dataset PaviaU --mode mixed
python test.py --model CLSNet --dataset PaviaU --mode mixed
python test_fixed_deformation.py --model CLSNet --dataset PaviaU --mode mixed
python train_real.py --model CLSNet
python test_real.py --model CLSNet
```

## 主表10×10形变测试与mean±std

`python test.py --model <Method> --dataset <Dataset> --mode mixed`默认使用
新共享协议，Registered单独评估1次，Warp使用10个测试形变种子×每种子每patch 10个case。
先得到每个种子的完整测试集均值，再对10个均值计算mean与样本std（ddof=1）。
模型权重固定，std不表示10次训练的波动。
两个仓库的形变/指标/统计模块逐字相同，支持逐种子保存和`--resume_output`续跑。
命令、输出和新旧协议差异见 [MULTISEED_MAIN_TABLE_TEST.md](MULTISEED_MAIN_TABLE_TEST.md)。

## 训练进度条重复换行

CLSNet、DRTNet与EMR-Diff的tqdm显示采用动态终端宽度、1秒刷新间隔；
每个batch更新postfix时使用`refresh=False`，由迭代器统一决定何时绘制。
旧版强制postfix刷新可与迭代刷新叠加，使同一个batch计数显示两次；
终端缩窄或IDE分屏后，缓存的旧行宽还可能导致换行，回车无法覆盖上一行。
这些重复状态行不表示训练batch被重新执行。

重定向到文件、pipe或非TTY的IDE输出窗口时，自动关闭覆盖式进度条；
CLSNet/DRTNet每个epoch仍输出一条loss和identity摘要，EMR-Diff保留原epoch摘要。
EMR-Diff逐patch评价信息通过`tqdm.write`输出，避免打断活动状态行。
本项修复只改变显示与日志，不改变模型、优化器、训练协议和checkpoint兼容性。
已启动的Python进程不会热更新；更新后在下次启动或正常断点续训时生效。

回归检查（无需GPU与数据集）：

```bash
python -m pytest -q tests/test_training_progress.py tests/test_emr_training_protocol.py
```


## NonRegSRNet逐观测对自监督对比

已接入官方NonRegSRNet（TGRS 2022），说明与命令见
[comparison/NonRegSRNet](comparison/NonRegSRNet/README.md)。
该方法保留官方逐HSI/MSI观测对优化机制，无需Registered→Mixed数据集预训练checkpoint。
测试时仅用观测进行固定预算自监督优化，GT只评分；每个形变case独立拟合。
共享6数据集划分、SRF、physical x4退化、固定强度和多seed主表评价。

```bash
python test.py --model NonRegSRNet --dataset PaviaU --mode registered
python test.py --model NonRegSRNet --dataset PaviaU --mode mixed
python test_fixed_deformation.py --model NonRegSRNet --dataset PaviaU --mode mixed
```

默认每观测对10000次Adam更新。环境检查可用
`python comparison/NonRegSRNet/smoke_test.py --device cpu`；
缩短预算的`--nonreg_iterations 2`只用于smoke，不作为正式结果。

## PMI-RFCoNet (TGRS 2024)

Added the released three-level registration/fusion network under
[comparison/PMI-RFCoNet](comparison/PMI-RFCoNet/README.md).
It uses dataset-level supervised training and fixed-checkpoint forward inference;
there is no observation-wise test-time optimization. All six synthetic x4 datasets
share the existing split, physical degradation, SRF and geometry protocol.
The released train configuration is retained: mid_channels=64, num_fc=4,
Adam lr=1e-3, mean L1 and MultiStepLR milestones 50/150/300 (gamma=0.1).

```bash
python comparison/PMI-RFCoNet/smoke_test.py --device cuda:0 --full
python train.py --model PMI-RFCoNet --dataset PaviaU --mode registered
python train.py --model PMI-RFCoNet --dataset PaviaU --mode mixed
python test.py --model PMI-RFCoNet --dataset PaviaU --mode registered
python test.py --model PMI-RFCoNet --dataset PaviaU --mode mixed
```

The common 800/600 stage budgets and batch1/patch64 replace the upstream
single-stage 500 epochs and batch4/patch160. Mixed initializes from Registered best;
testing restores architecture from checkpoint metadata. Official test/demo width128
conflicts with its train width64, so the adapter consistently follows train width64.
Real Augsburg Wald x3 is outside this fixed-x4 implementation.

## CNMF / HySure — Registered-only classical baselines

Two CPU numerical fusion methods are available without pretrained checkpoints:
[CNMF](comparison/CNMF/README.md) ports the author's released update routines;
[HySure](comparison/HySure/README.md) implements the original subspace/VTV objective
with an SVD basis and SALSA/ADMM. Both use the known common sensor SRF and exact
physical operator, including its nonperiodic boundary handling. HySure's spatial
normal equation uses conjugate gradients to match that common operator.

```bash
python -m pip install -r comparison/CNMF/requirements.txt
python test.py --model CNMF --dataset PaviaU --mode registered --device cpu
python test.py --model HySure --dataset PaviaU --mode registered --device cpu
```

Use the same commands for all six synthetic datasets by changing --dataset.
No train.py stage or Mixed/Warp evaluation is required or enabled for these methods.
Each registered patch is solved once; output under comparison/<method>/outputs/registered/<Dataset>
contains summary.json, summary.csv and per_sample_metrics.csv, including numerical
settings and solve times. HySure is explicitly the known-operator SVD variant;
it does not silently use the blind/VCA demo or a mismatched FFT blur model.
