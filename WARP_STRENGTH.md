# 非配准方法：形变强度实验

在 `comparison_experiments` 中运行：

```bash
python test_warp_strength.py --device cuda:0 --resume
```

默认仅测试 PaviaU 的完整正式测试集，以及 M2DTN、PMI-RFCoNet、
MoE-PNP、SA-RFM、UAFL、PSRF-HIFTool、ours。PSRF-HIFTool 和 ours 默认使用下文的主表 10×10 协议，其余方法沿用共享观测协议。每个方法只读取一组混合训练权重，
五档测试不重新训练。共同父目录的归档路径沿用可视化脚本：
`模型权重/<方法>-checkpoints/hsi_warp_final/<数据集>/best.pth.tar`。
ours 沿用 `S2Diff-MH-checkpoints`（也接受 `ours-checkpoints`）及
`--ours_config` 的 dataset/unregistered 配置，详见 [权重配置](PAPER_VISUALIZATION.md)。

| 强度系数 | 平移最大幅度（HR 像素，每轴） | 旋转最大幅度 | 局部形变峰值上限（HR 像素） |
| --- | --- | --- | --- |
| 0 | 0 | 0° | 0 |
| 0.25 | 1 | 0.5° | 1 |
| 0.50 | 2 | 1° | 2 |
| 0.75 | 3 | 1.5° | 3 |
| 1.00 | 4 | 2° | 4 |

## 共享观测协议（PSRF 和 Ours 可分别用 --psrf_protocol paired 和 --ours_protocol paired 选用）

dx、dy 和角度在相应正负范围随机采样；局部形变为零均值 5×5 控制网格
生成的三次 B 样条场，幅度从 [0,上限] 提议，筛选局部最小 Jacobian ≥0.5
的形变。每个块、每个随机组先生成 1.0 档形变，再用相同基础形变缩放出
其余四档，保证各档都符合 Jacobian 约束。所有方法读取逐字节相同的观测。
随机数流固定在 CPU，模型随机数和 GPU 不影响输入。0 档直接读取原始
registered LR-HSI，避免零形变重采样产生插值误差。

HSI 观测由 `P0(W_phi(GT))` 生成，采用物理 ×4、MTF=0.2、PSF truncate=3；
GT 和 HR-MSI 保持参考坐标，模型只能访问两份观测。测试模型的训练时
几何上限始终保持 4/2/4。ours 在全部五档都运行完整几何估计、扩散及
Refiner，不依据真实强度绕过几何估计。

每档默认每块 10 组随机形变，使用 PaviaU 正式中心 128×128 测试块。
先对每个随机组遍历测试集取块均值，
再报告 10 组的均值和总体标准差。0 档重复的观测相同，但为随机推理模型
保留相同的 10 组重建随机种子。确定性模型在 0 档标准差应为 0。
全部方法共用 `fixed_deformation_protocol.calc_metrics`，与现有 S2 正式
测试口径一致：PSNR/RMSE/SAM 使用 [0,1] 裁剪，SSIM/ERGAS/CC 使用原始
预测，SSIM 为全局统计版本。

统一表格：`outputs/warp_strength/summary.csv`，一行对应一个数据集、方法、
强度，默认共 7 个方法×5 档强度=35 行。包含 PSNR、SAM、RMSE、ERGAS、SSIM、CC
及各自标准差、样本数、随机种子、权重路径及哈希、输入哈希、状态及错误。
失败行不填虚假指标，其余方法继续测试。日志位于 `logs/<数据集>/<方法>.log`，
每档 JSON 位于 `results/<数据集>/<方法>/`。

```bash
# 只看权重规划，不跑推理
python test_warp_strength.py --datasets PaviaU --dry_run

# 运行 PaviaU，全部非配准方法及 ours
python test_warp_strength.py --datasets PaviaU --device cuda:0 --resume

# 重试单个方法；汇总表保留未选择方法已经得到的行
python test_warp_strength.py --datasets PaviaU --methods SA-RFM --device cuda:0 --resume
```

`--resume` 按每个强度完成的 JSON 跳过，输入哈希、权重哈希、推理随机种子
或模型配置改变时拒绝复用。共享输入每次从原始数据生成，以核对数据是否变化；
每次只临时缓存一个数据集的观测，完成该数据集后自动释放缓存。
可用 `--data_root`、`--weights_root`、`--s2diff_root` 指定服务器路径，
`--checkpoint 方法:数据集=/path/to/weights` 覆盖单个比较方法的权重，
`--training_srf 方法:数据集=/path/to/matrix.npy` 核对旧版 SRF。
修改 cases/seed/eval_seed 时请使用新输出目录，避免混用不同实验设置。

## 只补测 PSRF-HIFTool

```bash
python test_warp_strength.py --datasets PaviaU --methods PSRF-HIFTool --device cuda:0 --resume
```

同时测 CAVE 时改用 `--datasets PaviaU CAVE`。优先读取
`comparison/PSRF-HIFTool/hiftool_b8/checkpoints/hsi_warp_final/<数据集>/best.pth.tar`，
也支持 `--weights_root` 下的 `hiftool_b8/checkpoints/hsi_warp_final/<数据集>/best.pth.tar`。
五档都用同一份 mixed 权重（宽度 64、linear、8 步），每个测试块整块推理。
默认 `--psrf_protocol main_table`，与 `test.py --model PSRF-HIFTool --mode mixed` 使用同一模型构建器和主表评估函数。
比较时须保持 checkpoint、数据、设备、软件环境、seed 和 eval_seed 一致。

- 0 档直接对 GT 执行 P0，每块仅重建一次（case 0），对应 FINAL_REGISTERED，标准差留空。
- 1 档使用主表的 10001–10010 共 10 个几何种子，每个种子每块 10 个 case，对应 FINAL_WARP_MEAN_STD。
- 0.25、0.50、0.75 档缩放 1 档已接受的平移、角度和局部场，每块各 100 次。所有非零档使用主表重建种子，先平均每块的 case，再平均测试块，最后计算 10 个种子均值的平均值与样本标准差（ddof=1）。
- CSV 的 cases_per_patch 是每块总次数（1 或 100），--cases 固定为每个种子 10 次。端点详细记录在 results/<数据集>/PSRF-HIFTool/main_table_10x10/summary.json。--resume 按种子续跑，不复用原来的 10 次结果。
- 除 PSRF 和 Ours 外的五个方法默认仍为每块 10 次，不可声称七个方法共用逐例相同的观测。需要旧版共享观测时用 `--psrf_protocol paired --ours_protocol paired --output_dir outputs/warp_strength_paired`。

### 指定 PSRF-HIFTool 的 mixed 轮次

```bash
python test_warp_strength.py --datasets PaviaU CAVE --methods PSRF-HIFTool --epoch 50 --device cuda:0 --resume
```

轮次从 1 开始。新版 mixed 训练每 5 轮保存完整的 `epoch_50.pth.tar` 等快照。
若旧训练只有 `best.pth.tar` 和 `last.pth.tar`，仅当内部轮次与请求一致时才能使用。
指定 `--epoch 50` 时结果保存在 `outputs/warp_strength/epoch_50/summary.csv`，
不影响默认 best 曲线。可以加 `--dry_run` 核对权重。

## 只重测 Ours（PaviaU 和 CAVE）

```bash
python test_warp_strength.py \
  --datasets PaviaU CAVE \
  --methods ours \
  --diffusion_output terminal_correction \
  --device cuda:0 \
  --output_dir outputs/warp_strength
```

默认 `--ours_protocol main_table`。请使用带有 test_multiseed_deformation.py 的 S2Diff-MH，保持数据、权重、模型参数和运行环境与主表一致。
使用 S2Diff-MH 主表的数据加载器、物理退化算子和两条推理路径。

- 0 档对应 mixed 测试的 FINAL_REGISTERED，沿用适配后的扩散模型和 Refiner，跳过几何估计，每块一次，标准差留空。
- 非零档都运行 CDRDI。1 档对应 FINAL_WARP_MEAN_STD。中间三档缩放同一批主表形变，使用与 PSRF 相同的 10×10 种子、case 和统计方式。
- 主表端点记录在 `outputs/warp_strength/results/<数据集>/ours/main_table_10x10/summary.json`。旧版 10 次缓存不会被主表模式复用。

无需额外 JSON 配置。只读取 Ours 的 geometry、diffusion、refiner，其他方法的权重无需存在。
在 `模型权重/S2Diff-MH-checkpoints/hsi_warp_final/<数据集>/`（也接受 `ours-checkpoints`）中，
该参数选择名称包含 `terminal_correction` 的 Refiner：
优先 `refiner_terminal_correction.pth`（也支持 `.pth.tar`、`.pt`），
否则匹配唯一一个原始 refiner/gigi 文件名中含 `terminal_correction` 的检查点。
geometry、diffusion 继续读取原来的对应权重。
缺少校正版或检查点元数据模式不符会明确报错，不会退回旧版 Refiner。
新旧 Refiner 可放在同一目录。显式 `--diffusion_output state` 则选择旧版名称。
不传此参数时保留原有自动读取检查点模式的行为，`--ours_config` 仍可选用。

CAVE 使用正式 12 张测试图的 128×128 网格块（每张 16 块），不使用可视化中心裁剪。
新权重第一次重测不要加 `--resume`；只覆盖所选 Ours 的汇总行，
保留其他方法已有结果。后续中断续跑同一组权重可加 `--resume`。
参数会传入完整推理链并记录在缓存身份中，不能复用另一种输出模式的缓存。
