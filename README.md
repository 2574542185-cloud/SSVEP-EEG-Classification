# 基于连续时间神经网络与频率状态空间模型的 SSVEP 目标识别研究

现代信号处理期末项目 · 第 4 组 · 主题一

从单次注视的九通道脑电片段预测 1 至 40 号刺激目标。模型结合多尺度卷积、GRU-ODE 和谐波投影。报告在清华大学 Benchmark 数据集上比较五种识别方法，并研究输入窗长、消融实验与计算效率。仓库提供四种方法的逐试次结果，以及新增实验的独立复现代码。

**快速查看**　[固定刺激比较通道](report/fig/channels.pdf) · [固定 O1 比较目标](report/fig/targets.pdf) · [网络结构](report/fig/diagram.pdf) · [方法比较](results/task2/comparison.csv) · [窗长结果](results/task3_formal/duration_metrics.csv)

## Docker 快速复现

在包含 [Dockerfile](Dockerfile) 的仓库根目录执行以下命令。使用 Linux 容器、x86-64 CPU 和 Python 3.12。第一次构建需要联网下载官方 Python 镜像、PyTorch CPU 版和 [固定版本依赖](requirements.txt)。运行阶段无需联网或 GPU。

```bash
docker build -t ssvep-group4 .
docker run --rm ssvep-group4
docker run --rm ssvep-group4 python experiments.py check
```

默认命令为 `python verify_ssvep.py --tables-only`，从 [传统方法和主模型的逐条预测](results/task2/comparison_trials.csv) 与 [三个窗长的逐条预测](results/task3_formal/) 重新计算指标。每个窗长有 35 × 2 × 40 = 2,800 条测试试次。无需下载原始数据。请核对终端中三个窗长的正确数分别为 **959、2,145、2,625**，以及四种方法的结果，详见第 3 节。脚本核验失败会报错。第三条命令用合成输入检查四个网络的参数量、40 类输出和反向传播。

若 Linux 上的隔离构建网络无法解析下载站点，可在可信主机上用 `docker build --network=host -t ssvep-group4 .`。本项目在 WSL 2 的临时 Docker 引擎上采用这个构建选项。镜像使用 CPU 版 PyTorch，不能直接传入 `--device cuda`。

### 挂载原始数据，重新执行模型推理

按第 2 节准备数据。以下命令在 Windows PowerShell 中执行，若数据已在别处，将第一行改为该目录的绝对路径。数据只读挂载，训练输出写入宿主机的 `runs/`，删除容器后仍保留。

```powershell
$DataDir = (Resolve-Path .\data).Path
$RunDir = (New-Item -ItemType Directory -Force .\runs).FullName
docker run --rm -v "${DataDir}:/app/data:ro" ssvep-group4 python predict.py --weights checkpoint/GRUODE_2s.pth --subject 1 --block 5 --target 1 --device cpu
docker run --rm -v "${DataDir}:/app/data:ro" ssvep-group4 python verify_ssvep.py
docker run --rm -v "${DataDir}:/app/data:ro" -v "${RunDir}:/app/runs" ssvep-group4 python compare.py
```

第一条推理用 S1 和两个配套文件，预期识别为目标 1（8 Hz）。第二条使用所有 35 人和三份已发布权重，逐条对照 8,400 个测试预测。第三条独立重算三种传统方法。Linux 下把两行变量初始化换成 `DataDir="$PWD/data"` 和 `RunDir="$PWD/runs" && mkdir -p "$RunDir"`，其余命令通用。

### 新增实验：2 秒消融、Dual-MH-FreqSSM 与计算效率

[experiments.py](experiments.py) 复用原始数据划分、预处理、多尺度编码器、GRU-ODE 和学习率函数。以下数值摘自报告表 4、6、7，用于核对实验目标。只有完整模型随仓库提供原始权重和逐条预测。其余三组需要重新训练，当前没有原实验的权重、日志和逐试次预测，无法逐条验证原结果。

| 命令参数 | 实验设置 | 参数量 | 报告正确数 | 报告准确率 | 报告宏平均 F1 | 入选轮次 |
|---|---|---:|---:|---:|---:|---:|
| full | 多尺度 CNN + GRU-ODE + 谐波投影 | 34,100 | 2,625 | 93.75% | 93.76% | 29 |
| no_fp | 关闭谐波投影，保留时间分支 | 33,812 | 1,166 | 41.64% | 41.30% | 45 |
| linear | 逐点 9→32 线性映射及两点平均池化 | 9,480 | 2,543 | 90.82% | 90.81% | 50 |
| dual | 多谐波频率状态空间模型 | 26,940 | 2,563 | 91.54% | 91.53% | 18 |

沿用上文的 `DataDir` 和 `RunDir`。先用 S1 跑一轮检查训练、权重保存、重载和测试，替换 `dual` 可检查其他模型。单人单轮结果只用于验证流程。

```powershell
docker run --rm -v "${DataDir}:/app/data:ro" -v "${RunDir}:/app/runs" ssvep-group4 python experiments.py dual --subjects 1 --stop-after 1
```

正式实验对每种模型独立训练。35 人，第 1–3 块训练、第 4 块验证、第 5–6 块测试。使用种子 42、AdamW、批量 64、峰值学习率 0.001、权重衰减 0.0001、Dropout 0.15，预热 5 轮，按 200 轮余弦计划最多执行 50 轮。按验证准确率选权重，同分取验证损失较低者，连续 25 轮无改进停止。

```powershell
foreach ($model in 'full','no_fp','linear','dual') {
    docker run --rm -v "${DataDir}:/app/data:ro" -v "${RunDir}:/app/runs" ssvep-group4 python experiments.py $model
    if ($LASTEXITCODE -ne 0) { throw "运行失败 $model" }
}
```

Linux 可逐个执行上面的单轮命令，删除 `--subjects 1 --stop-after 1` 并替换模型名。原训练入口也支持 `python train.py --seconds 2 --no-frequency-pool --stop-after 50 --device cpu`。如使用本机 CUDA 环境，按第 1 节安装 GPU 依赖后运行 `python experiments.py dual --device cuda`。

- **实现范围**　`linear` 和 `dual` 按报告重新实现。Dual 使用 40 个目标、3 阶谐波、4 个时间尺度，复状态递推后合并相位对齐和时间统计分支。报告未明确的细节采用 36→16→3 的 ELU 网络、跨候选均方根归一化、混合权重初值 0.5。参数量一致不能证明原实现和训练结果完全相同。
- **结果文件**　每次在 `runs/<模型>_<时间戳>/` 保存 `best.pth`、`history.csv`、`predictions.csv`、`metrics.csv` 和 `latency.csv`。按 subject、block、target 对齐四组预测，统计正确数和宏平均 F1。以完整模型准确率减对照准确率，乘以 100 得到百分点差值。报告中的两项消融差值分别为 52.11 和 2.93 个百分点。
- **计时**　使用同一设备，预热一次，再对每位受试者的第一条测试试次计时，含前向计算、取最大类别和读取结果。对 35 个耗时取均值。报告的 455.99 ms 与 7.16 ms 来自 RTX 5060 Ti。CPU 时间不能直接比较。history 中的秒数覆盖训练和验证，不含写盘，无法据此还原原始完整实验墙钟时间。

## 1. 本机 Python 环境与快速复核

在仓库根目录执行命令。推荐 Python 3.12（64 位）。依赖版本见 [requirements.txt](requirements.txt)。在 Windows PowerShell 中创建并激活独立环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Linux 使用 `python3.12 -m venv .venv` 和 `source .venv/bin/activate` 创建、激活环境。若使用 NVIDIA GPU 训练，可在新环境中把上面的 CPU 安装命令换成 `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128`，再安装其余依赖。运行 `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` 查看 PyTorch 版本和 CUDA 是否可用。

**无需下载脑电数据或重新训练**，可先运行以下命令。Python 命令生成的文件写入 `runs/`，随仓库提供的权重与原始实验结果保持不变。

```powershell
python verify_ssvep.py --tables-only
python -m ssvep.task3 --analyze
python reproduce.py
```

- 第一条从逐试次预测重算准确率、宏平均 F1、混淆矩阵、受试者统计及配对区间，核验三个窗长和四种方法。请使用普通 Python 模式，以启用断言检查。
- 第二条核对三份权重的训练配置、最佳轮次和学习率记录，重新汇总窗长实验，输出到 `runs/task3/`。额外的中文简报仅在安装微软雅黑时生成。
- 第三条从仓库中的 CSV 和通道坐标重建原有统计和 10 幅图，不包含新增实验的图表，输出到 `runs/report/analysis/`、`runs/report/fig/`。绘图需中文字体，如 Microsoft YaHei 或 Noto Sans CJK SC。图 3 默认复制随附的矢量图。安装 XeLaTeX、ctex、standalone、TikZ 与 TeX Gyre 字体后，可执行 `python reproduce.py --diagram` 一并重绘网络图。

## 2. 获取原始数据

从[清华大学脑机接口研究组 Benchmark Dataset](https://bci.med.tsinghua.edu.cn/download.html)下载 S1 至 S35 的压缩包。可从 [S1.mat.7z](https://bci.med.tsinghua.edu.cn/upload/yijun/S1.mat.7z) 开始，依次将文件名中的编号替换为 2 至 35。解压后将各个 MAT 文件直接放在根目录下的 `data/`，并下载[频率和相位表](https://bci.med.tsinghua.edu.cn/upload/yijun/Freq_Phase.mat)、[电极坐标](https://bci.med.tsinghua.edu.cn/upload/yijun/64-channels.loc)。[数据集说明](https://bci.med.tsinghua.edu.cn/upload/yijun/Readme.txt)介绍了采集和刺激流程。

```text
data/
├── S1.mat
├── …                 # 其余受试者，直到 S35.mat
├── S35.mat
├── Freq_Phase.mat
└── 64-channels.loc
```

已有数据可通过环境变量指向存放这些文件的目录，避免重复复制。在 PowerShell 中执行 `$env:SSVEP_DATA_DIR = "D:\datasets\SSVEP\data"`，Linux 使用 `export SSVEP_DATA_DIR=/path/to/data`。未设置时使用仓库下的 `data/`。

只做任务一、S1 示例推理和单人诊断时，准备 S1.mat 和两个配套文件即可。三种基线全量复算、全体受试者权重验证及正式重训需要全部 35 人。仓库只保留画图所需的 S1 六个短片段及其统计、公开刺激参数、电极坐标和实验输出。

## 3. 从原始数据运行

### 任务一 · 对照实验

```powershell
python -m ssvep.plots
```

取 S1 第 1 块、刺激起点后的前 2 秒。固定目标 5（12 Hz），比较 O1、Oz、O2 和 Cz。固定 O1，比较目标 1、5、8（8、12、15 Hz）。使用 Hann 窗估计功率谱密度。原始分析图和 CSV 写入 `runs/task1/`，报告版图形由第 1 节的脚本绘制。

### 任务二 · 单试次识别与方法比较

```powershell
python train.py --check --subjects 1 --device cpu --seconds 0.5 1 2
python predict.py --weights checkpoint/GRUODE_2s.pth --subject 1 --block 5 --target 1 --device cpu
python verify_ssvep.py
python compare.py
```

第一条检查输入形状、梯度和 RK4 积分稳定性，不更新权重。第二条加载 2 秒权重，S1 第 5 块示例预测为目标 1（8 Hz）。`--target` 仅用于定位试次与显示真实标签。使用自己的片段时，可执行 `python predict.py --weights checkpoint/GRUODE_2s.pth --input trial.npy --device cpu`。该方式还需要 `Freq_Phase.mat`。输入为从刺激起点截取、未滤波和未标准化的 9 × 500 数组，单位与数据集一致，通道顺序见第 4 节。

第三条在 CPU 上从原始数据重算训练集统计量，用三个权重逐条复核验证集和测试集。第四条按课堂演示《SSVEP课堂演示.ipynb》第 04、09 至 12 节的设置重新计算频谱法、CCA 和 FBCCA，并与存档对照。输出在 `runs/task2/`，主模型一列取自归档的 2 秒预测。两条命令配合使用可核验下表四种方法。

| 2 秒窗方法 | 正确数 / 2,800 | 准确率 | 宏平均 F1 |
|---|---:|---:|---:|
| 谐波加权频谱法 | 1,059 | 37.82% | 38.48% |
| 标准 CCA | 1,932 | 69.00% | 69.34% |
| 课程版 FBCCA | 2,304 | 82.29% | 82.56% |
| CNN + GRU-ODE | 2,625 | 93.75% | 93.76% |

各方法使用相同的九通道和测试片段，保留各自的预处理。神经网络使用训练标签，三种传统方法无需训练。课程版 FBCCA 采用三个子带。主模型与其准确率相差 11.46 个百分点，按受试者配对重采样 10,000 次得到的 95% 区间为 6.96 至 16.61 个百分点。

### 任务三 · 窗长实验与从头训练

| 窗长 | 正式权重 | 最佳轮次 | 准确率 | 宏平均 F1 | ITR | 另计 1 秒的 ITR |
|---|---|---:|---:|---:|---:|---:|
| 0.5 秒 | [GRUODE_0.5s.pth](checkpoint/GRUODE_0.5s.pth) | 28 | 34.25% | 34.18% | 110.35 | 36.78 |
| 1 秒 | [GRUODE_1s.pth](checkpoint/GRUODE_1s.pth) | 34 | 76.61% | 76.68% | 198.04 | 99.02 |
| 2 秒 | [GRUODE_2s.pth](checkpoint/GRUODE_2s.pth) | 29 | 93.75% | 93.76% | 139.63 | 93.09 |

ITR 单位为 bit/min。两列分别只计输入窗、另计提示和休息共 1 秒，均未测量在线系统延迟。2 秒窗单次识别最准，另计 1 秒时，1 秒窗的估算传输率最高。

如需从头训练，运行下面的命令。第一条只训练 S1 一个轮次，方便检查流程。第二条为正式配置，三种窗长各自从随机初始化开始。没有 CUDA 时可将 `cuda` 换成 `cpu`，计算时间会增加。

```powershell
python train.py --device cpu --subjects 1 --seconds 0.5 --epochs 200 --stop-after 1
python train.py --device cuda --seconds 0.5 1 2 --seeds 42 --epochs 200 --stop-after 50 --warmup 5 --batch-size 64 --lr 0.001 --weight-decay 0.0001 --patience 25
```

学习率按 200 轮计划执行，先线性预热 5 轮，再余弦衰减。正式实验最多执行 50 轮。直接将 `--epochs` 改成 50 会改变学习率曲线。按验证准确率选权重，同分选验证交叉熵更低的一轮。每次运行创建 `runs/<时间戳>/`，其中 `checkpoint/` 保存新权重，各 `<窗长>s_seed42/` 保存 history、metrics、predictions 和 confusion 等文件。可在 `predict.py --weights` 中指定新权重。第 1 节的复核脚本始终读取随仓库发布的正式结果。

## 4. 实验设计与复核范围

- 每人数组为 64 × 1,500 × 40 × 6，依次对应通道、采样点、目标和实验块。采样率 250 Hz，刺激前提示 0.5 秒，刺激 5 秒，结束后空屏 0.5 秒。目标编号沿用数据集顺序。
- 通道顺序为 PZ、PO5、PO3、POz、PO4、PO6、O1、Oz、O2。神经网络从第 125 个采样索引开始截窗，逐段进行 6–50 Hz 四阶 Butterworth 双向滤波，按训练块的逐通道统计量标准化。
- 35 名受试者联合训练。第 1–3 块训练（4,200 条），第 4 块验证（1,400 条），第 5–6 块测试（2,800 条）。每个窗长使用种子 42。该划分衡量已知受试者的跨块表现，测试块也曾用于早期模型评估，不能据此推断新受试者的准确率。
- 原始 CPU 复核中，三个窗长的测试预测均与存档一致。0.5 秒窗验证集复算判对 491 条，训练日志为 492 条，原因尚未确定。表中选定轮次采用训练日志。硬件和浮点运算差异可能影响重新训练结果。

本仓库整理后还使用 Python 3.14.7、PyTorch 2.14.0 CPU 版、torchdiffeq 0.2.5、NumPy 2.5.3、SciPy 1.18.1 和 Matplotlib 3.11.2 做了交叉检查。三份权重的 8,400 条测试预测及三种传统方法的 8,400 条预测均与存档一致。此检查包含单人单轮训练测试，未重复完整 GPU 训练。上方安装步骤使用原实验的 Python 3.12 依赖。

**Docker 实测**　在 WSL 2、Python 3.12.16、PyTorch 2.8.0+cpu 下完成镜像构建、存档重算和 35 人原始数据推理。三个窗长的测试预测共 8,400 条，与存档逐条一致。三种传统基线从原始 EEG 重算的 8,400 条预测也全部匹配。0.5 秒验证集仍有上述 1 条差异。四种网络均通过合成输入梯度检查和 S1 单轮训练、保存、重载、测试。未对新增实验执行 35 人完整重训。

## 5. 报告与仓库对应关系

| 报告内容 | 代码或结果 |
|---|---|
| 图 1、2 和表 1 | [信号提取与频谱](ssvep/plots.py) · [任务一 CSV](results/task1/) |
| 图 3、4 和表 2、3 | [模型](ssvep/model.py) · [预处理](ssvep/data.py) · [训练](ssvep/training.py) · [网络图](report/architecture.tex) · [电极图](report/montage.py) |
| 图 5 | [Dual 复现模型](experiments.py) |
| 图 6、7 和表 4、5（原有四种方法） | [基线算法](ssvep/baseline.py) · [逐试次对比](results/task2/comparison_trials.csv) · [配对统计](report/analysis/baseline_paired.csv) · [混淆矩阵](report/analysis/confusion_2s.csv) |
| 图 8–12 和表 6、7 | [消融、训练曲线与计时数据生成](experiments.py)，原图及原始记录未收录 |
| 图 13、14 和表 8、9 | [窗长分析](ssvep/task3.py) · [训练及测试记录](results/task3_formal/) · [判断变化](report/analysis/transitions.csv) |
| 图 15、16 | [频差及传输率绘图](report/figures.py) · [频率差分布](report/analysis/frequency_errors.csv) |

[查看仓库原有的 10 幅图](report/fig/) · [查看统计表及脚本](report/analysis/)

数据来源为 Wang 等人的 [A Benchmark Dataset for SSVEP-Based Brain-Computer Interfaces](https://doi.org/10.1109/TNSRE.2016.2627556)。[课程版传统方法实现](ssvep/baseline.py)标明了代码来源和参数。

