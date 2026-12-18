[README.md](https://github.com/user-attachments/files/36544398/README.md)
# 基于连续时间神经网络与频率状态空间模型的 SSVEP 目标识别研究

现代信号处理期末项目 · 第 4 组 · 主题一

从 9 通道脑电片段识别 40 个 SSVEP 目标。清华 Benchmark 数据集的 35 名受试者均参与训练和测试，按实验块划分。2 秒窗下，完整 GRU-ODE 的测试准确率为 **93.75%**，Dual-MH-FreqSSM 为 **90.75%**。若每次选择另计 1 秒固定开销，1 秒窗的估算信息传输率最高，达 **99.02 bit/min**。

**快速查看**　[固定刺激比较通道](report/fig/channels.pdf) · [固定 O1 比较目标](report/fig/targets.pdf) · [网络结构](report/fig/diagram.pdf) · [传统基线](results/task2/comparison.csv) · [消融与 Dual 对比](results/rerun/comparison.csv) · [新版图表](results/rerun/figures/) · [窗长结果](results/task3_formal/duration_metrics.csv)

## Docker 快速复现

在包含 [Dockerfile](Dockerfile) 的仓库根目录执行以下命令。使用 Linux 容器、x86-64 CPU 和 Python 3.12。第一次构建需要联网下载官方 Python 镜像、PyTorch CPU 版和 [固定版本依赖](requirements.txt)。运行阶段无需联网或 GPU。

```bash
docker build -t ssvep-group4 .
docker run --rm ssvep-group4
docker run --rm ssvep-group4 python verify_rerun.py
```

构建后，两条运行命令都无需原始 EEG。第一条从存档预测核对三种传统方法与完整模型的三个窗长。第二条加载四份 2 秒权重，检查最佳轮次、试次编号与预测指标。若需检查四个网络的前向和反向传播，运行 `docker run --rm ssvep-group4 python experiments.py check`。

若 Linux 上的隔离构建网络无法解析下载站点，可在可信主机上用 `docker build --network=host -t ssvep-group4 .`。本项目在 WSL 2 的临时 Docker 引擎上采用这个构建选项。镜像使用 CPU 版 PyTorch，不能直接传入 `--device cuda`。

### 挂载原始数据，重新执行模型推理

按第 2 节准备数据。以下命令在 Windows PowerShell 中执行，若数据已在别处，将第一行改为该目录的绝对路径。数据只读挂载，训练输出写入宿主机的 `runs/`，删除容器后仍保留。

```powershell
$DataDir = (Resolve-Path .\data).Path
$RunDir = (New-Item -ItemType Directory -Force .\runs).FullName
docker run --rm -v "${DataDir}:/app/data:ro" ssvep-group4 python predict.py --weights checkpoint/GRUODE_2s.pth --subject 1 --block 5 --target 1 --device cpu
docker run --rm -v "${DataDir}:/app/data:ro" ssvep-group4 python verify_ssvep.py
docker run --rm -v "${DataDir}:/app/data:ro" -v "${RunDir}:/app/runs" ssvep-group4 python compare.py
docker run --rm -v "${DataDir}:/app/data:ro" ssvep-group4 python verify_rerun.py --raw
```

第一条推理用 S1 和两个配套文件，预期识别为目标 1（8 Hz）。第二条使用所有 35 人和三份已发布权重，逐条对照 8,400 个测试预测。第三条独立重算三种传统方法。第四条复测完整模型、两组消融和 Dual 的 11,200 条预测，包含第二条中完整模型的 2,800 条 2 秒预测。Linux 下把两行变量初始化换成 `DataDir="$PWD/data"` 和 `RunDir="$PWD/runs" && mkdir -p "$RunDir"`，其余命令通用。

## 2 秒窗消融与计算效率（表 6、7）

保留原有 2 秒完整模型作为对照。用 [experiments.py](experiments.py) 在 35 人数据上分别重训移除谐波投影组（no_fp）、用逐点线性映射替换 CNN 组（linear）和多谐波频率状态空间模型（dual）。下表的模型名可直接下载对应权重。

| 模型 | 参数量 | 训练轮数 | 入选轮次 | 判对数 / 2,800 | 准确率 | 宏平均 F1 | 对照减本模型（百分点，95% 区间） | 本机前向耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [full](checkpoint/GRUODE_2s.pth) | 34,100 | 50 | 29 | 2625 | 93.75% | 93.76% | — | 105.08 ms |
| [no_fp](checkpoint/rerun_no_fp.pth) | 33,812 | 50 | 50 | 1257 | 44.89% | 44.40% | 48.86 [44.79, 52.89] | 108.74 ms |
| [linear](checkpoint/rerun_linear.pth) | 9,480 | 50 | 48 | 2558 | 91.36% | 91.37% | 2.39 [0.96, 3.89] | 104.53 ms |
| [dual](checkpoint/rerun_dual.pth) | 26,940 | 36 | 11 | 2541 | 90.75% | 90.77% | 3.00 [1.68, 4.75] | 10.64 ms |

移除谐波投影后，35 人的准确率均下降，净少判对 1,368 条。将 CNN 换为线性映射后，净少判对 67 条。Dual 在第 11 轮达到最佳验证准确率 90.86%，连续 25 轮未改善，于第 36 轮早停。

在同一台 Intel Core i7-12700H 上，完整模型与 Dual 的延迟中位数分别为 103.47 和 10.46 ms，范围分别为 95.76–128.53 和 8.44–17.24 ms。每个模型预热一次，每位受试者取第一条测试试次，计时包含前向、选取最大得分类别和读取结果。完整模型平均延迟约为 Dual 的 9.88 倍。若另计 2 秒采集，等待时间从约 2.105 秒降至 2.011 秒，缩短约 4.5%。

本次训练使用 Windows、Intel Core i7-12700H、Python 3.14.7、PyTorch 2.14.0+cpu、torchdiffeq 0.2.5、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.2，每个训练进程使用一个 PyTorch 计算线程。三个进程同时运行，训练时间受资源共享影响。Docker 仍采用第 1 节列出的 Python 3.12 环境。不同版本或硬件可能导致细小差异。

[重训结果](results/rerun/) 包含各组 history、metrics、逐试次 predictions 与 latency。[比较表](results/rerun/comparison.csv) 以受试者为单位配对重采样 10,000 次（种子 42，百分位法）。[同机计时](results/rerun/cpu_latency.csv) 在训练完成后依次测试四个模型，各预热一次，每人取第一条测试试次，均值用于上表。各组 metrics.csv 中的 ms 来自训练刚结束时的计时，不能直接与原报告显卡结果对比。

在仓库根目录运行下列命令。第一条加载全部四份 2 秒权重并从存档重算统计，第二条还需第 2 节的原始数据，第三条根据已发布的统计表绘制 [图 8–12](results/rerun/figures/)。生成文件默认写入 runs/rerun_check 和 runs/rerun_figures。 仓库随附报告中的中文原图，绘图脚本使用英文标注以兼容不同系统，两者使用相同统计数据。

```bash
python verify_rerun.py
python verify_rerun.py --raw
python plot_rerun.py
```

### 从头训练三个新增模型

沿用上文的 `DataDir` 和 `RunDir`。先用 S1 跑一轮检查训练、权重保存、重载和测试，替换 `dual` 可检查其他模型。单人单轮结果只用于验证流程。

```powershell
docker run --rm -v "${DataDir}:/app/data:ro" -v "${RunDir}:/app/runs" ssvep-group4 python experiments.py dual --subjects 1 --stop-after 1
```

正式实验对每种模型独立训练。35 人，第 1–3 块训练、第 4 块验证、第 5–6 块测试。使用种子 42、AdamW、批量 64、峰值学习率 0.001、权重衰减 0.0001、Dropout 0.15，预热 5 轮，按 200 轮余弦计划最多执行 50 轮。按验证准确率选权重，同分取验证损失较低者，连续 25 轮无改进停止。

```powershell
foreach ($model in 'no_fp','linear','dual') {
    docker run --rm -v "${DataDir}:/app/data:ro" -v "${RunDir}:/app/runs" ssvep-group4 python experiments.py $model
    if ($LASTEXITCODE -ne 0) { throw "运行失败 $model" }
}
```

Linux 可逐个执行上面的单轮命令，删除 `--subjects 1 --stop-after 1` 并替换模型名。原训练入口也支持 `python train.py --seconds 2 --no-frequency-pool --stop-after 50 --device cpu`。如使用本机 CUDA 环境，按第 1 节安装 GPU 依赖后运行 `python experiments.py dual --device cuda`。

`no_fp` 保留时间统计分支，`linear` 对每个时间点做 9→32 线性映射再做两点平均池化。`dual` 使用 40 个目标、3 阶谐波、4 种时间尺度，采用 36→16→3 的 ELU 网络、跨候选均方根归一化和初值为 0.5 的混合权重。
每次训练在 `runs/<模型>_<时间戳>/` 保存 `best.pth`、`history.csv`、`predictions.csv`、`metrics.csv` 和 `latency.csv`。正式复核脚本读取仓库中的权重和结果。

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
python verify_rerun.py --raw
```

第一条检查输入形状、梯度和 RK4 积分稳定性，不更新权重。第二条加载 2 秒权重，S1 第 5 块示例预测为目标 1（8 Hz）。`--target` 仅用于定位试次与显示真实标签。使用自己的片段时，可执行 `python predict.py --weights checkpoint/GRUODE_2s.pth --input trial.npy --device cpu`。该方式还需要 `Freq_Phase.mat`。输入为从刺激起点截取、未滤波和未标准化的 9 × 500 数组，单位与数据集一致，通道顺序见第 4 节。

第三条在 CPU 上从原始数据重算训练集统计量，用三个权重逐条复核验证集和测试集。第四条按课堂演示《SSVEP课堂演示.ipynb》第 04、09 至 12 节的设置重新计算频谱法、CCA 和 FBCCA，并与存档对照。输出在 `runs/task2/`，主模型一列取自归档的 2 秒预测。第五条重新推理完整模型、Dual 和两组消融。表 4 的 Dual 行来自 [重训对比表](results/rerun/comparison.csv)，其余四行来自 [方法比较表](results/task2/comparison.csv)。

| 2 秒窗方法 | 正确数 / 2,800 | 准确率 | 宏平均 F1 |
|---|---:|---:|---:|
| 谐波加权频谱法 | 1,059 | 37.82% | 38.48% |
| 标准 CCA | 1,932 | 69.00% | 69.34% |
| 课程版 FBCCA | 2,304 | 82.29% | 82.56% |
| Dual-MH-FreqSSM | 2,541 | 90.75% | 90.77% |
| CNN + GRU-ODE + FP | 2,625 | 93.75% | 93.76% |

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

本机 CPU 复核时，四组 2 秒模型各 2,800 条测试预测均与存档一致。原有三份窗长权重和三个传统基线也在 Docker 中通过了逐条测试。三项新增实验的完整训练和权重复核在上述 Windows CPU 环境完成。

## 5. 报告与仓库对应关系

| 报告内容 | 代码或结果 |
|---|---|
| 图 1、2 和表 1 | [信号提取与频谱](ssvep/plots.py) · [任务一 CSV](results/task1/) |
| 图 3、4 和表 2、3 | [模型](ssvep/model.py) · [预处理](ssvep/data.py) · [训练](ssvep/training.py) · [网络图](report/architecture.tex) · [电极图](report/montage.py) |
| 图 5 | [Dual 网络结构](results/rerun/figures/05_dual_architecture.png) · [实现](experiments.py) |
| 图 6、7 和表 4、5 | [Dual 对比](results/rerun/comparison.csv) · [基线算法](ssvep/baseline.py) · [逐试次对比](results/task2/comparison_trials.csv) · [配对统计](report/analysis/baseline_paired.csv) · [混淆矩阵](report/analysis/confusion_2s.csv) |
| 图 8–12 和表 6、7 | [图 8](results/rerun/figures/08_ablation_by_subject.pdf) · [图 9](results/rerun/figures/09_ablation_accuracy.pdf) · [图 10](results/rerun/figures/10_dual_by_subject.pdf) · [图 11](results/rerun/figures/11_learning.pdf) · [图 12](results/rerun/figures/12_efficiency.pdf) · [统计复核](verify_rerun.py) · [绘图](plot_rerun.py) |
| 图 13、14 和表 8、9 | [窗长分析](ssvep/task3.py) · [训练及测试记录](results/task3_formal/) · [判断变化](report/analysis/transitions.csv) |
| 图 15、16 | [频差及传输率绘图](report/figures.py) · [频率差分布](report/analysis/frequency_errors.csv) |

[查看仓库原有的 10 幅图](report/fig/) · [查看统计表及脚本](report/analysis/)

数据来源为 Wang 等人的 [A Benchmark Dataset for SSVEP-Based Brain-Computer Interfaces](https://doi.org/10.1109/TNSRE.2016.2627556)。[课程版传统方法实现](ssvep/baseline.py)标明了代码来源和参数。
