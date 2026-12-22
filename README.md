# 数据挖掘导论 2026 课程大作业

完成四项必做任务和拓展一（跨模态异常检测）。代码按任务拆分为可独立运行的模块，共享图像特征提取、异常记忆库、随机种子、计时和指标工具；输出统一保存到 `outputs/`，作业数据和大型缓存不进入 Git。

## 目录

```text
src/dm2026/
  common.py                 公共路径、评估、计时和设备选择
  image_features.py         WRN50-2 图像特征与磁盘图像缓存
  memory_bank.py            PatchCore 风格记忆库、核心集和交叉拟合
  tasks/cluster.py          任务 1：图像聚类
  tasks/image_anomaly.py    任务 2：图像异常检测
  tasks/weather.py          任务 3：CO₂ 时间序列预测
  tasks/thyroid.py          任务 4：无监督疾病判断
  tasks/cross_modal.py      拓展一：跨模态异常检测
tests/test_core.py         核心算法和边界测试
report/                    报告 LaTeX 工程和 PDF
outputs/                   可复现的指标、图表和 GRU 训练记录
```

## 环境与数据

需要 Python 3.10+。首次安装 PyTorch 和 torchvision 时，按机器选 CPU 或 CUDA wheel；CUDA 轮子较大，执行 `pip install torch torchvision` 前确认有足够磁盘空间。其余依赖由项目配置管理：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

默认数据目录为仓库根目录下的 `DM_2026_Dataset/`，其中应包含课程提供的 `Cluster/`、`Image_Anomaly_Detection/`、`weather.csv` 和 `thyroid/`。数据目录可用环境变量指定：

```powershell
$env:DM_DATA_ROOT = "D:\DM_2026_Dataset"
```

任务 1、2 和跨模态拓展使用 ImageNet 预训练的 WideResNet-50-2。首次运行会下载模型权重；缓存遵循 PyTorch Hub 的 `TORCH_HOME`，可指定到空间充足的盘符：

```powershell
$env:TORCH_HOME = "D:\torch-cache"
```

## 运行

命令不带任务名时依次运行全部项目；单独运行任务会保留其余输出：

```powershell
python -m dm2026
python -m dm2026 cluster
python -m dm2026 image_anomaly
python -m dm2026 weather
python -m dm2026 thyroid
python -m dm2026 cross_modal
python -m dm2026 image_anomaly thyroid --seed 1
```

指标 JSON、可视化 PNG 和训练记录写入 `outputs/task1_cluster/`、`outputs/task2_image_anomaly/`、`outputs/task3_weather/`、`outputs/task4_thyroid/` 和 `outputs/ext_cross_modal/`。CPU 可运行，但图像特征和 PatchCore 计算较慢；建议使用 CUDA GPU。

运行核心测试：

```powershell
python -m pytest -q tests
```

## 报告

报告工程放在 `report/`，遵循课程提供的双栏 LaTeX 模板。安装 TeX Live（含 `ctex`、`acmart`、`algorithm`、`tikz`、`pgfplots` 和 `placeins`），确保课程模板目录 `DM_2026_Dataset/course-report-template/` 可用，然后运行 PowerShell 编译脚本：

```powershell
.\report\build-report.ps1
```

提交前请补齐小组成员姓名、学号和按实际情况核对的分工比例，并将报告导出为 PDF。代码仓库：<https://github.com/YeLn10/DataMining>。
