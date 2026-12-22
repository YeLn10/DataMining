"""数据挖掘导论 2026 大作业。"""

# Windows 下若先加载 pandas/sklearn 的运行库再加载 torch，c10.dll 会初始化失败（WinError 1114），
# 因此在包入口最先导入 torch。
import torch  # noqa: F401
