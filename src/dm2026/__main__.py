"""命令行入口：python -m dm2026 [task ...]，不带参数时依次运行全部任务。"""

from __future__ import annotations

import argparse
import importlib

TASKS = {
    "cluster": "dm2026.tasks.cluster",
    "image_anomaly": "dm2026.tasks.image_anomaly",
    "weather": "dm2026.tasks.weather",
    "thyroid": "dm2026.tasks.thyroid",
    "cross_modal": "dm2026.tasks.cross_modal",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dm2026", description=__doc__)
    parser.add_argument("tasks", nargs="*", choices=[*TASKS, []], help="要运行的任务，默认全部")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    for name in args.tasks or TASKS:
        print(f"\n===== {name} =====", flush=True)
        importlib.import_module(TASKS[name]).run(seed=args.seed)


if __name__ == "__main__":
    main()
