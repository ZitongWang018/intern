import sys
from pathlib import Path


def add_core_path():
    """直接运行 extra 脚本时添加 rl/，以便复用核心题。"""
    core_path = str(Path(__file__).resolve().parents[1])
    if core_path not in sys.path:
        sys.path.insert(0, core_path)
