from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

SETUP_SCRIPT = Path(__file__).parent.parent / "setup_env.py"


def update_llama_cpp() -> Iterator[str]:
    """调用 setup_env.py 智能升级整个环境。

    Yields:
        逐行输出安装日志，供 UI 流式显示。
    """
    if not SETUP_SCRIPT.exists():
        yield f"[Updater] ✗ 未找到安装脚本: {SETUP_SCRIPT}\n"
        return

    cmd = [sys.executable, str(SETUP_SCRIPT)]

    yield f"[Updater] 执行: {' '.join(cmd)}\n"
    yield "[Updater] 正在智能升级环境，请耐心等待 ...\n\n"

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None
    for line in process.stdout:
        yield line

    process.wait()

    if process.returncode == 0:
        yield "\n[Updater] ✓ 环境升级完成！请重新选择模型加载。\n"
    else:
        yield f"\n[Updater] ✗ 升级失败（exit code {process.returncode}），请检查日志。\n"
