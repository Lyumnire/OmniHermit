#!/usr/bin/env python3
"""AI 工作站环境智能安装器。

自动检测平台和 GPU，安装所有依赖及 llama-cpp-python 的正确版本。
用法：python setup_env.py
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"


def run(cmd: list[str], env: dict | None = None, **kwargs) -> int:
    """执行命令并实时打印输出。"""
    print(f"\n{'='*60}")
    print(f"[setup] 执行: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    merged_env = {**os.environ, **(env or {})}
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=merged_env,
        **kwargs,
    )

    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)

    proc.wait()
    return proc.returncode


# ------------------------------------------------------------------
# 步骤 A：安装 requirements.txt
# ------------------------------------------------------------------

def install_requirements() -> bool:
    print("\n" + "=" * 60)
    print("[步骤 A] 安装 requirements.txt")
    print("=" * 60)

    if not REQUIREMENTS.exists():
        print("[setup] requirements.txt 不存在，跳过")
        return True

    code = run([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)])
    if code != 0:
        print(f"[setup] ⚠️ requirements.txt 安装部分失败 (exit {code})，继续执行 …")
    return True


# ------------------------------------------------------------------
# 步骤 B：检测 NVIDIA 显卡
# ------------------------------------------------------------------

def has_nvidia_gpu() -> bool:
    print("\n" + "=" * 60)
    print("[步骤 B] 检测 NVIDIA 显卡")
    print("=" * 60)

    try:
        result = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            # 提取 GPU 名称
            for line in result.stdout.splitlines():
                if "NVIDIA" in line and "MiB" not in line:
                    print(f"[setup] 检测到 GPU: {line.strip()}")
                    break
            print("[setup] ✓ NVIDIA 显卡可用")
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    print("[setup] ✗ 未检测到 NVIDIA 显卡")
    return False


# ------------------------------------------------------------------
# 步骤 C：智能安装 llama-cpp-python
# ------------------------------------------------------------------

def detect_cuda_version() -> str:
    """尝试从 nvidia-smi 或 torch 检测 CUDA 版本。"""
    # 方法 1：从 nvidia-smi 检测
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10,
        )
        if result.returncode == 0:
            # 驱动版本 >= 525 支持 CUDA 12.x
            driver_ver = result.stdout.strip().split(".")[0]
            if int(driver_ver) >= 525:
                return "cu124"
            elif int(driver_ver) >= 510:
                return "cu121"
    except Exception:
        pass

    # 方法 2：从已安装的 torch 检测
    try:
        import torch
        if torch.cuda.is_available():
            cuda_ver = torch.version.cuda  # e.g. "12.4"
            major_minor = cuda_ver.replace(".", "")[:3]
            return f"cu{major_minor}"
    except Exception:
        pass

    return "cu124"  # 保守默认


def install_llama_cpp() -> bool:
    print("\n" + "=" * 60)
    print("[步骤 C] 安装 llama-cpp-python")
    print("=" * 60)

    system = platform.system()
    has_gpu = has_nvidia_gpu()

    # macOS：Metal 加速
    if system == "Darwin":
        print("[setup] macOS 环境，启用 Metal 加速编译")
        env = {"CMAKE_ARGS": "-DGGML_METAL=on"}
        code = run(
            [sys.executable, "-m", "pip", "install", "llama-cpp-python", "--upgrade"],
            env=env,
        )
        return code == 0

    # Windows / Linux + NVIDIA GPU
    if has_gpu:
        cuda_tag = detect_cuda_version()
        index_url = f"https://abetlen.github.io/llama-cpp-python/whl/{cuda_tag}"
        print(f"[setup] NVIDIA GPU 环境，安装 CUDA 版本 ({cuda_tag})")
        code = run([
            sys.executable, "-m", "pip", "install",
            "llama-cpp-python",
            "--extra-index-url", index_url,
            "--upgrade",
        ])
        return code == 0

    # 无 GPU：纯 CPU 版本
    print("[setup] 未检测到 GPU，安装 CPU 版本")
    code = run([
        sys.executable, "-m", "pip", "install",
        "llama-cpp-python",
        "--upgrade",
    ])
    return code == 0


# ------------------------------------------------------------------
# 入口
# ------------------------------------------------------------------

def main() -> None:
    print("╔══════════════════════════════════════════════╗")
    print("║       AI 工作站 — 环境智能安装器             ║")
    print("╚══════════════════════════════════════════════╝")
    print(f"Python: {sys.executable}")
    print(f"平台: {platform.system()} {platform.machine()}")

    # 步骤 A
    install_requirements()

    # 步骤 C（包含步骤 B 的检测）
    install_llama_cpp()

    print("\n" + "=" * 60)
    print("[setup] ✓ 环境安装完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
