"""AI 工作站主入口。

启动模式：
    python main.py                # 默认启动 FastAPI + WebUI
    python main.py --mode api     # 仅 FastAPI 后端
    python main.py --mode gradio  # 仅 Gradio WebUI（独立）
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

# ------------------------------------------------------------------
# SoX 路径注入
# ------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent
_SOX_DIR = _PROJECT_ROOT / "bin" / "sox"

if _SOX_DIR.is_dir():
    sox_exe = _SOX_DIR / "sox.exe"
    if sox_exe.exists():
        os.environ["PATH"] = str(_SOX_DIR) + os.pathsep + os.environ.get("PATH", "")
        print(f"[启动] 已注入 SoX 路径: {_SOX_DIR}")

warnings.filterwarnings("ignore", message=".*SoX.*")
os.environ["SOX_WARNINGS"] = "0"


def main():
    parser = argparse.ArgumentParser(description="AI 工作站")
    parser.add_argument(
        "--mode",
        choices=["api", "gradio"],
        default="api",
        help="启动模式: api=FastAPI后端(推荐), gradio=独立Gradio WebUI",
    )
    parser.add_argument("--port", type=int, default=8087, help="服务端口")
    parser.add_argument(
        "--webui",
        action="store_true",
        default=False,
        help="启动时自动开启 WebUI (仅 api 模式)",
    )
    args = parser.parse_args()

    if args.mode == "gradio":
        _launch_gradio(args.port)
    else:
        _launch_api(args.port, enable_webui=args.webui)


def _launch_gradio(port: int):
    """独立启动 Gradio WebUI。"""
    import gradio as gr
    from core.scanner import ModelScanner
    from core.scheduler import ModelScheduler
    from webui import create_gradio_app

    scanner = ModelScanner(models_root="models")
    scheduler = ModelScheduler()

    demo = create_gradio_app(scanner, scheduler)
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        theme=gr.themes.Soft(),
    )


def _launch_api(port: int, enable_webui: bool = False):
    """启动 FastAPI 后端服务。"""
    import uvicorn
    from server import app

    if enable_webui:
        # 启动时自动挂载 WebUI
        from webui import create_gradio_app
        from core.scanner import ModelScanner
        from core.scheduler import ModelScheduler

        scanner = ModelScanner(models_root="models")
        scheduler = ModelScheduler()
        demo = create_gradio_app(scanner, scheduler)
        import gradio as gr
        gr.mount_gradio_app(app, demo, path="/webui")
        print(f"[启动] Gradio WebUI → http://0.0.0.0:{port}/webui")

    print(f"[启动] FastAPI 后端 → http://0.0.0.0:{port}")
    print(f"[启动] API 文档 → http://0.0.0.0:{port}/docs")
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
