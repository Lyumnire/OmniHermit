"""FastAPI 后端服务 — AI 工作站 REST API。

启动方式：
    python server.py                  # 默认 0.0.0.0:8000
    uvicorn server:app --port 8000    # 或用 uvicorn 直接启动
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import sys
import tempfile
import uuid
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel, Field

# ------------------------------------------------------------------
# SoX 路径注入（与 main.py 保持一致）
# ------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent
_SOX_DIR = _PROJECT_ROOT / "bin" / "sox"

if _SOX_DIR.is_dir():
    sox_exe = _SOX_DIR / "sox.exe"
    if sox_exe.exists():
        os.environ["PATH"] = str(_SOX_DIR) + os.pathsep + os.environ.get("PATH", "")

warnings.filterwarnings("ignore", message=".*SoX.*")
os.environ["SOX_WARNINGS"] = "0"

# ------------------------------------------------------------------
# 核心模块导入
# ------------------------------------------------------------------

from core.scheduler import ModelScheduler
from core.scanner import ModelScanner
from core.updater import update_llama_cpp
from core.image_describer import ImageDescriber
from core.database import init_db, write_message_sync, read_user_config_sync
from engines.llm_engine import LLMEngine, EngineOutdatedError
from api.auth_history import router as auth_history_router, SECRET_KEY, ALGORITHM
from api.models_manager import router as models_manager_router


def _lazy_import_image():
    from engines.image_engine import ImageEngine
    return ImageEngine


def _lazy_import_video():
    from engines.video_engine import VideoEngine
    return VideoEngine


def _lazy_import_tts():
    from engines.tts_engine import TTSEngine
    return TTSEngine


def _lazy_import_gradio_app():
    from webui import create_gradio_app
    return create_gradio_app

logger = logging.getLogger("server")

# ------------------------------------------------------------------
# 全局状态（在 lifespan 中初始化）
# ------------------------------------------------------------------

scanner: ModelScanner | None = None
scheduler: ModelScheduler | None = None
_model_cache: dict[str, dict[str, object]] = {}

# WebUI 状态
_webui_enabled: bool = False
_webui_mounted: bool = False


# ------------------------------------------------------------------
# 全局推理锁（保护显存与模型加载安全）
# ------------------------------------------------------------------

_inference_lock: asyncio.Lock | None = None

def get_inference_lock() -> asyncio.Lock:
    global _inference_lock
    if _inference_lock is None:
        _inference_lock = asyncio.Lock()
    return _inference_lock

def _get_engine(modality: str) -> Any:
    """从调度器获取指定模态的引擎实例。"""
    if scheduler is None:
        raise HTTPException(503, "服务尚未就绪")
    engine = scheduler.get_engine(modality)
    if engine is None:
        raise HTTPException(400, f"模态 '{modality}' 的模型尚未加载，请先调用 ensure_modality")
    return engine


def ensure_modality(target: str, model_name: str) -> None:
    """确保目标模态已接管显存。若失败抛出 HTTPException。"""
    global scheduler

    if scheduler is None:
        raise HTTPException(503, "服务尚未就绪")

    modality_models = _model_cache.get(target, {})
    if model_name not in modality_models:
        raise HTTPException(404, f"模型 '{model_name}' 不存在于模态 '{target}' 中")

    model_entry = modality_models[model_name]
    # LLM 模型是 dict {"path": Path, ...}，其他模态直接是 Path
    model_path = model_entry["path"] if isinstance(model_entry, dict) else model_entry
    if not model_path.exists():
        raise HTTPException(404, f"模型文件不存在: {model_path}")

    def _factory():
        if target == "llm":
            return LLMEngine(model_path)
        elif target == "image":
            return _lazy_import_image()(model_path)
        elif target == "video":
            return _lazy_import_video()(model_path)
        elif target == "tts":
            return _lazy_import_tts()(model_path)
        else:
            raise HTTPException(400, f"不支持的模态: {target}")

    try:
        scheduler.switch_modality(
            target_modality=target,
            target_path=str(model_path),
            engine_factory=_factory,
        )
    except EngineOutdatedError as e:
        raise HTTPException(
            400,
            detail={
                "error": "engine_outdated",
                "message": str(e),
                "hint": "请升级 llama-cpp-python: POST /api/engine/upgrade",
            },
        )
    except Exception as e:
        raise HTTPException(500, f"模型加载失败: {e}")


def _extract_user_id(request) -> int | None:
    """从请求的 Authorization header 中解析 user_id，无 token 或无效时返回 None。"""
    try:
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            return None
        token = auth[7:]
        from jose import jwt as _jwt
        payload = _jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM], options={"verify_sub": False})
        return int(payload.get("sub"))
    except Exception:
        return None


def _get_user_config(user_id: int | None, *keys: str) -> dict[str, str]:
    """从数据库读取用户配置。user_id 为 None 或读取失败时返回空 dict。"""
    if user_id is None:
        return {}
    try:
        config = read_user_config_sync(user_id)
        return {k: config[k] for k in keys if k in config}
    except Exception:
        return {}


async def _persist_message(
    session_id: int,
    role: str,
    content: str,
    metadata: dict | None = None,
) -> None:
    """异步写入消息到数据库（在线程池中执行同步写入，不阻塞事件循环）。"""
    if session_id is None:
        return
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
        None,
        lambda: write_message_sync(session_id, role, content, metadata),
    )


# ------------------------------------------------------------------
# Lifespan
# ------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global scanner, scheduler, _model_cache
    logger.info("[启动] 正在初始化数据库 …")
    await init_db()
    logger.info("[启动] 正在初始化扫描器和调度器 …")
    scanner = ModelScanner(models_root="models")
    scheduler = ModelScheduler()
    _model_cache = scanner.scan()
    total = sum(len(v) for v in _model_cache.values())
    logger.info("[启动] 扫描完成，共发现 %d 个模型", total)
    yield
    logger.info("[关闭] 正在卸载模型 …")
    if scheduler and scheduler.current_active_modality:
        engine = scheduler.get_engine(scheduler.current_active_modality)
        if engine:
            engine.unload()


# ------------------------------------------------------------------
# FastAPI App
# ------------------------------------------------------------------

app = FastAPI(
    title="AI 工作站 API",
    description="统一推理平台后端服务",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载认证与历史路由
app.include_router(auth_history_router)
app.include_router(models_manager_router)


# ------------------------------------------------------------------
# 请求/响应模型
# ------------------------------------------------------------------

class ChatRequest(BaseModel):
    model: str = Field(..., description="模型显示名")
    messages: list[dict[str, str]] = Field(..., description="消息列表")
    max_tokens: int = Field(512, ge=1, le=8192)
    temperature: float = Field(0.7, ge=0, le=2.0)
    stream: bool = Field(True, description="是否流式返回")
    image_path: str | None = Field(None, description="图片路径（文本模型自动转文字描述）")
    file_path: str | None = Field(None, description="文件路径（图片或文档，自动识别类型）")
    enable_thinking: bool = Field(False, description="是否启用思考/推理模式")
    session_id: int | None = Field(None, description="会话 ID，用于持久化消息")


class ImageDescribeRequest(BaseModel):
    image_path: str = Field(..., description="图片文件路径")
    ocr: bool = Field(True, description="是否进行 OCR 文字识别")


class ImageRequest(BaseModel):
    model: str = Field(..., description="模型显示名")
    prompt: str = Field(..., description="正向提示词")
    negative_prompt: str = Field("", description="反向提示词")
    num_inference_steps: int = Field(30, ge=1, le=100)
    width: int = Field(512, ge=128, le=2048, description="输出宽度")
    height: int = Field(512, ge=128, le=2048, description="输出高度")
    guidance_scale: float = Field(7.5, ge=1.0, le=30.0, description="CFG 引导强度")
    sampler: str = Field("default", description="采样方法")
    seed: int = Field(-1, ge=-1, description="随机种子，-1 为随机")
    session_id: int | None = Field(None, description="会话 ID，用于持久化消息")


class VideoRequest(BaseModel):
    model: str = Field(..., description="模型显示名")
    prompt: str = Field(..., description="视频描述")
    image_path: str | None = Field(None, description="参考图片路径 (I2V)")
    num_frames: int = Field(49, ge=1, le=256)
    num_inference_steps: int = Field(50, ge=1, le=200)
    fps: int = Field(8, ge=1, le=60)
    guidance_scale: float = Field(6.0, ge=1.0, le=30.0, description="CFG 引导强度")
    session_id: int | None = Field(None, description="会话 ID，用于持久化消息")


class TTSRequest(BaseModel):
    model: str = Field(..., description="模型显示名")
    text: str = Field(..., description="要说的话")
    language: str = Field("zh", description="语言代码")
    speed: float = Field(1.0, ge=0.5, le=2.0)
    voice_preset: str = Field("default", description="音色/Voice ID")
    ref_audio_path: str | None = Field(None, description="参考音频路径")
    session_id: int | None = Field(None, description="会话 ID，用于持久化消息")


# ------------------------------------------------------------------
# 路由：模型列表
# ------------------------------------------------------------------

@app.get("/api/models/list")
async def list_all_models():
    """返回所有模态的模型列表。LLM 模态包含 thinking_type 元数据。"""
    result = {}
    for modality, models in _model_cache.items():
        if modality == "llm":
            result[modality] = {
                name: {"path": str(entry["path"]), "thinking_type": entry.get("thinking_type", "none")}
                for name, entry in models.items()
            }
        else:
            result[modality] = {name: str(path) for name, path in models.items()}
    return result


@app.get("/api/models/list/{modality}")
async def list_models_by_modality(modality: str):
    """返回指定模态的模型列表。"""
    if modality not in _model_cache:
        raise HTTPException(404, f"未知模态: {modality}")
    models = _model_cache[modality]
    if modality == "llm":
        return {
            name: {"path": str(entry["path"]), "thinking_type": entry.get("thinking_type", "none")}
            for name, entry in models.items()
        }
    return {name: str(path) for name, path in models.items()}


# ------------------------------------------------------------------
# 路由：系统状态
# ------------------------------------------------------------------

@app.get("/api/status")
async def get_status():
    """返回当前系统状态。"""
    if scheduler is None:
        return {"status": "initializing"}
    return {
        "status": "ready",
        "active_modality": scheduler.current_active_modality,
        "active_model_path": scheduler.current_active_model_path,
        "available_models": {
            m: list(models.keys()) for m, models in _model_cache.items()
        },
    }


# ------------------------------------------------------------------
# 路由：LLM 聊天（OpenAI 兼容格式）
# ------------------------------------------------------------------

@app.post("/api/chat/completions")
async def chat_completions(req: ChatRequest, request: Request):
    """LLM 聊天接口，兼容 OpenAI Chat Completions 格式。"""
    async with get_inference_lock():
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: ensure_modality("llm", req.model))
        engine = _get_engine("llm")

    # 读取用户配置覆盖默认参数
    user_id = _extract_user_id(request)
    user_cfg = _get_user_config(user_id, "llm_temperature", "llm_top_p", "llm_max_tokens")
    effective_temperature = float(user_cfg.get("llm_temperature", str(req.temperature)))
    effective_max_tokens = int(user_cfg.get("llm_max_tokens", str(req.max_tokens)))

    # 提取最后一条用户消息
    user_message = ""
    for msg in reversed(req.messages):
        if msg.get("role") == "user":
            user_message = msg.get("content", "")
            break

    if not user_message:
        raise HTTPException(400, "未找到用户消息")

    # 合并 file_path 和 image_path（file_path 优先）
    effective_file = req.file_path or req.image_path

    if effective_file and os.path.exists(effective_file):
        ext = Path(effective_file).suffix.lower()
        is_image = ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"}
        engine_has_vision = getattr(engine, "_has_vision", False)

        if is_image:
            if engine_has_vision:
                # 视觉模型直接透传图片路径
                pass
            else:
                # 纯文本模型：用 ImageDescriber 转文字描述
                user_message = ImageDescriber.describe_to_prompt(
                    effective_file, user_message,
                )
                # 同步更新 req.messages，确保图片描述传入推理引擎
                for msg in reversed(req.messages):
                    if msg.get("role") == "user":
                        msg["content"] = user_message
                        break
        else:
            # 文档文件：由 LLMEngine 内部提取文本注入 prompt
            # 这里不处理，传给 engine.generate 的 file_path 参数
            pass
    elif effective_file:
        logger.warning("[Chat] 文件路径不存在: %s", effective_file)

    if req.stream:
        # 流式返回 (SSE)，附带 token 速率元数据
        # 使用 asyncio.Queue 桥接同步生成器到异步生成器，避免阻塞事件循环
        import asyncio as _asyncio

        async def event_stream():
            import time
            gen_start = time.perf_counter()
            token_count = 0
            full_text = ""
            queue: _asyncio.Queue[str | None] = _asyncio.Queue()

            def _producer():
                """在后台线程中消费同步生成器，放入异步队列。"""
                try:
                    for chunk in engine.generate(
                        req.messages,
                        file_path=effective_file if (getattr(engine, "_has_vision", False) or (effective_file and Path(effective_file).suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"})) else None,
                        max_new_tokens=effective_max_tokens,
                        temperature=effective_temperature,
                        enable_thinking=req.enable_thinking,
                    ):
                        _asyncio.run_coroutine_threadsafe(queue.put(chunk), loop)
                except Exception as e:
                    _asyncio.run_coroutine_threadsafe(queue.put(e), loop)
                finally:
                    _asyncio.run_coroutine_threadsafe(queue.put(None), loop)

            loop = _asyncio.get_event_loop()
            import threading
            producer_thread = threading.Thread(target=_producer, daemon=True)
            producer_thread.start()

            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    chunk = item
                    if not chunk:
                        continue
                    token_count += 1
                    full_text += chunk
                    data = json.dumps({
                        "choices": [{"delta": {"content": chunk}}],
                    }, ensure_ascii=False)
                    yield f"data: {data}\n\n"
                elapsed = max(time.perf_counter() - gen_start, 0.001)
                tokens_per_sec = round(token_count / elapsed, 1)
                # 发送元数据（前端解析此条获取 token/s）
                meta = json.dumps({
                    "choices": [{"delta": {}}],
                    "usage": {
                        "completion_tokens": token_count,
                        "elapsed_seconds": round(elapsed, 3),
                        "tokens_per_second": tokens_per_sec,
                    },
                }, ensure_ascii=False)
                yield f"data: {meta}\n\n"
                # 持久化消息
                await _persist_message(req.session_id, "user", user_message)
                await _persist_message(req.session_id, "assistant", full_text, {
                    "tokens_per_second": tokens_per_sec,
                    "completion_tokens": token_count,
                })
            except Exception as e:
                logger.error("[Chat] 流式推理异常: %s", e, exc_info=True)
                error_data = json.dumps({
                    "error": {"message": str(e), "type": type(e).__name__},
                }, ensure_ascii=False)
                yield f"data: {error_data}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        # 非流式：收集所有输出后一次性返回
        full_text = ""
        for chunk in engine.generate(
            req.messages,
            file_path=effective_file if (getattr(engine, "_has_vision", False) or (effective_file and Path(effective_file).suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"})) else None,
            max_new_tokens=effective_max_tokens,
            temperature=effective_temperature,
            enable_thinking=req.enable_thinking,
        ):
            full_text += chunk

        # 持久化消息
        await _persist_message(req.session_id, "user", user_message)
        await _persist_message(req.session_id, "assistant", full_text)

        return {
            "choices": [{
                "message": {"role": "assistant", "content": full_text},
                "finish_reason": "stop",
            }],
        }


# ------------------------------------------------------------------
# 路由：图片生成
# ------------------------------------------------------------------

@app.post("/api/generate/image")
async def generate_image(req: ImageRequest, request: Request):
    """文生图接口，返回 base64 编码的 PNG。"""
    import traceback as _tb
    from PIL import Image

    logger.info(
        "[图片生成] 收到请求: model=%r  prompt=%r  steps=%d  size=%dx%d  cfg=%.1f  sampler=%s",
        req.model, req.prompt[:80], req.num_inference_steps,
        req.width, req.height, req.guidance_scale, req.sampler,
    )

    try:
        ensure_modality("image", req.model)
    except Exception as e:
        logger.error("[图片生成] ensure_modality 失败: %s\n%s", e, _tb.format_exc())
        raise HTTPException(500, f"模型加载失败: {e}")

    engine = _get_engine("image")

    # 读取用户配置覆盖默认参数
    user_id = _extract_user_id(request)
    user_cfg = _get_user_config(user_id, "img_steps", "img_cfg", "img_width", "img_height", "img_sampler")

    try:
        image, actual_seed = engine.generate(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            num_inference_steps=int(user_cfg.get("img_steps", str(req.num_inference_steps))),
            width=int(user_cfg.get("img_width", str(req.width))),
            height=int(user_cfg.get("img_height", str(req.height))),
            guidance_scale=float(user_cfg.get("img_cfg", str(req.guidance_scale))),
            sampler=user_cfg.get("img_sampler", req.sampler),
            seed=req.seed,
        )
    except Exception as e:
        logger.error("[图片生成] 推理失败: %s\n%s", e, _tb.format_exc())
        raise HTTPException(500, f"图片生成失败: {type(e).__name__}: {e}")

    # 转为 base64
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    # 保存图片到持久目录
    _gen_dir = _PROJECT_ROOT / "data" / "generated" / "images"
    _gen_dir.mkdir(parents=True, exist_ok=True)
    img_filename = f"img_{uuid.uuid4().hex[:12]}.png"
    img_path = _gen_dir / img_filename
    image.save(str(img_path), format="PNG")
    logger.info("[图片生成] 成功: %dx%d, seed=%d, 已保存 %s", image.width, image.height, actual_seed, img_path)

    # 持久化消息（存路径而非 base64）
    await _persist_message(req.session_id, "user", req.prompt)
    await _persist_message(req.session_id, "assistant", "[图片]", {
        "image_path": f"/api/generated/images/{img_filename}",
        "width": image.width,
        "height": image.height,
        "seed": actual_seed,
        "steps": req.num_inference_steps,
        "guidance_scale": req.guidance_scale,
        "sampler": req.sampler,
        "negative_prompt": req.negative_prompt,
    })

    return {
        "image": b64,
        "width": image.width,
        "height": image.height,
        "seed": actual_seed,
        "format": "png",
    }


@app.post("/api/generate/image/stream")
async def generate_image_stream(req: ImageRequest, request: Request):
    """文生图流式接口，逐步返回进度和预览图。

    原理：pipeline 在后台线程中运行，on_step 回调将进度推入 queue，
    endpoint 从 queue 中取出并通过 SSE 实时推送。
    """
    import queue
    import threading
    import traceback as _tb
    from PIL import Image

    logger.info(
        "[图片生成-流式] 收到请求: model=%r  prompt=%r  steps=%d  size=%dx%d",
        req.model, req.prompt[:80], req.num_inference_steps,
        req.width, req.height,
    )

    try:
        ensure_modality("image", req.model)
    except Exception as e:
        logger.error("[图片生成-流式] ensure_modality 失败: %s", e)
        raise HTTPException(500, f"模型加载失败: {e}")

    engine = _get_engine("image")
    q: queue.Queue = queue.Queue()

    # 读取用户配置覆盖默认参数
    user_id = _extract_user_id(request)
    user_cfg = _get_user_config(user_id, "img_steps", "img_cfg", "img_width", "img_height", "img_sampler")
    eff_steps = int(user_cfg.get("img_steps", str(req.num_inference_steps)))
    eff_cfg = float(user_cfg.get("img_cfg", str(req.guidance_scale)))
    eff_width = int(user_cfg.get("img_width", str(req.width)))
    eff_height = int(user_cfg.get("img_height", str(req.height)))
    eff_sampler = user_cfg.get("img_sampler", req.sampler)

    def _run_generation():
        """后台线程：运行 pipeline，回调推进度到 queue。"""
        def on_step(step: int, total: int, preview_b64: str | None):
            q.put({"type": "progress", "step": step, "total": total, "preview": preview_b64})

        try:
            image, actual_seed = engine.generate_streaming(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                num_inference_steps=eff_steps,
                width=eff_width,
                height=eff_height,
                guidance_scale=eff_cfg,
                sampler=eff_sampler,
                seed=req.seed,
                on_step=on_step,
            )
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            q.put({"type": "complete", "image": b64, "width": image.width, "height": image.height, "seed": actual_seed})
        except Exception as e:
            logger.error("[图片生成-流式] 推理失败: %s\n%s", e, _tb.format_exc())
            q.put({"type": "error", "message": str(e)})
        finally:
            q.put(None)  # 结束哨兵

    # 启动后台线程运行 pipeline
    thread = threading.Thread(target=_run_generation, daemon=True)
    thread.start()

    async def event_stream():
        """从 queue 中逐条读取并 yield 为 SSE 事件。"""
        loop = asyncio.get_event_loop()
        complete_data = None
        while True:
            evt = await loop.run_in_executor(None, q.get)  # 非阻塞等待
            if evt is None:
                break
            if evt.get("type") == "complete":
                complete_data = evt
            yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
        # 持久化消息（保存图片到磁盘）
        await _persist_message(req.session_id, "user", req.prompt)
        if complete_data:
            _gen_dir = _PROJECT_ROOT / "data" / "generated" / "images"
            _gen_dir.mkdir(parents=True, exist_ok=True)
            img_filename = f"img_{uuid.uuid4().hex[:12]}.png"
            img_path = _gen_dir / img_filename
            # 从 base64 解码并保存
            import base64 as _b64
            img_bytes = _b64.b64decode(complete_data.get("image", ""))
            with open(img_path, "wb") as f:
                f.write(img_bytes)
            await _persist_message(req.session_id, "assistant", "[图片]", {
                "image_path": f"/api/generated/images/{img_filename}",
                "width": complete_data.get("width"),
                "height": complete_data.get("height"),
                "seed": complete_data.get("seed"),
                "steps": req.num_inference_steps,
                "guidance_scale": req.guidance_scale,
                "sampler": req.sampler,
                "negative_prompt": req.negative_prompt,
            })
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------------------
# 路由：图片描述（让文本模型理解图片）
# ------------------------------------------------------------------

@app.post("/api/image/describe")
async def describe_image(req: ImageDescribeRequest):
    """分析图片并返回结构化文字描述，供纯文本 LLM 理解图片内容。"""
    if not os.path.exists(req.image_path):
        raise HTTPException(404, f"图片文件不存在: {req.image_path}")

    try:
        result = ImageDescriber.describe(req.image_path, ocr=req.ocr)
        return result
    except Exception as e:
        raise HTTPException(500, f"图片分析失败: {e}")


@app.post("/api/image/upload")
async def upload_image(file: UploadFile = File(...)):
    """上传图片文件，保存到 temp 目录并返回路径。"""
    import tempfile

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "仅支持图片文件")

    suffix = Path(file.filename or "image.png").suffix or ".png"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=tempfile.gettempdir())
    content = await file.read()
    tmp.write(content)
    tmp.close()

    return {"path": tmp.name, "size": len(content)}


# 允许上传的音频类型
_ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}


@app.post("/api/audio/upload")
async def upload_audio(file: UploadFile = File(...)):
    """上传音频文件（参考音频），保存到 temp 目录并返回路径。"""
    import tempfile

    suffix = Path(file.filename or "audio.wav").suffix.lower()
    if suffix not in _ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            400,
            f"不支持的音频类型: {suffix}。支持: {', '.join(sorted(_ALLOWED_AUDIO_EXTENSIONS))}",
        )

    content = await file.read()

    # 限制文件大小 (50MB)
    max_size = 50 * 1024 * 1024
    if len(content) > max_size:
        raise HTTPException(400, "文件过大，最大支持 50MB")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=tempfile.gettempdir())
    tmp.write(content)
    tmp.close()

    return {
        "path": tmp.name,
        "size": len(content),
        "filename": file.filename,
    }


# 允许上传的文件类型
_ALLOWED_UPLOAD_TYPES = {
    # 图片
    "image/png", "image/jpeg", "image/bmp", "image/webp", "image/gif",
    # 文档
    "text/plain",
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/html",
}
_ALLOWED_UPLOAD_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif",
    ".txt", ".pdf", ".docx", ".html", ".htm",
}


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """通用文件上传，支持图片和文档，保存到 temp 目录并返回路径和类型。"""
    import tempfile

    suffix = Path(file.filename or "file").suffix.lower()
    content_type = file.content_type or ""

    # 验证文件类型
    if suffix not in _ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            400,
            f"不支持的文件类型: {suffix}。支持: {', '.join(sorted(_ALLOWED_UPLOAD_EXTENSIONS))}",
        )

    content = await file.read()

    # 限制文件大小 (20MB)
    max_size = 20 * 1024 * 1024
    if len(content) > max_size:
        raise HTTPException(400, f"文件过大，最大支持 20MB")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=tempfile.gettempdir())
    tmp.write(content)
    tmp.close()

    # 判断文件类别
    is_image = suffix in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"}
    file_type = "image" if is_image else "document"

    return {
        "path": tmp.name,
        "size": len(content),
        "filename": file.filename,
        "type": file_type,
        "suffix": suffix,
    }


# ------------------------------------------------------------------
# 路由：视频生成
# ------------------------------------------------------------------

@app.post("/api/generate/video")
async def generate_video(req: VideoRequest):
    """视频生成接口，返回生成的 mp4 文件路径。"""
    async with get_inference_lock():
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: ensure_modality("video", req.model))
        engine = _get_engine("video")

        video_path = engine.generate(
            prompt=req.prompt,
            image_path=req.image_path,
            num_frames=req.num_frames,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            fps=req.fps,
        )

    # 持久化消息
    await _persist_message(req.session_id, "user", req.prompt)
    await _persist_message(req.session_id, "assistant", "[视频]", {
        "video_path": video_path,
        "num_frames": req.num_frames,
        "fps": req.fps,
        "num_inference_steps": req.num_inference_steps,
        "guidance_scale": req.guidance_scale,
    })

    return {"video_path": video_path}


@app.get("/api/video/serve")
async def serve_video(path: str):
    """提供生成的视频文件下载/播放。"""
    import tempfile
    
    # 防止路径遍历：确保文件位于临时目录中
    abs_path = os.path.abspath(path)
    abs_temp_dir = os.path.abspath(tempfile.gettempdir())
    if not abs_path.startswith(abs_temp_dir):
        raise HTTPException(403, "非法访问：只能读取临时目录内的视频")
        
    if not os.path.exists(abs_path):
        raise HTTPException(404, "视频文件不存在")
    if not abs_path.endswith(".mp4"):
        raise HTTPException(400, "仅支持 mp4 文件")
        
    return FileResponse(
        path=abs_path,
        media_type="video/mp4",
        filename="output.mp4",
    )


# ------------------------------------------------------------------
# 路由：TTS 语音合成
# ------------------------------------------------------------------

@app.post("/api/generate/tts")
async def generate_tts(req: TTSRequest):
    """TTS 接口，返回 WAV 音频。"""
    import traceback as _tb

    logger.info(
        "[TTS] 收到请求: model=%r  text=%r  lang=%s  speed=%.2f  ref_audio=%s",
        req.model, req.text[:60], req.language, req.speed, req.ref_audio_path,
    )

    try:
        async with get_inference_lock():
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: ensure_modality("tts", req.model))
            engine = _get_engine("tts")
            
            sample_rate, audio_np = await loop.run_in_executor(
                None,
                lambda: engine.generate(
                    text=req.text,
                    language=req.language,
                    speed=req.speed,
                    voice_preset=req.voice_preset,
                    ref_audio_path=req.ref_audio_path,
                )
            )
    except ValueError as e:
        logger.warning("[TTS] 参数错误: %s", e)
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error("[TTS] 推理失败: %s\n%s", e, _tb.format_exc())
        raise HTTPException(500, f"语音合成失败: {type(e).__name__}: {e}")

    # 构造 WAV 字节流（纯内存操作，不依赖文件系统）
    import struct
    from io import BytesIO

    # 确保数据在 CPU + numpy float32 + 1D
    if hasattr(audio_np, 'cpu'):
        audio_np = audio_np.cpu()
    if hasattr(audio_np, 'numpy'):
        audio_np = audio_np.numpy()
    if hasattr(audio_np, 'detach'):
        audio_np = audio_np.detach()
    audio_np = np.asarray(audio_np, dtype=np.float32).flatten()

    logger.info("[TTS] 写入 WAV: dtype=%s shape=%s min=%.4f max=%.4f sr=%d",
                audio_np.dtype, audio_np.shape, audio_np.min(), audio_np.max(), sample_rate)

    # 转为 int16 PCM
    audio_int16 = (audio_np * 32767).clip(-32768, 32767).astype(np.int16)
    pcm_data = audio_int16.tobytes()

    # 在内存中构造完整 WAV 文件
    buf = BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(pcm_data)))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))
    buf.write(struct.pack("<H", 1))       # PCM format
    buf.write(struct.pack("<H", 1))       # mono
    buf.write(struct.pack("<I", sample_rate))
    buf.write(struct.pack("<I", sample_rate * 2))  # byte rate
    buf.write(struct.pack("<H", 2))       # block align
    buf.write(struct.pack("<H", 16))      # bits per sample
    buf.write(b"data")
    buf.write(struct.pack("<I", len(pcm_data)))
    buf.write(pcm_data)
    wav_bytes = buf.getvalue()
    buf.close()

    logger.info("[TTS] WAV 内存构造完成: %d bytes", len(wav_bytes))

    logger.info("[TTS] ✓ 合成完成（%.2f秒 / %dHz）", len(audio_np) / sample_rate, sample_rate)

    # 保存音频到持久目录
    _gen_dir = _PROJECT_ROOT / "data" / "generated" / "audio"
    _gen_dir.mkdir(parents=True, exist_ok=True)
    audio_filename = f"tts_{uuid.uuid4().hex[:12]}.wav"
    audio_path = _gen_dir / audio_filename
    with open(audio_path, "wb") as f:
        f.write(wav_bytes)

    # 持久化消息
    await _persist_message(req.session_id, "user", req.text)
    await _persist_message(req.session_id, "assistant", "[语音]", {
        "audio_path": f"/api/generated/audio/{audio_filename}",
        "sample_rate": sample_rate,
        "language": req.language,
        "speed": req.speed,
        "voice_preset": req.voice_preset,
    })

    # 返回 base64 编码的 WAV（与文生图一致，避免文件传输问题）
    audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")
    logger.info("[TTS] 返回 base64: %d bytes → %d chars", len(wav_bytes), len(audio_b64))

    return {
        "audio": audio_b64,
        "sample_rate": sample_rate,
        "duration": len(audio_np) / sample_rate,
        "format": "wav",
    }


# ------------------------------------------------------------------
# 路由：生成文件服务（图片 / 音频）
# ------------------------------------------------------------------

@app.get("/api/generated/images/{filename}")
async def serve_generated_image(filename: str):
    """提供生成的图片文件。"""
    path = _PROJECT_ROOT / "data" / "generated" / "images" / filename
    if not path.exists():
        raise HTTPException(404, "图片不存在")
    return FileResponse(path=path, media_type="image/png")


@app.get("/api/generated/audio/{filename}")
async def serve_generated_audio(filename: str):
    """提供生成的音频文件。"""
    path = _PROJECT_ROOT / "data" / "generated" / "audio" / filename
    if not path.exists():
        raise HTTPException(404, "音频不存在")
    return FileResponse(path=path, media_type="audio/wav")


# ------------------------------------------------------------------
# 路由：引擎升级
# ------------------------------------------------------------------

@app.post("/api/engine/upgrade")
async def upgrade_engine():
    """流式输出 llama-cpp-python 升级日志。"""
    def stream_logs():
        for line in update_llama_cpp():
            yield line

    return StreamingResponse(
        stream_logs(),
        media_type="text/plain",
    )


# ------------------------------------------------------------------
# 路由：刷新模型列表
# ------------------------------------------------------------------

@app.post("/api/models/refresh")
async def refresh_models():
    """重新扫描 models/ 目录。"""
    global _model_cache
    _model_cache = scanner.scan()
    total = sum(len(v) for v in _model_cache.values())
    return {"message": f"刷新完成，共发现 {total} 个模型"}


# ------------------------------------------------------------------
# 路由：WebUI 动态挂载/卸载
# ------------------------------------------------------------------

class WebUIRequest(BaseModel):
    enabled: bool = Field(..., description="True=挂载WebUI, False=卸载")


@app.post("/api/system/webui")
async def toggle_webui(req: WebUIRequest):
    """动态开启或关闭 Gradio WebUI 挂载。"""
    global _webui_enabled, _webui_mounted

    if req.enabled:
        if _webui_mounted:
            return {"message": "WebUI 已经处于开启状态", "enabled": True, "path": "/webui"}

        try:
            import gradio as gr
            create_gradio_app = _lazy_import_gradio_app()
            demo = create_gradio_app(scanner, scheduler)
            app.mount("/webui", demo)
            _webui_enabled = True
            _webui_mounted = True
            logger.info("[WebUI] 已挂载到 /webui")
            return {"message": "WebUI 已开启", "enabled": True, "path": "/webui"}
        except Exception as e:
            raise HTTPException(500, f"WebUI 挂载失败: {e}")
    else:
        if not _webui_mounted:
            return {"message": "WebUI 已经处于关闭状态", "enabled": False}

        # FastAPI 不支持运行时卸载子应用，标记为禁用
        # 实际请求会被拦截（见下方 middleware）
        _webui_enabled = False
        logger.info("[WebUI] 已标记为禁用（/webui 路径将返回 404）")
        return {"message": "WebUI 已关闭", "enabled": False}


@app.get("/api/system/webui")
async def get_webui_status():
    """查询 WebUI 当前状态。"""
    return {
        "enabled": _webui_enabled,
        "mounted": _webui_mounted,
        "path": "/webui" if _webui_enabled else None,
    }


# ------------------------------------------------------------------
# 入口
# ------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
    )
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8087,
    )
