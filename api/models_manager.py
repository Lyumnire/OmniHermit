"""模型管理 API 路由。

路由：
    GET  /api/models/local          — 获取本地已检测模型列表
    POST /api/models/download       — 启动 HuggingFace 模型下载
    GET  /api/models/download/progress — 查询下载进度
    DELETE /api/models/delete       — 删除本地模型
    POST /api/models/refresh        — 刷新模型列表缓存
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from core.database import User, get_db
from core.scanner import ModelScanner

logger = logging.getLogger("models_manager")

# ------------------------------------------------------------------
# 路由
# ------------------------------------------------------------------

router = APIRouter(prefix="/api/models", tags=["models"])

# ------------------------------------------------------------------
# 模型根目录
# ------------------------------------------------------------------

_MODELS_ROOT = Path(__file__).resolve().parent.parent / "models"

# ------------------------------------------------------------------
# 下载任务管理
# ------------------------------------------------------------------

@dataclass
class DownloadTask:
    task_id: str
    repo_id: str
    filename: str | None
    modality: str
    status: str = "pending"  # pending / downloading / done / error
    progress: float = 0.0    # 0~100
    speed: float = 0.0       # MB/s
    total_size: float = 0.0  # bytes
    downloaded: float = 0.0  # bytes
    target_dir: str = ""
    error: str = ""
    started_at: float = field(default_factory=time.time)


# 全局下载任务表（进程内）
_download_tasks: dict[str, DownloadTask] = {}
_download_lock = threading.Lock()


def _start_download(task: DownloadTask) -> None:
    """在后台线程中执行下载，使用自定义 tqdm 拦截器追踪进度。"""

    class _ProgressTqdm:
        """自定义 tqdm 替代品，拦截 huggingface_hub 的进度回调并写入 DownloadTask。"""

        def __init__(self, *args, **kwargs):
            self._task = task
            self._total = kwargs.get("total") or 0
            self._n = 0
            self._start_time = time.time()
            self._last_update = 0.0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def update(self, n=1):
            self._n += n
            now = time.time()
            # 限制更新频率：每 200ms 最多写入一次，避免锁竞争
            if now - self._last_update < 0.2 and n > 0:
                return
            self._last_update = now

            elapsed = max(now - self._start_time, 0.001)
            self._task.downloaded = float(self._n)
            if self._total and self._total > 0:
                self._task.total_size = float(self._total)
                self._task.progress = min(100.0, (self._n / self._total) * 100)
                self._task.speed = (self._n / elapsed) / (1024 * 1024)  # MB/s
            else:
                # 无法确定总量时，按已下载量估算
                self._task.progress = 0.0
                self._task.speed = (self._n / elapsed) / (1024 * 1024)

        def set_description(self, *args, **kwargs):
            pass

        def set_postfix(self, *args, **kwargs):
            pass

        def close(self):
            pass

        @property
        def total(self):
            return self._total

        @total.setter
        def total(self, value):
            self._total = value or 0

        @property
        def n(self):
            return self._n

        @n.setter
        def n(self, value):
            self._n = value

        @property
        def format_dict(self):
            return {"n": self._n, "total": self._total}

    def _worker():
        try:
            task.status = "downloading"
            modality_dir = _MODELS_ROOT / task.modality
            modality_dir.mkdir(parents=True, exist_ok=True)

            # 目标文件夹名 = repo_id 最后一段
            model_name = task.repo_id.split("/")[-1]
            target = modality_dir / model_name
            task.target_dir = str(target)

            if task.filename:
                # 单文件下载（GGUF）
                from huggingface_hub import hf_hub_download
                hf_hub_download(
                    repo_id=task.repo_id,
                    filename=task.filename,
                    local_dir=str(target),
                    tqdm_class=_ProgressTqdm,
                )
            else:
                # 完整模型下载
                from huggingface_hub import snapshot_download
                snapshot_download(
                    repo_id=task.repo_id,
                    local_dir=str(target),
                    tqdm_class=_ProgressTqdm,
                )

            task.status = "done"
            task.progress = 100.0
            task.speed = 0.0
            logger.info("[下载] 完成: %s → %s", task.repo_id, task.target_dir)

        except Exception as e:
            task.status = "error"
            task.error = str(e)
            logger.error("[下载] 失败: %s — %s", task.repo_id, e)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()


# ------------------------------------------------------------------
# 导入认证依赖
# ------------------------------------------------------------------

from api.auth_history import get_current_user  # noqa: E402


# ------------------------------------------------------------------
# 请求模型
# ------------------------------------------------------------------

class DownloadRequest(BaseModel):
    repo_id: str = Field(..., description="HuggingFace repo ID，如 Qwen/Qwen3-0.6B")
    filename: str | None = Field(None, description="单文件名（GGUF 场景），为空则下载整个仓库")
    modality: str = Field(..., description="目标模态: llm / image / video / tts")


class DeleteRequest(BaseModel):
    path: str = Field(..., description="要删除的模型文件夹绝对路径")


# ------------------------------------------------------------------
# 路由实现
# ------------------------------------------------------------------

@router.get("/local")
async def list_local_models():
    """扫描本地 models/ 目录，返回已检测到的模型列表。"""
    scanner = ModelScanner(models_root=str(_MODELS_ROOT))
    cache = scanner.scan()

    result: dict[str, list[dict[str, Any]]] = {}
    for modality, models in cache.items():
        result[modality] = []
        for name, entry in models.items():
            if isinstance(entry, dict):
                # LLM 格式
                path = entry.get("path", "")
                path_str = str(path)
                fmt = "dir" if Path(path_str).is_dir() else Path(path_str).suffix.lstrip(".")
            else:
                # 其他模态
                path_str = str(entry)
                fmt = "dir" if Path(path_str).is_dir() else Path(path_str).suffix.lstrip(".")

            result[modality].append({
                "name": name,
                "path": path_str,
                "format": fmt,
            })

    return {"models": result}


@router.post("/download")
async def start_download(
    req: DownloadRequest,
    user: User = Depends(get_current_user),
):
    """启动模型下载任务。"""
    if req.modality not in ("llm", "image", "video", "tts"):
        raise HTTPException(400, f"无效的模态: {req.modality}")

    # 检查是否已有相同任务在下载
    with _download_lock:
        for t in _download_tasks.values():
            if t.repo_id == req.repo_id and t.status in ("pending", "downloading"):
                raise HTTPException(409, "该模型正在下载中")

    task = DownloadTask(
        task_id=str(uuid.uuid4())[:8],
        repo_id=req.repo_id,
        filename=req.filename,
        modality=req.modality,
    )

    with _download_lock:
        _download_tasks[task.task_id] = task

    _start_download(task)
    logger.info("[下载] 启动: %s → %s (task=%s)", req.repo_id, req.modality, task.task_id)

    return {"task_id": task.task_id}


@router.get("/download/progress")
async def get_download_progress(
    user: User = Depends(get_current_user),
):
    """查询所有下载任务的进度。"""
    with _download_lock:
        tasks = list(_download_tasks.values())

    # 清理已完成超过 5 分钟的任务
    now = time.time()
    with _download_lock:
        to_remove = [
            tid for tid, t in _download_tasks.items()
            if t.status in ("done", "error") and now - t.started_at > 300
        ]
        for tid in to_remove:
            del _download_tasks[tid]

    return {
        "tasks": [
            {
                "task_id": t.task_id,
                "repo_id": t.repo_id,
                "filename": t.filename,
                "modality": t.modality,
                "status": t.status,
                "progress": round(t.progress, 1),
                "speed": round(t.speed, 1),
                "total_size": t.total_size,
                "downloaded": t.downloaded,
                "target_dir": t.target_dir,
                "error": t.error,
            }
            for t in tasks
        ]
    }


@router.delete("/delete")
async def delete_model(
    req: DeleteRequest,
    user: User = Depends(get_current_user),
):
    """安全删除模型文件夹。"""
    target = Path(req.path).resolve()

    # 安全检查：必须在 models/ 目录下
    try:
        target.relative_to(_MODELS_ROOT.resolve())
    except ValueError:
        raise HTTPException(400, "只能删除 models/ 目录下的模型")

    if not target.exists():
        raise HTTPException(404, "模型路径不存在")

    if not target.is_dir():
        raise HTTPException(400, "路径不是一个模型文件夹")

    # 检查是否正在被引擎使用
    # （简单检查：如果 scheduler 当前加载了这个路径，拒绝删除）
    try:
        from core.scheduler import ModelScheduler
        # 通过 import cycle 避免问题，直接检查路径
        import server as _srv
        if _srv.scheduler and _srv.scheduler.current_active_model_path:
            if str(target) in str(_srv.scheduler.current_active_model_path):
                raise HTTPException(409, "该模型正在使用中，无法删除")
    except HTTPException:
        raise
    except Exception:
        pass  # 如果无法检查，允许删除

    shutil.rmtree(target)
    logger.info("[删除] 模型已删除: %s", target)

    return {"message": f"已删除: {target.name}"}


@router.post("/refresh")
async def refresh_models(
    user: User = Depends(get_current_user),
):
    """触发模型列表刷新。"""
    return {"message": "请刷新页面以查看最新模型列表"}
