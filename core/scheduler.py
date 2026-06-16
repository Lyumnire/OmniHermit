from __future__ import annotations

import gc
import logging
import threading
from typing import Any, Callable

import torch

logger = logging.getLogger(__name__)


class ModelScheduler:
    """全局显存调度状态机。

    保证同一时刻只有一个模型占用 VRAM。
    核心状态：current_active_modality + current_active_model_path。
    """

    def __init__(self) -> None:
        # 当前占用显存的模态名（如 "llm"、"image"），None 表示空闲
        self.current_active_modality: str | None = None
        # 当前加载的模型文件/目录路径
        self.current_active_model_path: str | None = None
        # 模态 → 引擎实例映射
        self.engines: dict[str, Any] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 核心：模态切换（绝对排他）
    # ------------------------------------------------------------------

    def switch_modality(
        self,
        target_modality: str,
        target_path: str,
        engine_factory: Callable[[], Any],
    ) -> None:
        """切换模态：卸载旧引擎 → 清理显存 → 加载新引擎。

        Args:
            target_modality: 目标模态名（如 "llm"、"image"）。
            target_path: 目标模型的文件/目录路径。
            engine_factory: 工厂函数，返回一个已配置但未加载的引擎实例。
        """
        with self._lock:
            # ---- 拦判：完全相同的模态+路径，跳过 ----
            if (
                self.current_active_modality == target_modality
                and self.current_active_model_path == target_path
            ):
                logger.info(
                    "[调度] 模态 '%s' 路径 '%s' 已在显存中，无需切换",
                    target_modality,
                    target_path,
                )
                return

            # ---- 卸载：显存中有旧引擎 ----
            if self.current_active_modality is not None:
                old_modality = self.current_active_modality
                old_engine = self.engines.get(old_modality)
                if old_engine is not None:
                    logger.info(
                        "[调度] 开始卸载旧引擎 '%s' …",
                        old_modality,
                    )
                    old_engine.unload()
                    logger.info("[调度] 引擎 '%s' 已卸载", old_modality)
                self.current_active_modality = None
                self.current_active_model_path = None

            # ---- 清理显存 ----
            logger.info("[调度] 正在清空显存 …")
            self._cleanup_gpu()
            self._log_vram_status(label="清理后")

            # ---- 加载新引擎 ----
            logger.info(
                "[调度] 正在加载模态 '%s' → %s",
                target_modality,
                target_path,
            )
            engine = engine_factory()
            engine.load()
            self.engines[target_modality] = engine

            # ---- 更新状态 ----
            self.current_active_modality = target_modality
            self.current_active_model_path = target_path

            self._log_vram_status(label="加载后")
            logger.info(
                "[调度] ✓ 模态切换完成：%s 已就绪",
                target_modality,
            )

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def get_engine(self, modality: str) -> Any | None:
        """获取指定模态的引擎实例。"""
        return self.engines.get(modality)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    @staticmethod
    def _cleanup_gpu() -> None:
        """强制回收 GPU 显存碎片。"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    @staticmethod
    def _log_vram_status(label: str = "") -> None:
        """打印当前显存占用快照。"""
        if not torch.cuda.is_available():
            logger.info("[显存] CUDA 不可用，跳过显存报告")
            return
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        total = torch.cuda.get_device_properties(0).total_memory / 1024**2
        logger.info(
            "[显存] %s | 已分配: %.1f MB | 已保留: %.1f MB | 总计: %.1f MB",
            label,
            allocated,
            reserved,
            total,
        )
