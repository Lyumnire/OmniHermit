"""视频生成引擎 — 基于 diffusers pipeline 的模型无关实现。

通过 DiffusionPipeline.from_pretrained() 自动检测并加载模型，
不硬编码任何特定模型架构（Wan、CogVideoX、SVD 等均可透明支持）。
新增模型只需放到 models/video/ 目录下，引擎自动识别。
"""

from __future__ import annotations

import gc
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from engines.base_engine import BaseModelEngine

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# 环境变量
# ------------------------------------------------------------------
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ------------------------------------------------------------------
# triton/xformers 兼容补丁（与 image_engine 保持一致）
# 必须在 import diffusers 之前生效
# ------------------------------------------------------------------
try:
    from triton.runtime.jit import JITCallable as _JITCallable
    if not getattr(_JITCallable, "_patched_src_prop", False):
        def _patched_get_src(self):
            return self._src
        def _patched_set_src(self, new_src):
            self._unsafe_update_src(new_src)
        _JITCallable.src = property(_patched_get_src, _patched_set_src)
        _JITCallable._patched_src_prop = True
        logging.getLogger("video_engine.compat").info(
            "[兼容补丁] 已修复 triton JITCallable.src setter"
        )
except Exception:
    pass


# ------------------------------------------------------------------
# VideoEngine
# ------------------------------------------------------------------

class VideoEngine(BaseModelEngine):
    """视频生成引擎 — 模型无关，通过 diffusers pipeline 统一加载。

    支持的模型架构（取决于 diffusers 版本）：
    - CogVideoX (text2video / image2video)
    - Stable Video Diffusion (image2video)
    - AnimateDiff (text2video)
    - Wan2.1 (需 diffusers >= 0.32)
    - 任何未来通过 diffusers 支持的视频模型

    使用方式：将模型目录放到 models/video/ 下即可，
    引擎通过目录中的 config.json 自动识别 pipeline 类型。
    """

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._pipeline: Any = None
        self._pipeline_cls_name: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    # ------------------------------------------------------------------
    # BaseModelEngine 接口
    # ------------------------------------------------------------------

    def load(self, device: str = "cuda") -> None:
        """加载视频生成模型。"""
        if self._pipeline is not None:
            logger.info("[VideoEngine] 模型已加载，跳过重复加载")
            return

        path = self._model_path
        if not path.is_dir():
            raise FileNotFoundError(f"视频模型必须是目录: {path}")

        logger.info("[VideoEngine] 正在加载模型: %s", path.name)

        try:
            self._pipeline = self._load_pipeline(path, device)
            self._pipeline_cls_name = type(self._pipeline).__name__
            logger.info("[VideoEngine] ✓ 模型已就绪 (pipeline: %s)", self._pipeline_cls_name)

        except Exception as e:
            msg = (
                f"\n{'='*60}\n"
                f"[VideoEngine] 模型加载失败: {path.name}\n"
                f"错误: {type(e).__name__}: {e}\n"
                f"{'='*60}\n"
                f"可能原因:\n"
                f"  1. 当前 diffusers 版本不支持此模型架构\n"
                f"     请尝试: pip install diffusers --upgrade\n"
                f"  2. 模型文件不完整或格式不兼容\n"
                f"  3. 显存不足 — 请先卸载其他模型\n"
                f"{'='*60}"
            )
            logger.error(msg)
            raise RuntimeError(msg) from e

    def unload(self) -> None:
        """释放模型并清空 CUDA 缓存。"""
        if self._pipeline is None:
            return
        logger.info("[VideoEngine] 正在卸载模型 …")
        del self._pipeline
        self._pipeline = None
        self._pipeline_cls_name = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        logger.info("[VideoEngine] ✓ 模型已卸载，显存及碎片已清理")

    def generate(
        self,
        prompt: str,
        image_path: str | None = None,
        *,
        num_frames: int = 49,
        num_inference_steps: int = 50,
        guidance_scale: float = 6.0,
        fps: int = 8,
    ) -> str:
        """生成视频，返回 .mp4 文件的绝对路径。

        自动根据 pipeline 能力选择 text2video 或 image2video 模式。
        """
        if self._pipeline is None:
            raise RuntimeError("模型未加载，请先调用 load()")

        output_path = self._make_output_path()

        logger.info("[VideoEngine] 开始生成视频 …")
        logger.info("[VideoEngine] 提示词: %s", prompt[:100])
        logger.info("[VideoEngine] 参数: frames=%d, steps=%d, guidance=%.1f, fps=%d",
                    num_frames, num_inference_steps, guidance_scale, fps)

        try:
            import gc

            # 构造 pipeline 调用参数
            kwargs: dict[str, Any] = dict(
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                num_frames=num_frames,
            )

            # 如果有参考图片且 pipeline 支持 image 参数（I2V 模式）
            if image_path and os.path.exists(image_path):
                from PIL import Image as PILImage
                ref_image = PILImage.open(image_path).convert("RGB")
                if self._supports_image_input():
                    kwargs["image"] = ref_image
                    logger.info("[VideoEngine] 使用图生视频模式 (I2V)")

            # 调用 pipeline（torch.inference_mode 由 diffusers 内部管理）
            result = self._pipeline(**kwargs)

            gc.collect()

            # 从结果中提取视频帧并保存为 mp4
            video_frames = self._extract_frames(result)
            self._save_video(video_frames, output_path, fps)

            logger.info("[VideoEngine] ✓ 视频已保存: %s", output_path)
            return output_path

        except Exception as e:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.error("[VideoEngine] 视频生成失败: %s", e)
            raise

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _load_pipeline(self, path: Path, device: str) -> Any:
        """加载 pipeline 并启用 CPU offload，控制峰值内存。

        策略：不强制 float16（用模型原生 bfloat16 避免精度溢出），
        low_cpu_mem_usage=True 减少加载时的临时内存开销，
        enable_sequential_cpu_offload() 逐层搬 GPU，峰值最低。
        """
        import gc
        from diffusers import DiffusionPipeline

        # 检查 GPU 是否支持 bfloat16
        bf16_ok = torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16_ok else torch.float16
        logger.info("[VideoEngine] 加载 pipeline（dtype=%s, bfloat16_supported=%s）…",
                    "bfloat16" if bf16_ok else "float16", bf16_ok)

        pipe = DiffusionPipeline.from_pretrained(
            str(path),
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        gc.collect()

        # 动态探测物理显存，分配最优卸载策略，适配所有主流消费级显卡
        try:
            vram_bytes = torch.cuda.get_device_properties(device).total_memory
            vram_gb = vram_bytes / (1024 ** 3)
            logger.info("[VideoEngine] 探测到物理显存: %.1f GB", vram_gb)
            
            import psutil
            ram_gb = psutil.virtual_memory().available / (1024 ** 3)
            logger.info("[VideoEngine] 探测到可用系统内存: %.1f GB", ram_gb)

            # 视频模型往往体积庞大 (10GB-16GB)。
            # Offload 的本质是将模型放在系统内存 (RAM) 中，用到时再搬入显存 (VRAM)。
            # 如果用户的显存极大 (>= 18GB)，足以塞下整个模型，且系统内存吃紧时，直接塞进显存是最佳选择！
            if vram_gb >= 18.0:
                pipe = pipe.to(device)
                logger.info("[VideoEngine] 显存极度充裕 (>=18GB)，放弃 Offload 直接全量加载到 GPU，释放系统内存压力！")
            elif vram_gb >= 14.0:
                pipe.enable_model_cpu_offload()
                logger.info("[VideoEngine] 显存充裕 (>=14GB)，已启用 model_cpu_offload (速度快)")
            else:
                pipe.enable_sequential_cpu_offload()
                logger.info("[VideoEngine] 显存受限 (<14GB)，已启用 sequential_cpu_offload (极省显存，防 OOM)")
        except Exception as e:
            logger.warning("[VideoEngine] 显存探测或 Offload 挂载失败，将直接加载到 GPU: %s", e)
            pipe = pipe.to(device)

        return pipe

    def _supports_image_input(self) -> bool:
        """检查当前 pipeline 是否支持 image 参数（图生视频）。"""
        if self._pipeline is None:
            return False
        try:
            import inspect
            sig = inspect.signature(self._pipeline.__call__)
            return "image" in sig.parameters or "image_latents" in sig.parameters
        except Exception:
            return False

    @staticmethod
    def _extract_frames(result: Any) -> np.ndarray:
        """从 pipeline 输出中提取视频帧，统一转为 numpy 数组。

        不同 pipeline 的输出格式不同：
        - CogVideoX: result.frames[0] → list[PIL.Image] 或 np.ndarray
        - SVD: result.frames[0] → list[PIL.Image]
        - AnimateDiff: result.frames[0] → list[PIL.Image]
        - Wan (diffusers >= 0.32): result.frames[0] → np.ndarray
        """
        # 尝试标准 frames 属性
        frames = getattr(result, "frames", None)
        if frames is not None:
            frames = frames[0] if isinstance(frames, (list, tuple)) and len(frames) > 0 else frames
            if isinstance(frames, np.ndarray):
                return frames
            if isinstance(frames, list) and len(frames) > 0:
                # list of PIL Images
                if hasattr(frames[0], "convert"):
                    return np.stack([np.array(f.convert("RGB")) for f in frames])
                # list of tensors
                if isinstance(frames[0], torch.Tensor):
                    tensors = torch.stack(frames)
                    return (tensors.permute(0, 2, 3, 1).cpu().float().numpy() * 255).astype(np.uint8)

        # 尝试 images 属性（某些 pipeline 用 images 代替 frames）
        images = getattr(result, "images", None)
        if images is not None:
            if isinstance(images, np.ndarray):
                # 如果只有一个帧，扩展为序列
                if images.ndim == 3:
                    images = np.expand_dims(images, 0)
                return images
            if isinstance(images, list) and len(images) > 0:
                if hasattr(images[0], "convert"):
                    return np.stack([np.array(f.convert("RGB")) for f in images])

        raise RuntimeError(
            f"无法从 pipeline 输出中提取视频帧。\n"
            f"输出类型: {type(result).__name__}\n"
            f"可用属性: {[a for a in dir(result) if not a.startswith('_')]}"
        )

    @staticmethod
    def _save_video(frames: np.ndarray, output_path: str, fps: int) -> None:
        """将 numpy 帧数组保存为 mp4 视频文件。"""
        import imageio

        # 确保帧格式正确: (N, H, W, C), uint8
        if frames.dtype != np.uint8:
            if frames.max() <= 1.0:
                frames = (frames * 255).astype(np.uint8)
            else:
                frames = frames.astype(np.uint8)

        writer = imageio.get_writer(output_path, fps=fps, codec="libx264", quality=8)
        for frame in frames:
            writer.append_data(frame)
        writer.close()

    @staticmethod
    def _make_output_path() -> str:
        """生成临时输出文件路径。"""
        tmp_dir = tempfile.mkdtemp(prefix="video_gen_")
        return os.path.join(tmp_dir, "output.mp4")
