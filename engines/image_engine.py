from __future__ import annotations

import base64
import gc
import io
import logging
import os
from pathlib import Path
from typing import Any

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ------------------------------------------------------------------
# 兼容性补丁 1：triton 3.7 移除了 JITCallable.src 的 setter，
# 而 xformers 0.0.28 仍通过 jitted_fn.src = ... 赋值。
# 必须在 import xformers / diffusers 之前修复。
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
        logging.getLogger("image_engine.compat").info(
            "[兼容补丁] 已修复 triton JITCallable.src setter"
        )
except Exception:
    pass

# ------------------------------------------------------------------
# 兼容性补丁 2：transformers 4.44+ 移除了 CLIPTextModel.text_model，
# 但 diffusers 的 from_single_file 和 LoRA 加载仍依赖此属性。
# 补丁：让 CLIPTextModel 实例的 text_model 属性返回自身。
# ------------------------------------------------------------------

import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler,
    DDIMScheduler,
    PNDMScheduler,
    UniPCMultistepScheduler,
)
from PIL import Image

from engines.base_engine import BaseModelEngine

logger = logging.getLogger(__name__)

# 兼容性补丁：transformers 5.13+ 的 CLIPTextModel 不再有 embeddings/encoder/final_layer_norm，
# 它们移到了 self.text_model 下面。diffusers 的 from_single_file 直接访问 model.embeddings
# 会报 AttributeError。统一加属性代理，让新旧版本都能正常工作。
try:
    from transformers import CLIPTextModel as _CLIPTextModel
    _has_direct = hasattr(_CLIPTextModel, "embeddings")

    if not _has_direct:
        # text_model 是实例属性（在 __init__ 中设置），不是类属性，所以用实例检测
        _test_cfg = _CLIPTextModel.config_class() if hasattr(_CLIPTextModel, 'config_class') else None
        _has_text_model = False
        if _test_cfg:
            try:
                _has_text_model = hasattr(_CLIPTextModel(_test_cfg), "text_model")
            except Exception:
                pass

        if _has_text_model:
            # transformers 5.13+：实例有 text_model → 加属性代理
            _CLIPTextModel.embeddings = property(lambda self: self.text_model.embeddings)
            _CLIPTextModel.encoder = property(lambda self: self.text_model.encoder)
            _CLIPTextModel.final_layer_norm = property(lambda self: self.text_model.final_layer_norm)
            logger.info("[ImageEngine] 已应用 CLIPTextModel 属性代理补丁（5.13+）")
        else:
            # transformers 4.44~5.12：无 text_model → 加 text_model=self
            _CLIPTextModel.text_model = property(lambda self: self)
            logger.info("[ImageEngine] 已应用 CLIPTextModel.text_model 兼容补丁（4.44~5.12）")
except ImportError:
    pass

# 兼容性补丁：新版 transformers 的 CLIPTextModel.forward 有装饰器
# @capture_outputs 和 @merge_with_config_defaults，我们的 stub 实现不完整，
# 导致 forward 返回格式错误。正确实现 capture_outputs stub。
try:
    import transformers.utils.output_capturing as _oc_mod
    if hasattr(_oc_mod, "capture_outputs") and not getattr(_oc_mod.capture_outputs, "_is_real", False):
        def _capture_outputs_stub(func=None, *, tie_last_hidden_states=True):
            if func is None:
                return lambda f: f
            import functools
            @functools.wraps(func)
            def wrapper(self, *args, **kwargs):
                kwargs.pop("return_dict", None)
                kwargs.pop("output_hidden_states", None)
                kwargs.pop("output_attentions", None)
                return func(self, *args, **kwargs)
            wrapper._is_real = True
            return wrapper
        _oc_mod.capture_outputs = _capture_outputs_stub
        logger.info("[ImageEngine] 已应用 capture_outputs stub 修复")
except Exception as e:
    logger.warning("[ImageEngine] capture_outputs stub 应用失败: %s", e)

# 兼容性补丁：新版 transformers 的 CLIPTextModel.forward 硬编码 is_causal=True，
# 导致 CLS token 只能 attend 自己，prompt 编码失效。
# 直接替换 forward 方法为无 is_causal 的版本。
try:
    import transformers.models.clip.modeling_clip as _clip_mod

    if not getattr(_clip_mod.CLIPTextModel, "_is_causal_patched", False):
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        from transformers.modeling_attn_mask_utils import (
            _create_4d_causal_attention_mask,
            _prepare_4d_attention_mask,
        )

        def _clip_forward_no_causal(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            **kwargs,
        ):
            if input_ids is None:
                raise ValueError("You have to specify input_ids")
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
            # 属性代理已在上方补丁中设置，self.embeddings/encoder/final_layer_norm 可直接使用
            hidden_states = self.embeddings(input_ids=input_ids, position_ids=position_ids)
            # 使用旧版的 4D causal mask（与旧版 transformers 一致）
            causal_attention_mask = _create_4d_causal_attention_mask(
                input_shape, hidden_states.dtype, device=hidden_states.device,
            )
            # 合并用户 attention_mask 和 causal mask
            if attention_mask is not None:
                attention_mask = _prepare_4d_attention_mask(attention_mask, hidden_states.dtype)
                if causal_attention_mask is not None:
                    attention_mask = attention_mask + causal_attention_mask
            else:
                attention_mask = causal_attention_mask
            kwargs.pop("is_causal", None)
            kwargs.pop("output_hidden_states", None)
            kwargs.pop("output_attentions", None)
            kwargs.pop("return_dict", None)
            encoder_outputs = self.encoder(
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                **kwargs,
            )
            last_hidden_state = self.final_layer_norm(encoder_outputs.last_hidden_state)
            pooler_output = last_hidden_state[
                torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device),
                input_ids.to(dtype=torch.int, device=last_hidden_state.device).argmax(dim=-1),
            ]
            return BaseModelOutputWithPooling(
                last_hidden_state=last_hidden_state, pooler_output=pooler_output,
            )

        _clip_mod.CLIPTextModel.forward = _clip_forward_no_causal
        _clip_mod.CLIPTextModel._is_causal_patched = True
        logger.info("[ImageEngine] 已应用 CLIPTextModel forward 替换补丁（无 is_causal）")
except Exception as e:
    logger.warning("[ImageEngine] CLIPTextModel forward 替换失败: %s", e)

# 采样方法映射表
SAMPLER_MAP: dict[str, type] = {
    "euler_a": EulerAncestralDiscreteScheduler,
    "euler": EulerDiscreteScheduler,
    "dpm++_2m": DPMSolverMultistepScheduler,
    "dpm++_sde": DPMSolverSinglestepScheduler,
    "ddim": DDIMScheduler,
    "pndm": PNDMScheduler,
    "unipc": UniPCMultistepScheduler,
}


def _fix_text_encoder_meta(pipe: Any, safetensors_path: str, device: str, dtype: torch.dtype) -> None:
    """修复 text_encoder 在 meta 设备上的问题。

    from_single_file 在某些情况下可能无法正确加载 text_encoder 的权重，
    我们从 safetensors 手动加载权重到 text_encoder。
    A1111 格式前缀: cond_stage_model.transformer.text_model.*
    """
    from safetensors.torch import load_file

    te = getattr(pipe, "text_encoder", None)
    if te is None:
        return

    # 检查是否在 meta 设备上
    on_meta = any(p.device.type == "meta" for p in te.parameters())
    if not on_meta:
        te.to(device)
        return

    logger.info("[ImageEngine] text_encoder 在 meta 设备上，手动加载权重 …")

    # 读取 safetensors 中的 text_encoder 权重
    all_weights = load_file(safetensors_path, device="cpu")

    # A1111 格式前缀: cond_stage_model.transformer.text_model.
    # CLIPTextModel state_dict keys: embeddings.xxx, encoder.layers.N.xxx, final_layer_norm.xxx
    prefix = "cond_stage_model.transformer.text_model."
    te_weights = {}
    for k, v in all_weights.items():
        if k.startswith(prefix):
            bare_key = k[len(prefix):]
            te_weights[bare_key] = v.to(dtype)

    del all_weights

    if not te_weights:
        logger.warning("[ImageEngine] safetensors 中未找到 text_encoder 权重 (前缀 '%s')", prefix)
        te.to(device)
        return

    # to_empty 在目标设备上分配空间，然后注入权重
    # 必须使用原始 config 创建新实例，否则默认 hidden_size=512 与 SD1.5 的 768 不匹配
    logger.info("[ImageEngine] text_encoder: 加载 %d 个权重到 %s", len(te_weights), device)
    from transformers import CLIPTextModel as _CLIPTextModel
    empty_te = _CLIPTextModel._from_config(te.config)
    empty_te = empty_te.to_empty(device=device)
    # 先把权重移到目标设备，再用 assign=True 直接赋值
    te_weights = {k: v.to(device) for k, v in te_weights.items()}
    empty_te.load_state_dict(te_weights, assign=True, strict=False)
    # 修复 position_ids buffer：to_empty 后 position_ids 全为 0，需要手动初始化
    # position_ids 应为 [0, 1, 2, ..., max_position_embeddings-1]
    empty_te.embeddings.position_ids = torch.arange(
        empty_te.config.max_position_embeddings, device=device
    ).unsqueeze(0)
    pipe.text_encoder = empty_te

    logger.info("[ImageEngine] text_encoder 修复完成")


def _move_pipe_to_device(pipe: Any, device: str, safetensors_path: str, dtype: torch.dtype) -> None:
    """将管线迁移到目标设备，兼容 meta tensor。"""
    # 先尝试正常迁移
    try:
        pipe.to(device)
    except RuntimeError as e:
        if "meta" not in str(e).lower():
            raise
        logger.warning("[ImageEngine] .to(device) 失败: %s", e)

    # 检查并修复 meta 组件
    for attr in ("unet", "text_encoder", "vae", "text_encoder_2"):
        comp = getattr(pipe, attr, None)
        if comp is None:
            continue
        on_meta = any(p.device.type == "meta" for p in comp.parameters())
        if on_meta:
            logger.info("[ImageEngine] 组件 '%s' 仍在 meta 设备上，尝试修复 …", attr)
            if attr == "text_encoder":
                _fix_text_encoder_meta(pipe, safetensors_path, device, dtype)
            else:
                # 对于其他组件，尝试 to_empty（权重应该已被 from_single_file 加载）
                try:
                    empty = comp.to_empty(device=device)
                    setattr(pipe, attr, empty)
                    logger.info("[ImageEngine] 组件 '%s' 已迁移到 %s (to_empty)", attr, device)
                except Exception as e:
                    logger.error("[ImageEngine] 组件 '%s' 迁移失败: %s", attr, e)
        else:
            comp.to(device)


class ImageEngine(BaseModelEngine):
    """文生图引擎：自动识别 SD1.5 / SDXL，fp16 推理。"""

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = str(model_path)
        self._pipe: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    # ------------------------------------------------------------------
    # BaseModelEngine 接口
    # ------------------------------------------------------------------

    def load(self, device: str = "cuda") -> None:
        """从单文件 .safetensors 加载模型，自动回退 SDXL → SD1.5。"""
        if self._pipe is not None:
            logger.info("[ImageEngine] 模型已加载，跳过重复加载")
            return

        path = Path(self._model_path)
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {self._model_path}")

        logger.info("[ImageEngine] 正在加载模型: %s (float16 → %s)", path.name, device)

        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch.float16,
            "local_files_only": False,
        }

        def _try_load_sd15(kwargs: dict[str, Any]):
            """尝试以 SD1.5 架构加载。"""
            logger.info("[ImageEngine] 尝试以 SD1.5 架构加载 …")
            self._pipe = StableDiffusionPipeline.from_single_file(
                self._model_path,
                **kwargs,
            )
            logger.info("[ImageEngine] 识别为 SD1.5 架构")

        def _try_load_sdxl(kwargs: dict[str, Any]):
            """尝试以 SDXL 架构加载。"""
            logger.info("[ImageEngine] 回退尝试 SDXL 架构 …")
            self._pipe = StableDiffusionXLPipeline.from_single_file(
                self._model_path,
                **kwargs,
            )
            logger.info("[ImageEngine] 识别为 SDXL 架构")

        def _is_network_error(e: Exception) -> bool:
            """判断是否为网络/SSL 错误。"""
            err_str = str(e).lower()
            return any(kw in err_str for kw in ("ssl", "maxretry", "connection", "eof occurred", "network"))

        def _load_with_fallback(load_fn, kwargs: dict[str, Any]):
            """加载并处理网络错误回退。"""
            try:
                load_fn(kwargs)
            except Exception as e:
                if _is_network_error(e):
                    logger.warning("[ImageEngine] 网络错误，回退至本地缓存模式: %s", e)
                    local_kwargs = {**kwargs, "local_files_only": True}
                    load_fn(local_kwargs)
                else:
                    raise

        # ---- 第一次尝试：SD1.5 ----
        try:
            _load_with_fallback(_try_load_sd15, load_kwargs)
        except (ValueError, RuntimeError) as e:
            err_msg = str(e).lower()
            is_arch_mismatch = (
                "unet" in err_msg
                or "model_type" in err_msg
                or "sd-vae" in err_msg
                or "not a valid" in err_msg
                or "config" in err_msg
            )
            if not is_arch_mismatch:
                self._pipe = None
                self._raise_load_error(path, e)

            # ---- 第二次尝试：SDXL ----
            try:
                _load_with_fallback(_try_load_sdxl, load_kwargs)
            except Exception as e2:
                self._pipe = None
                self._raise_load_error(path, e, e2)
        except Exception as e:
            self._pipe = None
            self._raise_load_error(path, e)

        # 移动到目标设备（兼容 meta tensor）
        try:
            _move_pipe_to_device(self._pipe, device, self._model_path, torch.float16)
        except Exception as e:
            self._pipe = None
            raise RuntimeError(
                f"模型移至 {device} 失败: {e}\n可能原因: 显存不足，请先卸载其他模型"
            ) from e

        self._pipe.safety_checker = None
        logger.info("[ImageEngine] ✓ 模型已就绪（%s / fp16）", device)

    def unload(self) -> None:
        """释放管线并清空 CUDA 缓存。"""
        if self._pipe is None:
            return
        logger.info("[ImageEngine] 正在卸载模型 …")
        del self._pipe
        self._pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[ImageEngine] ✓ 模型已卸载，显存已释放")

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        *,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        width: int = 512,
        height: int = 512,
        sampler: str = "default",
        seed: int = -1,
    ) -> Image.Image:
        """文生图推理，返回 PIL Image。"""
        if self._pipe is None:
            raise RuntimeError("模型未加载，请先调用 load()")

        # 切换采样方法
        if sampler != "default" and sampler in SAMPLER_MAP:
            sched_cls = SAMPLER_MAP[sampler]
            self._pipe.scheduler = sched_cls.from_config(self._pipe.scheduler.config)
            logger.info("[ImageEngine] 采样器切换为: %s", sampler)

        logger.info(
            "[ImageEngine] 生成中 … prompt=%r  neg=%r  steps=%d  size=%dx%d  cfg=%.1f  sampler=%s  seed=%d",
            prompt[:80], negative_prompt[:80] if negative_prompt else "(none)",
            num_inference_steps, width, height, guidance_scale, sampler, seed,
        )

        if seed >= 0:
            actual_seed = seed
        else:
            actual_seed = torch.randint(0, 2**32, (1,)).item()
        generator = torch.Generator(device="cuda").manual_seed(actual_seed)

        try:
            result = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                generator=generator,
            )
        except Exception as e:
            logger.error("[ImageEngine] 推理执行失败: %s: %s", type(e).__name__, e)
            raise

        image: Image.Image = result.images[0]
        logger.info("[ImageEngine] ✓ 生成完成 (%dx%d) seed=%d", image.width, image.height, actual_seed)
        return image, actual_seed

    def generate_streaming(
        self,
        prompt: str,
        negative_prompt: str = "",
        *,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        width: int = 512,
        height: int = 512,
        sampler: str = "default",
        seed: int = -1,
        on_step=None,
    ) -> Image.Image:
        """文生图推理（流式进度），通过 on_step(step, total, preview_b64) 回报进度。

        注意：on_step 在 pipeline 内部的去噪循环中同步调用，
        不可在 on_step 中 yield（会导致嵌套生成器错误）。
        服务端应使用 threading + queue 模式来实现真正的流式推送。
        """
        if self._pipe is None:
            raise RuntimeError("模型未加载，请先调用 load()")

        if sampler != "default" and sampler in SAMPLER_MAP:
            sched_cls = SAMPLER_MAP[sampler]
            self._pipe.scheduler = sched_cls.from_config(self._pipe.scheduler.config)
            logger.info("[ImageEngine] 采样器切换为: %s", sampler)

        logger.info(
            "[ImageEngine] 流式生成中 … prompt=%r  neg=%r  steps=%d  size=%dx%d  cfg=%.1f  sampler=%s  seed=%d",
            prompt[:80], negative_prompt[:80] if negative_prompt else "(none)",
            num_inference_steps, width, height, guidance_scale, sampler, seed,
        )

        vae = self._pipe.vae
        scaling_factor = getattr(vae.config, "scaling_factor", 0.18215)

        def _step_callback(pipe, step_index, timestep, callback_kwargs):
            if on_step is not None:
                latents = callback_kwargs.get("latents")
                if latents is not None:
                    try:
                        with torch.no_grad():
                            decoded = vae.decode(latents / scaling_factor).sample
                        preview = self._latents_to_preview_b64(decoded)
                    except Exception:
                        preview = None
                    on_step(step_index + 1, num_inference_steps, preview)
            return callback_kwargs

        if seed >= 0:
            actual_seed = seed
        else:
            actual_seed = torch.randint(0, 2**32, (1,)).item()
        generator = torch.Generator(device="cuda").manual_seed(actual_seed)

        try:
            result = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                generator=generator,
                callback_on_step_end=_step_callback,
            )
        except Exception as e:
            logger.error("[ImageEngine] 推理执行失败: %s: %s", type(e).__name__, e)
            raise

        image: Image.Image = result.images[0]
        logger.info("[ImageEngine] ✓ 流式生成完成 (%dx%d) seed=%d", image.width, image.height, actual_seed)
        return image, actual_seed

    @staticmethod
    def _latents_to_preview_b64(latents: "torch.Tensor") -> str | None:
        """将 latent tensor 解码为 JPEG base64 预览图。"""
        try:
            # latents → [-1, 1] 范围的图像
            latents = latents / 2 + 0.5
            latents = latents.clamp(0, 1)
            # NCHW → NHWC → 0-255
            img_array = (latents[0].permute(1, 2, 0).cpu().float().numpy() * 255).round().astype("uint8")
            pil = Image.fromarray(img_array)
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=60)
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    @staticmethod
    def _raise_load_error(path: Path, e1: Exception, e2: Exception | None = None) -> None:
        msg = (
            f"\n{'='*60}\n"
            f"[ImageEngine] 加载失败: {path.name}\n"
            f"SD1.5 错误: {type(e1).__name__}: {e1}\n"
        )
        if e2 is not None:
            msg += f"SDXL 错误: {type(e2).__name__}: {e2}\n"
        msg += (
            f"{'='*60}\n"
            f"可能原因:\n"
            f"  1. 文件既不是 SD1.5 也不是 SDXL 的 checkpoint\n"
            f"  2. 显存不足 — 请先卸载其他模型\n"
            f"  3. 文件损坏或不完整\n"
            f"{'='*60}"
        )
        logger.error(msg)
        raise RuntimeError(msg) from (e2 or e1)
