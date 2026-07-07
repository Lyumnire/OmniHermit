from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

# ------------------------------------------------------------------
# Monkey-patch: transformers 5.13+ 兼容补丁
# ------------------------------------------------------------------

# 1) check_model_inputs: transformers 5.13 签名是 check_model_inputs(tie_last_hidden_states=True)
#    返回 wrapped_fn(func) 装饰器。qwen_tts 用 @check_model_inputs() 需要兼容。
#    同时保留 **kwargs 透传，避免影响 diffusers 等其他模块。
try:
    from transformers.utils.generic import check_model_inputs as _orig_check_model_inputs

    def _compat_check_model_inputs(func=None, **kwargs):
        if func is None:
            # @check_model_inputs() → 调用无参版，返回 wrapped_fn 装饰器
            return _orig_check_model_inputs(**kwargs)
        # @check_model_inputs → 直接传 func 给装饰器
        return _orig_check_model_inputs(**kwargs)(func)

    import transformers.utils.generic
    transformers.utils.generic.check_model_inputs = _compat_check_model_inputs
except ImportError:
    pass

# 2) PretrainedConfig: 新版对缺失属性抛 AttributeError，旧版返回 None/默认值
#    transformers 5.13 改名为 PretrainedConfig（小写 t）
try:
    try:
        from transformers import PretrainedConfig as _PTC
    except ImportError:
        from transformers import PreTrainedConfig as _PTC
    _orig_getattr = _PTC.__getattr__ if hasattr(_PTC, '__getattr__') else None

    def _compat_getattr(self, key):
        _TOKEN_DEFAULTS = {
            "pad_token_id", "eos_token_id", "bos_token_id",
            "unk_token_id", "sep_token_id", "cls_token_id",
            "mask_token_id", "pad_token", "eos_token", "bos_token",
        }
        if key in _TOKEN_DEFAULTS:
            return None
        if _orig_getattr:
            return _orig_getattr(self, key)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{key}'")

    _PTC.__getattr__ = _compat_getattr
except (ImportError, AttributeError):
    pass

# 3) ROPE_INIT_FUNCTIONS: 新版移除了 'default' key，但 qwen_tts 配置用 rope_type='default'
try:
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    if 'default' not in ROPE_INIT_FUNCTIONS:
        ROPE_INIT_FUNCTIONS['default'] = ROPE_INIT_FUNCTIONS['linear']
except (ImportError, KeyError):
    pass

from engines.base_engine import BaseModelEngine

logger = logging.getLogger(__name__)

# 语言代码映射：UI 简写 → 模型全称
_LANG_MAP: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
    "auto": "Auto",
}

# 模型类型标识
_MODEL_CUSTOM_VOICE = "custom_voice"
_MODEL_VOICE_DESIGN = "voice_design"
_MODEL_BASE = "base"


class TTSEngine(BaseModelEngine):
    """高级 TTS 引擎：支持 Qwen3-TTS 全系列模型。

    - CustomVoice: 自带 9 种音色，无需参考音频
    - VoiceDesign: 通过文字描述设计声音
    - Base: 声音克隆（需要参考音频）

    返回格式：(sample_rate, numpy_array) 可直接传给 gr.Audio。
    """

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._model: Any = None
        self._sample_rate: int = 24000
        self._model_type: str | None = None  # custom_voice / voice_design / base
        self._speakers: list[str] = []

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_type(self) -> str | None:
        return self._model_type

    @property
    def speakers(self) -> list[str]:
        return self._speakers

    # ------------------------------------------------------------------
    # BaseModelEngine 接口
    # ------------------------------------------------------------------

    def load(self, device: str = "cuda") -> None:
        """加载 TTS 模型，自动判断类型。"""
        if self._model is not None:
            logger.info("[TTSEngine] 模型已加载，跳过重复加载")
            return

        path = self._model_path
        if not path.exists():
            raise FileNotFoundError(f"模型路径不存在: {path}")

        logger.info("[TTSEngine] 正在加载模型: %s", path.name)

        # 检测模型类型
        self._model_type = self._detect_model_type(path)
        logger.info("[TTSEngine] 检测到模型类型: %s", self._model_type)

        from qwen_tts import Qwen3TTSModel

        try:
            self._model = Qwen3TTSModel.from_pretrained(
                str(path),
                device_map=device,
                dtype=torch.bfloat16,
            )
        except Exception as e:
            msg = (
                f"\n{'='*60}\n"
                f"[TTSEngine] 加载失败: {path.name}\n"
                f"错误: {type(e).__name__}: {e}\n"
                f"{'='*60}\n"
                f"可能原因:\n"
                f"  1. 缺少 qwen_tts 包 — pip install qwen-tts\n"
                f"  2. 显存不足 — 请先卸载其他模型\n"
                f"  3. 模型文件不完整\n"
                f"{'='*60}"
            )
            logger.error(msg)
            raise RuntimeError(msg) from e

        # 获取支持的音色列表
        try:
            self._speakers = self._model.get_supported_speakers()
        except Exception:
            self._speakers = []

        self._sample_rate = 24000
        logger.info(
            "[TTSEngine] ✓ 模型已就绪（%s / %s / %dHz）",
            device, self._model_type, self._sample_rate,
        )

    def unload(self) -> None:
        """释放模型并清空 CUDA 缓存。"""
        if self._model is None:
            return
        logger.info("[TTSEngine] 正在卸载模型 …")

        del self._model
        self._model = None
        self._model_type = None
        self._speakers = []

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[TTSEngine] ✓ 模型已卸载，显存已释放")

    # ------------------------------------------------------------------
    # 推理接口
    # ------------------------------------------------------------------

    def generate(
        self,
        text: str,
        language: str = "zh",
        speed: float = 1.0,
        voice_preset: str = "default",
        ref_audio_path: str | None = None,
        instruct: str = "",
    ) -> tuple[int, np.ndarray]:
        """合成语音，返回 (sample_rate, audio_numpy_array)。

        根据模型类型自动选择推理方式：
        - CustomVoice: 使用内置音色，instruct 可控制语气
        - VoiceDesign: instruct 描述目标声音特征
        - Base: 使用 ref_audio_path 克隆声音

        Args:
            text: 要合成的文本。
            language: 语言代码（zh / en / ja 等）。
            speed: 语速倍率（预留，当前未生效）。
            voice_preset: 音色名称（CustomVoice）或参考音频路径（Base）。
            ref_audio_path: 参考音频路径（仅 Base 模型）。
            instruct: 声音风格描述（CustomVoice/VoiceDesign）。

        Returns:
            (sample_rate, numpy.ndarray) 元组，可直接传给 gr.Audio。
        """
        if self._model is None:
            raise RuntimeError("模型未加载，请先调用 load()")

        lang_full = _LANG_MAP.get(language, language)

        logger.info(
            "[TTSEngine] 合成中 … text=%r  lang=%s  type=%s",
            text[:60], lang_full, self._model_type,
        )

        if self._model_type == _MODEL_CUSTOM_VOICE:
            audio_np, sr = self._generate_custom_voice(text, lang_full, voice_preset, instruct)
        elif self._model_type == _MODEL_VOICE_DESIGN:
            audio_np, sr = self._generate_voice_design(text, lang_full, instruct)
        elif self._model_type == _MODEL_BASE:
            audio_np, sr = self._generate_voice_clone(text, lang_full, ref_audio_path or voice_preset)
        else:
            raise RuntimeError(f"未知的模型类型: {self._model_type}")

        self._sample_rate = sr
        audio_np = self._normalize_audio(audio_np)

        # 语速后处理：通过重采样调整播放速度
        # 重采样改变样本数，同时调整采样率使浏览器以正确速度播放（不改变音高）
        if speed != 1.0 and speed > 0:
            audio_np = self._adjust_speed(audio_np, speed)
            sr = int(sr * speed)

        logger.info(
            "[TTSEngine] ✓ 合成完成（%.2f秒 / %dHz / 速度%.2f×）",
            len(audio_np) / sr, sr, speed,
        )
        return sr, audio_np

    # ------------------------------------------------------------------
    # 内部：三种生成模式
    # ------------------------------------------------------------------

    def _generate_custom_voice(
        self, text: str, language: str, speaker: str, instruct: str,
    ) -> tuple[np.ndarray, int]:
        """CustomVoice 模式：使用内置音色。"""
        gen_kwargs: dict[str, Any] = {
            "text": text,
            "language": language,
        }

        # 音色选择
        if speaker and speaker != "default":
            gen_kwargs["speaker"] = speaker
        elif self._speakers:
            gen_kwargs["speaker"] = self._speakers[0]

        # 语气控制
        if instruct:
            gen_kwargs["instruct"] = instruct

        wavs, sr = self._model.generate_custom_voice(**gen_kwargs)
        return wavs[0], sr

    def _generate_voice_design(
        self, text: str, language: str, instruct: str,
    ) -> tuple[np.ndarray, int]:
        """VoiceDesign 模式：通过描述设计声音。"""
        if not instruct:
            raise ValueError("VoiceDesign 模式必须提供声音描述 (instruct)")

        wavs, sr = self._model.generate_voice_design(
            text=text,
            language=language,
            instruct=instruct,
        )
        return wavs[0], sr

    def _generate_voice_clone(
        self, text: str, language: str, ref_audio: str | None,
    ) -> tuple[np.ndarray, int]:
        """Base 模式：声音克隆。"""
        # 确定参考音频路径
        ref_path = None
        if ref_audio and ref_audio != "default" and Path(ref_audio).exists():
            ref_path = ref_audio
        elif self._model_path.is_dir():
            wav_files = list(self._model_path.glob("*.wav"))
            if wav_files:
                ref_path = str(wav_files[0])

        if ref_path is None:
            raise ValueError(
                "Base 模型需要参考音频！\n"
                "请上传参考音频，或使用 CustomVoice 模型（自带音色）。"
            )

        wavs, sr = self._model.generate_voice_clone(
            text=text,
            language=language,
            ref_audio=ref_path,
            x_vector_only_mode=True,
        )
        return wavs[0], sr

    # ------------------------------------------------------------------
    # 内部：工具
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_model_type(path: Path) -> str:
        """从目录名或 config.json 检测模型类型。"""
        name_lower = path.name.lower()
        if "customvoice" in name_lower or "custom_voice" in name_lower:
            return _MODEL_CUSTOM_VOICE
        if "voicedesign" in name_lower or "voice_design" in name_lower:
            return _MODEL_VOICE_DESIGN

        # 从 config.json 检测
        config_path = path / "config.json"
        if config_path.exists():
            try:
                with open(config_path, encoding="utf-8") as f:
                    cfg = json.load(f)
                model_id = cfg.get("_name_or_path", "").lower()
                if "customvoice" in model_id:
                    return _MODEL_CUSTOM_VOICE
                if "voicedesign" in model_id:
                    return _MODEL_VOICE_DESIGN
            except Exception:
                pass

        return _MODEL_BASE

    @staticmethod
    def _normalize_audio(audio) -> np.ndarray:
        """归一化音频到 [-1, 1] 范围。确保输出为 CPU numpy float32。"""
        # 兼容 torch tensor → numpy
        if hasattr(audio, 'cpu'):
            audio = audio.cpu()
        if hasattr(audio, 'numpy'):
            audio = audio.numpy()
        if hasattr(audio, 'detach'):
            audio = audio.detach()
        audio = np.asarray(audio, dtype=np.float32).flatten()
        peak = np.abs(audio).max()
        if peak > 1e-6:
            audio = audio / peak
        return audio

    @staticmethod
    def _adjust_speed(audio: np.ndarray, speed: float) -> np.ndarray:
        """通过重采样调整播放速度（不改变音高）。

        speed > 1.0: 加速（缩短时长）
        speed < 1.0: 减速（延长时长）
        """
        n_samples = len(audio)
        new_n = max(1, int(n_samples / speed))
        indices = np.linspace(0, n_samples - 1, new_n)
        return np.interp(indices, np.arange(n_samples), audio.astype(np.float64)).astype(np.float32)
