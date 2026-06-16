"""
inspector.py — 纯元数据嗅探器，精确判定模型思考能力。

返回值：
  "controllable" — 模型支持显式开关思考（如 Qwen3.5 有 enable_thinking 变量）
  "forced"       — 模型强制思考（有 <think> 标签但无法关闭）
  "none"         — 不支持思考
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# 思考标签特征
_THINK_TAG_VARIANTS = ("<think>", "</think>", "<|think|>", "<|reasoning_start|>", "<|thought|>")


def detect_thinking_type(model_path: str | Path) -> str:
    """判定模型思考能力类型。"""
    p = Path(model_path)

    if p.is_dir():
        return _detect_transformers(p)
    elif p.is_file() and p.suffix.lower() == ".gguf":
        return _detect_gguf(p)
    else:
        return "none"


# ------------------------------------------------------------------
# Transformers 格式（目录）
# ------------------------------------------------------------------

def _detect_transformers(model_dir: Path) -> str:
    """从 tokenizer_config.json 判定。"""
    config_path = model_dir / "tokenizer_config.json"
    if not config_path.exists():
        return "none"

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return "none"

    template = data.get("chat_template", "")

    # 1. 检查是否有显式控制变量 → "controllable"
    if isinstance(template, str):
        if "enable_thinking" in template or "reasoning_format" in template:
            return "controllable"

    # 2. 检查 added_tokens_decoder 中是否有思考标签 → "forced"
    added = data.get("added_tokens_decoder", {})
    if isinstance(added, dict):
        for _id, token_info in added.items():
            content = token_info.get("content", "") if isinstance(token_info, dict) else ""
            if any(tag in content for tag in _THINK_TAG_VARIANTS):
                # 有思考标签，检查模板是否有控制变量
                if isinstance(template, str) and "enable_thinking" in template:
                    return "controllable"
                return "forced"

    # 3. 检查模板是否硬编码了思考标签 → "forced"
    if isinstance(template, str):
        if any(tag in template for tag in ("<think>", "</think>")):
            return "forced"

    return "none"


# ------------------------------------------------------------------
# GGUF 格式（单文件）
# ------------------------------------------------------------------

def _detect_gguf(gguf_path: Path) -> str:
    """从 GGUF 元数据判定。优先 gguf 包，其次 llama-cpp-python API，最后字节嗅探。"""

    # 方案 1：gguf 独立包（最快，不加载模型权重）
    try:
        from gguf import GGUFReader
        reader = GGUFReader(str(gguf_path), load_index=False)
        return _classify_from_template_field(reader)
    except ImportError:
        pass  # gguf 包未安装，继续尝试方案 2
    except Exception as e:
        logger.debug("gguf 包解析失败: %s，尝试 llama-cpp-python", e)

    # 方案 2：llama-cpp-python 的 Llama API（读 metadata，精度等同 gguf 包）
    try:
        from llama_cpp import Llama
        m = Llama(
            model_path=str(gguf_path),
            n_ctx=512,
            n_gpu_layers=0,
            verbose=False,
            logits_all=False,
        )
        template = m.metadata.get("tokenizer.chat_template", "")
        del m
        import gc
        gc.collect()
        if template:
            if "enable_thinking" in template or "reasoning_format" in template:
                return "controllable"
            if any(tag in template for tag in ("<think>", "</think>")):
                return "forced"
        return "none"
    except Exception as e:
        logger.debug("llama-cpp-python 读取失败: %s，回退到字节嗅探", e)

    # 方案 3：字节嗅探（最后兜底）
    return _detect_gguf_bytes(gguf_path)


def _classify_from_template_field(reader) -> str:
    """从 GGUFReader 实例判定思考模式类型。"""
    # 检查 tokenizer.chat_template
    chat_template_field = reader.fields.get("tokenizer.chat_template")
    if chat_template_field:
        template = _extract_gguf_string(chat_template_field)
        if template:
            if "enable_thinking" in template or "reasoning_format" in template:
                return "controllable"
            if any(tag in template for tag in ("<think>", "</think>")):
                return "forced"

    # 检查词表 tokens
    tokens_field = reader.fields.get("tokenizer.ggml.tokens")
    if tokens_field:
        tokens = _extract_gguf_tokens(tokens_field)
        if any(tag in tokens for tag in _THINK_TAG_VARIANTS):
            return "forced"

    return "none"


def _detect_gguf_bytes(gguf_path: Path) -> str:
    """无 gguf 包时的回退方案：读取原始字节嗅探。"""
    try:
        with open(gguf_path, "rb") as f:
            head = f.read(64 * 1024 * 1024)  # 读前 64MB

        has_think_tags = any(tag.encode() in head for tag in _THINK_TAG_VARIANTS)
        has_enable_thinking = b"enable_thinking" in head

        if has_enable_thinking and has_think_tags:
            return "controllable"
        if has_think_tags:
            return "forced"
    except Exception:
        pass

    return "none"


def _extract_gguf_string(field) -> str:
    """从 GGUFReader field 提取字符串值。"""
    try:
        parts = []
        for part in field.parts:
            if hasattr(part, "data"):
                data = part.data
                if hasattr(data, "tolist"):
                    data = data.tolist()
                parts.append(bytes(data).decode("utf-8", errors="ignore"))
        return "".join(parts)
    except Exception:
        return ""


def _extract_gguf_tokens(field) -> list[str]:
    """从 GGUFReader field 提取 token 列表。"""
    try:
        tokens = []
        for part in field.parts:
            if hasattr(part, "data"):
                data = part.data
                if hasattr(data, "tolist"):
                    data = data.tolist()
                # token 字段是长度前缀的字符串列表
                buf = bytes(data)
                offset = 0
                while offset < len(buf):
                    if offset + 4 > len(buf):
                        break
                    length = int.from_bytes(buf[offset:offset + 4], byteorder="little")
                    offset += 4
                    if offset + length > len(buf):
                        break
                    tokens.append(buf[offset:offset + length].decode("utf-8", errors="ignore"))
                    offset += length
                break  # 只处理第一个 part
        return tokens
    except Exception:
        return []
