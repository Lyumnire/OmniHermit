from __future__ import annotations

import base64
import gc
import logging
import os
import threading
from pathlib import Path
from typing import Any, Iterator

import torch

from engines.base_engine import BaseModelEngine

logger = logging.getLogger(__name__)

# 支持的文件类型
_DOC_EXTENSIONS = {".txt", ".docx", ".pdf", ".html", ".htm"}
_IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class EngineOutdatedError(RuntimeError):
    """当模型架构不被当前 llama-cpp-python 版本支持时抛出。"""
    pass


_BACKEND_LLAMA = "llama_cpp"
_BACKEND_TRANSFORMERS = "transformers"


class LLMEngine(BaseModelEngine):
    """多格式兼容文本推理引擎，支持文档/图片多模态输入。"""

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._backend: str | None = None
        self._llama_model: Any = None
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._hf_processor: Any = None
        self._has_vision: bool = False  # GGUF 是否挂载了视觉处理器
        self._thinking_type: str = "none"  # "controllable" | "forced" | "none"

    @property
    def is_loaded(self) -> bool:
        return self._llama_model is not None or self._hf_model is not None

    # ------------------------------------------------------------------
    # BaseModelEngine 接口
    # ------------------------------------------------------------------

    def load(self, device: str = "cuda") -> None:
        if self.is_loaded:
            logger.info("[LLMEngine] 模型已加载，跳过重复加载")
            return

        path = self._model_path
        if not path.exists():
            raise FileNotFoundError(f"模型路径不存在: {path}")

        # 探测思考模式类型
        from core.inspector import detect_thinking_type
        self._thinking_type = detect_thinking_type(path)
        logger.info("[LLMEngine] 思考模式类型: %s", self._thinking_type)

        if path.is_file() and path.suffix.lower() == ".gguf":
            self._load_llama_cpp(path)
        elif path.is_dir():
            self._load_transformers(path, device)
        else:
            raise ValueError(f"不支持的模型格式: {path}")

    def unload(self) -> None:
        if not self.is_loaded:
            return
        logger.info("[LLMEngine] 正在卸载模型 …")

        if self._backend == _BACKEND_LLAMA:
            del self._llama_model
            self._llama_model = None
        elif self._backend == _BACKEND_TRANSFORMERS:
            del self._hf_model
            del self._hf_tokenizer
            del self._hf_processor
            self._hf_model = None
            self._hf_tokenizer = None
            self._hf_processor = None

        self._backend = None
        self._has_vision = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[LLMEngine] ✓ 模型已卸载，显存已释放")

    # ------------------------------------------------------------------
    # 推理接口
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        file_path: str | None = None,
        max_new_tokens: int = 2048,
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        enable_thinking: bool = True,
    ) -> Iterator[str]:
        """流式推理，支持文件附件和思考模式控制。"""
        if not self.is_loaded:
            raise RuntimeError("模型未加载，请先调用 load()")

        # ---- 规范化 prompt：统一为消息列表格式（深拷贝，避免修改调用方数据）----
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        elif isinstance(prompt, list):
            messages = [dict(m) for m in prompt]  # 浅拷贝每个消息 dict
        else:
            messages = [{"role": "user", "content": str(prompt)}]

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            # controllable: 用户控制；forced: 始终开启；none: 始终关闭
            "enable_thinking": enable_thinking if self._thinking_type == "controllable" else (self._thinking_type == "forced"),
        }

        # ---- 处理附件（仅对纯字符串 prompt 有效）----
        if file_path and os.path.exists(file_path):
            ext = Path(file_path).suffix.lower()
            if ext in _DOC_EXTENSIONS:
                # 文档：提取文本追加到最后一条用户消息
                last_user = next((m for m in reversed(messages) if m["role"] == "user"), messages[-1])
                last_user["content"] = self._build_doc_prompt(last_user["content"], file_path)
            elif ext in _IMG_EXTENSIONS:
                yield from self._generate_with_image(messages, file_path, **gen_kwargs)
                return

        # ---- 纯文本推理 ----
        if self._backend == _BACKEND_LLAMA:
            yield from self._generate_llama(messages, **gen_kwargs)
        elif self._backend == _BACKEND_TRANSFORMERS:
            yield from self._generate_transformers(messages, **gen_kwargs)

    # ------------------------------------------------------------------
    # 文档提取
    # ------------------------------------------------------------------

    def _extract_text(self, file_path: str) -> str:
        path = Path(file_path)
        ext = path.suffix.lower()
        try:
            if ext == ".txt":
                return path.read_text(encoding="utf-8", errors="ignore")
            elif ext == ".docx":
                from docx import Document
                return "\n".join(p.text for p in Document(str(path)).paragraphs if p.text.strip())
            elif ext == ".pdf":
                from pypdf import PdfReader
                return "\n\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
            elif ext in (".html", ".htm"):
                from bs4 import BeautifulSoup
                return BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser").get_text("\n", strip=True)
            else:
                raise ValueError(f"不支持的文档格式: {ext}")
        except Exception as e:
            raise RuntimeError(f"文档解析失败 ({path.name}): {e}") from e

    def _build_doc_prompt(self, prompt: str, file_path: str) -> str:
        text = self._extract_text(file_path)
        if len(text) > 8000:
            text = text[:8000] + "\n\n[... 已截断]"
        return f"以下是从文档 \"{Path(file_path).name}\" 中提取的内容：\n{'='*40}\n{text}\n{'='*40}\n\n用户问题：{prompt}"

    # ------------------------------------------------------------------
    # 图片/多模态推理
    # ------------------------------------------------------------------

    def _generate_with_image(
        self, messages: list[dict[str, str]], image_path: str, **kwargs: Any,
    ) -> Iterator[str]:
        """带图片的多模态推理，含降级机制。"""
        if self._backend == _BACKEND_LLAMA:
            yield from self._generate_llama_vision(messages, image_path, **kwargs)
        elif self._backend == _BACKEND_TRANSFORMERS:
            yield from self._generate_transformers_vision(messages, image_path, **kwargs)

    def _generate_transformers_vision(
        self, messages: list[dict[str, str]], image_path: str, **kwargs: Any,
    ) -> Iterator[str]:
        """视觉多模态推理（Qwen3.5-VL / LLaVA / Qwen2-VL 等）。"""
        from PIL import Image

        # 提取最后一条用户消息的文本
        user_text = ""
        for m in reversed(messages):
            if m["role"] == "user":
                user_text = m["content"] if isinstance(m["content"], str) else str(m["content"])
                break

        # 纯文本模型不支持视觉输入
        if not self._has_vision:
            logger.warning("[LLMEngine] 当前模型不支持视觉输入，回退至纯文本模式")
            yield "⚠️ 当前模型是纯文本模型，不支持图片输入。已自动切换为纯文本模式。\n\n"
            yield from self._generate_transformers(messages, **kwargs)
            return

        # 尝试加载 processor
        if self._hf_processor is None:
            try:
                from transformers import AutoProcessor
                self._hf_processor = AutoProcessor.from_pretrained(
                    str(self._model_path), trust_remote_code=True,
                )
            except Exception as e:
                logger.warning("[LLMEngine] 加载 processor 失败: %s，回退纯文本", e)
                yield from self._generate_transformers(messages, **kwargs)
                return

        try:
            image = Image.open(image_path).convert("RGB")

            # 多模态 messages 格式
            vision_messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_text},
                ]}
            ]

            # 使用 apply_chat_template 构建输入
            text = self._hf_processor.apply_chat_template(
                vision_messages, add_generation_prompt=True, tokenize=False,
            )
            inputs = self._hf_processor(
                text=[text], images=[image], return_tensors="pt",
            ).to(self._hf_model.device)

            from transformers import TextIteratorStreamer

            streamer = TextIteratorStreamer(
                self._hf_tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=30,
            )

            eos_token_id = self._hf_tokenizer.eos_token_id
            pad_token_id = self._hf_tokenizer.pad_token_id or eos_token_id

            # 只保留模型能识别的参数，过滤掉多余的视觉参数
            gen_kwargs = {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
                "max_new_tokens": kwargs.get("max_new_tokens", 2048),
                "do_sample": kwargs.get("temperature", 0.7) > 0,
                "temperature": kwargs.get("temperature", 0.7),
                "pad_token_id": pad_token_id,
                "eos_token_id": eos_token_id,
                "streamer": streamer,
            }

            # 如果模型支持 pixel_values，添加到生成参数中
            if "pixel_values" in inputs:
                gen_kwargs["pixel_values"] = inputs["pixel_values"]
            if "image_grid_thw" in inputs:
                gen_kwargs["image_grid_thw"] = inputs["image_grid_thw"]

            thread = threading.Thread(target=self._hf_model.generate, kwargs=gen_kwargs)
            thread.start()
            for chunk in streamer:
                yield chunk
            thread.join()

        except Exception as e:
            logger.warning("[Warning] 视觉推理失败，回退至纯文本模式 (%s)", e)
            yield f"⚠️ 图片处理失败: {e}\n\n"
            yield from self._generate_transformers(messages, **kwargs)

    def _generate_llama_vision(
        self, messages: list[dict[str, str]], image_path: str, **kwargs: Any,
    ) -> Iterator[str]:
        """llama-cpp 多模态推理（官方推荐格式）。"""
        if not self._has_vision:
            logger.error("[LLMEngine] 未找到 mmproj 视觉投影器文件，GGUF 模型无法处理图片！")
            yield "❌ 错误：当前 GGUF 模型未加载视觉投影器（mmproj），无法处理图片。\n请将 mmproj-*.gguf 文件放置到模型目录下后重新加载。"
            return

        try:
            # 提取最后一条用户消息的文本
            user_text = ""
            for m in reversed(messages):
                if m["role"] == "user":
                    user_text = m["content"] if isinstance(m["content"], str) else str(m["content"])
                    break

            # 关键：图片必须转为 base64 data URI（官方文档要求）
            image_data_uri = self._image_to_data_uri(image_path)

            # 官方推荐的消息格式
            vision_messages = [
                {"role": "system", "content": "You are a helpful assistant that accurately describes images and reads text from them."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": image_data_uri}},
                    ]
                }
            ]

            stream = self._llama_model.create_chat_completion(
                messages=vision_messages,
                max_tokens=kwargs.get("max_new_tokens", 512),
                temperature=kwargs.get("temperature", 0.1),
                top_p=kwargs.get("top_p", 0.9),
                stream=True,
            )
            for chunk in stream:
                delta = chunk["choices"][0]["delta"]
                content = delta.get("content")
                if content:
                    yield content

        except Exception as e:
            logger.warning("[Warning] 视觉推理失败，回退至纯文本模式 (%s)", e)
            yield from self._generate_llama(messages, **kwargs)

    @staticmethod
    def _image_to_data_uri(image_path: str) -> str:
        """将图片转换为 base64 data URI（官方推荐格式）。"""
        import base64
        ext = Path(image_path).suffix.lower().lstrip(".")
        mime_map = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "bmp": "bmp", "webp": "webp", "gif": "gif"}
        mime = mime_map.get(ext, "jpeg")

        with open(image_path, "rb") as f:
            base64_data = base64.b64encode(f.read()).decode("utf-8")

        return f"data:image/{mime};base64,{base64_data}"

    # ------------------------------------------------------------------
    # llama-cpp 后端
    # ------------------------------------------------------------------

    def _load_llama_cpp(self, path: Path) -> None:
        from llama_cpp import Llama

        model_dir = path.parent
        mmproj_path = self._find_mmproj(model_dir)

        # 多模态模型需要更大的上下文窗口
        # Qwen-VL 训练时 n_ctx=262144，尽量给足空间
        n_ctx = 16384 if mmproj_path is not None else 4096

        init_kwargs: dict[str, Any] = {
            "model_path": os.path.abspath(str(path)),
            "n_gpu_layers": -1,
            "n_ctx": n_ctx,
            "verbose": False,
        }

        if mmproj_path is not None:
            logger.info("[LLMEngine] 找到视觉投影器: %s", mmproj_path.name)
            # 通用方案：仅传 clip_model_path，让 llama-cpp-python
            # 根据 mmproj 内部元数据自动选择正确的 chat_handler 和 template
            init_kwargs["clip_model_path"] = os.path.abspath(str(mmproj_path))
            self._has_vision = True
        else:
            logger.info("[LLMEngine] 未找到 mmproj 文件，加载纯文本 GGUF 模型")
            self._has_vision = False

        try:
            self._llama_model = Llama(**init_kwargs)
        except ValueError as e:
            if "Failed to load model" in str(e):
                raise EngineOutdatedError(
                    f"当前 llama-cpp-python 版本不支持该模型架构: {path.name}"
                ) from e
            raise
        except Exception as e:
            raise RuntimeError(f"GGUF 加载失败: {path.name}\n{e}") from e

        self._backend = _BACKEND_LLAMA
        status = "多模态" if self._has_vision else "纯文本"
        logger.info("[LLMEngine] ✓ GGUF 模型已就绪（%s / GPU 全层卸载 / n_ctx=%d）", status, n_ctx)

    @staticmethod
    def _find_mmproj(model_dir: Path) -> Path | None:
        """在模型目录下搜索 mmproj 视觉投影器文件，优先选择 BF16 版本。"""
        # 优先级：BF16 > F16 > F32 > 其他
        candidates = list(model_dir.glob("*mmproj*.gguf"))
        if not candidates:
            candidates = list(model_dir.glob("*clip*.gguf"))
        if not candidates:
            return None

        def _sort_key(p: Path) -> int:
            name = p.name.lower()
            if "bf16" in name:
                return 0
            if "f16" in name:
                return 1
            if "f32" in name:
                return 2
            return 3

        candidates.sort(key=_sort_key)
        return candidates[0]

    def _generate_llama(self, messages: list[dict[str, str]], **kwargs: Any) -> Iterator[str]:
        enable_thinking = kwargs.get("enable_thinking", True)

        if self._thinking_type == "controllable":
            # 可控思考模型：用原始 completion API + Jinja2 模板渲染
            template_str = self._llama_model.metadata.get("tokenizer.chat_template", "")
            from jinja2 import BaseLoader, Environment, Undefined
            original_tag = "{%- if enable_thinking is defined and enable_thinking is true %}"
            tag = "{% if true %}" if enable_thinking else "{% if false %}"
            modified = template_str.replace(original_tag, tag)
            env = Environment(loader=BaseLoader(), undefined=Undefined)
            env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(Exception(msg))
            template = env.from_string(modified)
            rendered = template.render(
                messages=messages,
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
                tools=[],
                add_vision_id=False,
            )

            tokens = self._llama_model.tokenize(rendered.encode("utf-8"), special=True)
            self._llama_model.reset()
            self._llama_model.eval(tokens)

            if enable_thinking:
                yield "<think>\n"

            max_tokens = kwargs.get("max_new_tokens", 2048)
            for _ in range(max_tokens):
                token = self._llama_model.sample(
                    temp=kwargs.get("temperature", 0.7),
                    top_p=kwargs.get("top_p", 0.9),
                    top_k=kwargs.get("top_k", 40),
                    repeat_penalty=kwargs.get("repeat_penalty", 1.1),
                )
                if token == self._llama_model.token_eos():
                    break
                text = self._llama_model.detokenize([token]).decode("utf-8", errors="ignore")
                # 拦截残留的终止符明文
                if " im_end" in text or "<|eot_id|>" in text:
                    break
                yield text
                self._llama_model.eval([token])
        else:
            # 无思考或强制思考模型：用 chat completion
            stream = self._llama_model.create_chat_completion(
                messages=messages,
                max_tokens=kwargs.get("max_new_tokens", 512),
                temperature=kwargs.get("temperature", 0.7),
                top_p=kwargs.get("top_p", 0.9),
                top_k=kwargs.get("top_k", 40),
                repeat_penalty=kwargs.get("repeat_penalty", 1.1),
                stream=True,
            )
            for chunk in stream:
                delta = chunk["choices"][0]["delta"]
                content = delta.get("content")
                if content:
                    yield content

    # ------------------------------------------------------------------
    # transformers 后端
    # ------------------------------------------------------------------

    def _load_transformers(self, path: Path, device: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        try:
            self._hf_tokenizer = AutoTokenizer.from_pretrained(
                str(path), trust_remote_code=True,
            )
        except Exception as e:
            raise RuntimeError(f"Tokenizer 加载失败: {e}") from e

        # 检测是否为视觉多模态模型
        self._has_vision = self._detect_vision_model(path)

        try:
            if self._has_vision:
                # 视觉模型使用 AutoModelForImageTextToText 加载
                from transformers import AutoModelForImageTextToText
                self._hf_model = AutoModelForImageTextToText.from_pretrained(
                    str(path),
                    dtype=torch.bfloat16,
                    device_map='cpu',
                    trust_remote_code=True,
                )
                self._hf_model = self._hf_model.to(device)
                logger.info("[LLMEngine] 检测到视觉多模态模型，使用 ImageTextToText 加载")
            else:
                self._hf_model = AutoModelForCausalLM.from_pretrained(
                    str(path),
                    dtype=torch.bfloat16,
                    device_map='cpu',
                    trust_remote_code=True,
                )
                self._hf_model = self._hf_model.to(device)
        except Exception as e:
            self._hf_tokenizer = None
            raise RuntimeError(f"Transformers 模型加载失败: {path.name}\n{e}") from e

        # 加载 processor（多模态模型）
        try:
            from transformers import AutoProcessor
            self._hf_processor = AutoProcessor.from_pretrained(
                str(path), trust_remote_code=True,
            )
        except Exception:
            self._hf_processor = None

        self._hf_model.eval()
        self._backend = _BACKEND_TRANSFORMERS
        logger.info("[LLMEngine] ✓ Transformers 模型已就绪（%s / bfloat16）", device)

    def _detect_vision_model(self, path: Path) -> bool:
        """检测模型是否支持视觉多模态输入。"""
        config_path = path / "config.json"
        if not config_path.exists():
            return False
        try:
            import json
            with open(config_path, encoding="utf-8") as f:
                cfg = json.load(f)
            arch = cfg.get("architectures", [""])[0].lower()
            model_type = cfg.get("model_type", "").lower()
            # 检查是否为视觉多模态架构
            vision_keywords = ["vision", "vl", "visual", "multimodal", "image", "conditional"]
            return any(kw in arch or kw in model_type for kw in vision_keywords)
        except Exception:
            return False

    def _generate_transformers(self, messages: list[dict[str, str]], **kwargs: Any) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        device = self._hf_model.device
        enable_thinking = kwargs.get("enable_thinking", True)

        # 废弃字符串二次切词，直接让模板输出最终的 Token ID 字典
        try:
            template_out = self._hf_tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            if not enable_thinking:
                messages = [{"role": "system", "content": "You must answer the user's question directly. Do not output any thinking process. Do not use <think> tags."}] + messages
            template_out = self._hf_tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            )

        if hasattr(template_out, "input_ids"):
            # BatchEncoding 或 dict 格式
            input_ids = torch.tensor([template_out["input_ids"]]).to(device)
            attention_mask = torch.tensor([template_out["attention_mask"]]).to(device)
        elif isinstance(template_out, dict):
            input_ids = torch.tensor([template_out["input_ids"]]).to(device)
            attention_mask = torch.tensor([template_out["attention_mask"]]).to(device)
        else:
            input_ids = torch.tensor([template_out]).to(device)
            attention_mask = torch.ones_like(input_ids).to(device)

        streamer = TextIteratorStreamer(
            self._hf_tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=30,
        )

        # 构建多终止符列表（兼容 Qwen 和 Llama3）
        terminators = [self._hf_tokenizer.eos_token_id]
        if hasattr(self._hf_tokenizer, "convert_tokens_to_ids"):
            for t in ["<|im_end|>", "<|eot_id|>"]:
                tid = self._hf_tokenizer.convert_tokens_to_ids(t)
                if tid is not None:
                    terminators.append(tid)
        pad_token_id = self._hf_tokenizer.pad_token_id or self._hf_tokenizer.eos_token_id

        gen_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": kwargs.get("max_new_tokens", 2048),
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "top_k": kwargs.get("top_k", 40),
            "repetition_penalty": kwargs.get("repeat_penalty", 1.1),
            "do_sample": kwargs.get("temperature", 0.7) > 0,
            "pad_token_id": pad_token_id,
            "eos_token_id": terminators,
            "streamer": streamer,
        }

        thread = threading.Thread(target=self._hf_model.generate, kwargs=gen_kwargs)
        thread.start()
        try:
            for chunk in streamer:
                yield chunk
        except Exception:
            # streamer 超时或线程崩溃时，确保线程资源被回收
            thread.join(timeout=5)
            raise
        thread.join()
