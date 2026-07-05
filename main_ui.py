from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import gradio as gr

from core.scheduler import ModelScheduler
from core.scanner import ModelScanner
from core.updater import update_llama_cpp
from engines.llm_engine import LLMEngine, EngineOutdatedError
from engines.image_engine import ImageEngine
from engines.video_engine import VideoEngine
from engines.tts_engine import TTSEngine

# ------------------------------------------------------------------
# 初始化
# ------------------------------------------------------------------

scanner = ModelScanner(models_root="models")
scheduler = ModelScheduler()

# 引擎实例（通过调度器管理，此处缓存引用供 UI 调用）
_llm_engine: LLMEngine | None = None
_image_engine: ImageEngine | None = None
_video_engine: VideoEngine | None = None
_tts_engine: TTSEngine | None = None

MODALITIES = ["llm", "image", "video", "tts"]
TAB_LABELS = ["LLM 多模态聊天", "Image 文生图", "Video 视频生成", "TTS 语音克隆"]
MODALITY_TO_TAB = dict(zip(MODALITIES, TAB_LABELS))

# ------------------------------------------------------------------
# 日志捕获
# ------------------------------------------------------------------

_log_buffer: list[str] = []
_log_lock = threading.Lock()


class _UILogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        with _log_lock:
            _log_buffer.append(msg)


handler = _UILogHandler()
handler.setFormatter(logging.Formatter("%(message)s"))
for name in (
    "core.scheduler",
    "engines.llm_engine",
    "engines.image_engine",
    "engines.video_engine",
    "engines.tts_engine",
):
    logging.getLogger(name).addHandler(handler)
    logging.getLogger(name).setLevel(logging.INFO)

# ------------------------------------------------------------------
# 模型扫描
# ------------------------------------------------------------------

# 缓存结构: {模态: {显示名: 模型路径}}
_model_cache: dict[str, dict[str, Path]] = scanner.scan()


def refresh_model_lists() -> None:
    global _model_cache
    _model_cache = scanner.scan()


def get_choices(modality: str) -> list[str]:
    """返回指定模态的模型显示名列表。"""
    return list(_model_cache.get(modality, {}).keys())


def get_model_path(modality: str, model_name: str) -> Path:
    """根据显示名查找模型的实际加载路径。"""
    modality_models = _model_cache.get(modality, {})
    if model_name not in modality_models:
        raise KeyError(f"模型 '{model_name}' 不存在于模态 '{modality}' 中")
    return modality_models[model_name]


# ------------------------------------------------------------------
# 模态切换 + 推理
# ------------------------------------------------------------------

def _clear_logs() -> None:
    with _log_lock:
        _log_buffer.clear()


def _drain_logs() -> str:
    with _log_lock:
        return "\n".join(_log_buffer) if _log_buffer else ""


def ensure_modality(target: str, model_name: str) -> str:
    """确保目标模态已接管显存，返回调度日志。"""
    global _llm_engine, _image_engine, _video_engine, _tts_engine
    _clear_logs()

    model_path = get_model_path(target, model_name)
    if not model_path.exists():
        return f"模型文件不存在: {model_path}"

    def _factory():
        if target == "llm":
            return LLMEngine(model_path)
        elif target == "image":
            return ImageEngine(model_path)
        elif target == "video":
            return VideoEngine(model_path)
        elif target == "tts":
            return TTSEngine(model_path)
        else:
            raise NotImplementedError(f"模态 '{target}' 暂未实现")

    scheduler.switch_modality(
        target_modality=target,
        target_path=str(model_path),
        engine_factory=_factory,
    )

    # 从调度器获取已加载的引擎实例
    engine = scheduler.get_engine(target)
    if target == "llm":
        _llm_engine = engine
    elif target == "image":
        _image_engine = engine
    elif target == "video":
        _video_engine = engine
    elif target == "tts":
        _tts_engine = engine

    return _drain_logs()


# ------------------------------------------------------------------
# Gradio UI
# ------------------------------------------------------------------

def create_ui() -> gr.Blocks:
    with gr.Blocks(title="AI 工作站") as demo:
        gr.Markdown("# 🖥️ AI 工作站 — 统一推理平台")

        # ---- 全局状态 ----
        with gr.Row():
            status_box = gr.Textbox(
                label="系统状态",
                value="空闲 — 等待用户操作",
                interactive=False,
                scale=4,
            )
            refresh_btn = gr.Button("🔄 刷新模型列表", scale=1)

        # ---- 标签页 ----
        with gr.Tabs() as tabs:
            # ========== LLM ==========
            with gr.TabItem(TAB_LABELS[0], id=0):
                with gr.Row():
                    llm_dd = gr.Dropdown(
                        label="选择 LLM 模型",
                        choices=get_choices("llm"),
                        value=get_choices("llm")[0] if get_choices("llm") else None,
                        interactive=True,
                        scale=3,
                    )
                with gr.Row():
                    llm_max_tokens = gr.Slider(
                        minimum=256, maximum=8192, value=2048, step=256,
                        label="最大输出长度 (max_new_tokens)", scale=2,
                    )
                    llm_thinking = gr.Checkbox(
                        label="思考模式 (Thinking Mode)",
                        value=True,
                        info="开启后模型会先推理再回答，关闭可加速简单问题",
                    )
                llm_upgrade_btn = gr.Button(
                    "⚠️ 检测到模型架构不支持，点击安全升级 LLM 引擎",
                    variant="stop",
                    visible=False,
                )
                chatbot = gr.Chatbot(label="对话", height=400)
                with gr.Row():
                    llm_input = gr.Textbox(
                        label="输入",
                        placeholder="输入消息 …（支持上传文档/图片附件）",
                        scale=3,
                        lines=2,
                    )
                    llm_file = gr.File(
                        label="附件 (可选)",
                        file_types=[".txt", ".docx", ".pdf", ".html", ".htm", ".png", ".jpg", ".jpeg"],
                        type="filepath",
                        scale=2,
                    )
                    llm_send = gr.Button("发送", variant="primary", scale=1)

            # ========== Image ==========
            with gr.TabItem(TAB_LABELS[1], id=1):
                with gr.Row():
                    img_dd = gr.Dropdown(
                        label="选择绘图模型",
                        choices=get_choices("image"),
                        value=get_choices("image")[0] if get_choices("image") else None,
                        interactive=True,
                        scale=3,
                    )
                with gr.Row():
                    img_prompt = gr.Textbox(
                        label="正向提示词",
                        placeholder="a photo of an astronaut riding a horse on mars",
                        lines=3,
                        scale=4,
                    )
                with gr.Row():
                    img_neg = gr.Textbox(
                        label="反向提示词（可选）",
                        placeholder="blurry, low quality",
                        lines=1,
                        scale=4,
                    )
                    img_steps = gr.Slider(1, 80, value=30, step=1, label="推理步数", scale=1)
                    img_btn = gr.Button("生成图片", variant="primary", scale=1)
                img_output = gr.Image(label="生成结果", height=512)

            # ========== Video ==========
            with gr.TabItem(TAB_LABELS[2], id=2):
                with gr.Row():
                    vid_dd = gr.Dropdown(
                        label="选择视频模型",
                        choices=get_choices("video"),
                        value=get_choices("video")[0] if get_choices("video") else None,
                        interactive=True,
                        scale=3,
                    )
                with gr.Row():
                    vid_prompt = gr.Textbox(
                        label="视频描述",
                        placeholder="A cat playing piano in a cozy room",
                        lines=2,
                        scale=4,
                    )
                    vid_ref_image = gr.Image(
                        type="filepath",
                        label="参考图片 (可选，用于图生视频 I2V)",
                        scale=2,
                    )
                with gr.Row():
                    vid_frames = gr.Slider(16, 128, value=49, step=1, label="帧数", scale=1)
                    vid_steps = gr.Slider(10, 100, value=50, step=1, label="推理步数", scale=1)
                    vid_fps = gr.Slider(4, 30, value=8, step=1, label="帧率 FPS", scale=1)
                    vid_btn = gr.Button("生成视频", variant="primary", scale=1)
                vid_output = gr.Video(label="生成结果", height=512)

            # ========== TTS ==========
            with gr.TabItem(TAB_LABELS[3], id=3):
                with gr.Row():
                    tts_dd = gr.Dropdown(
                        label="选择 TTS 模型",
                        choices=get_choices("tts"),
                        value=get_choices("tts")[0] if get_choices("tts") else None,
                        interactive=True,
                        scale=3,
                    )
                tts_text = gr.Textbox(
                    label="要说的话",
                    placeholder="你好，欢迎使用 AI 工作站的语音合成功能。",
                    lines=3,
                )
                with gr.Row():
                    tts_lang = gr.Dropdown(
                        choices=["zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it", "auto"],
                        value="zh",
                        label="语言 (Language)",
                        scale=1,
                    )
                    tts_speaker = gr.Dropdown(
                        choices=["default", "vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee"],
                        value="default",
                        label="音色 (Speaker)",
                        info="CustomVoice 模型可用音色",
                        scale=1,
                    )
                with gr.Row():
                    tts_instruct = gr.Textbox(
                        label="声音描述/语气控制 (可选)",
                        placeholder="温柔的女声 / 用愤怒的语气说 / Male, 17 years old ...",
                        lines=1,
                        scale=3,
                    )
                    tts_btn = gr.Button("合成语音", variant="primary", scale=1)
                with gr.Accordion("高级选项", open=False):
                    tts_ref_audio = gr.Audio(
                        type="filepath",
                        label="参考音频 (仅 Base 声音克隆模型需要)",
                    )
                tts_output = gr.Audio(label="生成结果", type="numpy")

        # ==============================================================
        # 事件绑定
        # ==============================================================

        # ---- LLM 流式发送 ----
        def llm_send_handler(
            message: str, file_path: str | None, history: list,
            model_name: str, max_tokens: int, thinking: bool,
        ):
            # 定义输出：chatbot, upgrade_btn, input_box, file_box
            empty_update = gr.update()

            if not model_name:
                yield history + [{"role": "assistant", "content": "⚠️ 请先选择模型"}], empty_update, empty_update, None
                return
            if not message.strip() and not file_path:
                yield history, empty_update, empty_update, None
                return

            try:
                ensure_modality("llm", model_name)
            except EngineOutdatedError as e:
                err_msg = (
                    f"⚠️ 引擎版本过旧，无法加载该模型架构。\n\n"
                    f"错误详情：{e}\n\n"
                    f"请点击下方按钮安全升级 LLM 引擎后重试。"
                )
                yield history + [{"role": "assistant", "content": err_msg}], gr.update(visible=True), empty_update, None
                return
            except Exception as e:
                yield history + [{"role": "assistant", "content": f"❌ 加载失败: {e}"}], empty_update, empty_update, None
                return

            # 验证文件存在
            if file_path and not os.path.exists(file_path):
                yield history + [{"role": "assistant", "content": f"❌ 文件不存在: {file_path}"}], empty_update, empty_update, None
                return

            # 构建用户消息显示
            user_display = message or "(请分析附件)"
            if file_path:
                user_display += f"\n📎 {Path(file_path).name}"

            new_history = history + [{"role": "user", "content": user_display}]
            new_history.append({"role": "assistant", "content": ""})

            assert _llm_engine is not None
            try:
                for chunk in _llm_engine.generate(
                    message or "请分析这个文件",
                    file_path=file_path,
                    max_new_tokens=int(max_tokens),
                    enable_thinking=thinking,
                ):
                    new_history[-1]["content"] += chunk
                    yield new_history, empty_update, empty_update, None
            except Exception as e:
                new_history[-1]["content"] = f"❌ 推理失败: {e}"
                yield new_history, empty_update, empty_update, None

        llm_send.click(
            fn=llm_send_handler,
            inputs=[llm_input, llm_file, chatbot, llm_dd, llm_max_tokens, llm_thinking],
            outputs=[chatbot, llm_upgrade_btn, llm_input, llm_file],
        )
        llm_input.submit(
            fn=llm_send_handler,
            inputs=[llm_input, llm_file, chatbot, llm_dd, llm_max_tokens, llm_thinking],
            outputs=[chatbot, llm_upgrade_btn, llm_input, llm_file],
        )

        # ---- LLM 引擎升级 ----
        def llm_upgrade_handler():
            yield "[Updater] 开始升级 llama-cpp-python ...\n"
            for line in update_llama_cpp():
                yield line

        llm_upgrade_btn.click(
            fn=llm_upgrade_handler,
            inputs=[],
            outputs=[status_box],
        )

        # ---- Image 生成 ----
        def img_generate_handler(prompt: str, neg: str, steps: int, model_name: str):
            if not model_name:
                gr.Warning("请先选择绘图模型")
                return None
            if not prompt.strip():
                gr.Warning("请输入提示词")
                return None

            ensure_modality("image", model_name)
            yield gr.update(value=None)

            assert _image_engine is not None
            image, _seed = _image_engine.generate(
                prompt=prompt,
                negative_prompt=neg or "",
                num_inference_steps=int(steps),
            )
            yield image

        img_btn.click(
            fn=img_generate_handler,
            inputs=[img_prompt, img_neg, img_steps, img_dd],
            outputs=[img_output],
        )

        # ---- Video 生成 ----
        def vid_generate_handler(
            prompt: str, ref_image: str | None, frames: int,
            steps: int, fps: int, model_name: str,
        ):
            if not model_name:
                gr.Warning("请先选择视频模型")
                return None
            if not prompt.strip():
                gr.Warning("请输入视频描述")
                return None

            ensure_modality("video", model_name)
            yield gr.update(value=None)

            assert _video_engine is not None
            video_path = _video_engine.generate(
                prompt=prompt,
                image_path=ref_image,
                num_frames=int(frames),
                num_inference_steps=int(steps),
                fps=int(fps),
            )
            yield video_path

        vid_btn.click(
            fn=vid_generate_handler,
            inputs=[vid_prompt, vid_ref_image, vid_frames, vid_steps, vid_fps, vid_dd],
            outputs=[vid_output],
        )

        # ---- TTS 合成 ----
        def tts_generate_handler(
            text: str, lang: str, speaker: str,
            instruct: str, ref_audio: str | None, model_name: str,
        ):
            if not model_name:
                gr.Warning("请先选择 TTS 模型")
                return None
            if not text.strip():
                gr.Warning("请输入要说的话")
                return None

            ensure_modality("tts", model_name)

            assert _tts_engine is not None
            result = _tts_engine.generate(
                text=text,
                language=lang,
                voice_preset=speaker or "default",
                ref_audio_path=ref_audio,
                instruct=instruct or "",
            )
            return result

        tts_btn.click(
            fn=tts_generate_handler,
            inputs=[tts_text, tts_lang, tts_speaker, tts_instruct, tts_ref_audio, tts_dd],
            outputs=[tts_output],
        )

        # ---- 刷新模型列表 ----
        def _refresh():
            refresh_model_lists()
            total = sum(len(v) for v in _model_cache.values())
            if total == 0:
                return "✅ 模型列表已刷新（models/ 目录为空）"
            return f"✅ 模型列表已刷新，共发现 {total} 个模型"

        refresh_btn.click(fn=_refresh, inputs=[], outputs=[status_box])

    return demo


# ------------------------------------------------------------------
# 入口
# ------------------------------------------------------------------

if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
    )
