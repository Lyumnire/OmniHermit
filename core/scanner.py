from __future__ import annotations

import logging
from pathlib import Path

from core.inspector import detect_thinking_type

logger = logging.getLogger(__name__)

MODALITY_DIRS: dict[str, str] = {
    "llm": "llm",
    "image": "image",
    "video": "video",
    "tts": "tts",
}


class ModelScanner:
    """扫描 models/ 目录，按模态索引可用的模型。

    LLM 模态返回 {显示名: {"path": Path, "thinking_type": "controllable"|"forced"|"none"}}
    其他模态返回 {显示名: Path}
    """

    def __init__(self, models_root: str | Path = "models") -> None:
        self.models_root = Path(models_root)

    def scan(self) -> dict[str, dict[str, object]]:
        result: dict[str, dict[str, object]] = {}
        for modality, subdir in MODALITY_DIRS.items():
            dir_path = self.models_root / subdir
            if not dir_path.is_dir():
                logger.warning("模态目录不存在: %s，跳过", dir_path)
                result[modality] = {}
                continue
            result[modality] = self._scan_modality(dir_path, modality)
        return result

    def scan_modality(self, modality: str) -> dict[str, object]:
        subdir = MODALITY_DIRS.get(modality)
        if subdir is None:
            raise ValueError(f"未知模态: {modality}，可选: {list(MODALITY_DIRS)}")
        dir_path = self.models_root / subdir
        if not dir_path.is_dir():
            logger.warning("模态目录不存在: %s", dir_path)
            return {}
        return self._scan_modality(dir_path, modality)

    @staticmethod
    def _scan_modality(directory: Path, modality: str) -> dict[str, object]:
        models: dict[str, object] = {}
        for p in sorted(directory.iterdir()):
            if not p.is_dir():
                continue
            name = p.name

            # diffusers 标准格式：config.json 或 model_index.json
            has_config = (p / "config.json").exists() or (p / "model_index.json").exists()
            if has_config:
                if modality == "llm":
                    thinking_type = detect_thinking_type(p)
                    models[name] = {"path": p, "thinking_type": thinking_type}
                else:
                    models[name] = p
                continue

            gguf_files = [
                f for f in p.glob("*.gguf")
                if "mmproj" not in f.name.lower() and "clip" not in f.name.lower()
            ]
            if gguf_files:
                gguf_path = gguf_files[0]
                if modality == "llm":
                    thinking_type = detect_thinking_type(gguf_path)
                    models[name] = {"path": gguf_path, "thinking_type": thinking_type}
                else:
                    models[name] = gguf_path
                continue

            st_files = list(p.glob("*.safetensors"))
            if st_files:
                models[name] = st_files[0]
                continue

            pt_files = list(p.glob("*.pt"))
            if pt_files:
                models[name] = pt_files[0]
                continue

            logger.debug("目录 '%s' 内未识别到模型文件，跳过", name)

        return models
