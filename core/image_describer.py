"""图片描述器 — 让纯文本 LLM 理解图片内容。

通过 Pillow 轻量分析 + 可选 OCR，将图片转为结构化文字描述，
注入 LLM prompt 后可让不支持多模态的模型"看懂"图片。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageStat, ImageFilter

logger = logging.getLogger(__name__)

# 可选依赖：OCR
try:
    import pytesseract
    _HAS_TESSERACT = True
except ImportError:
    _HAS_TESSERACT = False

# 可选依赖：更精确的颜色分析
try:
    from collections import Counter
    _HAS_COUNTER = True
except ImportError:
    _HAS_COUNTER = False


class ImageDescriber:
    """将图片转为结构化文字描述，供纯文本 LLM 理解。"""

    # 常见颜色名映射（RGB 范围）
    _COLOR_RANGES: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = [
        ("黑色", (0, 0, 0), (50, 50, 50)),
        ("深灰", (50, 50, 50), (100, 100, 100)),
        ("灰色", (100, 100, 100), (160, 160, 160)),
        ("浅灰", (160, 160, 160), (210, 210, 210)),
        ("白色", (210, 210, 210), (255, 255, 255)),
        ("红色", (150, 0, 0), (255, 80, 80)),
        ("深红", (80, 0, 0), (150, 50, 50)),
        ("橙色", (200, 100, 0), (255, 180, 50)),
        ("黄色", (200, 200, 0), (255, 255, 80)),
        ("绿色", (0, 100, 0), (80, 200, 80)),
        ("深绿", (0, 50, 0), (50, 120, 50)),
        ("青色", (0, 150, 150), (80, 255, 255)),
        ("蓝色", (0, 0, 150), (80, 80, 255)),
        ("深蓝", (0, 0, 80), (50, 50, 150)),
        ("紫色", (100, 0, 150), (200, 80, 255)),
        ("粉色", (200, 100, 150), (255, 180, 220)),
        ("棕色", (100, 50, 0), (180, 120, 60)),
    ]

    @classmethod
    def describe(cls, image_path: str, *, ocr: bool = True, max_colors: int = 5) -> dict[str, Any]:
        """分析图片并返回结构化描述。

        Args:
            image_path: 图片文件路径
            ocr: 是否尝试 OCR 文字识别
            max_colors: 返回的主要颜色数量

        Returns:
            包含 description (文字描述) 和 metadata (元数据) 的字典
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"图片文件不存在: {image_path}")

        img = Image.open(str(path))
        img_rgb = img.convert("RGB")

        # 基础信息
        width, height = img_rgb.size
        fmt = img.format or path.suffix.lstrip(".").upper()
        mode = img.mode
        aspect = width / height if height > 0 else 0

        # 文件大小
        file_size = path.stat().st_size
        size_str = cls._format_size(file_size)

        # 亮度分析
        stat = ImageStat.Stat(img_rgb)
        avg_brightness = sum(stat.mean[:3]) / 3
        brightness_level = cls._classify_brightness(avg_brightness)

        # 主要颜色
        dominant_colors = cls._extract_colors(img_rgb, max_colors=max_colors)

        # 场景分类
        scene_type = cls._classify_scene(img_rgb, width, height, avg_brightness)

        # 图片复杂度（边缘密度）
        complexity = cls._estimate_complexity(img_rgb)

        # OCR 文字提取
        ocr_text = ""
        if ocr and _HAS_TESSERACT:
            ocr_text = cls._ocr(img_rgb)

        # 方向
        orientation = "横向" if width > height else ("纵向" if height > width else "正方形")

        # 组装描述
        description_parts = [
            f"这是一张 {width}×{height} 像素的{orientation}图片（{fmt} 格式，{size_str}）。",
            f"图片类型：{scene_type}。",
            f"整体亮度：{brightness_level}。",
            f"主要色彩：{'、'.join(dominant_colors)}。",
            f"视觉复杂度：{complexity}。",
        ]

        if ocr_text:
            # 截断过长的 OCR 文本
            if len(ocr_text) > 2000:
                ocr_text = ocr_text[:2000] + "…"
            description_parts.append(f"图片中包含以下文字：\n{ocr_text}")
        elif ocr and not _HAS_TESSERACT:
            description_parts.append("（OCR 不可用，无法识别图片中的文字）")

        return {
            "description": "\n".join(description_parts),
            "metadata": {
                "width": width,
                "height": height,
                "format": fmt,
                "mode": mode,
                "file_size": file_size,
                "brightness": round(avg_brightness, 1),
                "scene_type": scene_type,
                "dominant_colors": dominant_colors,
                "complexity": complexity,
                "ocr_available": _HAS_TESSERACT,
                "ocr_text": ocr_text or None,
            },
        }

    @classmethod
    def describe_to_prompt(cls, image_path: str, user_prompt: str = "", **kwargs: Any) -> str:
        """将图片描述注入到用户 prompt 中，返回完整的文本 prompt。

        这是纯文本 LLM 理解图片的核心方法。
        """
        result = cls.describe(image_path, **kwargs)
        desc = result["description"]

        parts = [
            "【图片描述】以下是用户发送的一张图片的详细分析：",
            desc,
            "",
        ]

        if user_prompt:
            parts.append(f"【用户问题】{user_prompt}")
        else:
            parts.append("请根据以上图片描述回答用户的问题。")

        return "\n".join(parts)

    # ------------------------------------------------------------------
    # 内部分析方法
    # ------------------------------------------------------------------

    @classmethod
    def _extract_colors(cls, img: Image.Image, *, max_colors: int = 5) -> list[str]:
        """提取图片的主要颜色名称。"""
        # 缩小图片加速分析
        small = img.resize((100, 100))
        pixels = list(small.getdata())

        # 量化颜色
        quantized = []
        for r, g, b in pixels:
            # 简单量化到 32 级
            qr, qg, qb = r // 32 * 32, g // 32 * 32, b // 32 * 32
            quantized.append((qr, qg, qb))

        counter = Counter(quantized)
        top_colors = counter.most_common(max_colors)

        result = []
        for (r, g, b), count in top_colors:
            name = cls._color_name(r, g, b)
            pct = count / len(pixels) * 100
            if pct >= 5:  # 忽略占比太小的颜色
                result.append(f"{name}（{pct:.0f}%）")

        return result if result else ["无法确定"]

    @classmethod
    def _color_name(cls, r: int, g: int, b: int) -> str:
        """将 RGB 值映射为中文颜色名。"""
        best_name = "未知"
        best_dist = float("inf")

        for name, (lr, lg, lb), (hr, hg, hb) in cls._COLOR_RANGES:
            mr, mg, mb = (lr + hr) // 2, (lg + hg) // 2, (lb + hb) // 2
            dist = ((r - mr) ** 2 + (g - mg) ** 2 + (b - mb) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_name = name

        return best_name

    @classmethod
    def _classify_brightness(cls, avg: float) -> str:
        if avg < 40:
            return "非常暗"
        elif avg < 80:
            return "较暗"
        elif avg < 140:
            return "中等"
        elif avg < 200:
            return "较亮"
        else:
            return "非常亮"

    @classmethod
    def _classify_scene(cls, img: Image.Image, w: int, h: int, brightness: float) -> str:
        """简单的场景分类。"""
        # 截图特征：常见分辨率比例 + 较高亮度/对比度
        common_screen_ratios = [(16, 9), (16, 10), (4, 3), (9, 16)]
        for rw, rh in common_screen_ratios:
            if abs(w / h - rw / rh) < 0.05:
                if brightness > 120:
                    return "可能是屏幕截图或 UI 界面"

        # 正方形 → 可能是社交媒体图片
        if abs(w - h) < 50:
            return "正方形图片（可能是社交媒体/头像）"

        # 超宽 → 可能是全景或横幅
        if w / h > 2.5:
            return "超宽图片（可能是横幅/全景图）"

        # 超高 → 可能是长截图
        if h / w > 3:
            return "超长图片（可能是长截图/聊天记录）"

        # 暗色 → 可能是照片
        if brightness < 80:
            return "暗调图片（可能是夜景或深色主题界面）"

        return "通用图片"

    @classmethod
    def _estimate_complexity(cls, img: Image.Image) -> str:
        """通过边缘检测估算图片复杂度。"""
        gray = img.convert("L")
        edges = gray.filter(ImageFilter.FIND_EDGES)
        edge_stat = ImageStat.Stat(edges)
        edge_mean = edge_stat.mean[0]

        if edge_mean < 10:
            return "简单（大面积纯色或渐变）"
        elif edge_mean < 25:
            return "中等（有清晰的图形元素）"
        elif edge_mean < 50:
            return "较高（包含丰富细节）"
        else:
            return "非常高（密集的纹理或文字）"

    @classmethod
    def _ocr(cls, img: Image.Image) -> str:
        """OCR 文字识别。"""
        try:
            # 尝试中英文混合识别
            text = pytesseract.image_to_string(img, lang="chi_sim+eng", timeout=10)
            return text.strip()
        except Exception as e:
            logger.debug("[ImageDescriber] OCR 失败: %s", e)
            try:
                # 回退到纯英文
                text = pytesseract.image_to_string(img, lang="eng", timeout=10)
                return text.strip()
            except Exception:
                return ""

    @staticmethod
    def _format_size(size_bytes: int) -> str:
        if size_bytes < 1024:
            return f"{size_bytes} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.1f} KB"
        else:
            return f"{size_bytes / (1024 * 1024):.1f} MB"
