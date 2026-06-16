from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseModelEngine(ABC):
    """所有模型引擎的抽象基类。

    子类必须实现 ``load``、``unload``、``generate`` 三个方法。
    """

    # ------------------------------------------------------------------
    # 抽象接口
    # ------------------------------------------------------------------

    @abstractmethod
    def load(self, device: str = "cuda") -> None:
        """将模型权重加载到指定设备。

        Args:
            device: 目标设备，如 ``"cuda"`` 或 ``"cpu"``。
        """

    @abstractmethod
    def unload(self) -> None:
        """释放模型占用的显存 / 内存，并将内部指针置空。"""

    @abstractmethod
    def generate(self, *args: Any, **kwargs: Any) -> Any:
        """统一的推理入口，具体签名由子类定义。"""
