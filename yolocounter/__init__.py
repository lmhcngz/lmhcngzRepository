"""YOLOv8 目标检测计数工具包。"""

from .counter import CountItem, MediaError, ObjectCounter, resolve_class_ids, summarize

__all__ = ["CountItem", "MediaError", "ObjectCounter", "resolve_class_ids", "summarize"]
__version__ = "1.1.1"
