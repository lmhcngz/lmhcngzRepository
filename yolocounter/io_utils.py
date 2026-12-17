"""输入解析与图像/视频写入工具。"""

from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np

# 支持的输入后缀（小写，含点）
IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}
VIDEO_SUFFIXES = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".flv",
    ".wmv",
    ".m4v",
    ".mpg",
    ".mpeg",
}


def read_image(path: Path) -> np.ndarray | None:
    """读取图片，兼容中文/空格路径；读取失败返回 None。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: Path, image: np.ndarray, jpeg_quality: int = 95) -> None:
    """写出图片，兼容中文/空格路径。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params: List[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    ok, buffer = cv2.imencode(ext, image, params)
    if not ok:
        raise IOError(f"图片编码失败：{path}")
    buffer.tofile(str(path))


def source_kind(path: Path) -> str | None:
    """返回输入类型：image / video / None（不支持）。"""
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    return None


def collect_inputs(source: Path) -> List[Path]:
    """把输入路径展开为文件列表：文件直接返回，目录递归收集图片与视频。"""

    if not source.exists():
        raise FileNotFoundError(f"输入路径不存在：{source}")

    if source.is_file():
        if source_kind(source) is None:
            raise ValueError(
                f"不支持的文件类型：{source.suffix}，"
                f"仅支持图片 {sorted(IMAGE_SUFFIXES)} 与视频 {sorted(VIDEO_SUFFIXES)}"
            )
        return [source]

    files = [p for p in sorted(source.rglob("*")) if p.is_file() and source_kind(p)]
    if not files:
        raise ValueError(f"目录中没有可处理的图片或视频：{source}")
    return files
