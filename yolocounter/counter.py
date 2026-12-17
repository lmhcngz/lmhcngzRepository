"""YOLOv8 检测与计数核心逻辑。"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import cv2
from ultralytics import YOLO

from .io_utils import read_image, source_kind, write_image


class MediaError(Exception):
    """素材本身无法处理（损坏、编码不支持等），携带可读原因与建议动作。"""

    def __init__(self, reason: str, suggestion: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.suggestion = suggestion


@dataclass
class CountItem:
    """单个输入文件的处理结果。"""

    source: str
    kind: str  # image / video
    output: str
    counts: Dict[str, int]  # 按类别计数，已按数量降序
    total: int
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "source": self.source,
            "kind": self.kind,
            "output": self.output,
            "counts": self.counts,
            "total": self.total,
        }
        if self.extra:
            data["detail"] = self.extra
        return data


def _sorted_counts(counts: Dict[str, int]) -> Dict[str, int]:
    """按数量降序、类别名升序排列，便于稳定输出。"""
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def resolve_class_ids(names: Dict[int, str], spec: Optional[str]) -> Optional[List[int]]:
    """把用户输入的类别（名称或 ID，逗号分隔）解析为类别 ID 列表。

    spec 为空表示不过滤（统计全部类别）。名称大小写不敏感。
    """
    if spec is None:
        return None
    tokens = [t.strip() for t in str(spec).split(",") if t.strip()]
    if not tokens or tokens[0].lower() in {"all", "*", "全部"}:
        return None

    name_to_id = {str(v).lower(): int(k) for k, v in names.items()}
    ids: List[int] = []
    unknown: List[str] = []
    for token in tokens:
        if token.isdigit():
            cid = int(token)
            if cid in names:
                ids.append(cid)
            else:
                unknown.append(token)
            continue
        cid = name_to_id.get(token.lower())
        if cid is None:
            unknown.append(token)
        else:
            ids.append(cid)

    if unknown:
        raise ValueError(
            f"无法识别的类别：{', '.join(unknown)}。可用类别：{', '.join(str(v) for v in names.values())}"
        )
    # 去重并保持用户输入顺序
    return list(dict.fromkeys(ids))


class ObjectCounter:
    """加载 YOLO 模型并对图片/视频做目标检测与类别计数。"""

    # 视频计数策略：unique=目标 ID 去重（PRD F7 默认），peak=单帧峰值
    VIDEO_STRATEGIES = ("unique", "peak")

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        classes: Optional[str] = None,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: Optional[str] = None,
        video_strategy: str = "unique",
        verbose: bool = True,
    ) -> None:
        if video_strategy not in self.VIDEO_STRATEGIES:
            raise ValueError(
                f"不支持的视频计数策略：{video_strategy}，可选：{', '.join(self.VIDEO_STRATEGIES)}"
            )
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.names: Dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        self.class_ids = resolve_class_ids(self.names, classes)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.video_strategy = video_strategy
        self.verbose = verbose

    @property
    def selected_names(self) -> Optional[List[str]]:
        """用户指定要统计的类别名；None 表示全部类别。"""
        if self.class_ids is None:
            return None
        return [self.names[cid] for cid in self.class_ids]

    # ---------- 内部工具 ----------

    def _predict_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.class_ids is not None:
            kwargs["classes"] = self.class_ids
        if self.device:
            kwargs["device"] = self.device
        return kwargs

    def _tally(self, boxes: Any) -> Dict[str, int]:
        """统计一组检测框里每个类别的数量。"""
        counts: Dict[str, int] = defaultdict(int)
        if boxes is None or len(boxes) == 0:
            return {}
        for cls_id in boxes.cls.tolist():
            counts[self.names.get(int(cls_id), str(int(cls_id)))] += 1
        return _sorted_counts(dict(counts))

    def _zero_fill(self, counts: Dict[str, int]) -> Dict[str, int]:
        """把用户指定的、本素材中未出现的类别补 0（PRD 5.2）。"""
        if self.class_ids is None:
            return counts
        filled = dict(counts)
        for cid in self.class_ids:
            filled.setdefault(self.names[cid], 0)
        return _sorted_counts(filled)

    def _reset_tracker(self) -> None:
        """每个视频开始前重置跟踪器，避免上一段视频的轨迹 ID 串到当前视频。"""
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) if predictor is not None else None
        for tracker in trackers or []:
            reset = getattr(tracker, "reset", None)
            if callable(reset):
                reset()

    # ---------- 图片 ----------
    def process_image(self, source: Path, output: Path) -> CountItem:
        image = read_image(source)
        if image is None:
            raise MediaError(
                "图片无法解码（文件损坏或格式不受支持）",
                "请确认图片能正常预览，或转换为 jpg/png 后重试",
            )

        result = self.model.predict(source=image, **self._predict_kwargs())[0]
        counts = self._zero_fill(self._tally(result.boxes))
        # 无目标时 plot() 仍返回原图副本，标注文件照常输出（PRD 5.2）
        write_image(output, result.plot())

        total = sum(counts.values())
        return CountItem(
            source=str(source),
            kind="image",
            output=str(output),
            counts=counts,
            total=total,
            extra={"width": int(image.shape[1]), "height": int(image.shape[0])},
        )

    # ---------- 视频 ----------

    def process_video(self, source: Path, output: Path) -> CountItem:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise MediaError(
                "视频无法解码（文件损坏或编码不受支持）",
                "请确认视频能正常播放，必要时用 ffmpeg 转码为 H.264/mp4 后重试",
            )

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1 or fps > 240:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0

        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            capture.release()
            raise IOError(f"视频写入器初始化失败，请确认输出目录可写：{output}")

        # 视频计数策略（PRD F7）：
        # - unique（默认）：ByteTrack 逐帧检测 + 目标 ID 去重，统计"出现过的不同目标数"；
        # - peak：取各帧同类目标数量的最大值，仅作对照/兜底用。
        use_track = self.video_strategy == "unique"
        if use_track:
            self._reset_tracker()
        unique_ids: Dict[str, set] = defaultdict(set)
        peak: Dict[str, int] = defaultdict(int)
        frame_counts: List[Dict[str, int]] = []
        total_detections = 0
        frame_index = 0

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1

                if use_track:
                    result = self.model.track(
                        source=frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        **self._predict_kwargs(),
                    )[0]
                else:
                    result = self.model.predict(source=frame, **self._predict_kwargs())[0]

                counts = self._tally(result.boxes)
                total_detections += sum(counts.values())
                if frame_index % 30 == 1:
                    frame_counts.append(counts)
                for name, value in counts.items():
                    peak[name] = max(peak[name], value)

                if use_track and result.boxes is not None and len(result.boxes) > 0:
                    ids = result.boxes.id
                    classes = result.boxes.cls
                    if ids is not None:
                        for track_id, cls_id in zip(ids.tolist(), classes.tolist()):
                            unique_ids[self.names.get(int(cls_id), str(int(cls_id)))].add(
                                int(track_id)
                            )

                writer.write(result.plot())

                if self.verbose and sys.stdout.isatty() and frame_index % 10 == 0:
                    print(f"\r[视频] {source.name} 已处理 {frame_index} 帧", end="", flush=True)
        finally:
            capture.release()
            writer.release()

        if self.verbose and sys.stdout.isatty():
            print("", flush=True)

        if frame_index == 0:
            # 编码不支持或文件损坏：视为处理失败（PRD 5.2 / B4）
            output.unlink(missing_ok=True)
            raise MediaError(
                "视频无法解码（文件损坏或编码不受支持）",
                "请确认视频能正常播放，必要时用 ffmpeg 转码为 H.264/mp4 后重试",
            )

        if use_track and unique_ids:
            counts = self._zero_fill(
                _sorted_counts({name: len(ids) for name, ids in unique_ids.items()})
            )
            strategy = "unique_track_id"
        else:
            # 跟踪未分配 ID（如画面几乎无变化）时退回单帧峰值，保证仍能给出计数
            counts = self._zero_fill(_sorted_counts(dict(peak)))
            strategy = "peak_per_frame"

        total = sum(counts.values())
        return CountItem(
            source=str(source),
            kind="video",
            output=str(output),
            counts=counts,
            total=total,
            extra={
                "frames": frame_index,
                "fps": round(float(fps), 3),
                "width": width,
                "height": height,
                "count_strategy": strategy,
                "peak_per_frame": _sorted_counts(dict(peak)),
                "total_detections": total_detections,
                "sampled_frame_counts": frame_counts[:20],  # 每隔 30 帧抽样，最多保留 20 条
            },
        )

    # ---------- 统一入口 ----------

    def process(self, source: Path, output: Path) -> CountItem:
        kind = source_kind(source)
        if kind == "image":
            return self.process_image(source, output)
        if kind == "video":
            return self.process_video(source, output)
        raise ValueError(f"不支持的文件类型：{source}")


def summarize(items: Iterable[CountItem]) -> Dict[str, Any]:
    """汇总多个文件的结果，得到全局按类别计数。"""
    by_class: Dict[str, int] = defaultdict(int)
    for item in items:
        for name, value in item.counts.items():
            by_class[name] += value
    ordered = _sorted_counts(dict(by_class))
    return {"total": sum(ordered.values()), "by_class": ordered}
