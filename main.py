"""命令行入口：用 YOLOv8 检测目标并统计数量（PRD v0.2）。

示例：
    python main.py -s samples/bus.jpg
    python main.py -s samples/ -c person,bus -o output
    python main.py -s samples/demo.mp4              # 默认按目标 ID 去重计数
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

# 支持在任意目录下通过绝对/相对路径执行本脚本
sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolocounter import __version__
from yolocounter.counter import CountItem, MediaError, ObjectCounter, summarize
from yolocounter.io_utils import source_kind

DEFAULT_OUTPUT_DIR = "output"
DEFAULT_MODEL = "yolov8n.pt"
ANNOTATED_SUFFIX = "_annotated"
VIDEO_OUTPUT_SUFFIX = ".mp4"
MAX_LISTED_SKIPS = 10

# 退出码：0=成功（含无素材/仅有跳过项）；1=有素材处理失败；2=参数或路径错误；3=输出目录不可写
EXIT_OK = 0
EXIT_PARTIAL_FAILURE = 1
EXIT_USAGE = 2
EXIT_OUTPUT_ERROR = 3

# 跳过类型：区分"上一轮标注产物"与"格式不支持"，两者提示口径不同
SKIP_PREVIOUS_OUTPUT = "previous_output"
SKIP_UNSUPPORTED = "unsupported_format"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用 YOLOv8 预训练模型检测图片/视频中的目标并统计数量",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-s",
        "--source",
        required=True,
        help="素材路径：单张图片、单个视频，或包含图片/视频的目录（目录递归处理，按文件名排序）",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help="模型权重，默认自动下载 yolov8n.pt；也可填本地 .pt 路径",
    )
    parser.add_argument(
        "-c",
        "--classes",
        default=None,
        help="要统计的目标类别，逗号分隔的类别名或类别 ID，如 person,bus 或 0,5；默认统计全部类别",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸")
    parser.add_argument(
        "--device",
        default=None,
        help="推理设备，如 cpu / 0 / cuda:0；默认由 ultralytics 自动选择",
    )
    parser.add_argument(
        "--video-strategy",
        choices=ObjectCounter.VIDEO_STRATEGIES,
        default="unique",
        help="视频计数策略：unique=逐帧检测+目标 ID 去重（不同目标数），peak=单帧峰值",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT_DIR,
        help="输出目录（标注素材与结果文件），不存在会自动创建",
    )
    parser.add_argument("--quiet", action="store_true", help="不打印过程与汇总信息，仅写结果文件")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="输出 ffmpeg 等底层原生日志（默认已屏蔽到日志文件），用于排查解码问题",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def scan_source(source: Path, output_dir: Path) -> Tuple[List[Path], List[Dict[str, str]]]:
    """展开输入：返回（可处理素材列表, 跳过记录）。

    目录内按文件名排序；不支持的格式不报错，记录到跳过列表（PRD 5.2）。
    输出目录位于素材目录之内时，其中的文件（本工具生成的结果）不参与统计，
    避免二次运行时把标注结果当素材重复计数。
    """
    if source.is_file():
        if source_kind(source) is None:
            return [], [
                {
                    "source": str(source),
                    "reason": f"不支持的素材格式：{source.suffix or '无扩展名'}",
                    "type": SKIP_UNSUPPORTED,
                }
            ]
        return [source], []

    files = [path for path in source.rglob("*") if path.is_file()]
    files.sort(key=lambda path: (path.name.lower(), str(path)))

    source_root = source.resolve()
    output_root = output_dir.resolve()
    nested_output = output_root != source_root and output_root.is_relative_to(source_root)

    processable: List[Path] = []
    skipped: List[Dict[str, str]] = []
    result_file = (output_root / "counts.json").resolve()
    for path in files:
        resolved = path.resolve()
        if nested_output and resolved.is_relative_to(output_root):
            continue  # 本工具上次运行的结果，不算素材
        if resolved == result_file:
            continue  # 本工具上一次运行的结果文件，不算素材
        if path.stem.lower().endswith(ANNOTATED_SUFFIX):
            skipped.append(
                {
                    "source": str(path),
                    "reason": (
                        f"此前运行生成的标注产物（文件名以 {ANNOTATED_SUFFIX} 结尾），"
                        "不属于素材，已跳过"
                    ),
                    "type": SKIP_PREVIOUS_OUTPUT,
                }
            )
            continue
        if source_kind(path) is None:
            skipped.append(
                {
                    "source": str(path),
                    "reason": f"不支持的素材格式：{path.suffix or '无扩展名'}",
                    "type": SKIP_UNSUPPORTED,
                }
            )
        else:
            processable.append(path)
    return processable, skipped


def prepare_output_dir(output_dir: Path) -> None:
    """创建输出目录并校验可写，不可写时抛出带路径的 OSError。"""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe = output_dir / ".write_check"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise OSError(f"输出目录不可写：{output_dir}（{exc.strerror or exc}）") from exc


def plan_output_paths(
    inputs: List[Path],
    output_dir: Path,
    protected_paths: Optional[set] = None,
) -> Dict[Path, Path]:
    """生成输出路径：沿用原文件名并追加 `_annotated` 后缀，同名时追加序号。

    绝不覆盖原始素材，也不覆盖被判定为"上一轮标注产物"的既有文件（PRD B3）。
    """
    input_paths = {path.resolve() for path in inputs}
    protected = protected_paths or set()
    used_names: set = set()
    plan: Dict[Path, Path] = {}

    for source in inputs:
        suffix = VIDEO_OUTPUT_SUFFIX if source_kind(source) == "video" else source.suffix.lower()
        base = f"{source.stem}{ANNOTATED_SUFFIX}"
        candidate = output_dir / f"{base}{suffix}"
        index = 1
        while (
            candidate.name in used_names
            or candidate.resolve() in input_paths
            or candidate.resolve() in protected
        ):
            # 序号放在 _annotated 之前，保证重名产物仍能被"标注产物"规则识别
            candidate = output_dir / f"{source.stem}_{index}{ANNOTATED_SUFFIX}{suffix}"
            index += 1
        used_names.add(candidate.name)
        plan[source] = candidate
    return plan


def format_counts(counts: Dict[str, int]) -> str:
    return ", ".join(f"{name}: {value}" for name, value in counts.items())


@contextlib.contextmanager
def native_stderr_log(log_path: Path, enabled: bool = True) -> Iterator[None]:
    """把进程级 stderr（含 ffmpeg 解码原生日志）重定向到日志文件。

    默认开启，避免底层原生输出先于可读错误刷屏（PRD B4）；
    `--debug` 时关闭重定向，原生日志直接打到终端。
    """
    if not enabled:
        yield
        return

    try:
        saved_fd = os.dup(2)
        stream = open(log_path, "a", encoding="utf-8", errors="replace")
    except OSError:
        # 日志文件不可创建时不阻断主流程
        yield
        return

    try:
        os.dup2(stream.fileno(), 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        stream.close()


def print_summary(summary: Dict[str, Any], specified_names: Optional[List[str]] = None) -> None:
    print("\n========== 汇总结果（按类别） ==========")
    if summary["total"] == 0 and not specified_names:
        print("未检测到目标")
    else:
        for name, value in summary["by_class"].items():
            print(f"{name}: {value}")
    hint = "（未检测到目标）" if summary["total"] == 0 and specified_names else ""
    print(f"总计: {summary['total']}{hint}")


def print_failure_block(
    failures: List[Dict[str, str]], native_log: Optional[Path], debug: bool
) -> None:
    if not failures:
        return
    print(f"\n处理失败（{len(failures)}）：")
    for failure in failures:
        print(f"  - {failure['source']}：{failure['reason']}")
        if failure.get("suggestion"):
            print(f"      建议：{failure['suggestion']}")
    if debug:
        print("  详细日志：已开启 --debug，底层（ffmpeg）原生日志直接输出在终端")
    elif native_log is not None:
        print(f"  详细日志：{native_log}")
        print("      默认已屏蔽 ffmpeg 原生日志，查看该文件可定位底层错误；加 --debug 可直接在终端输出")
    else:
        print("  详细日志：无（该素材解码未产生底层原生日志，图片解码不经过 ffmpeg）")


def print_skipped_block(skipped: List[Dict[str, str]]) -> None:
    previous = [item for item in skipped if item.get("type") == SKIP_PREVIOUS_OUTPUT]
    unsupported = [item for item in skipped if item.get("type") != SKIP_PREVIOUS_OUTPUT]

    if previous:
        names = [Path(item["source"]).name for item in previous]
        print(
            f"\n已跳过 {len(names)} 个文件：它们是此前运行生成的标注产物"
            f"（文件名以 {ANNOTATED_SUFFIX} 结尾），不属于素材，因此不参与检测与计数。"
        )
        for name in names[:MAX_LISTED_SKIPS]:
            print(f"  - {name}")
        if len(names) > MAX_LISTED_SKIPS:
            print(f"  ……其余 {len(names) - MAX_LISTED_SKIPS} 个未列出")
        print("  建议：用 -o 将输出目录与素材目录分开（例如 -o output），避免每次运行都扫描上一轮的标注产物。")

    if unsupported:
        print(f"\n已跳过 {len(unsupported)} 个文件（格式不支持，不计入统计）：")
        for item in unsupported:
            print(f"  - {item['source']}：{item['reason']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    source = Path(args.source)
    output_dir = Path(args.output)
    silent = args.quiet

    # 1) 素材路径校验（致命错误，立即终止）
    if not source.exists():
        print(f"错误：素材路径不存在：{source}", file=sys.stderr)
        return EXIT_USAGE

    # 2) 模型与类别参数校验：先校验后落盘，避免未知类别残留空输出目录（PRD B1）
    try:
        counter = ObjectCounter(
            model_path=args.model,
            classes=args.classes,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            video_strategy=args.video_strategy,
            verbose=not silent,
        )
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_USAGE

    # 3) 展开素材，收集跳过项（纯读取，不落盘）
    inputs, skipped = scan_source(source, output_dir)

    # 4) 输出目录可写性校验
    try:
        prepare_output_dir(output_dir)
    except OSError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_OUTPUT_ERROR

    if not silent:
        scope = "全部类别" if counter.selected_names is None else ", ".join(counter.selected_names)
        print(f"模型：{args.model}")
        print(f"统计类别：{scope}")
        print(f"视频计数策略：{args.video_strategy}")
        if skipped:
            print(f"待处理素材：{len(inputs)} 个（另有 {len(skipped)} 个文件已跳过）")
        else:
            print(f"待处理素材：{len(inputs)} 个")
        print()

    # 5) 逐个处理：单文件失败不中断，原生日志统一进日志文件（PRD B4）
    protected = {
        Path(item["source"]).resolve()
        for item in skipped
        if item.get("type") == SKIP_PREVIOUS_OUTPUT
    }
    plan = plan_output_paths(inputs, output_dir, protected)
    failures: List[Dict[str, str]] = []
    items: List[CountItem] = []
    native_log = Path(tempfile.gettempdir()) / (
        f"yolo_counter_native_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log"
    )
    started = time.time()

    if inputs:
        with native_stderr_log(native_log, enabled=not args.debug):
            for index, path in enumerate(inputs, start=1):
                try:
                    item = counter.process(path, plan[path])
                except MediaError as exc:
                    failures.append(
                        {"source": str(path), "reason": exc.reason, "suggestion": exc.suggestion}
                    )
                    if not silent:
                        print(f"[{index}/{len(inputs)}] {path.name}：处理失败")
                    continue
                except Exception as exc:  # 其他异常同样不中断批量流程
                    failures.append(
                        {
                            "source": str(path),
                            "reason": f"处理失败：{exc}",
                            "suggestion": "请检查素材是否完整，并确认输出目录可写后重试",
                        }
                    )
                    if not silent:
                        print(f"[{index}/{len(inputs)}] {path.name}：处理失败")
                    continue

                items.append(item)
                if not silent:
                    label = format_counts(item.counts) if item.counts else "未检测到目标"
                    print(f"[{index}/{len(inputs)}] {path.name}：{label}（合计 {item.total}）")

    elapsed = time.time() - started

    # 6) 汇总并落盘：无论是否处理到素材都产出 counts.json（PRD B2）
    summary = summarize(items)
    if counter.selected_names is not None:
        # 指定了类别但素材中没有出现，仍需在汇总中体现 0（PRD 5.2）
        filled = dict(summary["by_class"])
        for name in counter.selected_names:
            filled.setdefault(name, 0)
        summary["by_class"] = dict(sorted(filled.items(), key=lambda kv: (-kv[1], kv[0])))

    report_log: Optional[Path] = None
    if failures and not args.debug:
        # 仅当日志确实有内容时才给出路径，避免图片解码失败等场景给出空日志（D-1）
        if native_log.exists() and native_log.stat().st_size > 0:
            report_log = native_log
        else:
            native_log.unlink(missing_ok=True)
    elif native_log.exists():
        native_log.unlink(missing_ok=True)

    result = {
        "app_version": __version__,
        "model": args.model,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(elapsed, 3),
        "settings": {
            "classes": counter.selected_names,
            "conf": args.conf,
            "iou": args.iou,
            "imgsz": args.imgsz,
            "video_strategy": args.video_strategy,
        },
        "stats": {
            "input_files": len(inputs),
            "processed": len(items),
            "failed": len(failures),
            "skipped": len(skipped),
        },
        "summary": summary,
        "items": [item.to_dict() for item in items],
        "failures": failures,
        "skipped": skipped,
    }

    result_path = output_dir / "counts.json"
    with result_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    if not silent:
        if not inputs:
            print("未找到可处理的素材（本次计数结果全部为 0，已写入 counts.json）")
        print_summary(summary, counter.selected_names)
        print_failure_block(failures, report_log, args.debug)
        print_skipped_block(skipped)
        print(f"\n标注素材：{output_dir}")
        print(f"结果文件：{result_path}")
        print(f"耗时：{elapsed:.2f}s")

    return EXIT_PARTIAL_FAILURE if failures else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
