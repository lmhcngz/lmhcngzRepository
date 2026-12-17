# YOLOv8 目标检测与数量统计

基于 Python + ultralytics 的 YOLOv8 预训练模型，对**图片**或**视频**做目标检测，输出**标注后的素材**与**按类别统计的数量**结果（终端打印 + `counts.json`）。

本期功能范围对齐 PRD v0.1（F1–F7）：图片、视频、目录批量、类别可配置、标注输出、按类别计数、视频按目标 ID 去重计数。

## 功能一览

- 单张图片 / 单个视频 / 整个目录（递归扫描，按文件名排序）
- 目标类别可配置：类别名或类别 ID，默认统计全部类别；写了未知类别会报错并列出可选类别
- 输出标注后的图片/视频（画框 + 类别 + 置信度，视频额外绘制跟踪 ID）
- 按类别计数 + 总计，落盘为 `counts.json`（含逐文件结果、汇总、失败与跳过清单）
- 视频默认**逐帧检测 + 目标 ID 去重**（ByteTrack），统计"出现过的不同目标数"，而非帧数累加；`--video-strategy peak` 可切到单帧峰值口径做对照
- 单文件失败不中断批量流程；失败项与跳过项单独列出

## 目录结构

```
yolo_object_counter/
├── main.py                  # 命令行入口（参数、批量调度、汇总、结果落盘）
├── requirements.txt         # 依赖清单
├── README.md
├── yolocounter/
│   ├── __init__.py
│   ├── counter.py           # 检测、标注、计数核心逻辑
│   └── io_utils.py          # 输入解析、图片读写（兼容中文路径）
├── samples/
│   ├── bus.jpg              # 样例图片（ultralytics 官方示例）
│   ├── zidane.jpg           # 样例图片（ultralytics 官方示例）
│   └── demo.mp4             # 样例视频（由 bus.jpg 平移生成的 40 帧片段）
├── yolov8n.pt               # 预训练权重（首次运行自动下载，已随项目附带）
└── output/                  # 默认输出目录（运行后生成）
```

## 环境要求

- Python 3.9 ~ 3.13
- 可选 GPU（CUDA）加速；CPU 亦可运行，视频处理较慢

```bash
cd yolo_object_counter
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -U pip
pip install -r requirements.txt
```

说明：

- `torch` 随 `ultralytics` 自动安装；纯 CPU 环境可先装 CPU 版以减小体积：
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
- `lap` 是视频目标 ID 去重（ByteTrack）的依赖，已写入 `requirements.txt`。
- 国内网络可加镜像：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`

## 快速开始

```bash
# 1) 单张图片，统计全部类别，结果写入 ./output
python main.py -s samples/bus.jpg

# 2) 只统计指定类别（类别名，逗号分隔；未出现的类别显示为 0）
python main.py -s samples/bus.jpg -c person,bus

# 3) 视频：默认按目标 ID 去重计数
python main.py -s samples/demo.mp4

# 4) 视频：切换为单帧峰值口径（对照用）
python main.py -s samples/demo.mp4 --video-strategy peak

# 5) 目录批量：逐个文件结果 + 汇总结果
python main.py -s samples/

# 6) 自定义输出目录、置信度与设备（COCO 中 0=person、2=car、5=bus）
python main.py -s samples/ -c 0,2,5 -o output/batch --conf 0.4 --device cpu
```

## 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-s/--source` | 必填 | 素材路径：图片、视频或目录（目录递归处理，按文件名排序） |
| `-m/--model` | `yolov8n.pt` | 权重文件，可换 `yolov8s.pt` 等或自训练权重 |
| `-c/--classes` | 无（全部类别） | 统计的类别，逗号分隔的名称或 ID，如 `person,bus` 或 `0,5` |
| `--conf` | `0.25` | 置信度阈值 |
| `--iou` | `0.45` | NMS 的 IoU 阈值 |
| `--imgsz` | `640` | 推理输入尺寸 |
| `--device` | 自动 | `cpu` / `0` / `cuda:0` |
| `--video-strategy` | `unique` | 视频计数策略：`unique`=目标 ID 去重，`peak`=单帧峰值 |
| `-o/--output` | `output` | 输出目录，不存在自动创建 |
| `--quiet` | 关闭 | 不打印过程与汇总，仅写结果文件 |
| `--debug` | 关闭 | 关闭原生日志屏蔽，把 ffmpeg 等底层输出直接打到终端（默认写入日志文件） |
| `--version` | — | 打印版本号 |

## 输出定义

默认输出目录 `./output`（`-o` 可改），产出两类结果：

1. **标注素材**：命名规则为 `原文件名 + _annotated + 原扩展名`，如 `bus.jpg` → `bus_annotated.jpg`；视频统一输出为 `_annotated.mp4`。批量时文件名重复会在 `_annotated` 前插入序号（如 `bus_1_annotated.jpg`），从不覆盖原始素材。

   关于"不覆盖上一轮标注产物"的适用范围：**仅当输出目录与素材目录相同**时，为避开同目录下上一轮的同名标注产物，会插入序号另存（如 `bus_1_annotated.jpg`）；**输出目录独立时**（默认 `-o output`），重复运行会原地重写上一轮的同名标注产物，内容确定相同（同一素材、同一参数），仅文件修改时间变化。
2. **结果数据**：`output/counts.json`，结构如下。

```json
{
  "app_version": "1.1.1",
  "model": "yolov8n.pt",
  "created_at": "2026-12-17 10:00:00",
  "elapsed_seconds": 1.62,
  "settings": {
    "classes": null,
    "conf": 0.25,
    "iou": 0.45,
    "imgsz": 640,
    "video_strategy": "unique"
  },
  "stats": { "input_files": 3, "processed": 2, "failed": 1, "skipped": 1 },
  "summary": {
    "total": 14,
    "by_class": { "person": 10, "bus": 2, "stop sign": 1, "tie": 1 }
  },
  "items": [
    {
      "source": "samples/bus.jpg",
      "kind": "image",
      "output": "output/bus_annotated.jpg",
      "counts": { "person": 4, "bus": 1, "stop sign": 1 },
      "total": 6,
      "detail": { "width": 810, "height": 1080 }
    }
  ],
  "failures": [
    {
      "source": "samples/broken.mp4",
      "reason": "视频无法解码（文件损坏或编码不受支持）",
      "suggestion": "请确认视频能正常播放，必要时用 ffmpeg 转码为 H.264/mp4 后重试"
    }
  ],
  "skipped": [
    { "source": "samples/readme.txt", "reason": "不支持的素材格式：.txt", "type": "unsupported_format" }
  ]
}
```

- `by_class` 中只会出现"模型可识别 + 本次过滤后"的类别；显式指定 `-c` 时，未出现的类别补 0。
- `stats` 记录本次的素材总数、成功处理、失败与跳过数量；空目录或全部素材不可处理时也会生成 `counts.json`，各项计数为 0。
- `skipped[].type` 区分跳过原因：`previous_output`（上一轮运行生成的标注产物）与 `unsupported_format`（格式不支持）。
- 视频条目 `detail` 额外包含 `frames`、`fps`、`count_strategy`（`unique_track_id` / `peak_per_frame`）、`peak_per_frame`、`total_detections`（帧数累加，仅供参照）。

终端同时打印逐文件结果与汇总：

```
[1/3] bus.jpg：person: 4, bus: 1, stop sign: 1（合计 6）
...
========== 汇总结果（按类别） ==========
person: 10
bus: 2
总计: 14
```

## 计数口径

- **图片**：统计检测框数量，按类别分组。
- **视频（默认 `unique`）**：逐帧检测 + ByteTrack 目标 ID 去重，同一目标只计 1 次，结果为"出现过的不同目标数"。遮挡、快速移动导致 ID 断开时可能漏计或重复计入，属已知限制。
- **视频（`peak`）**：取各帧同类目标数量的最大值，结果用于对照；同一目标不会因跨帧重复而虚高，但会统计到短暂误检。
- 若跟踪过程中完全拿不到 ID（例如画面几乎静止），自动回退为单帧峰值并在 `detail.count_strategy` 中标注 `peak_per_frame`。

## 边界情况行为

| 情况 | 行为 |
| --- | --- |
| 素材路径不存在 | 打印具体路径并退出（退出码 2） |
| 图片/视频中无目标 | 正常结束，逐文件提示"未检测到目标"，计 0，标注文件照常输出 |
| 指定类别在素材中不存在 | 该类别计数为 0，不报错 |
| 指定了未知类别名 | 报错并列出可选类别，整体不执行；不创建/不修改输出目录，不产生标注与 `counts.json`（退出码 2） |
| 不支持的素材格式 | 跳过并记录到结果文件 `skipped`，其余文件继续 |
| 视频编码不支持 / 素材损坏 | 终端给出可读原因与建议动作，原生日志写入日志文件（路径会打印）；计入 `failures`，其余文件继续；不产出标注视频、结果中无该条目；有失败项时退出码 1 |
| 目录为空 | 提示"未找到可处理的素材"，仍生成全 0 的 `counts.json`，正常退出（退出码 0） |
| 目录非空但全部不可处理 | 同上，`counts.json` 计数为 0，`skipped` 中保留逐项原因 |
| 输出目录不可写 | 处理前即报错，提示输出路径（退出码 3） |
| 输出目录在素材目录内 | 输出目录内的文件不参与扫描；素材目录里上一轮的标注产物按"此前运行生成的标注产物"汇总提示跳过（带数量、文件名与建议）。输出目录等于素材目录时既有标注产物不被覆盖；输出目录独立时，重复运行会原地重写同名标注产物（内容确定相同，仅修改时间变化） |

退出码：`0` 成功（允许有跳过项或无素材）、`1` 有素材处理失败、`2` 参数/路径错误、`3` 输出目录不可写。

## 使用自己的模型

```bash
python main.py -s samples/ -m weights/best.pt -c your_class_1,your_class_2
```

类别名取自权重内的 `names`；写错时程序会列出该模型支持的全部类别。

## 常见问题

| 问题 | 处理方式 |
| --- | --- |
| 首次运行卡住 | 正在下载 `yolov8n.pt`，可手动下载后用 `-m` 指定本地路径 |
| 未安装 `lap` 导致跟踪报错 | `pip install lap`（已列入 requirements.txt） |
| 视频输出无法播放 | 输出使用 `mp4v` 编码，可用 VLC 或 `ffmpeg -i in.mp4 -c:v libx264 out.mp4` 转码 |
| CPU 处理视频很慢 | 降低 `--imgsz`（如 416）或使用 GPU（`--device 0`） |
| 检测不到目标 | 降低 `--conf`（如 0.1），或确认目标属于模型支持的类别（默认 COCO 80 类） |
| 视频结果与预期差异大 | 试 `--video-strategy peak` 对照；ID 去重对遮挡敏感 |
| 想看 ffmpeg 等底层日志 | 处理失败时终端会打印日志文件路径（如 `/tmp/yolo_counter_native_<时间>_<pid>.log`）；也可加 `--debug` 直接在终端输出原生日志 |

## 失败日志（v1.1.0 起）

默认把进程级原生 stderr（`ffmpeg`/OpenCV 解码日志）重定向到临时日志文件，避免大段原生输出先于可读提示刷屏：

- 终端优先给出：素材路径、失败原因归类（如"视频无法解码（文件损坏或编码不受支持）"）、建议动作；
- 存在失败项且确实产生了底层日志时，打印日志文件绝对路径，可据此查看底层错误；无失败或无底层日志（如图片解码失败，不经过 ffmpeg）时不打印路径，只提示"无底层原生日志"；
- `--debug` 关闭重定向，原生日志直接输出到终端。

## 版本历史

- **v1.1.1**（收口，计数/标注/去重口径与默认参数不变）
  - D-1：图片解码失败时不再打印空的底层日志路径，改为"无底层原生日志"提示，并清理空日志文件；视频解码失败仍给出有效日志路径（B4 行为不变）
  - O-1：README 补充"不覆盖上一轮标注产物"的适用条件——仅在输出目录等于素材目录时成立，输出目录独立时同名产物会被原地重写（内容相同）
- **v1.1.0**（PRD v0.2，仅修 N2–N5，计数/标注/去重口径与默认参数不变）
  - N2 未知类别：参数与模型校验前移到创建输出目录之前，报错后不留空目录、不改动既有输出目录内容
  - N3 空目录：仍生成 `counts.json`（全 0，新增 `stats` 统计），覆盖"目录非空但全部不可处理"场景
  - N4 同目录运行：标注产物跳过改为汇总提示（数量 + 文件名，超 10 个列前 10 并注明剩余），明确"此前运行生成的标注产物"而非格式不支持，并给出去分开目录的建议；既有产物不被覆盖
  - N5 坏视频：屏蔽 ffmpeg 原生日志到日志文件，终端先给可读错误、建议动作与日志路径，新增 `--debug`
  - 新增 `app_version`、`stats`、`skipped[].type`、`failures[].suggestion` 字段，原有字段与 CLI 参数、退出码保持兼容
- **v1.0.0**：PRD v0.1 首版（F1–F7）

## 已知限制

- 默认权重为 COCO 80 类通用目标，未覆盖的类别需自行训练模型。
- 视频计数为单视频内的画面级去重，不做跨镜头/跨视频融合，也不含跨线计数。
- 视频标注统一输出 `.mp4`（`mp4v`）；原始素材为其他封装格式时文件名后缀会变为 `.mp4`。
- 未做多进程并发，大批量素材建议分批处理。

## 样例素材来源

`samples/bus.jpg`、`samples/zidane.jpg` 来自 ultralytics 官方示例资源；`samples/demo.mp4` 由 `bus.jpg` 平移生成，仅用于本地功能验证。
