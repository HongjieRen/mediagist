# mediagist 0.2

从长视频生成**可核对的图文学习材料**：保留原视频时间轴和画面证据，再在其上组织章节、图文页和可搜索的离线学习界面。

这一版是“证据底座 + 学习界面”的第一阶段，不是完整的语义知识引擎。当前标记为 `skeleton`（证据整理版）的输出**不会伪造摘要、概念关系或练习题**。

---

## 快速开始

```bash
cd "/Users/kevinren/Nutstore Files/Personal project/mediagist"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

# 可选：真实语音识别与 OCR
# python -m pip install -e '.[asr]'
# python -m pip install -e '.[ocr]'

mediagist doctor
```

如果不安装命令行脚本，也可以：

```bash
PYTHONPATH=src python -m mediagist doctor
```

如果 Hugging Face 下载提示 `Using SOCKS proxy, but the 'socksio' package is not installed`：

```bash
python -m pip install socksio
```

MLX Whisper 首次运行会下载模型；默认 `large-v3-turbo` 较大，验证流程可先用 `--model mlx-community/whisper-small-mlx`。

### 处理视频

```bash
# PPT/讲座型：每 3 秒安全采样，尽量不漏页
mediagist process /path/to/lecture.mp4 -o /path/to/out --profile slides

# 电视/路演/摄像机型：采样更稀、硬切更严格、OCR 默认最多 120 张
mediagist process /path/to/talk.mp4 -o /path/to/out --profile talk
```

`--profile` 会覆盖 `[scenes]`、`[dedup]` 和 `[ocr].max_slides` 的相关预设；不传时使用配置文件/默认值。

输出目录包含：

```text
out/
├── run.json                     # 阶段状态、输入指纹、输出清单
├── manifest.json                # 证据清单（schema v2）
├── audio/
│   ├── full.mp3                 # 连续音频，不删除静音
│   ├── info.json                # 时长、语音区间
│   ├── speech_intervals.json    # 语音/静音区间
│   └── chunks/                  # 转写分块（按静音边界）
├── slides/
│   ├── raw/                     # 360p 检测候选，带真实时间戳
│   ├── deduped/                 # 去重后的缩略图
│   ├── unique/                  # 从原视频提取的全分辨率画面
│   ├── removed/                 # 被判定为空白的画面（不删除）
│   ├── candidates.json
│   ├── deduped.json
│   └── filter_report.json
├── transcript/                  # 可选：带时间戳转写
├── ocr/                         # 可选：画面文字识别
└── knowledge/
    ├── knowledge.json           # 章节、单元、证据引用
    ├── notes.md                 # Markdown 学习笔记
    └── index.html               # 离线图文学习界面
```

### 生成学习材料

```bash
mediagist transcribe out/        # 需要 mlx-whisper
mediagist ocr out/               # 需要 paddleocr
mediagist knowledge out/
mediagist export out/
mediagist verify out/
```

`transcribe` / `ocr` 默认继承 `process` 时保存的模型与 OCR 数量设置；显式 `--config` 优先。`ocr --max-slides 0` 可强制识别全部画面。

没有转写时也可以先生成“画面索引版”：`knowledge` 和 `export` 仍可用，但会明确提示缺少语音内容。

---

## 命令

| 命令 | 作用 |
|---|---|
| `mediagist info video` | 查看时长、大小、流信息 |
| `mediagist process video -o out` | 提取连续音频、语音区间、画面、去重、清晰截图、证据清单 |
| `mediagist transcribe out` | 分块转写并保存带时间戳的文本 |
| `mediagist ocr out` | 对代表画面做 OCR |
| `mediagist knowledge out` | 建立可追溯的章节/单元骨架 |
| `mediagist export out` | 生成 Markdown 和离线 HTML |
| `mediagist verify out` | 校验 schema、引用、时间范围和文件完整性 |
| `mediagist doctor` | 检查 FFmpeg、OpenCV、ASR、OCR 环境 |

常用参数：

```bash
mediagist process video -o out --no-resume   # 重跑全部阶段
mediagist process video -o out --force       # 允许复用旧目录/更换源视频
mediagist transcribe out --provider mlx-whisper
```

---

## 关键设计

### 1. 原始证据与加工结果分层

- **源媒体**：只读，不复制、不修改。
- **机器识别**：转写、OCR，允许有错，必须可修订。
- **加工知识**：章节、单元、关系，必须引用证据。
- **学习记录**：后续扩展，不覆盖原文。

任何知识单元都带 `evidence` 引用；`verify` 会检查引用是否真实存在、时间是否越界。来源支持只表示“忠于这份材料”，**不代表材料中的主张已经得到外部证实**。

### 2. 时间轴优先

- 音频保留完整时间轴，静音只测量、不删除。
- 转写分块优先切在静音中间，每块保存源偏移。
- 画面候选从 FFmpeg `showinfo` 读取真实出帧时间，不从文件名猜。
- 幻灯片重复出现时保留全部 `occurrences`，只合并图片文件。
- 全分辨率截图在去重之后从原视频提取，避免 360p 检测图损坏小字。

### 3. 去重不是“看起来差不多就删”

去重同时使用：

1. 64 位 pHash；
2. 平均颜色；
3. 160×90 灰度图的局部像素变化比例。

这样能区分“同一模板只改一行字”的页面，也能把真正的重复页合并，同时保留每一次出现的时间。

### 4. 恢复必须可信

`run.json` 记录每个阶段的：

- 输入内容指纹；
- 阶段配置指纹；
- 工具版本；
- 输出文件清单与大小；
- 成功/失败状态。

只有指纹匹配、状态成功、输出仍存在时才复用。修改视频、配置或删除输出会导致对应阶段及其下游重跑。

### 5. 失败可见

- ASR/OCR 依赖缺失时直接报错，不生成假文本。
- 全分辨率截图失败时使用低清图并标记 `missing`，同时写入警告。
- 空白画面移到 `slides/removed/`，不永久删除；如果全部被判定为空白，则保留全部并警告。
- `verify` 以非零退出码报告引用缺失、时间越界、源文件变化和失败阶段。

---

## 当前限制（重要）

1. **知识层仍是骨架**：当前单元类型为 `source_section`，按时间和画面切分，引用原文和 OCR 文字；没有自动生成概念、因果关系、摘要或练习题。
2. **语义增强尚未接入**：代码保留了 `mode="enriched"` 和 `EvidenceRef` 契约，但本轮没有接 LLM。接入时必须让每条摘要/关系可回溯，不能覆盖原文。
3. **ASR 未实际运行**：当前只实现了 MLX Whisper 适配器；本机尚未安装 `mlx-whisper`，因此没有对目标视频做真实转写。
4. **OCR 已用 PaddleOCR 验证**：本机 PaddleOCR 3.4 可运行；文字识别会有错，必须保留原始结果与修订入口。
5. **区分幻灯片和电视/摄像机内容**：`--profile slides` 适合讲座、课程；`--profile talk` 适合路演、访谈、电视节目。真实路演样片中，3 分钟从 52 张降到 23 张候选画面；talk 模式仍会把舞台镜头当作画面，需要人工复核。
6. **HTML 原片链接是相对路径**：移动视频或输出目录后需要重新导出/重新关联。
7. **没有说话人分离、外部事实核查、Anki 导出、React 桌面端**。这些属于后续阶段。

---

## 配置

```bash
cp config.example.toml ~/.mediagist.toml
# 或 mediagist process ... --config config.toml
```

重点参数：

```toml
profile = "slides"        # slides | talk；CLI --profile 也会覆盖相关预设

[scenes]
periodic_sec = 3          # 文字型页面变化的安全采样；0 关闭
threshold = 0.3           # 硬切场景分数

[dedup]
phash_distance = 8
changed_pixel_ratio = 0.005

[audio]
chunk_minutes = 10
silence_db = -40.0

[transcribe]
provider = "auto"         # auto | mlx-whisper
language = "auto"

[ocr]
max_slides = 0            # 0 = 全部；talk 预设为 120
```

---

## 验证

```bash
ruff check src tests
mypy src/mediagist --ignore-missing-imports
pytest -q
```

测试覆盖：

- 时间格式化；
- 输入/配置指纹；
- 检查点失效、旧目录冲突、强制迁移；
- 场景真实时间戳；
- 连续音频与静音区间；
- 分块偏移；
- pHash + 颜色 + 像素差去重；
- 重复出现记录；
- 空白过滤和“不发布零页面”回退；
- OCR 结果归一化；
- 完整流程、转写、OCR、知识、导出、校验。

当前：`26 passed`。

### 真实样片验收（3 分钟路演片段）

| 项目 | 结果 |
|---|---|
| `--profile slides` | 6 秒提取；74 候选 → 52 张画面 |
| `--profile talk` | 5 秒提取；31 候选 → 23 张画面 |
| OCR（slides，52 张） | 约 221 秒 |
| OCR（talk，限制 10 张） | 约 49 秒 |
| MLX Whisper small（含首次下载） | 63 秒，其中转写约 27 秒 |
| 转写结果 | 75 段，中文可读 |
| 知识包 | 1 章、22 单元，证据引用完整 |
| `verify` | 通过 |

已知识别错误包括“路演→路远”“之江→吃江”。这说明**机器识别必须保留原始结果并允许修订**，不能直接当成事实。

---

## 迁移说明

旧版输出目录没有 `run.json`。为避免把旧结果误当新结果：

- 推荐使用新的输出目录；
- 或显式 `--force`，程序会备份 `run.json`/`manifest.json` 后再重建；
- 旧目录中的历史实验文件不会被自动删除。

---

## 下一阶段

1. **P5 语义增强**：接入可替换的 LLM 提供方，生成概念/关系/摘要/练习，但每条都保留证据引用和 `origin`。
2. **学习闭环**：遮挡解释、关系补全、应用题、错题回看。
3. **真实目标视频验收**：安装 MLX Whisper，测量 5 小时视频的转写时间、错误类型和内存占用；在此之前不给速度承诺。
4. **跨材料**：多视频、讲义、笔记之间的概念合并与冲突保留。
5. **交互界面**：在静态 HTML 验证需求后，再考虑 React/桌面端。
