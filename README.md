# mediagist 2.2

把长视频变成**简洁、可核对、可纠错**的图文学习手册。

不是把识别文字塞进页面，也不是另一个全能笔记平台。每条重要归纳或段落都能展开原文和画面，点击时间回到原片。

当前提供三种整理形态。主线是不依赖大模型的阅读版，但独立素材验收只部分完成（见「当前限制」第 3 条）；云端语义整理已可用，内容质量**尚未经人工验收**（见第 1 条）：

- **阅读版（`reading` / `export --reading-only`）**：不依赖大模型，按画面变化与语段切分，支持 `primary` / `shown` 按需高清 OCR、工作台内直接修订转写与 `terms suggest` 拼音同音术语纠错，导出交互式离线 `reading.html` 与带 YAML frontmatter 的 `reading.md`。当项目已跑 `--enrich` 时，**阅读版自动融合内嵌「语义总览」与分节「本节要点」**，成为统一精读主手册。
- **证据整理版（skeleton）**：按时间和画面切分并生成结构化证据包，不生成语义摘要。
- **语义整理版（enriched，`--enrich`）**：模型只做一件事——为证据块提取带逐字引文的具体知识点；引文必须在所引块原文中定位，定位不到候选直接丢弃并记录。**支持配置两种输入模式**：默认 `text`（**仅发送转写与本地 OCR 纯文本，不上传图片**），以及可选 `multimodal`（附带去重缩放后的关键帧截图，用于图表/公式/架构图，支持「画面读图」分级核验；若端点不支持图片会自动降级为纯文本并提示）。本地 7B/14B/32B 均未通过内容闸门；云端后端链路可用，但内容质量尚未经人工验收。**使用云端后端会把转写和 OCR 文本（`multimodal` 模式下还有截图）发送到你配置的第三方端点**，该功能默认关闭，需要显式 `--enrich` 并配置 `base_url`；处理私密材料前请先确认。

## 与 course2md 的分工与定位

`mediagist` 站在 `course2md` 的基础上协同演进，不重复造网络下载器或平台登录器：

- **上游复用（`course2md` / 外部字幕）**：通过 `mediagist import course2md` 与 `--from-subtitles` 直接导入 `course2md` 产出的原始 `timeline.jsonl`（含其获取的视频、字幕优先及高精度本地 `Qwen3-ASR-1.7B` 转写），或本地 VTT/SRT 字幕（支持 `--rolling-vtt`）。
- **精读与证据补强（`mediagist`）**：① 毫秒级精准回跳本地原片（含非零容器起始偏移对齐）；② 保留完整画面出现记录（含手写圈注与 A→B→A 复现）；③ 画面 OCR 与拼音同音术语纠错建议（`terms suggest`）；④ 按稳定身份保存人工修订，重导或重建后不丢失，底文变化时标记 `stale` 保护。

---

## 快速开始

macOS arm64 / Chrome 本地证据整理与云端语义整理版：当前正式版门禁与构件信息见 [2.2.0 正式版门禁](docs/ACCEPTANCE.md#220-正式版门禁)（历史版本说明保留在同文档）。以下 editable 安装面向源码开发。

在项目根目录运行。需要 Python 3.10+，并确保 `ffmpeg` 和 `ffprobe` 在 `PATH` 上。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

# 可选：真实语音识别与 OCR
# python -m pip install -e '.[asr]'     # Whisper turbo：Apple Silicon 用 MLX，其他平台用 faster-whisper
# 中文推荐另装 course2md（Qwen3-ASR）：brew install mizorewww/tap/course2md，再运行 course2md models prepare
# python -m pip install -e '.[ocr]'     # 同时安装 PaddleOCR 和 PaddlePaddle

mediagist doctor
```

### 一条命令打开工作台

```bash
mediagist serve --root "/path/to/learning-projects" --course2md-root "/path/to/course2md-notes"
```

浏览器会打开 `http://127.0.0.1:8765/?token=...`。页面里可以：

1. 导入本地视频（可选 `auto` / `course2md` Qwen3 / Whisper turbo 转写与语言，或直接导入本地 `.vtt`/`.srt` 字幕与 `--rolling-vtt` 滚动去重），或切换到「course2md 笔记」标签浏览并一键导入已处理的 `course2md` 笔记目录。默认 `talk`（OCR 上限 120 张）；`slides` 不限张数。要保留配置文件中的上限，选择「按配置文件」。
2. 勾选转写、OCR、模型整理。
3. 查看阶段进度、请求取消；失败或取消的任务可以一键重试，已完成的阶段会复用。对已有项目可以「重新识别…」：换引擎重新转写（或改用字幕），或重新识别画面文字。修订转写后，证据整理版会在后台自动重新整理；语义整理版只标为过期，由你决定是否再次调用模型。
   第一次打开时，工作台会列出 ffmpeg、识别引擎、模型、OCR 的检查结果和安装提示（与 `mediagist doctor` 相同）。
4. 阅读总览、章节、单元、图示与「阅读版」（支持全局三 Tab 搜索命中计数、播放实时高亮与跟随、快捷倍速 `1x`–`2x`、`Space`/`←`/`→`/`[`/`]`/`/` 快捷键、阅读版内直接修订转写）。
5. 点击时间跳转原片，展开原文证据，或按需触发单张/批量高清 OCR（支持切换 `auto` / `Apple Vision` / `PaddleOCR` 引擎与同画面防错核对），并在顶部直达待审术语建议（支持一键勾选低风险候选）。
6. 修订标题、摘要或转写；重新整理后修订仍在。支持项目置顶、标签筛选、跨项目全局搜索（含单元/转写/书签笔记），以及离线轻量 LaTeX 数学公式渲染（点击复制源码）。
7. 导出带 Obsidian YAML frontmatter 的 Markdown 与支持页内搜索/倍速/高亮的离线 HTML（结果卡片展示全部 4 个文件并支持一键复制路径）。

右上角「设置」可以改默认档位、识别引擎、course2md 路径、OCR 引擎、模型下载源（Hugging Face / hf-mirror.com）和云端整理（实验功能）。设置写入 `~/.mediagist.toml`（用 `-c` 启动时写入该文件）。直接粘贴的 API key 单独保存在 `~/.config/mediagist/secrets.toml`（权限 0600），不会写进项目或导出文件。缺少识别模型时不会自动下载：CLI 会先询问（`--yes` 跳过），工作台会显示「下载并继续」按钮。

服务只监听本机，写操作需要本次启动生成的令牌。令牌不要发给别人。
重新整理默认保留当前项目的模式，切换模式需确认。取消不会强杀正在执行的 ASR/OCR 或 HTTP 请求，但会在当前步骤/请求返回后停止后续调用与导出。

### CLI 流程

一条命令跑完全部阶段（提取 → 转写 → OCR → 整理 → 阅读版 → 校验），中断后重跑会复用已完成的阶段：

```bash
mediagist run lecture.mp4                     # 输出到 lecture_mediagist/
mediagist run lecture.mp4 --subtitles lecture.srt --no-ocr
mediagist run lecture.mp4 --asr course2md --language zh --enrich   # --enrich 为实验功能，会上传文字
```

也可以分步执行，单独重跑某个阶段；转写或 OCR 之后会自动刷新阅读版：

```bash
mediagist process video.mp4 -o out --profile talk
mediagist models status                      # 查看可用的识别引擎（不下载任何模型）
mediagist transcribe out/                    # auto：中文优先 course2md Qwen3，其他语言 Whisper turbo
mediagist transcribe out/ --provider course2md --language zh
mediagist transcribe out/ --provider whisper --language en
mediagist transcribe out/ --from-subtitles captions.vtt   # 本地 VTT/SRT 导入，不跑 ASR
mediagist transcribe out/ --from-subtitles captions.vtt --rolling-vtt
# 滚动自动字幕（YouTube 风格）：去掉与上一 cue 末行重复的首行；默认仅清理行内时间标记
# 已导入的项目可用原文件加 --rolling-vtt 重跑，指纹变化会触发重新导入
mediagist import course2md NOTE_DIR --media video.mp4 -o out --receipt run.json
mediagist ocr out/ --max-slides 20
mediagist ocr out/ --reading-hd            # 对阅读版主图提取原分辨率帧并 OCR（--scope primary|shown）
mediagist ocr out/ --reading-hd --scope shown --provider vision  # 覆盖全部展示帧（主图+同期图）
mediagist ocr out/ --at-ms 840533          # 单张按需高清帧提取 + OCR
mediagist ocr out/ --provider vision       # macOS 内置 Apple Vision OCR（零下载、快 25-31 倍）
mediagist knowledge out/                    # 证据整理版
mediagist knowledge out/ --enrich           # 语义整理版（默认纯文本）
mediagist knowledge out/ --enrich --input-mode multimodal  # 图文多模态（含关键帧）
mediagist export out/                       # 知识页 + 阅读版
mediagist export out/ --reading-only        # 只重建阅读版，不需要知识包
mediagist terms suggest out/                # OCR 术语候选（需 pypinyin）
mediagist verify out/
```

course2md 原始时间线的互操作范围与阅读段落阈值参考见 [NOTICE](NOTICE)。

---

## 模型后端：一套流程，两种部署

`local` 和 `cloud` 共用同一套 OpenAI 兼容协议客户端。后端名称只决定默认地址和凭据规则，知识流程不分叉。

```toml
[enrich]
backend = "cloud"          # none | local | cloud
base_url = "https://api.example.com/v1"  # cloud 必填；local 默认 http://127.0.0.1:8080/v1
model = "your-model"
api_key_env = "MEDIAGIST_API_KEY"
input_mode = "text"        # text（仅转写+OCR，默认）| multimodal（含去重关键帧）
max_images_per_call = 8    # multimodal 单次请求最多附带张数（超出均匀抽样）
max_image_px = 1280        # multimodal 截图长边缩放上限
block_seconds = 60         # 按分钟分块以保留每分钟 slides[:4] 画面
block_chars = 4000
max_blocks_per_call = 6    # 单次请求打包多块，提供跨块上下文
timeout_sec = 180.0
```

- **本地后端**：连接你已有的本地模型服务；产品不负责下载或部署模型。
- **云端后端**：必须显式填写 `base_url`，不假设任何厂商地址；密钥从环境变量读取。若推理模型端点拒绝非默认 `temperature`（HTTP 400），客户端会自动省略 `temperature` 并重试一次。
- 本地失败**不会**自动转云端。
- 只发送转写和 OCR 文字，不发送视频、音频、图片。
- 整片处理前先看 `max_calls`（含 HTTP 重试）和 `max_blocks` 预算；部分结果明确标记。改变预算、地址或其他整理配置会使缓存失效。
- `context_chars` 限制系统提示词和实际证据输入的字符数；按实际大小缩小分组。单个证据块仍过大时明确报错，不静默截断；它不是模型 token 上限的自动探测器。

模型选择放在配置里，用户主要看到的是“整理成学习手册”。

---

## 证据契约

分层保存：

```text
源视频（只读）
  → 机器识别：转写、OCR
  → 加工知识：章节、单元、关系、图示
  → 用户修订：独立修订库
  → 表达：Markdown、离线 HTML、工作台页面
```

规则：

- 知识对象必须引用真实存在的转写片段或画面显示区间。
- 模型只能引用请求中给出的 `block_id`；时间和片段 ID 由本地数据展开，模型无法伪造。
- 提示词要求提供逐字 `quote`；缺失或在所引块原文中找不到时，候选直接丢弃并记录警告，原始响应留在 `enrich/` 供审计。
- 定位引文时容许空白、全角/半角、大小写和分句标点差异。数值、运算符和比较符号不会当作排版去掉，`5%` 也不能从 `<5%` 里截取。展示的是匹配到的识别原文，不是模型抄写的版本；片段命中不证明摘要结论正确。
- `origin` 区分原文、结构、模型和用户；模型归纳不标成事实。
- 有明确步骤才画流程图，有明确维度才做对比表，有明确关系才连图；没有依据就不生成。
- 章节、单元、关系、图示都通过结构、时间和引用校验。

来源支持不等于事实核验。识别错误（例如“路演→路远”）会保留原文和修订入口。
多次调用的总览按原片顺序保留各段主题，不冒充一次全片综合。覆盖数字表示“正文引用过的证据块”，不是重点完整率；总览、图示不会增加正文覆盖数字。

---

## 修订不会被重建吞掉

修订保存到 `revisions/revisions.json`，按稳定身份匹配，不按 `unit_00003` 这种顺序 ID：

- 转写：源哈希 + 起止时间。
- 知识单元与章节：独立稳定 key；同一证据可支持多个不同单元。

行为：

- 普通重建会应用修订，修订过的对象标记为人工修订。
- 重建必须同时匹配原生成标题（忽略空格/大小写）、类型和证据时间，且候选一对一，才继承 key；不按时间重叠或模糊标题硬套。
- 模型重切分、拆分/合并或标题变化太大导致无法确定身份时，旧修订标为 `orphaned`，由 `verify` 报错。
- 已标为人工修订的知识 JSON 如果被手工修改，普通重建会拒绝；直接改 JSON 不是推荐入口。保护复用 `run.json` 的产物哈希，`--force` 仍先逐字节备份。
- 删除修订后重建，回到模型/识别结果。
- 阅读和导出同时保留有效转写修订、原始识别及修订说明；仅改标题不会把不确定结论自动改成确定。

CLI：

```bash
mediagist revisions list out/
mediagist revisions add out/ --kind transcript --key <key> --field text --value "路演"
mediagist revisions replace out/ --find "滑东" --replace "华东" [--dry-run]
mediagist revisions undo-batch out/ <batch_id>
mediagist revisions delete out/ --id <id>
mediagist revisions prune out/ --yes
```

工作台里直接点“修订”，不需要手改 JSON。

---

## 输出目录

```text
out/
├── run.json                     # 阶段状态、指纹、输出清单
├── manifest.json                # 证据清单
├── audio/                       # 连续音轨、语音区间、ASR 分块
├── slides/                      # 候选、去重、清晰截图、出现记录
├── transcript/                  # 机器转写；chunks/ 为逐块识别结果，用于续跑
├── ocr/                         # 画面文字与图片身份
├── enrich/                      # 每次模型请求/响应审计
├── revisions/revisions.json     # 稳定身份修订库
├── backups/                     # 显式覆盖前的逐字节备份
└── knowledge/
    ├── knowledge.json           # 总览、章节、单元、关系、图示、覆盖范围
    ├── notes.md
    └── index.html
```

---

## 恢复与失败

- 阶段指纹包含源、配置、工具版本、完整输入内容和上游产物摘要。
- 输出必须存在且完整哈希匹配才复用；损坏的非空文件不会被当成有效缓存。
- 源视频指纹是“首尾各 8 MiB + 大小”的快速采样，不是全文件哈希；加工产物使用完整哈希。
- 换源、改配置、改转写或改修订都会让知识重建。
- 知识输入变化后，`verify` 和 `export` 会要求先重建，不发布过期结果。
- 工作台仍可阅读上一份结果，但会显示“内容已过期”。
- ASR/OCR 依赖缺失时直接报错，不生成假文本。
- ASR 按分块续跑：每块识别完立即存到 `transcript/chunks/`。失败、中断或取消后重跑，只识别没完成的块；分块音频、起止时间、转写配置、模型或工具版本有变，或保存的结果被改动或损坏，该块就重新识别。`--force`、`--no-resume` 不复用已存分块。工作台取消会在当前块识别完后生效。
- 模型调用失败不会覆盖上一份有效知识包。

---

## 配置重点

```toml
profile = "slides"        # slides | talk

[scenes]
periodic_sec = 3          # talk 预设为 20
threshold = 0.12          # talk 预设为 0.45

[dedup]
changed_pixel_ratio = 0.005

[audio]
chunk_minutes = 10

[transcribe]
provider = "auto"
language = "auto"

[ocr]
max_slides = 0            # talk 预设为 120

[enrich]
backend = "none"
max_calls = 40
max_blocks = 0            # 0 = 全部证据块
```

---

## 验证

```bash
ruff check src tests
mypy src/mediagist --ignore-missing-imports
pytest -q
pytest --cov=mediagist --cov-report=term-missing   # 门槛 80%
# 可选：安装了 Playwright 的 Python + 系统 Chrome；服务仍使用项目 .venv
python3 tests/browser_workspace.py
python3 tests/browser_workspace.py --browser firefox
python3 tests/browser_workspace.py --browser webkit
```

当前 `2.2.0` 正式版 macOS 回归：见 [2.2.0 正式版门禁](docs/ACCEPTANCE.md#220-正式版门禁)。测试覆盖：

- 时间线、重复/跨章节画面、延迟音轨；
- 缓存内容变更、损坏产物、旧源隔离；
- 稳定身份修订、孤立修订、重建保护与备份；
- 模型请求协议、重试、引用展开、预算与非法引用；
- 转写/OCR 精确引句、同名知识点保留、相邻上下文硬上限、总览修订同步及待核对内容隔离；
- 总览、章节、图示和导出；
- 本地工作台令牌、来源校验、路径穿越、视频 Range、后台任务；
- CLI 与真实短样片流程。

真实 3 分钟路演样片已完成提取、MLX Whisper 转写、OCR、知识构建、导出和校验。
工作台在 Chrome 完成：加载语义项目、搜索过滤、跳转 178.8 秒、保存人工修订、后台重建骨架项目、375px 无横向溢出。
界面保存的修订在证据从“整段”缩到“原句”后仍应用到正确单元，并通过 `verify`。该语义内容来自本地协议桩，只验证链路，不代表真实模型质量。
独立验收发现的身份错配、引用越界、缓存预算、覆盖虚高、取消失效、重建降级、删除恢复和证据展示问题已加入回归。`tests/browser_workspace.py` 复测默认模式、修订删除闭环、过期提示、有效/原始转写、导出及首次导入任务列表，使用合成素材和假模型，不上传数据。

---

内容质量验收方法见 `docs/EVAL.md`。
本轮真实素材、浏览器、模型与长视频验收状态见 `docs/ACCEPTANCE.md`。WebKit 的通过不等于原生 Safari 通过。

## 当前限制

1. **语义整理版（`--enrich`）仍为实验功能**：Qwen2.5-7B 4bit、Qwen2.5-14B-Instruct-4bit（宽松最多 3/9 与 3/6）以及 Qwen2.5-32B-Instruct-4bit（`pitch-raw` 仍未过 8/9 门禁，且 32B 单次推理在 300s 预算下触发超时）均未通过内容质量闸门。云端后端（2.0 起）链路可用，但 2.x 的内容验收不成立：参考清单是在运行之后写的，且由 agent 自评，也没有做人工抽查，因此**云端语义整理同样未验收**。阅读版里内嵌的「语义总览」「本节要点」也在同样的限制之内。2026-12-01 由 agent 对现有三份云端输出逐条核对了 33 条，全部忠实、无关键错误，但这不能替代人工抽查。详见 `docs/ACCEPTANCE.md` 顶部的复核更正汇总和文末「云端语义整理第二次验收」。
2. **中文 ASR 与防幻觉边界**：`whisper-large-v3-turbo` 在中文（显式 `--language zh`，或 `auto` 检测为中文）时启用 M2 防幻觉解码参数（长讲座幻觉循环由 `276.2s` 降至 `0.0s`，耗时增加约 23%，18 窗盲评出现 1 处局部漏词）；其他语言保持原默认参数与指纹不变。`auto` 语言检测只取约 30 秒样本，片头很长或开头不说话的素材请显式指定语言。3.0 起移除 SenseVoice；中文默认改由 `course2md` 的 `Qwen3-ASR-1.7B` 识别（需单独安装 course2md 并准备模型），其时间戳精度仍在核对中。
3. **阅读版已知限制（M1–M3 与 1.1.0 优化后）**：
   - **独立素材验收只部分完成**：M3 三段里只有 `lecture-seal` 真正通过；`slides-xiyan` 在 1.0 时回跳未过（1.1.0 针对它调整了场景检测，待按冻结参考重跑），`mixed-roadshow2` 不是独立来源。还缺一段真正留出的混合类素材；
   - 冻结回放存在 34 张已知漏图（由 `scripts/release_gate.sh` 硬限值 `<=34` 守护）；
   - `1.1.0`（`reading-5`）已新增：① 连续静态同期图去重（抑制鼠标微动重复图）；② 超过 6 张同期图的无主图长段按 2 分钟切窗导航；③ `slides` 预设场景阈值调敏至 `0.12`（`min_gap_ms=500`）以捕获快翻页；
   - `--profile talk` 仍采用保守策略不伪造主图，混合路演在 2 分钟窗口内仍以同期图形式聚合展示。
4. **平台与功能边界**：当前验收基线为 macOS arm64 + 系统 Chrome + Python 3.10+（实测 Python 3.12.11）；不做模型部署管理、说话人分离、外部事实核查、跨材料知识库或多人协作。
5. **修订不自动合并**：切分变化导致身份不匹配时报告冲突，不按顺序猜测。
6. **离线 HTML 是导出物**：修订和重新整理在工作台完成，不在导出页完成。

---

## 从 0.2.x 升级

- 知识包 schema 升到 3，新增总览、图示、覆盖范围和生成器信息。
- 旧缓存没有新的完整哈希和修订指纹，会要求重建。
- 建议用新输出目录，依次 `process → transcribe → ocr → knowledge → export → verify`。
- 已有手工修改请先在工作台保存为修订，再重建。
