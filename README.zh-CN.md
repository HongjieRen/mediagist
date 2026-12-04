# reelbind

把长视频课程变成**简洁、可核对、可纠错**的图文学习手册。

[English](README.md)

reelbind 按画面变化和讲话内容切分本地视频，生成阅读版：每一节有这一页的画面、
下面的讲稿，以及从画面里识别出的文字。每一句都带时间，点一下就回到原片对应的
时刻。语音或 OCR 识别错了，可以就地修改；重新整理后，你的修订仍然保留。

它为自学者设计：把录播课（中文或英文）整理成可信的笔记，而不是另一个通用笔记软件。

- **本地优先。** 视频、音频和讲稿都留在你的电脑上。除非你开启实验性的云端整理，
  不会发送任何内容（见[隐私与联网](#隐私与联网)）。
- **有据可查。** 笔记指向真实的讲稿片段和真实的画面。模型输出如果找不到原文依据，
  会被丢弃，不会展示。
- **可以纠错。** 修订按稳定身份（来源 + 时间）保存，重新转写或重建后仍然有效；
  原文变了的修订会标为过期，不会被静默套用。

> **状态：3.0 预发布。** 阅读版是主线产品。3.0 的盲测验收已在 3 类中文素材
> （纯 PPT 课程、讲者与大屏交替、密集讲解/翻页）上全部通过；英文 PPT 讲座尚未做
> 人工实测。语义整理版（由模型撰写）是**实验功能**，内容质量还没有经过人工核对。
> 见[当前限制](#当前限制)。

## 能得到什么

- **阅读版**（`reading.html`、`reading.md`）：按画面切换分节，含画面截图、讲稿和画面
  文字，支持搜索、倍速、播放跟随高亮；Markdown 适配 Obsidian。离线可用。
- **工作台**（`reelbind serve`）：导入视频、查看进度、阅读、修订讲稿和标题、换引擎
  重新识别语音或画面文字、审阅 OCR 术语建议、书签、跨项目搜索和导出。界面支持中文
  和英文，默认跟随浏览器语言。
- **命令行**（`reelbind run`）：一条命令跑完同一套流程，中断后可续跑。
- **语义整理（实验功能）**：模型按证据块提取要点，每条要点都必须附上能在所引原文里
  找到的逐字引文。

## 支持的平台

| 平台 | 中文语音识别 | 其他语言 | 画面文字（OCR） |
|---|---|---|---|
| macOS Apple Silicon | Whisper turbo（MLX） | Whisper turbo（MLX） | Apple Vision 或 PaddleOCR |
| Linux、Windows | Whisper turbo（faster-whisper） | Whisper turbo（faster-whisper） | PaddleOCR |
| macOS Intel | 应该能用，未验证 | | |

可选：`course2md`（Qwen3-ASR）可通过 `--asr course2md` 手动选用（在 Linux 和 Windows 上它还需要
`llama-server`，那种配置本项目不提供支持）；其时间戳精度尚未做基准验收。

各平台的测试情况：macOS 用真实讲座测过；Linux 做过无缓存首装，并实际跑过 Whisper 和
PaddleOCR（ARM，Python 3.13）；Windows 只在 CI 里跑过自动测试，没有人工测过。

需要 Python 3.10 或更新版本，以及 [ffmpeg](https://ffmpeg.org)。

## 安装

```bash
pipx install "reelbind[asr,ocr]"      # 或：uv tool install "reelbind[asr,ocr]"
```

3.0.0 正式发布前，要安装候选版，pipx 加 `--pip-args=--pre`（uv 加
`--prerelease=allow`），或从源码目录安装：`pipx install ".[asr,ocr]"`。

可选组件：`asr` 安装 Whisper turbo（Apple Silicon 上用 MLX，其他平台用
faster-whisper），`ocr` 安装 PaddleOCR，`terms` 增加基于拼音的术语建议。不装 `asr`
也可以导入字幕文件；不装 `ocr`（且不在 macOS 上）时，画面只保留截图。PaddleOCR 还没有
Python 3.14 的版本：在 3.14 上 `ocr` 组件什么也不装，需要 OCR 请用 Python 3.13
（`pipx install --python python3.13 ...`）。

ffmpeg：

```bash
brew install ffmpeg           # macOS
sudo apt install ffmpeg       # Debian/Ubuntu
winget install ffmpeg         # Windows
```

macOS 上可选安装 course2md（仅在手动使用 `--asr course2md` 时需要）：

```bash
brew install mizorewww/tap/course2md
course2md models prepare
```

然后检查环境：

```bash
reelbind doctor
```

## 快速开始

**工作台**（推荐）：

```bash
reelbind serve --root ~/study
```

浏览器会打开工作台。填入本地视频路径，选择预设（课程用 `slides`，访谈用 `talk`），
点「开始处理」。第一次打开时会显示与 `reelbind doctor` 相同的检查结果和安装提示。

**命令行：**

```bash
reelbind run lecture.mp4                       # 输出到 lecture_reelbind/
reelbind run lecture.mp4 --subtitles lecture.srt
reelbind run lecture.mp4 --asr whisper --language en
```

用浏览器打开 `lecture_reelbind/knowledge/reading.html`。重复运行同一条命令会复用
已完成的阶段。

只接受本地文件。要处理在线课程，请先下载（例如用
[course2md](https://github.com/mizorewww/course2md) 或 yt-dlp），并遵守网站的使用条款。

## 隐私与联网

reelbind 不收集使用数据，除以下两种情况外不发起任何网络请求：

1. **你同意后的模型下载。** 语音模型（Whisper turbo 约 1.6 GB，来自 Hugging Face）和
   PaddleOCR 模型（约 200 MB，安装了 `ocr` 组件时）只在第一次使用并经你同意后下载。
   命令行会先询问（`--yes` 跳过询问）；工作台会显示大小和来源，等你点「下载并继续」。
   可以在「设置」里为 Hugging Face 下载改用 hf-mirror.com；环境变量 `HF_ENDPOINT` 优先。
2. **你开启的云端整理。** 配置了云端后端并选择 `--enrich`（或勾选「模型整理成章节」）
   时，讲稿和画面文字会发送给你填写的服务商；`multimodal` 模式下还会发送关键帧截图。
   默认关闭。

在「设置」里粘贴的 API key 只保存在用户配置目录的 `secrets.toml` 里（macOS/Linux：
`~/.config/reelbind/`，Windows：`%APPDATA%\reelbind\`；macOS/Linux 上文件权限为
0600），不会写进项目、导出文件或日志。也可以改用环境变量（默认 `REELBIND_API_KEY`）。

工作台只监听 127.0.0.1，所有写操作都需要启动时打印的令牌。

## 纠正错误

在工作台里，点讲稿或笔记标题旁的「修订」。命令行：

```bash
reelbind revisions list out/
reelbind revisions replace out/ --find "滑东" --replace "华东" --dry-run
reelbind revisions delete out/ --id <id>
```

证据整理版在修订后会自动重新整理。语义整理版只会标为过期，不会在你没要求时再次
调用模型。

`reelbind terms suggest out/`（需要 `terms` 组件）会在讲稿里的词与画面上的词读音
相同时给出修改建议。你采纳之前不会改动任何文字。

## 命令一览

```bash
reelbind run VIDEO [-o OUT] [--asr auto|course2md|whisper|none] [--language zh|en|auto]
                    [--subtitles FILE] [--ocr/--no-ocr] [--profile slides|talk] [--enrich] [--yes]
reelbind serve [--root DIR] [--course2md-root DIR]
reelbind doctor                 # 已安装什么、缺什么、怎么装
reelbind models status          # 可用的语音识别引擎（不下载任何东西）

# 分阶段执行，便于单独重跑某一步：
reelbind process VIDEO -o OUT
reelbind transcribe OUT [--provider ...] [--from-subtitles FILE]
reelbind ocr OUT [--reading-hd] [--provider vision|paddleocr]
reelbind knowledge OUT [--enrich]
reelbind export OUT [--reading-only]
reelbind verify OUT
reelbind import course2md NOTE_DIR --media VIDEO -o OUT
```

设置保存在 `~/.reelbind.toml`（或 `-c` 指定的文件），参见
[config.example.toml](config.example.toml)。工作台的「设置」页编辑的是同一个文件。

## 语义整理（实验功能）

支持任何 OpenAI 兼容接口，本地或云端均可：

```toml
[enrich]
backend = "cloud"                         # none | local | cloud
base_url = "https://api.example.com/v1"
model = "your-model"
api_key_env = "REELBIND_API_KEY"
input_mode = "text"                       # text | multimodal（附带关键帧）
```

模型只能引用请求里给出的证据块，每条要点都需要一段能在该块原文里找到的逐字引文；
不满足的要点会被丢弃，并记录在 `enrich/` 下。引文能找到，只说明原文支持这个说法，
不代表归纳一定正确。目前只有 Kimi 预设完整跑通过；本地 7B–32B 模型都没有通过质量门槛。

## 当前限制

- **验收只完成了一部分。** 3.0 盲测验收已在 3 类中文素材（纯 PPT 课程、讲者与
  大屏交替、密集讲解/翻页）上全部通过；英文 PPT 讲座与专有名词闭环尚未实测。冻结
  回放有 34 张已知漏图，门禁保证不会变多。
- **画面去重边界情况。** 角落画中画讲师小窗等局部微动可能导致同一页幻灯片输出多张
  重复缩略图；PPT 逐行动画的中间态与最终完整态目前各自独立成帧，暂未自动合并。
- **语义整理未经验证。** 还没有人工核对过它的内容质量。
- **各平台默认使用 Whisper turbo 进行语音识别**（中文自动启用防幻觉参数）。`course2md`
  （Qwen3-ASR）保留为手动选项（`--asr course2md`），以及未安装 Whisper 时的后备；其时间戳
  精度尚未做基准验收。语言自动检测只取约 30 秒样本，片头很长或开头不说话的视频请用
  `--language` 指定语言。
- **不包含：** 说话人分离、事实核查、跨视频知识库、多人协作、链接输入。

## 致谢

- [course2md](https://github.com/mizorewww/course2md)（MIT）为中文语音运行 Qwen3-ASR，
  并生成 `reelbind import course2md` 读取的时间线。
- Qwen 团队的 [Qwen3-ASR](https://github.com/QwenLM)，通过 course2md 使用。
- [Whisper](https://github.com/openai/whisper)、[MLX Whisper](https://github.com/ml-explore/mlx-examples)
  和 [faster-whisper](https://github.com/SYSTRAN/faster-whisper)。
- 画面文字识别使用 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 和 Apple Vision。

reelbind 不分发上述项目的程序或模型；它们从各自的来源安装，遵循各自的许可证。
安装问题请向上游反馈。详见 [NOTICE](NOTICE)。

## 交流与反馈

欢迎聊聊你用 reelbind 整理课程的经历：提问、提想法、分享哪些好用或不好用，中英文都可以。

- [Discussions](https://github.com/HongjieRen/reelbind/discussions)：提问、使用技巧、想法、展示你整理出的笔记。
- [Issues](https://github.com/HongjieRen/reelbind/issues)：bug 和具体的功能需求，请附上 `reelbind doctor` 的输出。

## 参与贡献与许可证

欢迎提 Issue 和 Pull Request，见 [CONTRIBUTING.md](CONTRIBUTING.md)。
设计说明见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

MIT 许可证，见 [LICENSE](LICENSE)。
