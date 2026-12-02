# 项目文件夹格式（Python 引擎与桌面版共用）

mediagist 有两个引擎：本仓库的 Python 引擎（CLI 和浏览器工作台），以及 `mediagist-desktop` 仓库里的 Rust 引擎（桌面应用和 `mediagist` 二进制）。2026-12-02 决定：**保留两个引擎，统一项目文件夹格式**。目标是两边做出的项目互相能打开、列出、核对，修订不会因为换了引擎而失效。

**以本仓库为准。** 字段名、类型、schema 版本以这里的 pydantic 模型为准（`src/mediagist/models.py`、`revisions.py`）。桌面版改格式之前，先改这份文档和两边的测试。

## 1. 身份：两边必须算出同样的值

| 值 | 算法 | Python | Rust |
|---|---|---|---|
| 视频身份 `content_hash` | SHA-256，依次喂入 `"size:<字节数>\n"`，再喂入整个文件（文件不超过 16 MiB 时）或者开头 8 MiB 加结尾 8 MiB | `fingerprint.sha256_content` | `compat::sha256_content` |
| `stable_hash` | 键排序、紧凑分隔符（`,` `:`）、非 ASCII 字符原样输出的 JSON，再取 SHA-256 | `fingerprint.stable_hash` | `compat::stable_hash`（不能用于浮点数） |
| 讲稿段落的修订键 | `stable_hash({"kind":"transcript","source":<content_hash>,"start":<start_ms>,"end":<end_ms>})` 的前 20 个十六进制字符 | `revisions.transcript_key` | `revisions::transcript_key` |

测试向量同时写在两边：`tests/test_project_format.py` 和 `crates/mediagist-core/src/compat.rs`。改算法必须两边一起改，向量一起换。

`content_hash` 是整个项目的身份：讲稿、修订、笔记都通过 `source_hash` 绑定到它。两边算法不同，就会互相把对方的项目判成"换了视频"。

## 2. 已对齐的文件

| 文件 | 规则 |
|---|---|
| `run.json` | schema 2。Python 的运行状态（`source`、`config_hash`、`stages`、`updated_at`），加上桌面版的项目信息（`title`、`profile`、`created_at`，可选 `author`、`origin_url`）。两边都**保留不认识的键**：Python 的 `RunState` 允许额外字段，Rust 的 `RunMeta` 带 `extra`。Python 写的文件没有 `title`，桌面版用文件夹名代替。 |
| `manifest.json` | schema 2，字段与 Python `EvidenceManifest` 一致。`source` 必须有 `size_bytes`、`mtime_ns`（Python 核对视频时先比大小）。桌面版暂不写 `audio`，所以 Python `verify` 会提示 "no audio artifact recorded"（警告，不是错误）。 |
| `transcript/transcript.json` | Python `Transcript`。桌面版不产生 `words`、`request_config`、`quality`，但读到时原样保留。 |
| `revisions/revisions.json` | 键见第 1 节。`original_value` 必须存在（未知时写 `""`）；书签是 `kind = "bookmark"`、`field = "note"`，键同讲稿段落。Python 的 `created_at` 桌面版原样保留。 |
| `manifest.json` 里的 `quality[]`、笔记里的问题 | 字段名是 `ref`（桌面版以前写 `ref_id`，现在读写都用 `ref`，读时兼容旧名）。 |
| `<工作区>/.mediagist-library.json` | 置顶和标签，两边格式本来就一致。 |
| `~/.mediagist.toml` | 两边共用一个文件，**各自只改自己的键，保存时合并，其余原样写回**。共用的是 `[enrich]`（同名同类型；但两边默认值不同：`context_seconds` 15 / 25，`neighbor_chars` 1200 / 300，桌面版保存后会写下它的值）和 `[course2md].library_root`。只属于 Python 的：`[transcribe]`、`[audio]`、`[scenes]`、`[dedup]`、`[filter]`、`[reading]`、`[ocr].provider/lang`、`[downloads].hf_endpoint/allow_model_downloads`、`[course2md].binary` 等。只属于桌面版的：`[asr]`、`[media]`、`[ui]`、`[ocr].enabled/model`、`[downloads].mirror`。 |

**换引擎重跑时**，哪个引擎重跑，哪个就接管处理结果：Python 在桌面版项目上重跑，会因为没有阶段记录而重做所有阶段，但保留标题等项目信息；桌面版目前不做阶段续跑，每次都重做。

## 3. 还没对齐的（第二阶段）

| 部分 | Python | 桌面版 | 现在的表现 |
|---|---|---|---|
| OCR 结果 | `ocr/index.json`、`ocr/slide_*.json`、`ocr/frames/` | `ocr/ocr.json`、`ocr/frames.json` | 互相读不到对方的画面文字 |
| 笔记 `knowledge/knowledge.json` | schema 3，有 `chapters`，有证据版和语义版 | schema 1，只有语义版的 `units` | 桌面版 `verify` 认出 Python 的笔记后跳过检查；Python `verify` 会把桌面版的语义笔记判为错误 |
| 阅读版 `knowledge/reading.json` | Python 的阅读版结构 | 桌面版自己的结构 | 两边导出时都会按自己的格式重建；Python 工作台读桌面版重建过的 `reading.json` 还没验证 |
| 阶段续跑 | `run.json` 的 `stages` | 无 | 见上文 |
| 音频文件 | `audio/`，记录在 manifest | 无 | Python `verify` 给出警告 |
| 任务队列 | `<工作区>/.mediagist/jobs.json` | `<工作区>/.mediagist-jobs.json` | 文件不同，互不影响，也互不可见 |
| API key | 用户配置目录的 `secrets.toml`（0600） | 系统钥匙串 | 两边要分别设置 |
| course2md 笔记导入 | `importers/course2md.py` | `pipeline.rs`（`source_hash` 取 `timeline.jsonl` 的哈希） | 没有核对是否一致 |

## 4. 回归测试

- **Python 读桌面版：** `tests/fixtures/project_format/desktop/` 是桌面版 CLI（`mediagist run --subtitles`）做出的项目文件，路径已替换。`revisions.json` 是按桌面版的序列化格式手写的（桌面版 CLI 没有修订命令）。测试在 `tests/test_project_format.py`。
- **桌面版读 Python：** `mediagist-desktop/crates/mediagist-core/tests/fixtures/python-project/` 是本仓库 `mediagist run --subtitles` 加 `mediagist revisions replace` 做出的项目文件。测试在 `crates/mediagist-core/tests/python_project.rs`，覆盖读取、按键找到 Python 的修订、改写时不丢 Python 的字段，以及 `verify` 接受 Python 的笔记。
- **手工交叉验证（2026-12-02，Linux）：** 用同一段合成视频，分别由两个引擎做项目，再互相 `verify`；在 Python 项目上做批量替换，桌面版导出的阅读版用上了替换后的文字；Python 在桌面版项目上重跑后，标题和创建时间都保留，桌面版 `verify` 仍然通过。

## 5. 迁移

桌面版还没有发布过（没有标签）。这次修改之前用桌面版做的项目，`content_hash` 是整文件哈希，修订键也是旧格式，需要重新导入；不做自动迁移。
