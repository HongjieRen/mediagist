# 与桌面版的约定（两个独立产品，同一套规则）

mediagist 有两个产品：本仓库的 Python 版（CLI 和浏览器工作台），以及 `mediagist-desktop` 仓库里的桌面版（Rust 引擎、Tauri 应用和 `mediagist` 二进制）。

2026-12-02 定下的关系：**两个独立产品，处理逻辑相同，各自用自己的语言实现**。前端、使用方式、配置文件、任务队列、密钥存放都各管各的。两边的规则靠**行为一致性测试**保持一致：同一份输入，两个引擎必须给出同样的结果。

**以本仓库为准。** 规则以这里的实现为准；`expected.json` 由本仓库生成。改规则时先改这里，重新生成用例，再让桌面版通过。

## 1. 身份算法：两边必须算出同样的值

| 值 | 算法 | Python | Rust |
|---|---|---|---|
| 视频身份 `content_hash` | SHA-256，依次喂入 `"size:<字节数>\n"`，再喂入整个文件（文件不超过 16 MiB 时）或者开头 8 MiB 加结尾 8 MiB | `fingerprint.sha256_content` | `compat::sha256_content` |
| `stable_hash` | 键排序、紧凑分隔符（`,` `:`）、非 ASCII 字符原样输出的 JSON，再取 SHA-256 | `fingerprint.stable_hash` | `compat::stable_hash`（不能用于浮点数） |
| 讲稿段落的修订键 | `stable_hash({"kind":"transcript","source":<content_hash>,"start":<start_ms>,"end":<end_ms>})` 的前 20 个十六进制字符 | `revisions.transcript_key` | `revisions::transcript_key` |

测试向量同时写在两边：`tests/test_project_format.py` 和 `crates/mediagist-core/src/compat.rs`。改算法必须两边一起改，向量一起换。

## 2. 行为一致性测试

### 阅读版（已建立）

- **用例：** `tests/fixtures/reading_behavior/<用例>/`。每个用例是一个小项目文件夹（`manifest.json`、讲稿、修订、PNG 画面），加上 `expected.json`。`expected.json` 是本仓库的阅读版结果，只保留两边必须一致的字段：`source_hash`、`duration_ms`、`transcript_label`、`sections`（主图、附图、段落、成员、修订、书签）。不比较的字段：`schema_version` 和 `input_fingerprint`（各自的缓存键），以及 `title`、`author`、`origin_url`（各产品从自己的地方取项目信息）。
- **生成：** `tests/make_reading_behavior_cases.py`。输出是确定的，同样的代码生成同样的字节。
- **Python 检查：** `tests/test_reading_behavior.py`，当前规则必须得出 `expected.json`。
- **Rust 检查：** `mediagist-desktop/crates/mediagist-core/tests/reading_behavior.rs`，读的是原样复制过去的 `tests/fixtures/reading-behavior/`。
- **改规则的流程：**
  1. 改本仓库的 `reading.py`，并提升 `RULES_VERSION`。
  2. 重新生成用例，确认 `expected.json` 的变化符合预期。
  3. 把整个目录复制到桌面版。
  4. 改桌面版的 `reading.rs`，直到它的测试通过。
- **11 个用例覆盖的规则：**
  - 稳定主图和备选图，重复的备选图不重复加入；
  - 不稳定的画面合并成一个文字节；A→B→A 算三段；
  - 换片检测的灵敏度：细线刚好超过分块规则，轻微噪声不算变化，分散的小变化只由整体比例判定；
  - 小数形式的 `periodic_sec`；
  - 讲稿相关：开头和结尾的讲稿，跨两节、重叠不足一半的句子；
  - 段落合并：420 个字符的上限，超长句子保持完整，停顿正好 3500 ms 时合并、3501 ms 时断开；
  - 文字节的分窗：没有画面时按 6 分钟分窗，并在回看区间里的停顿处切开；附图超过 6 张时按 2 分钟分窗；
  - 修订替换和书签；
  - 阅读区域 ROI；
  - 粗采样时的主图否决（看文字行得分）；
  - 跳过被过滤的画面，缩略图缺失时退回原图；
  - 同一时刻有两张画面时报错。

**2026-12-02 第一次运行**，桌面版有 6 处和 Python 不一致，已经按 Python 改好：

| 差异 | 桌面版原来的做法 |
|---|---|
| 粗采样主图否决 | 没有这条规则 |
| ROI 裁剪 | 不支持 |
| 同一时刻两张画面 | 没有报错 |
| 文字节分窗上限 | 10 分钟（Python 是 6 分钟） |
| `periodic_sec` 为小数时 | 读不到，退回 3 秒 |
| 换片比例 | 从 `scenes` 读，默认 0.025（Python 从 `dedup.changed_pixel_ratio` 读，默认 0.005） |

另外：

- 桌面版画面签名的算法换成和 OpenCV 一致：BT.601 灰度加面积缩放，原来是 Rec.709 灰度加三角滤波。
- 同时发现并修好了 Python 自己的一个问题：没有画面的项目，阅读版不显示书签星标。
- 规则版本两边都升到 `reading-6`。

**仍然存在的差异风险：**

- 用例画面都是 PNG 灰度图。真实素材的 JPEG 缩略图，两边的解码器可能差 1～2 个灰度级。
- OpenCV 在少数取整平局时和 Rust 实现差 1 个灰度级。

两者都远小于 32 的像素阈值，只会影响刚好卡在阈值上的画面。要验证，可以用冻结回放素材（`tests/replay_reading_cases.py`）对两边做一次对比。

### 以后可以加的

按收益排序：

1. 讲稿修订的应用（批量替换、撤销）；
2. course2md 导入；
3. 导出 Markdown 的文本。

每一项都按阅读版的做法：Python 生成用例和期望结果，Rust 读同一份用例。

## 3. 项目文件（2026-12-02 已对齐，保留）

两边做出的项目文件互相能读。这是产品决定之前完成的工作。它不是产品承诺，但保留着，因为两边的回归测试都依赖这些文件格式。

| 文件 | 规则 |
|---|---|
| `run.json` | schema 2。Python 写运行状态（`source`、`config_hash`、`stages`、`updated_at`），桌面版写项目信息（`title`、`profile`、`created_at`，可选 `author`、`origin_url`）。两边都**保留不认识的键**。Python 写的文件没有 `title`，桌面版用文件夹名代替。 |
| `manifest.json` | schema 2，字段与 Python `EvidenceManifest` 一致。 |
| `transcript/transcript.json` | Python `Transcript`。桌面版读到 `words`、`request_config`、`quality` 时原样保留。 |
| `revisions/revisions.json` | 键见第 1 节。`original_value` 必须存在（未知时写 `""`）；书签是 `kind = "bookmark"`、`field = "note"`。 |
| `quality[]` 里的问题 | 字段名是 `ref`（桌面版读时兼容旧名 `ref_id`）。 |

回归测试：

- **Python 读桌面版的项目：** fixture 在 `tests/fixtures/project_format/desktop/`，测试是 `tests/test_project_format.py`。
- **桌面版读 Python 的项目：** fixture 在 `crates/mediagist-core/tests/fixtures/python-project/`，测试是 `tests/python_project.rs`。

## 4. 各管各的（不对齐，也不打算对齐）

| 部分 | Python | 桌面版 |
|---|---|---|
| 配置文件 | `~/.mediagist.toml` | 系统配置目录下的 `mediagist-desktop/config.toml`。桌面版不读也不写 `~/.mediagist.toml`。 |
| OCR 结果 | `ocr/index.json`、`ocr/slide_*.json`、`ocr/frames/` | `ocr/ocr.json`、`ocr/frames.json` |
| 笔记 `knowledge/knowledge.json` | schema 3，有 `chapters` | schema 1，只有 `units`。桌面版 `verify` 认出 Python 的笔记后跳过检查。 |
| 阅读版缓存 `knowledge/reading.json` | 各自的结构和缓存键 | 内容规则靠第 2 节保持一致 |
| 阶段续跑、音频文件 | `run.json` 的 `stages`，`audio/` | 无 |
| 任务队列 | `<工作区>/.mediagist/jobs.json` | `<工作区>/.mediagist-jobs.json` |
| API key | 用户配置目录的 `secrets.toml`（0600） | 系统钥匙串 |

原来计划的"第二阶段"（对齐 OCR、笔记和阅读版缓存的文件格式）**不做了**。两个产品不需要打开对方的项目；规则一致靠第 2 节的测试保证。

## 5. 迁移

桌面版还没有发布过。

- **项目：** 2026-12-02 之前用桌面版做的项目，`content_hash` 是整文件哈希，修订键也是旧格式，需要重新导入。
- **设置：** 桌面版原来的设置在 `~/.mediagist.toml`，现在不再读取，需要在设置页重新填写。

不做自动迁移。
