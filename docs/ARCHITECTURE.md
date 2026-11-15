# 架构与数据契约

## 目标

`mediagist` 的输出必须同时满足三件事：

1. **可核对**：任何知识单元都能回到原视频、转写片段或画面。
2. **可恢复**：中断、改配置或换模型后，不会把旧结果当新结果。
3. **可扩展**：后续加入语义整理、学习练习或新模型时，不推翻证据层。

## 分层

```text
源媒体（只读）
    ↓
证据层：时间、音轨、画面、转写、OCR
    ↓
知识层：章节、单元、关系、摘要
    ↓
学习层：练习、回答、修订、复习
    ↓
表达层：Markdown、离线 HTML、（后续）交互界面
```

关键约束：

- 源媒体只读。
- 机器识别与人工修订分开保存。
- 知识层对象必须引用证据层对象。
- 学习层可以覆盖知识展示，但不能覆盖源证据。
- 表达层是可再生产物，不是事实来源。

## 数据对象

| 对象 | 文件 | 作用 |
|---|---|---|
| `SourceInfo` | `manifest.json` | 源路径、大小、内容指纹、时长、流起点 |
| `AudioInfo` | `manifest.json` / `audio/info.json` | 连续音轨、语音/静音区间 |
| `SlideInfo` | `manifest.json` | 代表画面、时间、全部出现记录、OCR 文件 |
| `Transcript` | `transcript/transcript.json` | 带时间戳的转写段落，含 provider/model |
| OCR 结果 | `ocr/{slide_id}.json` | 文本、置信度、框、来源哈希 |
| `KnowledgePackage` | `knowledge/knowledge.json` | 总览、章节、单元、关系、图示、覆盖范围、质量说明 |
| `Overview` / `Visual` | `knowledge/knowledge.json` | 全片定位与有证据的结构化图示 |
| `RevisionStore` | `revisions/revisions.json` | 按稳定身份保存的用户修订 |
| `RunState` | `run.json` | 阶段状态、指纹、输出清单 |

所有持久化时间统一为**源播放毫秒**（`*_ms`），不保存浮点秒。
`SourceInfo.format_start_ms` 保存容器原始时间起点。音轨通过保留原时间戳、减去容器起点和补静音对齐；画面检测使用 FFmpeg 的相同播放起点。

## 证据引用

```json
{
  "kind": "transcript",
  "ref_id": "seg_00012",
  "start_ms": 125000,
  "end_ms": 131400
}
```

`kind` 支持：

- `transcript`：转写段落；
- `slide`：代表画面及其出现时段；
- `source_span`：原视频区间；
- `user_note`：用户补充。

`source_span.ref_id` 必须为当前源 `content_hash`。`user_note` 是保留类型，尚无独立笔记存储，当前校验会拒绝无法解析的笔记引用，不将其标为已核对证据。
所有单元与关系的引用均检查时间范围；画面引用必须处在该画面某一次实际显示区间内，转写引用必须处在对应转写段落范围内。

`origin` 区分：

- `source`：原文/原画面；
- `structure`：结构关系（如“属于章节”，不代表语义依赖）；
- `model`：模型归纳；
- `user`：用户补充。

任何 `summary` 只有在 `origin=source` 时才可视为引文；模型摘要必须标记 `model`，并尽量附证据。

## 阶段状态机

```text
pending → running → complete
                  ↘ failed
pending → skipped
```

阶段：

1. `audio`
2. `scenes`
3. `dedup`
4. `filter`
5. `representatives`
6. `manifest`
7. `transcribe`（可选）
8. `ocr`（可选）
9. `knowledge`（可选）

复用条件：

```text
fingerprint 匹配
AND status == complete
AND 所有输出仍存在且非空
AND 输出的完整内容哈希匹配
```

指纹包含：

- 源内容指纹；
- 阶段相关配置；
- 工具版本；
- 阶段特有输入（如候选帧列表、音轨哈希）。
- 去重包含缩略图内容；OCR 包含图片内容、时间和选片信息；知识包含全部画面出现记录、模式、转写和有效 OCR。

源视频使用首尾各 8 MiB 加大小的采样指纹，是性能取舍，不是完整内容校验。所有加工产物和 ASR 分块使用完整流式 SHA-256。

`run.json` 和 `manifest.json` 使用临时文件 + `os.replace` 原子写入。

## 为什么不做破坏性音频处理

早期实现会先删除静音、再拼接语音。这样得到的音频更小，但：

- 转写时间无法直接映射回原视频；
- 无法区分“没有说话”和“被算法删掉”；
- 无法复查边界处的漏字。

当前做法：

- 保留 `audio/full.mp3`；
- 用 `silencedetect` 生成语音/静音区间；
- 只为 ASR 生成带偏移的分块；
- 分块优先切在静音中间。

## 为什么场景检测需要两路

单一 `select='gt(scene,0.3)'` 对硬切有效，但对“同一模板只改一行字”的页面可能完全漏检。

当前：

- 场景分数检测硬切；
- `--profile slides` 默认每 3 秒 `select` 一帧做安全采样；
- `--profile talk` 每 20 秒采样、提高硬切阈值，并限制 OCR 数量；
- 两路都从 `showinfo` 读取真实出帧时间；
- 去重负责合并重复页。

代价：长时间视频会产生大量候选帧。当前以“先不漏页”为优先，去重后再提取清晰图。电视/路演类视频的舞台镜头仍会被当作画面，因此 `talk` 模式只把 OCR 当作辅助证据，标题使用时间范围。

## 去重策略

三重签名：

1. 64 位 pHash（布局相似度）；
2. 平均 BGR 颜色（区分纯色页）；
3. 160×90 灰度图的“变化像素比例”（区分同模板不同文字）。

比较对象是**聚类代表**，不是任意成员，避免 A≈B、B≈C 导致 A 与 C 被链式合并。

图片只保留一份代表；`occurrences` 保留每一次出现的时间。
知识层展开全部出现记录，并合并连续相同画面的重复采样。A→B→A 保留三段显示区间；章节边界继承当时正在显示的画面，不能仅查询代表图的首次时间。

## 修订与重建

修订不按顺序 ID 保存，而按内容身份：

- 转写：`source_hash + start_ms + end_ms`；
- 单元：`source_hash + type + 证据区间集合`；
- 章节：`source_hash + start_ms + end_ms`。

重建时先应用转写修订，再构建知识，最后应用单元/章节修订。修订过的对象标记 `origin="user"` 或 `title_origin="user"`，导出时显示“人工修订”。

- 稳定身份跨重建继承：按证据时间包含度、单元类型和标题相似度匹配旧单元；章节按时间重叠继承。
- 两个候选得分接近时新建身份，不做模糊套用。
- 目标仍存在：应用并保留。
- 目标消失：标记 `orphaned`，`verify` 报错；绝不按位置猜测。
- 同一目标同一字段再次修订：新修订替代旧修订。
- 未保存为修订的手工 JSON 修改：普通重建拒绝；`--force` 先逐字节备份。

导出前同时检查证据引用和知识输入指纹；修改转写、画面或修订后必须先重建知识。

## 语义整理契约

`EnrichmentProvider` 只有 `complete(system, user) -> str`，本地与云端共用 OpenAI 兼容客户端。

输入证据块：

```json
{"block_id": "b0001", "time": "00:00:00-00:10:00",
 "transcript": "...", "slides": [{"slide_id": "...", "text": "OCR"}]}
```

模型只允许引用输入中存在的 `block_id`。本地负责展开真实的转写片段和画面显示区间，因此模型不能伪造时间或 ID。可选 `quote` 必须是逐字片段：找到则缩小证据，找不到则提示并退回整块。

输出经结构校验：

- 章节、单元、关系、图示都必须有证据；
- 图示按类型限制规模：步骤 2-8、对比 2-4 列且行宽一致、关系 2-12 节点且边不越界；
- 非法图示丢弃并记录，不用坏数据渲染；
- 未覆盖的证据块明确写入 `coverage` 和警告，不冒充完整。

缓存指纹包含转写、OCR 内容、画面出现记录、修订哈希、模式、后端、模型和提示词版本。切换模型或修订后不会误用旧结果。

## 本地工作台

`mediagist serve` 启动单进程 HTTP 服务：

- 只绑定 loopback；
- 写请求需要本次启动的随机令牌，并校验 `Origin`；
- 项目只能位于 `--root` 下；媒体路径解析后必须仍在项目内；
- 视频支持 Range，便于拖动；
- 后台任务持久化到 `.mediagist/jobs.json`，重启后把未完成任务标为失败，交给可恢复的管线重跑；
- 构建和导出仍复用 CLI 的同一套函数，不维护第二套业务逻辑。

## 失败与降级

| 情况 | 行为 |
|---|---|
| 无音轨 | `audio` 阶段失败，提示源文件问题 |
| ASR 未安装 | `transcribe` 失败，不生成假文本 |
| OCR 未安装 | `ocr` 失败，不生成假文本 |
| 全分辨率截图失败 | 使用低清图，标记 `missing`，写入警告 |
| 全部画面被判定空白 | 保留全部，写入警告 |
| 旧目录无 `run.json` | 拒绝，要求新目录或 `--force` |
| 源视频改变 | 指纹不匹配，拒绝复用；`verify` 报错 |
| `--skip-*` 遇到无效/异源缓存 | 省略该部分并写警告，不导入旧源文件 |
| 转写/OCR 属于另一源 | `knowledge` 拒绝混用 |

## 扩展点

### ASR

实现 `AsrProvider.transcribe(path, language) -> (segments, language)`：

- `segments` 使用块内毫秒偏移；
- 由 `transcribe_project` 加上块起点；
- 新 provider 必须返回真实时间，不得用固定时长伪造。

### OCR

实现 `OcrProvider.read(path) -> [{text, score, box}]`。

`ocr.max_slides` 可以按“画面累计可见时长”选取前 N 张，避免电视/路演视频对每帧做昂贵 OCR。索引中记录 `total_slides`、`selected_slides`、`skipped_slides` 和警告，`knowledge` 会携带“OCR 受限”的说明。

### 语义增强

建议新增 `EnrichmentProvider`，输入：

- 完整转写；
- OCR；
- 画面时间索引；
- 用户学习目标。

输出必须符合 `KnowledgePackage` 的 `units/relations`，且每条带 `evidence`。禁止：

- 只读章节开头就生成摘要；
- 将共同出现写成因果；
- 将模型补充标成 `source`；
- 覆盖人工修订。

## 已知取舍

- 静态 HTML 先行，React/桌面端后置：先用真实材料验证信息结构。
- SQLite 尚未引入：当前 JSON + 文件足够；跨材料检索和修订历史增多后再迁移。
- 不做说话人分离：成本高、错误率不低，且不是当前学习闭环的瓶颈。
- 不做外部事实核查：来源支持和事实为真是两个不同问题，后续单独设计。
