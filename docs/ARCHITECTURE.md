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

修订不按顺序 ID 保存：

- 转写：`source_hash + start_ms + end_ms`；
- 单元和章节：独立稳定 key；首次生成分配，重建时只继承可靠匹配。

重建时先应用转写修订，再构建知识，最后应用单元/章节修订。修订过的对象标记 `origin="user"` 或 `title_origin="user"`，导出时显示“人工修订”。

- 同时要求原生成标题归一化后相同、类型一致、时间证据重叠；不使用容易忽略否定词的模糊标题匹配。`generated_title` 保存修订前标题，用户改标题不会污染下次匹配。
- 同名同证据的多个单元优先用 `generated_identity` 区分：记录修订前的标题、正文、条件、状态与证据的指纹，只接受唯一的精确匹配。没有确切匹配时仍检查完整候选集，不用排除法猜测修订归属。
- 只接受一对一候选。候选接近、拆分/合并时新建身份，不把一个旧 key 分给多个对象。
- 目标仍存在：应用并保留。
- 目标消失：标记 `orphaned`，`verify` 报错；绝不按位置猜测。
- 同一目标同一字段再次修订：新修订替代旧修订。
- 未保存为修订的手工 JSON 修改：普通重建拒绝；`--force` 先逐字节备份。
- 删除修订不等于手改知识文件。依据已有检查点的完整哈希区分两者，不另设修订快照库。失败阶段保留上一份产物元数据，便于重试和保护已有修订。
- 同目标同字段只保留最新修订，不宣称完整版本历史。

导出前同时检查证据引用和知识输入指纹；修改转写、画面或修订后必须先重建知识。

## 外部转写导入

两条入口，都不跑 ASR、不改动 `transcript/chunks/`：

- `mediagist transcribe OUT --from-subtitles FILE [--rolling-vtt]`：解析本地 VTT/SRT。时间是媒体播放毫秒，不减容器时间；尾端最多 500ms 容器舍入并钳到 `duration_ms`，其余越界、负数、倒序/零长、同时间键不同文本一律拒绝；精确同时间同文去重，时间相邻或重叠且整句相同才合并，滚动重叠保留；`seg_00001` 起按开始/结束/输入顺序稳定编号。来源记 `provider=subtitle`、`model=本地字幕`，`request_config` 只存文件名与 SHA-256，不存绝对路径；启用 `--rolling-vtt` 时另存 `subtitle_rolling_vtt: true`，开关变化计入 resume 指纹，可用原文件重跑触发重新导入。
- VTT 专有清理（SRT 正文不动）：`WEBVTT` 行后到首个空行（或直接到首条时间行）之间的 `Kind:`/`Language:` 等头部行跳过，不当字幕块；时间行后、首个正文行之前的纯空白占位行保留在块内，真正空行仍分隔块；原始文本中严格符合 VTT 时间语法（分钟/秒范围同 `_vtt_timestamp`）的 `<MM:SS.mmm>`/`<HH:MM:SS.mmm>` 行内标签在 HTML 解码前移除，不替换成空格、不改 cue 起止；转义的 `&lt;…&gt;` 与无效时间形状保留字面。
- `--rolling-vtt` 只处理 YouTube 滚动自动字幕的去重，且必须配 `--from-subtitles`（内容识别为 SRT 时报 `SubtitleError`）。仅当上一 cue 起点 < 当前起点 ≤ 上一 cue 终点、上一 cue 未裁剪的最后非空显示行与当前第一条非空显示行完全相同（区分大小写与标点）、当前首行无有效行内时间标签、且至少一条后续可见行含有效行内时间标签时，才去掉一条首行；按尾端钳制规则计算后时间键重复的 cue 一律不裁，留给原合并/冲突逻辑。单行过渡 cue 不猜，仍走整 cue 合并；不做模糊去重或时间重分配。
- `mediagist import course2md NOTE_DIR --media VIDEO -o OUT [--receipt run.json]`：只读固定文件名（`manifest.json`/`meta.json`/`timeline.jsonl`），`schema=2` 且非空 `task_id`；只取 `type=speech` 的 `start/end/text`，四舍五入到毫秒，忽略 `raw`/`frame`，不读加工后的 `document.json`。相邻或重叠的同文事件仍保留各自时间，只有时间和文本完全相同才去重。提取前校验所有事件：尾端漂移最多容许 1000ms，钳到时长并记 `course2md_tail_clamp`；超过容差或起点越界则拒绝。提供回执时要求 `success=true`、两边 `task_id` 一致、任务目录 `media.sha256` 与所给媒体全量哈希相同，才写 `media_verified=true` 与 `transcript_source`/来源字段；来源 URL 只接受带主机名、无用户凭据的 http(s)。无回执标“媒体由用户指定”。

两者都经 `save_external_transcript` 落盘：阶段指纹区分 ASR 与 external（provider/model/输入全量哈希/规范化段），同输入重复导入保持字节与 mtime；未保存为修订的手工改写按原规则拒绝或 `--force` 备份。显示标签统一由 `reading.source_label` 从 provider 与已确认的 `transcript_source` 渲染，不凭文件名猜人工/自动。

## 阅读版

`knowledge/reading.json` 是可重建的派生缓存（`schema_version=1` + `input_fingerprint`），只由证据生成，不调用模型：

- 候选来自 manifest 的实测出现帧：occurrence 缩略图在各自 `ts_ms`；完整代表图只在该 slide 的 `ts_ms` 使用；缺失图片省略并计入指纹，不嫁接早帧；同一时刻两个 slide 冲突报错。
- 相邻同 slide 出现聚为 run，A→B→A 是三个 run；run 内以首样本为基准比较 `changed_pixel_ratio`（阈值取 manifest dedup 配置）与 32×32 tile 规则（任一 tile ≥1% 像素灰阶差 >32）。该 1% 阈值按冻结 MIT 圈注标定：真实手绘圈注为 1.3–1.9%，已验证未变化的帧对为 0。
- 稳定主图要求 run 内至少两个间隔 ≥800ms 的未变化样本；其余实测图按时间折叠为“同期画面”。采样窗口到下一候选为止，尾窗最多延长一个 `scenes.periodic_sec`；文字不越过窗口继承图片。
- `config.reading.roi`（`x1%,y1%-x2%,y2%`）只裁比较矩阵，输出仍引用未裁原文件；非法 ROI 直接报错。画中画或分屏位置固定的素材（左侧幻灯片、右侧讲者小窗），建议把 ROI 设在幻灯片区域并向内收 1%，避免讲者的动作让整段 run 判为"有变化"。五分钟路演的诊断显示，这样能补回漏掉的主图，且不多出主图，但这只是诊断性证据（见 ACCEPTANCE「reading-next 实验」）。ROI 对整个项目生效，分屏与全屏镜头交替的素材（如长路演）不适用。
- 按需高清帧 OCR（`mediagist ocr --at-ms` / `--reading-hd`，结果在 `ocr/frames/`，帧图在 `slides/hd/`，只新增文件）：
  - 只接受实测采样时刻。代表图时刻直接使用 `slide.file`。
  - 其他时刻用 ffmpeg 按播放时间重新抽帧。抽出的帧先缩放到同一时刻实测缩略图的尺寸，再走 160×90 签名，按阅读版同一套变化规则（manifest 的 `changed_pixel_ratio` 加 32px tile 规则）核对。
  - 核对不一致就删除这一帧，抛出 `HdFrameMismatch`，不写 OCR。批量处理时只跳过并记录在 `rejected`，展示仍用原缩略图。
  - 核对结果写进帧 OCR 的 `match` 字段（schema 2）。`load_frame_ocr` 每次加载都重新核对，不一致记 `ocr_frame_sample_mismatch`，阅读版和术语建议都不使用这一帧。
  - 旧 schema 1 的帧 OCR 不再加载，需要重新生成。
- 段落按时间编排；停顿 >3500ms、合并超过 420 Unicode 字符或换节才断开。OCR 只附在其已校验的代表图身份上，不把带改动的 alternate 当 OCR 原图。
- 无主图输出（无稳定主图的 run 节、leading/overflow/trailing 纯文字节、无帧整节）在图文归属完成后按导航窗口分节（`reading-3`）：窗口半开 `[start, end)`，跨度不超过一章（`knowledge.MAX_CHAPTER_MS`，360s）；非末窗取 `[deadline−60s, deadline)` 内最后一个满足条件的语音起点为切点——本窗已有语音且其起点距之前语音最大结束时刻 >3500ms，找不到则切在 deadline；某窗无任何事件（语音起点或附图时刻）则跳过、从下一实际事件起步，末尾无事件不产生空节。成员与附图按各自 `start_ms`/`at_ms` 归窗，同起点语音始终同窗，跨窗长句不裁不复写，附图不复用不移时，恰在原节末端的附图归入末窗；≤360s 的节输出不变。主图节永不拆分。标题只表示导航窗口，不是语音或画面覆盖声明。
- 节数 ≥2 时离线 `reading.html` 与工作台阅读版在正文头部渲染默认折叠的节目录，按数组序号锚点 `reading-section-N` 定位，不触发 seek；回跳原片仍由各节/各图的 seek 按钮完成。Markdown 继续用时间标题导航，不加 HTML 锚点。
- 指纹涵盖转写（含来源）、修订哈希、校验后的 OCR+warnings、全部画面记录、用作挑图的文件内容或缺失、规则版本、ROI、采样周期与画面变化阈值。同输入重复编排字节一致；`load_current` 只校验不写盘，缺失/过期抛 `ReadingError`，工作台提示重新整理。
- `export --reading-only` 产出 `knowledge/reading.html` 与 `reading.md`（旧导出键不变）；工作台 `/api/reading` 与“阅读版”tab 只渲染同一份编排。播放器按播放毫秒回跳：对带容器起始偏移的 MP4，Chrome 暴露容器时间线且在首个 seek 前报告未就绪的归一化时长，因此 seek 目标加 `format_start_ms`，必要时等一次 `durationchange` 再落点。

## OCR 术语建议

`mediagist terms suggest OUT` 与工作台“阅读版”tab 只做候选，不直接改文字：

- 只使用通过 `_load_ocr` 校验的 OCR；证据区间从该代表图的采样时刻到下一候选采样，且不超过 `scenes.periodic_sec`，必须与目标语音严格相交，不搜索 ±60s、不把 OCR 概括成全时段事实。
- 在有效转写与 OCR 文本中扫连续 2–6 个汉字的等长窗口，整窗无声调拼音完全相等且相差 1–2 个位置才成为候选；非汉字不参与比较，不做 `shen/sheng` 之类近音猜测。裁掉未变字符后，片段必须能在原段唯一确定。
- 记录 `{id, segment_key, segment_id, start_char, end_char, before, after, base_hash, slide_id, at_ms, ocr_hash, ocr_text, risk}`，offset 为 Unicode 码点、半开区间。同槽不同值是冲突，不生成候选；同一修改的多个证据只保留最早画面。数字、单位、否定或公式符号附近标 `high`；数字和拉丁式公式不生成机器替换。
- 持久化 `revisions/suggestions.json` 保存被拒 id；`list_current` 只返回仍然成立的候选且不写盘。接受必须显式传入用户勾选的一组同片段 id，服务端重读证据后按偏移降序作用在当前有效整句上，一次 `add_edit`（`expected_base` 指向当前原始底文），保留已有说明并追加画面时刻、OCR 原文与变更；任一失败不写任何内容。拒绝只记录 id。撤销沿用整句修订删除。
- 工作台对建议 refresh/接受/拒绝、常规修订和删除使用同一项目级串行锁；两进程并发写同一项目不在支持范围。`pypinyin` 只属于可选依赖 `mediagist[terms]`，缺失时提示安装，不影响读取与导出。

## 语义整理契约

`EnrichmentProvider` 只有 `complete(system, user) -> str`，本地与云端共用 OpenAI 兼容客户端。

模型每次调用只做一件事：从实际提供的证据块中提取具体知识点。章节来自确定性骨架（时间/OCR 标题），总览在应用人工修订后从有效知识点摘录，不由模型二次归纳；模型不生成关系或图示（历史包中的旧图示仍可读取导出）。

输入证据块保留片段身份与时间，并附有限相邻上下文：

```json
{"block_id": "b0001", "time": "00:00:00-00:01:00",
 "segments": [{"id": "seg_001", "time": "00:00:00-00:00:02", "text": "..."}],
 "context_before": [{"id": "seg_000", "time": "...", "text": "..."}],
 "context_after": [],
 "slides": [{"slide_id": "...", "time": "...", "text": "OCR", "truncated": false}]}
```

`context_before`/`context_after` 只帮助模型判断主题，不能作为引文。每侧都在加入前检查 `enrich.context_seconds` 与 `enrich.neighbor_chars` 上限，只加入整个时间范围落在窗口内、且字符预算容得下的完整片段。过长的相邻片段略过，不凭没有逐字时间的信息切出“15 秒原文”。

模型只允许引用**当前一次请求**实际提供的 `block_id`。未知或未发送的 ID 即使与有效 ID 混用，也会拒绝结果，不先静默过滤。本地展开真实的片段和显示区间。

每个候选单元必须携带逐字 `quote`（直接复制识别原文，含错字）。`quote_kind="transcript"` 是默认值，引用所引块的 `segments`，可跨相邻 ASR 片段；`quote_kind="slide"` 必须另给 `quote_ref_id` 为当前块实际提供的 `slide_id`，引用其 OCR。OCR 只对请求中实际发送的前 400 字校验，不搜索完整 OCR 文件；时间由代码从当前块提供的画面显示区间计算，保留返回画面的出现位置。英文 OCR 可以直接引用英文原文支持中文整理，不拿译文充当逐字引文。
ASR 的 `quote_ref_id` 可选；指定时，只返回覆盖该片段的匹配。同一引文出现多次时不会把其他位置的原文和时间合并进来。

定位引文时（`quote-match-v4`），只折叠宽度变体和大小写，忽略空白及分句标点；不把 `²` 或 `½` 展开成普通数字。保留数值里的小数点、分隔逗号、时间冒号，以及百分号、正负号、范围和比较符号。紧邻数字的长破折号、省略号不作为分句标点丢弃，防止把 `5—7%` 匹配成 `57%` 或 `7%`。匹配不得截断数值或省略紧邻数字的常见限定词（如把 `<5%` 引成 `5%`、把 `不到5度` 引成 `5度`）。只有可忽略标点的引文不匹配，这不是对所有自然语言限定的语义判断。

命中后，`EvidenceRef.quote` 存原文的对应字符区间（包括区间内的标点；跨 ASR 片段时仅在相邻 ASCII 字母或数字之间补空格），不存模型抄写的版本。模型原始引文仍留在 `enrich/` 审计中。匹配规则版本写入 `generator.matcher`，版本变化使语义整理缓存失效。

模型用 `uncertainty` 标注识别歧义，对应单元保持 `uncertain`。可选的 `uncertainty`、`detail`、`conditions` 为 `null` 时按空值处理；其他字段必须满足类型约束，不把字典、数字或 `null` 强制转成标题和正文。找不到定位引文或字段类型非法的候选**直接丢弃**并记录警告，原始响应留存 `enrich/` 供审计，不再回退为“整块引用”。没有通过核验的候选时，本次整理失败报错，保留原知识文件。结构校验不等于语义事实核验。

输出经结构校验：

- 正文单元按转写或 OCR 引文的证据时间挂到骨架章节，并生成结构 `part_of` 关系；没有通过核验单元的骨架章节不纳入正文并记录说明；
- 去重要求正文、类型、条件、歧义状态与证据（含引句、时间及出现位置）相同，不按标题全片去重；
- 总览应用单元、章节的人工修订后生成，仅将 `supported` 单元摘录为主要结论与关键问题；待核对或缺少支持的单元保留在正文并在总览提示，不升级为确定结论；
- 总览引用保留被摘录知识点的真实逐字引文来源，不引用无关的章节开头或邻近缩略图；全为待核对单元时只保留证据导航及提示，不列主要结论；
- 模型若仍返回 `visuals`/`relations` 等旧形态字段，一律忽略，不进入知识包；
- `coverage.blocks_used` 只计数正文实际采纳引文所属的请求块，不按画面时间重叠反推；`blocks_sent` 为已发送的块。总览不计入正文覆盖，不把引用率当重点完整率；
- 单元证据记录逐字引文（`EvidenceRef.quote`），工作台与导出展示转写及 OCR 的“逐字引文”；历史包缺少该字段时不会补造引句。

缓存指纹包含转写、OCR、全部画面出现记录、修订哈希、模式、提示词版本、引文匹配规则版本和整理配置哈希。地址、模型、分块、上下文窗口、相邻上下文、预算、语言、温度、能力参数变化均使缓存失效。`context_chars` 按实际系统提示词及证据文本检查（含上下文与 OCR），而非按标称块大小估算。`max_calls` 包含兼容客户端的 HTTP 重试；`usage` 持久化请求次数与字符数，不是计费 token 或价格。

## 本地工作台

`mediagist serve` 启动单进程 HTTP 服务：

- 只绑定 loopback；
- 写请求需要本次启动的随机令牌，并校验 `Origin`；
- 项目只能位于 `--root` 下；媒体路径解析后必须仍在项目内；
- 视频支持 Range，便于拖动；
- 支持后缀 Range，无效范围返回 416；
- 请求取消后，在当前阶段/模型请求返回后停止，不发起后续请求或导出，不强杀进程；
- 重建默认保留当前整理模式，切换需确认；知识读取返回 stale 状态，页面显示过期提示；
- 阅读与导出显示单元不确定性、detail、有效修订文本、原始识别和修订说明；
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

分块续跑：每块返回后，块内结果（`start_ms`/`end_ms`/`text` 与检测语言）原子写入 `transcript/chunks/chunk_NNNN.json`。键为 `transcribe` 阶段指纹、块文件路径、起止时间、块文件完整 SHA-256、provider、model 和请求语言的哈希；文件另存内容摘要。键或摘要不符、字段类型不对、文件损坏时该块重新识别，不报错也不沿用。阶段完成时删除已不存在的块序号的结果。这些文件不列入阶段输出：删掉它们只会让下次失败后多识别几块，不影响已完成阶段的复用。`cancelled` 在每块开始前检查，取消抛出 `TranscriptCancelled`，阶段记为失败、已完成的块保留。

### OCR

实现 `OcrProvider.read(path) -> [{text, score, box}]`。

`ocr.max_slides` 可以按“画面累计可见时长”选取前 N 张，避免电视/路演视频对每帧做昂贵 OCR。索引中记录 `total_slides`、`selected_slides`、`skipped_slides` 和警告，`knowledge` 会携带“OCR 受限”的说明。

### 语义增强

已实现 `EnrichmentProvider`，输入：

- 按块划分的转写片段（附有限相邻上下文）；
- OCR；
- 画面时间索引；

输出只包含带逐字引文的知识点 `units`；章节与总览由代码装配，不由模型生成。禁止：

- 只读章节开头就生成摘要；
- 将共同出现写成因果；
- 引文无法定位时仍把整块当作支持证据；
- 将模型补充标成 `source`；
- 覆盖人工修订。

## 已知取舍

- 静态 HTML 先行，React/桌面端后置：先用真实材料验证信息结构。
- SQLite 尚未引入：当前 JSON + 文件足够；跨材料检索和修订历史增多后再迁移。
- 不做说话人分离：成本高、错误率不低，且不是当前学习闭环的瓶颈。
- 不做外部事实核查：来源支持和事实为真是两个不同问题，后续单独设计。
