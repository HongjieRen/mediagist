# 本机验收记录

本轮采用真实素材和真实本地模型，不上传转写、OCR 或媒体。云端验收按用户选择暂缓。

## 发布规则

每个正式版本标签都必须在**待打标签的干净提交**上直接运行仓库脚本：

```bash
sh scripts/release_gate.sh vX.Y.Z
```

脚本会检查工作区干净状态、执行 `ruff`、`mypy`、`pytest`（覆盖率门槛 80%）、`chrome` 回归、`replay_reading_cases.py` 与离线 wheel 构建，并将汇总写入 `.work/release-gate/<tag>/summary.txt`。全部步骤退出码为 0 且 `tree unchanged` 后，方可创建本地附注标签 `vX.Y.Z`；门禁汇总与 wheel SHA-256 在打标签后的文档提交里补录。

冻结阅读回放的限制写死在脚本里：窗口数必须为 15，`unexpected` 必须为 0，`missing` 不得超过 34（`reading-4` 的已知限制）。漏图数增加、出现 unexpected 或窗口数变化，门禁都判为失败。调整这些限值必须单独提交，并在提交里附上新的实测结果。

## 基线

- 修复提交：`2f58450`（未推送）。
- 基线自动检查：129 项通过，覆盖率 87.56%；ruff、mypy、pip check 通过。
- 真实模型适配修复后：131 项通过，覆盖率 87.57%，Chrome 回归通过。
- Wheel 构建通过，确认包含工作台 HTML 和语义/修订模块。
- 机器内存 32 GiB；模型服务仅绑定 loopback，不修改全局配置。
- 本地模型：`mlx-community/Qwen2.5-7B-Instruct-4bit`；MLX-LM 0.32.2。
- 模型已下载，固定 revision `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed`，缓存文件约 4.00 GiB。后续运行使用离线模式，不再向模型仓库发送请求。
- 语音识别：缓存的 `mlx-community/whisper-small-mlx`，中文；OCR 限 12 张并保留覆盖警告。

## 浏览器

| 浏览器 | 状态 | 范围 |
|---|---|---|
| Chrome | 通过 | 3 秒视频跳转、默认重建模式、修订新增/删除、原文对照、过期提示、导出、首次导入、375px 布局 |
| Playwright Firefox | 通过 | 同上；证据展开断言等待页面更新，不依赖同步布局时机 |
| Playwright WebKit | 通过 | 同上；等待页面完成任务结果刷新后再重载，避免测试主动中止仍在途的请求。不能等同于原生 Safari |
| 原生 Safari | 环境阻塞 | Safari 未启用“允许远程自动化”；本轮未更改系统设置 |

可重跑：

```bash
python3 tests/browser_workspace.py --browser chrome
python3 tests/browser_workspace.py --browser firefox
python3 tests/browser_workspace.py --browser webkit
```

浏览器测试使用合成视频和假模型，只证明界面/媒体链路，不作为内容质量证据。

## 真实短素材

从同一份 5 小时 10 分钟路演视频截取，**不是三个独立题材**：

| 原片窗口 | 内容 | 本地提取 | ASR | OCR |
|---|---|---:|---:|---:|
| 02:10–07:10 | 开场宣传、活动及评委介绍 | 3.81s | 22.76s | 21.90s |
| 07:30–12:30 | 植物养护产品路演，含 PPT/舞台混合镜头 | 3.38s | 20.50s | 38.57s |

两份骨架、导出和 verify 均通过；衍生产物各约 7 MiB，不含截取视频。样片处理进程峰值 RSS 约 1.8–1.9 GiB，另行生成的模型服务不计在此数值中。这不是严格隔离的性能基准。

原片画面、OCR 和识别文本已用于建立路演参考重点：养护痛点、创始人农业经历、环境与植物状态关系、模型/硬件/数据组成、养护建议、情绪价值、CES/众筹时间语境、机器人未来设想、有用与有趣。

已确认识别文本存在“植物→职务”等术语错字，以及统计单位/数字歧义。后续抽查必须区分识别错误、模型归纳错误和未经外部核验的讲者主张。没有进行逐字人耳校对，不能声称 ASR 忠实度已全面通过。

### 真实模型第一轮：链路通过，内容不通过

| 样片 | 整理耗时 | 请求 | 章节/单元 | 正文引用块 | 结构 verify |
|---|---:|---:|---:|---:|---|
| 开场/评委介绍 | 51.90s | 2 | 2 / 4 | 2 / 2 | 通过 |
| 植物产品路演 | 105.65s | 1 | 3 / 8 | 1 / 1 | 通过 |

模型服务子进程峰值 RSS 约 3.10 GiB。以上为本机观察值，不是独占资源基准。

已检查全部 12 个知识单元和 2 张图示，未生成非结构语义关系，因此关系质量没有样本。内容未通过：

- 产品路演输出重复、过于概括，缺少产品组成、创始人经历、里程碑与机器人未来计划等重点。
- 对识别文本中的可疑数字/单位照抄，未作足够的语义保留。
- 对比图丢失“小于/不到”的限定语；开场片段把宣传性表达组织成流程图，依据不足。
- 所有单元均因逐字引文未匹配而降为 uncertain。这是可见警告，但不能据此认为正文已合格。

发现并修复两项适配错误：精确引文可跨相邻 ASR 片段映射；图示步骤对象不再强制转为字典字符串。新增回归测试。模型提示明确要求直接复制识别引文、保留限定词与计划语境、避免凑类型重复内容。

### 真实模型第二轮：引用改善，内容仍不通过

第二轮使用 60 秒块，独立保存产物；第一轮没有覆盖。

| 样片 | 整理耗时 | 请求 | 章节/单元 | 正文引用块 | 结构 verify |
|---|---:|---:|---:|---:|---|
| 开场/评委介绍 | 225.14s | 6 | 10 / 10 | 6 / 6 | 通过 |
| 植物产品路演 | 206.64s | 6 | 6 / 6 | 6 / 6 | 通过 |

第二轮模型进程峰值 RSS 约 3.03 GiB。抽查全部 16 个单元和 2 张图示，结论：

- 引文匹配改善：开场 7/10、路演 4/6 单元有匹配到的逐字引文；其余保留 uncertain。匹配引文不证明摘要的解释正确。
- 关键错误仍在：识别错字引发“植物养护”被解释为“职业发展”；开场生成了没有来源支持的传统创业负面对比；可疑数字/单位未被充分保留。
- 路演的创始人经历、产品组成、软件细节仍有遗漏。引用块 6/6 不代表必现重点覆盖完整。
- 浇水导致根部腐烂的说明在英文 OCR 中有来源，不能误报为无来源编造；但模型没有直接复制该英文证据作有效 quote，定位仍不理想。
- 畸形步骤对象已被丢弃并警告，没有再显示为字典字符串。两轮均没有非结构语义关系输出，关系质量不作通过结论。

停止继续对同一素材调提示词以追求“通过”。当前这组小模型/识别配置不能认定为合格的自动学习手册生成后端；应先改善识别或另选模型，再重新做独立质量验收。

### 准确优先改造（原 enrich-v4，后续 review 发现缺口）

按既定方案完成整理契约改造，自动回归 134 项通过（含新增：上下文引文拒收、纠错后引文匹配、上下文配置缓存失效、无引文候选丢弃、旧形态 visuals/relations 忽略）：

- 模型每次调用只输出带逐字 `quote` 的知识点；章节复用确定性骨架（时间/OCR 标题），总览由通过核验的知识点自动汇总，不再由模型生成章节、关系或图示（历史图示仍可读取导出）。
- 输入保留片段身份与时间，每块附 `context_before`/`context_after`（`enrich.context_seconds=15`、`enrich.neighbor_chars=1200`）；上下文与 slides 文字不能充当引文。
- 引文必须在所引用块的原文中逐字定位（可跨相邻 ASR 片段）；定位不到的候选直接丢弃并记录 `quote_not_found`/`unit_dropped`，原始响应留存 `enrich/` 审计，不再回退整块引用；全部候选被拒时本次整理明确失败。
- 单元证据记录逐字引文（`EvidenceRef.quote`），工作台与导出新增“逐字引文”展示；模型可用 `uncertainty` 标注识别歧义（单元保持 `uncertain`）。

阶段 A（原始转写 vs 人工确认纠错转写的受控对照）尚未执行：需要人工听看确认关键识别错误并写入修订层，不能代劳。完成阶段 A/B 后，须用同一固定模型与素材重新进行真实内容验收，通过线见 `docs/EVAL.md`；在此之前不宣称语义质量改善已验证。

### Review 修复（2026-11-17，enrich-v5）

复现并修复上述改造的 7 项缺口：OCR 独有证据被拒、同名知识点误删、总览未同步人工修订、不确定性在总览丢失、总览引用无关开场、相邻上下文超限，以及 `null` 被字符串化。

- OCR 引文必须显式指定 `quote_kind="slide"` 和当前请求实际提供的 `quote_ref_id`，只匹配实际发送的 OCR 文本，不能引用被截断或别块的内容；按对应画面出现区间挂载章节、统计正文覆盖并展示逐字引句。
- 仅折叠内容和证据相同的候选，不因同名删除不同观点、条件或不同项目的知识点。
- 总览在人工修订生效后装配，保留摘录单元的真实引文依据；待核对内容不列为主要结论，全为待核对时明确提示并保留证据导航。
- 相邻上下文在加入完整片段前检查时间和字符上限；过长片段略过。严格检查模型输出字段类型，可选字段的 `null` 不变成 `"None"`。
- 新增 `tests/test_review_fixes.py` 的 28 项回归。修复前首批 26 项中 22 项失败，修复后完整自动检查 **162 项通过，覆盖率 86.28%**；ruff、mypy、pip check 通过。
- Chrome、Firefox、WebKit 均通过扩展后的工作台验收，新增验证 OCR 引句可见、待核对摘要不进入主要结论、摘要修订及删除同步到总览，以及包含 OCR 引句的导出。

本次只使用合成素材、协议桩与本地回归，没有下载模型、上传素材或运行真实模型。真实内容复验及人工确认纠错输入对照仍待执行；不能把这些代码修复与测试通过写成模型理解准确率已达标。

### 新版真实短素材诊断复验（2026-11-18）

离线使用同一 Qwen2.5-7B 4bit 固定 revision、既有 Whisper small 转写和 OCR，沿用第二轮 60 秒、每次 1 块、温度 0 的设置。试验使用独立输出目录，不覆盖旧验收产物。两段均来自同一原片，是已知失败样片，不是独立留出素材。

新版路演原始转写组结构 `verify` 通过，6 个主块均已发送，4 块各留下 1 条知识点。采纳的 4 条均来自转写，无 OCR 引文；实际请求已提供相关产品和 App 画面文字，模型没有使用这条引用路径。产品组成、软件细节等重点漏掉；“职务生长模型”仍未经警告进入正文和总览。即使把部分涉及的重点宽松计入，采纳正文也最多涉及 3/9 个必现重点，未达到 8/9 门槛。两个被拒候选分别缺标题、引文未命中；后者将筹备众筹错写成成功。它因引文未命中被丢弃，不是程序判断出了语义错误。

新版开场原始转写组也通过结构 `verify`，6 个主块均已发送，接纳 3 条、另有 3 条因引文未匹配被拒。1 条成功引用画面 OCR，但“路演评估维度”引用的是 03:00 后的评委介绍，不支持该结论；真正的维度在 03:00 前。正文宽松计算也最多涉及 2/6 个必现重点，未达到 5/6 门槛。两段诊断复验均不通过，未计算笼统的整体忠实度百分比。

原始/修订转写对照只改路演的 7 个“职务→植物”，逐处用同期产品、模型及 App 画面确认所指对象，再走原有修订层。其他语句、数字、单位及 OCR 保持不变。该对照不等于全片逐字听校或 ASR 字错误率测试。运行记录与逐条复核留在本机 `.work/acceptance-20261116/v5-reeval/`。

#### 路演原始／纠错对照结果

四组实际重跑均完成、各请求 6 次、结构 `verify` 均通过。核对确认四组原始转写哈希、OCR 内容哈希、片段 ID 和时间一致；两组纠错输入使用同样的 7 处修订。新旧版对照的是整套整理契约，而非单独某条提示词。部分运行并发、机器资源相互影响，耗时仅保留在本地日志，不据此比较效率。

| 整理版本 | 原始转写 | 7 处源画面确认的术语修订 |
|---|---|---|
| v3 基线 | 6 条；仍误写为职业发展，照搬错误单位 | 11 条；恢复植物主题和模型／硬件／数据组成，但错误的 `7%` 仍进总览，众筹等条目的引用也错指媒体反馈和软件介绍 |
| v5 新版 | 4 条；把“职务生长模型”当成正常结论，宽松覆盖最多 3/9 | 5 条；植物主题恢复，接纳有直接来源的 CES 反馈，但遗漏众筹计划、完整产品组成和软件细节；宽松覆盖最多 4/9 |

四组内容均未达到通过线。**识别错误确实造成主题误判，但仅修正这七处不能解决漏点或引文与结论不符。** 这不等于已测过完整正确转写，也不足以量化两类错误的相对份额。下一轮建议先在人工核对的短证据上比较一个本地归纳模型，验证覆盖和证据支持；再用未修改的原始转写及独立留出素材分别验收，不按当前样片继续调参。独立纯讲解、PPT／课程等素材仍缺，尚未做正式跨素材验收。未下载新模型、未上传素材、未运行全片语义整理。

### Qwen2.5-14B 固定候选（2026-11-18）

离线诊断使用已缓存的 `mlx-community/Qwen2.5-14B-Instruct-4bit`，固定 revision `dad510143ae5cdb1466778bde3161460f9e9f604`，Apache-2.0，12 个文件共 7.75 GiB。`mlx-lm` 仍为 0.32.2，没有升级依赖，没有上传素材。提示词、分块、温度和预算与上表 v5 相同：温度 0、60 秒、每次 1 块。本轮自动检查 162 项通过，只说明链路回归，不证明内容质量。

三案都单独启动 loopback 服务。工程核对通过：各 6/6 主块、结构 `verify` 通过；source hash、原始转写 SHA、实际送入的 OCR 文件和片段 ID/时间与 7B v5 对应输入一致；路演纠错案只有同一份七条修订，原始转写文件哈希未变。耗时只留在本地 metrics，不比较 7B 与 14B 的速度。请求、响应和逐条评审在 `.work/acceptance-20261116/v5-reeval/qwen25-14b-enrich-v5-*` 与 `qwen25-14b-review.md`。

| 案例 | Qwen2.5-7B v5 | Qwen2.5-14B v5 |
|---|---|---|
| 路演原始 | 4 条；宽松最多 3/9 | 4 条；严格 0/9，宽松最多 3/9。养护摘要把引文中的「职务」写成「植物」，并补上引文没有的照顾方式；CES 引文只支持反响；机器人条目丢掉未来限定 |
| 路演七处术语修订 | 5 条；植物主题进入正文，宽松最多 4/9 | 4 条；七处修订没有进入采纳引文。唯一写出植物表征的候选因多了一个逗号被丢弃。严格 0/9，宽松最多 3/9 |
| 开场原始 | 3 条；宽松最多 2/6 | 4 条；严格 1/6（五分钟陈述和随后的评委交流），宽松最多 3/6。求解/探索那条把「力气」改成「利器」后被丢弃；评委介绍没有进入正文 |

14B 没有复现开场里把宣传句写成传统创业负面对比的那一处，也没有把被拒的「7%→7盆」放进总览。采纳正文仍有引文不支持的措辞。两段原始转写都低于 8/9 和 5/6，纠错案不能代替原始案。**未过诊断闸门，不进入独立素材验证，不作为推荐默认后端。** 两段来自同一原片，不是留出通过，也不报告泛化准确率。不再为这组样片改提示词或继续下载模型。项目里还没有另一部 3–10 分钟的独立素材；要做留出验收，需要先由用户确认素材，并冻结 5–10 个必现重点后再按 `EVAL.md` 第一次评审。

#### 同块漏点的局部补提取对照

路演原始组 `b0005` 已收到「有用和有趣」原句，但 7B 和 14B 都只输出机器人话题。保留原始请求和产物，用同一 14B revision、`enrich-v5` 提示词、温度 0，额外请求一次：从原主块选出最长的未引用连续转写段（04:17.560–04:52.080），只允许引用该范围内的转写及实际发送的 OCR。邻文仅用于理解。不改原始转写、主块、已有 OCR 或引文校验。

模型新增一条「有用和有趣相结合」，与旧正文不重复；`seg_00106`、`seg_00107` 的逐字引文同时支持策略和情绪价值目的，邻文引用反例被拒。额外成本为 1 次请求、2,584 输入字符、253 输出字符，本机记录 95.10 秒（含服务启动）。请求、响应与指标保留在 `.work/acceptance-20261116/v5-reeval/qwen25-14b-enrich-v5-pitch-raw-b0005-focus/`。这是单块机制验证，不重算原诊断成绩，也不能证明全片收益足以抵销额外调用；未接入产品或启用默认补提取。

#### 自动选段的整段补提取对照

以 14B 两段原始转写的归档请求和正文为基线。每个已部分引用转写的主块取最长的连续未引用段，按时长降序选每段前两处；不读取参考清单，不手选时间点。不补跑完全没有转写引用的块。使用同一模型 revision、提示词、温度和引文边界，基线请求、ASR 和 OCR 不变。原始请求复核一致，原始转写 SHA 未变。

| 样片 | 自动选块 | 额外请求 / 输入字符 | 通过引文定位 | 新增完整重点 |
|---|---|---:|---:|---:|
| 路演原始 | `b0004`、`b0002` | 2 / 7,851 | 2 | 0 |
| 开场原始 | `b0004`、`b0002` | 2 / 7,023 | 0 | 0 |

路演的农业经历只提到观察作物，漏掉垂直农业，且照搬未核实的作物名；众筹条目把「正在准备、计划五月上线」摘要成已经上线，逐字引文定位未能拦下该关键错误。该条也重复了基线的媒体报道主张。开场的评委和创业标准两个候选分别因跳过中间原句、插入标点而未通过引文校验。

两段各增加 33% 请求，合计增加 33.8% 输入字符，实测两段补提取分别 68.67 秒、82.23 秒（同一次本机服务，不含启动）。没有新增完整必现重点，还引入了一个关键时态错误。**不将按未引用时长排序的补提取接入产品。** 单块正例仍成立，但不能外推。此轮不重算原诊断，不以这两段调整排序或放宽引文校验；有新的方案再用预先标注的独立素材做对照。实验脚本和产物保留在 `.work/acceptance-20261116/v5-reeval/` 的 `focus_replay.py` 与 `qwen25-14b-enrich-v5-focus-budget2/`。

### Qwen2.5-32B 固定候选（2026-11-20，收尾未启动）

固定候选：`mlx-community/Qwen2.5-32B-Instruct-4bit`，revision `2938092373e5f97b95538884112085364c2da315`；预期完整快照为 14 个文件共 18,443,113,407 字节，四个分片 SHA-256 固定。固定条件：快照须先通过完整性核对（精确文件集合、逐文件大小、四个分片 SHA-256、总字节），再进冻结预检（`check_frozen_files`、`load_cfg`、`precheck_case` 与 14B 输入身份比对），最后只跑一次 tag 为 `qwen25-32b` 的三案工程运行。

本轮收尾状态：原下载作业已取消，快照未完成（7/14 文件完整，第三分片仅 1,609,251,374/5,366,641,934 字节、第四分片 0 字节，tokenizer 与 index 等 5 个文件缺失），无任何缓存写入进程。**记下载技术阻塞，不是质量失败；未运行推理，三案均无产物。** 三案工程状态均为未启动，与 14B 的可比性不成立，质量栏全部「未评」，不判通过也不判失败，无任何关键错误数、必现分数或忠实度统计。按既定规则保留部分缓存：两个完整分片 10,702,295,637 字节加第三分片已下载的 1,609,251,374 字节，权重部分共约 11.47 GiB（此前误记为约 1.50 GiB，那只是第三分片的已下载量）。不自动恢复下载、不清理不完整权重；恢复条件是原下载自然结束（或经单独批准的重新下载）后重跑完整性核对。逐案状态与证据见 `.work/acceptance-20261116/v5-reeval/qwen25-32b-review.md` 与 `qwen25-32b-compare/`（清理前后盘点、删除策略、实测 `du`）。

模型空间已按精确策略收回：7B revision `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` 与 14B revision `dad510143ae5cdb1466778bde3161460f9e9f604` 已用 `huggingface_hub` 原生删除（策略校验 `repos` 恰为两仓库、`snapshots`/`refs`/`blobs`/`files` 全空），实测 `du -sk "$HF_HOME"` 从 24,821,364 KB 降至 12,500,024 KB，差 12,321,340 KB（约 11.75 GiB）。Whisper small（revision `45f3915923c7a79a5a5b5a7d909d39aeb0e5630e`）与 PaddleOCR 保留。回放独立性在清缓存前复核：6 个归档包齐全，回放载荷 `status=replayed`、matcher `quote-match-v4`、6/6 请求逐字、5/5 单元，不读取模型权重。

沿用 14B 真人评审结论：该诊断闸门未过，不因此试更大的本地语义模型；若日后确有独立验收需求，重新下载须单独批准，并冻结一段 3–10 分钟、未参与开发的 5–10 个重点素材。

### 引文匹配忽略标点（2026-11-19～20，quote-match-v2～v4）

起因：14B 路演纠错组唯一写出植物表征的候选，只因比原文多一个逗号就被丢弃。匹配改为忽略空白、全角/半角、大小写和分句标点；数字、小数点、`%`、正负号、范围、比较符号和文字仍须一致。存下的引文改为原文中的对应片段。提示词版本仍为 `enrich-v5`，没有改变“直接复制原文”的要求。

- Linux 首轮只单测匹配函数；随后 macOS 原版本工作树完整 pytest 188 项通过。端到端复查仍复现了数字截断（`5%` 命中 `<5%`）、宽度折叠误放行 `2² → 22` 和重复引文错配：指定第二段，存下的却是第一段文字。
- `quote-match-v3` 补上数值边界、常见数字限定词和指定出现位置的回归，仍保留格式差异容忍及原文展示。最终 macOS `.venv` 完整 pytest 195 项通过；ruff、仓库规定参数的 mypy、pip check、Chrome 合成回归通过。本轮未重测覆盖率。
- 没有重跑真实模型。已归档的 v5 结果不重算；这项改动可能让少数此前因标点被拒的候选进入正文，但不改变“引文命中不等于结论正确”的结论。

### ASR 跨窗条件开／关盲评（2026-11-20～21）

同一缓存的 `mlx-community/whisper-small-mlx`（revision `45f3915923c7a79a5a5b5a7d909d39aeb0e5630e`），两段已知样片（路演、开场）各解码两版，唯一差别是 `condition_on_previous_text`（开为产品默认，即 mlx-whisper 默认值）。开启组与归档转写逐段一致。只盲听两版文字不同的片段：按时间对齐、忽略空白／全半角／大小写／分句标点，每处差异前后留至多 1.5 秒，单段不超过 15 秒，每段两版随机排为甲／乙。共 47 段，由真人逐段给出整体判断；全部填完后才解盲。X/Y 在两段样片里对应的开关不同，只能逐样片解盲，不能跨样片相加 X/Y。

| 样片 | 开更好 | 关更好 | 两版都对 | 两版都错 | 听不清 |
|---|---:|---:|---:|---:|---:|
| 路演 | 11 | 7 | 5 | 0 | 0 |
| 开场 | 7 | 9 | 2 | 2 | 4 |

- **结论：两段方向相反，证据不足以改变默认，默认维持开。** 这不是证明两者打平：片段可能重叠、一段可能含多处差异，不是独立样本；也没有计算 CER。
- 关键错误标签 47 行 × 两版全部未评（`?`），不报告术语、数字单位、否定等关键错误率，也不把未评当无错。
- 繁体字：关闭版本路演 16 行、开场 4 行出现常见繁体字，开启版本均为 0 行。这是关闭条件的副作用，不是本次比较的胜负依据。
- 9 条评审备注里，5 条有同期画面／OCR 文字支持，做成了隔离的可读稿修订预览（路演 3 处、开场 2 处），未写入原工程；其余 4 条只列建议或待核。备注不当作已确认的原声听写。
- 本地材料：`.work/asr-diagnostic.nNfX5k/`（`diff/REVIEW-RESULTS.md`、`diff/tally.json`、`revision-preview/`）。这只回答了 whisper-small 一个开关在这两段上的相对表现，不是 ASR 准确率验收；默认模型 `whisper-large-v3-turbo` 仍未验收。

## 本地首发前回归

- 两个同名、同证据的知识点即使只在条件上不同，也能在重建和调换输出顺序后各自保留身份，人工摘要仍只应用于原目标。
- OCR 正文覆盖只计入实际采纳引文的请求块；时间重叠不会把未发送的块计入覆盖。旧语义包中的覆盖统计在重新整理时更新。
- 无识别文字的纯画面卡在 Markdown 和 HTML 保留「待核对」。两种导出逐卡检查画面、OCR 和折叠 ASR，确认识别稿不会在折叠外重复出现。
- 本轮定向回归 79 项通过，Chrome 合成工程工作台和离线 HTML 验收通过。未重跑真实模型，不改变原有语义质量结论。

## 历史候选包：真实素材端到端验收

- 在全新 macOS arm64 Python 3.12 虚拟环境安装非 editable 的 `mediagist-0.3.0-py3-none-any.whl`（SHA-256 `e412729d2501f6a8b432e062fee4b27ebfb1291fed729bbe95778b6fb9af2231`），工作目录不在源码树。包内有工作台 HTML；`doctor` 和隔离环境 `pip check` 通过。
- 用已知的五分钟真实片段在 Chrome 工作台从空目录导入。使用缓存的 Whisper small 和 PaddleOCR，不调用语义后端。得到 112 个转写片段、16 张画面及 16 页 OCR；检查到非空 OCR。工作台显式选择 `talk` 时会应用它的 120 张 OCR 上限，覆盖配置文件的 12 张；本片只有 16 张，全部识别。
- 工作台修订一个卡片标题及一处已由源画面核对的转写术语；重建后标题、纠错内容、原始识别及说明可核对，原始 ASR 文件字节不变。Markdown、HTML 均导出成功；Chrome 从 `file://` 打开 HTML，实际加载图片并回跳到 4.120 秒。CLI `verify` 通过。
- 音轨阶段完成后，在画面提取过程中用 `SIGINT` 中断，重新运行后完成提取；音轨检查点、文件 SHA-256 和 mtime 保持不变。另用复制品验证旧长视频证据包及带七处修订的旧语义包：都能读取、通过 `verify` 并重新导出，旧修订仍为 active。未覆盖原工程；旧语义结果未重新调用模型。

上述为旧构件记录，不是 ASR/OCR 精度、跨平台或语义质量验收。当前候选以本节下方的 SHA-256 为准。

## 历史首发候选（0.3.0）：macOS arm64 / Chrome

**可交付范围：** macOS arm64、Python 3.12.11、系统 Chrome、本地单用户证据整理版。语义模式仍非默认；不宣称 ASR/OCR 准确率、跨平台或无缓存首装通过。Git 标签已推送，wheel 未公开发布。

- 构件：`mediagist-0.3.0-py3-none-any.whl`，SHA-256 `3e02147e027633a0714e2c58c83c8161891357658581c8e157d1e712cccc2d13`。旧 wheel 文件名相同，须按指纹区分。
- 源码：工作树基于 `76726ab4f303`，含未提交改动；该提交不是构建源。Git refs 已推送并核验：`main`=`166686792697eb6a003ba980fb1b185e33c4fb5f`，附注标签对象=`3e4371690668d30658d4dfbb40cfe0699f1b7569`，剥离提交=`021acfe5653fd77686b020b347c2e852a66f70a5`。冻结的 `pyproject.toml` 与 `src/mediagist/` 共 24 个文件，复制前后清单一致，`source-manifest-frozen.txt` SHA-256 `712ef030b6c782f63cf7b17aaa309999a1531cda21ea68df3edee940cbaffb22`，wheel 内 23 个包文件与冻结副本逐字节一致。
- 门禁：198 项 pytest 通过，总覆盖 86.55%（门槛 80%）；Chrome 合成导入验证「按配置文件」保留 1、`talk` 覆盖为 120。新 venv 非 editable 安装同一 wheel，源码树外隔离导入、`pip check`、`mediagist doctor` 通过。
- 真实五分钟片段：用「按配置文件」导入，OCR 从 16 张中识别 12 张（均有文本，含 `ocr_limited`），本地 Whisper small 返回 112 段，模式为 `skeleton`。修订后重建生效，原始转写哈希不变；Markdown 和离线 HTML 均含新标题，Chrome 实测跳转 4.120 秒并加载图片，安装版 `verify` 通过。旧工程副本有 7 条 `active` 修订，回读与重新导出通过，未重建。中断恢复沿用历史实测，本轮未重跑。
- `quote-match-v4` 拒绝把 `5—7%` 或 `5 … 7%` 匹配成 `57%`，也拒绝把 `5——7%` 的末端单引为 `7%`。两案离线重放各 6/6 请求逐字一致；各多定位 1 个单元但内容待人工核对，不计恢复，不改变语义模式的默认策略。阅读布局沿用现状；临时原型在两种宽度下查看同卡三种证据均比现状多 2 次点击，未进入产品。

### 安装同一候选

构件与固定依赖清单位于本地 `wheel-gate/dist/` 和 `wheel-gate/constraints-macos-arm64-py312.txt`。交付时将两者一起提供；不要分发私有素材、转写、截图或运行日志。准备 Python 3.12.11，确保 `ffmpeg` 和 `ffprobe` 在 `PATH`，使用系统 Chrome。下列命令从仓库根执行；若已收到交付文件，改用其绝对路径。

```bash
(
set -e
G="$PWD/.work/release-candidate.LeN7e9/wheel-gate"
W="$G/dist/mediagist-0.3.0-py3-none-any.whl"
C="$G/constraints-macos-arm64-py312.txt"
printf '%s  %s\n' \
  '3e02147e027633a0714e2c58c83c8161891357658581c8e157d1e712cccc2d13' "$W" \
  'aed572b9b9cb5f7ad5a8ac4c8db91e6b765a6fc7d4838681b05a580c3e1bb4e4' "$C" |
  shasum -a 256 -c
mkdir -p "$HOME/.venvs"
V=$(mktemp -d "$HOME/.venvs/mediagist-0.3.0.XXXXXX")
python3.12 -m venv "$V"
"$V/bin/python" -m pip install --constraint "$C" "$W[asr,ocr]"
"$V/bin/python" -I -m pip check
HF_HUB_OFFLINE=1 PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True "$V/bin/mediagist" doctor
printf '启动工作台：%s serve --root <工程目录>\n' "$V/bin/mediagist"
)
```

验收使用已缓存的 `mlx-community/whisper-small-mlx` 与 PaddleOCR 权重，固定 `mlx-whisper==0.4.3`、`paddleocr==3.7.0`、`paddlepaddle==3.3.1`；安装依赖不等于已缓存模型。没有权重的机器未通过离线首装验收。

复核入口：`.work/release-candidate.LeN7e9/` 下的 `coverage.log`、`coverage.json`、`browser-chrome.log`、`replay/summary.json`，以及 `wheel-gate/` 下的 `source/`、源码清单、`wheel-sha256.txt`、`wheel-inspection.log`、`installenv-pip-freeze.txt` 和 `e2e-results.json`。

## 长视频与恢复

- 原片时长 18650.58 秒（约 5.18 小时），源文件保持只读。
- 短素材未通过。用户在了解结果后，明确选择继续进行**非语义的本地长任务压力测试**，不进行全片模型整理。
- 恢复验收通过：音轨阶段完成后有意中断，再重跑；音轨的 mtime 和完整哈希保持一致，确认没有重复提取。
- 该项仅证明阶段边界恢复，不等同于 ASR 进行到一半时的分块恢复。当时 ASR 阶段失败后会整段重跑；之后已加入逐块续跑（见 README「恢复与失败」），但只有 `tests/test_transcribe_resume.py` 的合成回归，尚未在真实长视频上中断 ASR 复验。
- 全片语义整理是否通过，须单列模型调用覆盖、耗时和内容抽查，不能把骨架流程跑完写成全产品验收完成。
- 长任务已完成，9 个阶段均为 complete，最终 verify 通过，无校验错误。OCR 仍明确限于 12 张，不是全片画面文字完整覆盖。

| 阶段 | 本机耗时 |
|---|---:|
| 音轨提取后中断 | 30.81s |
| 恢复并完成画面提取 | 262.07s |
| 全片 ASR | 1292.13s（约 21 分 32 秒） |
| OCR（12 张） | 52.90s |
| 骨架构建与导出 | 1.25s |
| 合计 | 1639.16s（约 27 分 19 秒） |

产出：7763 段转写、1219 张去重画面、1392 个骨架单元。衍生产物 458252570 字节（约 437 MiB），不含原片和模型缓存。处理主进程峰值 RSS 约 1.77 GiB，子进程峰值另为约 98 MiB；这不是整机或 GPU 的总峰值内存。

结论：该素材的长任务提取/转写/限量 OCR/骨架导出及音轨阶段恢复通过。没有进行全片语义生成，也没有逐字审核 7763 段转写，因此不宣称全片语义或识别质量通过。

私有素材、模型审计和运行指标保存于忽略目录 `.work/acceptance-20261116/`，不进入 Git。模型文件位于 Hugging Face 本机缓存。本文件只记录配置、指标、结论及限制。

## 阅读版、外部导入与 OCR 术语建议

**可交付范围：** macOS arm64、系统 Chrome、本地单用户；只用现有证据生成，不调用 ASR/LLM，不重新识别。私有素材与运行脚本留在本机忽略目录 `.work/evidence-reading.zi7dDe/`，不进入 Git。

### 外部转写导入

- 合成 MP4：红 1 秒→蓝 2 秒，`-output_ts_offset 5`（ffprobe `format_start_ms=4977`）。导入 `00:00:01.200` 字幕，转写保持 `start_ms=1200`；Chrome 实测回跳落在蓝段（截图采样 blue 15792 / red 0）。播放器按播放毫秒 + 容器偏移定位，必要时等一次 `durationchange`；不把容器偏移从字幕时间减掉。
- 在线 course2md 3.0.0（eda79caf4da2，SHA-256 `58b481ac…25941c`）用官方 `yt-dlp 2026.11.23` 拉取 MIT OCW 短课，98.4 秒完成。人工 CC 轨道被 YouTube 429 拒绝，上游回退自动字幕（`transcript_source=auto-caption`）；线上获取与字幕管线通过，人工字幕路径未验证。回执核验 `media_verified=true`，尾端 97.28s 事件钳到容器时长并记 `course2md_tail_clamp`。导入 33 段后 `verify` 通过，离线阅读版对 719ms 与 92159ms 字幕实测回跳误差 <0.6 秒。
- VTT/SRT 保留 `3.5%`、负号与英文词间空格；同输入重复导入保持转写字节与 mtime；媒体/回执不匹配、未知 schema、空时间线、起点越界的负例均被拒绝且不改原转写。
- 真实 yt-dlp VTT（2026-11-25，`yt-dlp 2026.11.23` 只拉字幕不下视频，MIT OCW「Python vs. Math」96 秒，带 `Kind: captions`/`Language: en` 头部）：修复头部解析后 `--from-subtitles --rolling-vtt` 导入 27 段，`verify` 通过；与 course2md 同片 33 段对照，词袋重叠 203/212（ ours ）与 203/216（ ref ），无相邻重复段。该轨道为人工 CC 形态（无行内时间戳），滚动去重未触发；滚动形态由合成 yt-dlp 全形状 fixture（头部、空白占位、`<c>` 行内时间戳、10ms 过渡条）冻结回归。

### 阅读版

- 冻结 MIT OCW 短课（197 段字幕、183 次画面出现）：05:44 主内容、06:45 更新式、07:52–08:17 停止条件正文可见；公式成员按钮实测回跳 405.560 秒。06:34 与 06:58 手绘圈注均由采样捕获：06:34 的 384384–393393ms 帧作为 alternate 展示；06:58 的 409709/411411/414414/417417 四态进入“同期画面”折叠，该 run 因检测到变化而无稳定主图，与原型结论一致。
- 圈注在 160×90 签名上只覆盖单个 tile 的 1.3–1.9%，全图变化率 0.0008–0.0036；已验证未变化的帧对（停止条件三帧、06:58 两帧、开场重复帧）灰阶差 >32 的像素数为 0。规则版本 `reading-2` 将 tile 阈值定为 1%（原 3% 漏报），并加入同尺度回归测试；阈值只影响展示，不回写证据。
- 五分钟路演隔离副本按 PPT / 讲者 / 交界三窗口人工核对：0–10s 讲者手持产品谈表情墨镜；19–62s 的 30%/50% 统计页与 “well intentioned but improper care” 英文页对应原句；290–300s 收尾从讲者切到舞台全景。均未发现图文错配。该素材为 talk 配置（20 秒采样），run 多为单样本，阅读版按保守规则输出文字主视图 + 同期画面折叠，不伪造主图，也不展示未经代表图校验的 OCR。
- 全片 5.18 小时隔离副本：`reading.build` 1.68s、`load_current` 1.59s；`reading.json` 2,304,252 字节、`reading.html` 1,236,311 字节、`reading.md` 3,094,455 字节；11 节、4 个主图节。长样片只用于规模与耗时，不作质量泛化。
- `reading-3` 分窗（2026-11-25，隔离副本 `export --reading-only` 重建，归档未动）：全片 11 → 55 节，主图节 5 个不变，最长无主图窗口 6,160.12s → 360.00s；`reading.build` 1.40s、`load_current` 0.97s，`reading.json` 2,312,742 字节。MIT 短课 24 → 24 节（最长纯文字 103.94s 不变），主图身份、时点与修订原文逐键一致；五分钟路演 1 → 1 节（300.08s 不变）。三份样片的转写成员与已展示附图按 `(id,start,end,text,original,note)` 与 `(slide_id,file,at_ms,ocr)` 全量一致。工作台与 `file://` 离线页的节目录、锚点不 seek、节/图按钮回跳（±1s）经 Chrome 实测。
- `reading-4` 保守否决（2026-11-25，同一归档隔离副本）：`periodic ≥ 20s` 粗采样下，恰好两个可用样本、跨距 < 半个周期且规格 P 文字行得分 ≤ 2 的既有主图仅置空（不删 run/样本/备选，不挑替代帧，原首帧保留为折叠同期图一次）；3s 默认采样不受影响。MIT-W1 标注经用户复核原片修正（32.633s 回切内容页持续至至少 54.000s，为唯一应有主图）。15 个冻结窗重放（`tests/replay_reading_cases.py`，fixture 在 `tests/fixtures/reading_cases/`）：unexpected 2 → 0，漏图 34 项不变（召回缺口照实保留，不豁免已有正确主图的丢失）。长路演 55 → 51 节、主图 5 → 3（均为节目标题卡）、附图 1424 → 1426；两个讲者镜头（0632@9396880、0620@14575680）仅降级为折叠同期图各一次，点击回跳同一时点；展示图与转写成员多重集合两轮全等，保护证据零字节变化；溢出节 4/0/1 → 4/0/0，原溢出句完整保留在无主图节。系统 Chrome 独立 profile 逐张核对剩余 14 张主图均为真实幻灯/标题卡，圈注帧无丢失。该规则按三份真实素材的精度优先门禁验收，未做独立泛化验证。
- rc2 验收复核：重放拒绝覆盖现有文件或写入归档（含解析后的符号链接路径）；缺少未标为主图的采样帧、坏配置也按结构错误处理，不生成基线。重新导出三份归档的两轮副本，最终清单均含原片和项目文件完整 SHA-256；保护内容无变化，三份候选 `reading.json` 与原 rc2 验收逐字节一致。系统 Chrome 在 15 个冻结窗内实测 24 次图像回跳、15 次语音回跳及另一次长路演原拒配句回跳；同时验证有目录的页内锚点，短路演目录不适用。重放仍为 4/38 个期望身份命中、34 漏、0 多；33 个漏项仍是同期图，MIT-W3 的 381381ms 在基线与候选均未展示。
- 工作台：改修订后 `/api/reading` 返回 `reading:null` 与原因，阅读版 tab 提示重新整理；重建后 API 与离线 HTML 均显示新字，原始折叠保留。修订前后 `manifest.json`、`transcript.json`、画面、OCR 负载与视频 SHA-256 不变（MIT 与含 OCR 的路演各测一次）。顺带修复工作台切换项目时的旧响应竞态（序列号守卫），避免把上一项目的转写/阅读数据挂到当前项目名下。
- Chrome `file://` 打开实际 `reading.html`：144 张图片全部加载（懒加载需滚动与展开折叠），无脚本错误。

### OCR 术语建议

- 60 秒合成输入（OCR 代表图在窗口中心）：00–15s 程序调试/程序调式命中「式→试」；15–30s 矩阵乘法/矩阵成法命中「成→乘」；30–45s 控制流程/矩阵成法不跨页（上一页候选区间不与本段相交，0 条）；45–60s 以静制动/以静治动出现 1 条可解释误报（本段 ASR 正确），未确认前不改任何文字。冻结正例召回 2/2，每分钟待审 3.0 条；这是合成样例，不是实地准确率。
- 接受按片段一次 `add_edit`，偏移降序作用在当前有效整句，`expected_base` 指向原始底文；空、重复、未知、过期、底文变化、重叠、未解决 stale 修订一律写前拒绝。拒绝后刷新不复活；新证据可产生新候选。撤销沿用整句修订删除。
- Chrome 工作台实测：3 条候选渲染（前后文、截图时间跳转、OCR 原文、风险标签、全部未勾选）；勾选一条→确认→有效转写更新、转写文件哈希不变；重建后阅读版显示修订与折叠原文；再接受第二条后两条修订并存；忽略第三条后重新生成不再出现。`pypinyin 0.55.0` 只装在隔离 `terms-venv`，`.venv` 下相关测试按 `importorskip` 跳过。
- 数字/单位/否定/公式附近标 `high`；数字与拉丁式片段不生成机器替换；近音（如 shen/sheng）不会命中。

### reading-next 实验（2026-11-25～26，未产品化）

两条预注册实验线均为**未证明**，产品代码、默认配置与匹配规则不变。证据、脚本、副本和完整报告留在本机忽略目录 `.work/reading-next/run-20261125-215835/`（`report.md`）。新增独立素材 zh-course：中文论文读书报告，121.4 分钟，talk 配置，82 页；本地 whisper-small 转写，不作为正确答案。

- **原片探针晋升主图（R 线）：**
  - 做法：对单样本 run 从原片按 PTS 补抓 1–3 帧作稳定证据，主图仍取原采样帧，探针帧不展示。
  - 校准：只评 9 个 calibration 窗，T=1 和 T=2 两档都是 3/21 → 3/21，新增 0，无锁档，不进入正式 holdout。
  - 安全性：历史诊断中新晋升的主图共 15 张（MIT 5、zh-course 10），用户逐张确认全部正确；全程 0 额外主图、0 丢失原有主图。
  - **已知限制：** 长路演 ROAD-W1/W4 的 23 个漏图都补抓到了探针帧，但分屏右侧讲者在动，变化检测始终判为"有变化"。这一类不是采样密度问题，需要自动识别分屏区域，本轮未立项。
- **画中画 ROI（诊断性，非验收）：** 在五分钟路演上设 `reading.roi = "1.5%,25.3%-49.3%,73.9%"`（只框幻灯区域）：
  - W3 不需要探针即修复；加历史 T=2 探针后，W4 也命中；
  - 额外主图 0；
  - 推荐用于画中画或分屏位置固定的素材，见 ARCHITECTURE。
- **展示帧 OCR 与术语建议（O 线）：** 三臂对比——A：talk 上限 120；B：全量代表图；C：精确展示帧。
  - 耗时：长路演 B 臂 1219 页 3146.5s（2.58 s/页）；C 臂 1429 帧 1228.5s（0.86 s/帧），但 C 用的是 360×203 展示缩略图，空结果 236 帧（16.5%），B 只有 45 页（3.7%）。zh-course 的 1920×1080 代表图为 13.6 s/页。
  - 术语评测：音频可标注的只有 26:00–29:00 一段，3 个冻结正例，都是同一个术语。三臂都没有比 A 多命中；盲审 12 对 8 错（A/B 精度 66.7%，C 为 0%），错页、错时均为 0。样本太小，既不能证明扩大 OCR 范围有用，也不能证明无用。
  - 结论：不改 OCR 默认范围和匹配规则；以后如果重做，要按同一时刻的高清帧做 OCR，并扩大标注规模。
- **OCR 提速：** Paddle 3.x 默认会额外加载 UVDoc 去弯曲、整页方向、文字行方向三个预处理模型，视频帧用不到。`ocr.PADDLE_OPTIONS` 已能把选项传给 `PaddleOCR(...)`：非空时写进每页 OCR 和阶段指纹，旧结果因此判为过期；为空时行为与指纹都和之前完全一样。默认值仍为空，等 `ocr_speed_ab.py` 的预注册门禁（代表图相似度均值 ≥0.98、最小值 ≥0.90、空结果不增加、秒/张中位数 ≤ 默认的 70%）有结果后再定。

### reading-ocr-budget 实验（2026-11-27，未产品化）

证据、脚本与完整报告留在本机忽略目录 `.work/reading-ocr-budget/run-20261127-143356/`（`report.md`）。基线 git `7f96dbab`，产品代码与默认配置不变。证据门通过：24 个有效配对、14 个冻结词项，覆盖 zh-course、full-roadshow、pitch-second-pass、mit-skeleton，`diagnostic_only=False`。

- **裁决一，关闭 Paddle 预处理（nopre）：维持默认。** 日志确认 nopre 臂只创建 `PP-OCRv6_medium_det` 与 `PP-OCRv6_medium_rec`，去掉了 UVDoc 与两个方向模型。但原图逐图耗时和第 1 轮为 183.56s 对 209.65s（省 12.4%），未达 ≥25% 的提速线；第 2 轮 144.76s 对 198.77s。
- **裁决二，按需高清（default 下 native 对 display）：有正向证据的候选。** 14 个冻结词项净差 +6，救回槽位 2、3、4、16、17、18，丢失 0 项。代价：native 中位 3.79s/张（p90 24.58s），display 为 1.42s/张（p90 5.08s）。
- **裁决三，OCR 排队预算回放：不推荐预算化。** 排序预算只保留 8/14 个无预算词项（<90%），并丢失了均匀基线已识别的槽位 0、2、4。
- 后续：`v0.4.0` 发布后，先跑 `ocr_speed_ab.py`（`det960`、`mobile`）摸清提速上限，再据实测单张耗时设计按需高清 OCR。当前仅为诊断结论，不改 OCR 默认范围。

### 中文 ASR 离线对比实验（2026-11-27，未产品化）

脚本、模型与完整评分记录留在本机忽略目录 `.work/asr-zh-eval/`（`ab_eval.py`、`onnx_eval.py`）。对照素材为 `pitch-second-pass`（5 分钟清晰普通话）和 `zh-course`（121.4 分钟重口音论文报告）；`whisper-small-mlx` 复用既有关联转写与归档耗时，其余三款均断网离线实跑（`course2md` 使用 `sandbox-exec (deny network*)`）。

| 模型 | pitch 耗时 (RTF) | zh-course 耗时 (RTF) | zh 循环 | zh 漏段 (>10s) | zh 繁体 |
|---|---|---|---|---|---|
| `whisper-small-mlx`（归档） | 20.5s (0.068) | 574.0s / 9.6m (0.079) | 10 次 / 346.9s（含 `好`×104、`m`×103） | 39.7s | 8.12% |
| `course2md Qwen3-ASR-1.7B-MLX-8bit` | 78.7s (0.262) | 1829.9s / 30.5m (0.251) | 5 次 / 40.7s（口语停顿，无死循环） | 0.0s | 0.05% |
| `sherpa-onnx SenseVoiceSmall INT8` | 11.1s (0.037) | 261.9s / 4.4m (0.036) | 5 次 / 31.3s（口语停顿，无死循环） | 120.5s | 0% |
| `sherpa-onnx Paraformer-zh INT8 + 标点` | 8.1s (0.027) | 192.9s / 3.2m (0.027) | 4 次 / 16.1s（口语停顿，无死循环） | 120.5s | 0% |

- **双盲 A/B（零打字，不计算绝对 CER）**：`small` vs `qwen3`（12s 中点切窗）：pitch `qwen3` 4 胜 1 负 1 平；zh-course `qwen3` 6 胜 5 负 1 平（`small` 胜出的 W02/W03/W08 为 `qwen3` 长句中点落在窗外的截断效应，非漏转）。
- **三路按时间重叠盲评**（`qwen3` vs `sensevoice` vs `paraformer`，pitch 6 窗 + zh-course 12 窗，共 18 窗）：`qwen3` 合计 **10 胜 0 负 8 平**（pitch 4 胜 2 平，zh-course 6 胜 6 平）；三者全部 **18/18 评为可用**。
- **宽松 VAD 诊断（`sensevoice-v2`，`threshold=0.25, min_silence=0.5`）**：在 `pitch` 确认找回原本因 `threshold=0.5` 丢失的 W06 轻声句（`把有用和有趣这两个点相结合`），但片段合并为 15 秒长段（71 → 27 段）导致推理变慢 4.5 倍（`11.1s` → `50.8s`，RTF 0.169）；`zh-course` 运行至 600s 超时中止。后续在 `v0.4.1` 产品化时需限制最大分块长度并按时长分批。
- **结论**：`whisper-small-mlx` 不适合中文讲座；配置默认 `whisper-large-v3-turbo` 仍未验收；`course2md Qwen3-ASR-1.7B` 为本机最高中文质量上限（可通过 `mediagist import course2md` 接入），`SenseVoiceSmall INT8`（2 小时约 4.4 分钟、单文件自带标点与 ITN）是 `v0.4.1` 最有潜力的快跑本地候选。

### 门禁与限制

- 阶段 2 收口：`ruff`、`mypy src/mediagist` 通过，全量 pytest 317 项通过；`tests/browser_workspace.py --browser chrome` 通过。阶段 3：`terms-venv` 下 `test_suggest.py` 26 项、`test_serve.py` 11 项通过。
- 未验证：真实滚动自动字幕轨道的端到端去重（2026-11-25 拉到的是人工 CC 形态；滚动形状只有合成 fixture）、真实素材的阅读版图文质量泛化、真实 ASR 的错误率、跨浏览器 seek 行为（只测 Chrome）。工作台的项目级锁只在单进程内生效，不宣称两进程并发写同一项目安全。

复核补测：字幕、course2md 导入和阅读缓存定向回归共 99 项通过；用已下载的在线样本及回执重新导入，33 段并通过 `verify`。Chrome 增加慢项目切换场景：新项目的转写请求尚未返回时，旧项目标题和正文保持一致；加载完成后同时切换。此次未重跑模型或重新下载字幕。

## 0.4.0 正式版门禁

**可交付范围：** macOS arm64、系统 Chrome、本地单用户证据整理与阅读工作台（含外部 VTT/SRT 与 `course2md` 原始时间线导入、阅读版 `reading-4` 与 OCR 术语建议）。语义整理质量、跨平台、`whisper-large-v3-turbo` 中文表现与无缓存首装仍未验收。

- 构件：`dist/mediagist-0.4.0-py3-none-any.whl`，SHA-256 `f54b80692d2bf398c1c45c04d48d4d0bb88d8c0d4c42b5960ba7c01f2df803f3`。
- 门禁：`pytest` **393 项通过**，总覆盖率 **88.46%**（门槛 80%）；`ruff check src tests`、`mypy src/mediagist --ignore-missing-imports` 通过；`python3 tests/browser_workspace.py --browser chrome` 通过。

## 0.4.1 正式版门禁

**可交付范围：** 在 `0.4.0` 基础上新增本地快速中文 ASR（`sherpa-onnx` `SenseVoiceSmall INT8` + `Silero VAD` 分批推理，可选依赖 `.[asr-zh]` 与 `mediagist models download sensevoice`）以及工作台（`mediagist serve`）完整导入能力（`--course2md-root` 浏览/导入 `course2md` 笔记、本地 VTT/SRT 字幕与 `--rolling-vtt`、ASR provider 与语言选择）。语义整理质量、跨平台、`whisper-large-v3-turbo` 中文表现与按需高清 OCR 仍未纳入本次发布。

- 真实素材实测（`SherpaSenseVoiceProvider`，断网离线，`.work/asr-zh-eval/`）：
  - `pitch-second-pass`（5 分钟清晰普通话）：**11.5s**（RTF **0.0384**），`segs=113`，`chars=1408`，`uncov=0.0s`，`loops=0`，找回 W06 轻声句。
  - `zh-course`（121.4 分钟重口音论文报告）：**165.8s / 2 分 46 秒**（RTF **0.0228**），`segs=2320`，`chars=32260`，`uncov=60.4s`（较此前 `120.5s` 减半），`loops=4`（无死循环），此前漏检的 5 个窗口（W06/W03/W04/W10/W12）全部恢复语音识别。
- 构件：`dist/mediagist-0.4.1-py3-none-any.whl`，SHA-256 `1a4a5b4e9e9e8abd7d93cbe42229d707dc934efad1ce7fb6e9a6ab6986703af2`。
- 门禁：`pytest` **402 项通过**，总覆盖率 **88.43%**（门槛 80%）；`ruff check src tests`、`mypy src/mediagist --ignore-missing-imports` 通过；`python3 tests/browser_workspace.py --browser chrome` 通过。

## 0.4.2 正式版门禁

**可交付范围：** 在 `0.4.1` 基础上新增 macOS Apple Vision OCR provider（`--provider vision`，`swiftc` 编译缓存 + `--stdin` 常驻模式，零 pip 依赖）与按需高清 OCR 全链路（单张 `mediagist ocr --at-ms` / `POST /api/ocr/frame`、阅读主图批量 `mediagist ocr --reading-hd` / `POST /api/ocr/reading-hd`、`reading.py` 高清图与文本回填、`suggest.py` 帧级高清术语建议、`verify.py` 完整性校验）。

- **离线 OCR 提速盲测与门禁裁决（断网 `sandbox-exec`）：**
  - 24 槽 / 14 冻结词项（2 轮）：`PaddleOCR default/native` 中位 **3.7885s**（14/14 命中，空 6/48）；`Apple Vision/native` 中位 **0.1222s**（**31.0×** 提速，空 6/48，命中 **12/14**，漏槽 10 `HydroLock`→`HydroLork`、槽 16 `屡屡受挫`→`腰展受挫`）。
  - 30 张代表图 `ocr_speed_ab.py`（2 轮）：`PaddleOCR default` 中位 **2.901s**（空 5/30）；`nopre` 中位 **2.329s**（`0.803x`，sim `0.807/0.000`）；`nopre-det960` 中位 **3.385s**（`1.167x`，sim `0.800/0.000`）；`Apple Vision` 中位 **0.1157s**（**25.1×** 提速，空 4/30）。
  - **裁决**：`Apple Vision` 未达 14/14 零丢失门禁，`nopre` / `nopre-det960` 未达 `ocr_speed_ab.py` 门禁，因此 `ocr.provider = "auto"` 保持优先 `PaddleOcrProvider`（`PADDLE_OPTIONS = {}`，未安装 `paddleocr` 时 macOS 回退 `AppleVisionOcrProvider`），并暴露 `--provider vision | paddleocr`。
- **真实素材端到端按需高清 OCR 实测**：
  - `zh-course`（121.4 分钟，63 张阅读主图，`--reading-hd --provider vision`）：总耗时 **20.92s**（抽帧 + OCR + 重建阅读版），`verify` 零错误。
  - `pitch-second-pass`（单帧 `at_ms=20000`，`--provider vision`）：耗时 **0.227s**，识别 8 行，`verify` 零错误。
- 构件：`dist/mediagist-0.4.2-py3-none-any.whl`，SHA-256 `2c9e4d5baf39f3c1463eb9273fc2b07c4e8a4c5305b7dbf40941c045582256c4`。
- 门禁：`pytest` **410 项通过**，总覆盖率 **87.73%**（门槛 80%）；`ruff check src tests`、`mypy src/mediagist --ignore-missing-imports` 通过；`python3 tests/browser_workspace.py --browser chrome`（含阅读页 `.hd-ocr-btn` 实测与 375px 无溢出）通过。
- **更正（2026-11-28）：** `v0.4.2` 发布提交 `68b728e` 的测试文件有一个未使用的导入，`ruff check src tests` 实际不通过；修复在随后的提交 `118954c`（只改测试），本地标签 `v0.4.2` 已指向 `118954c`。wheel 不含测试，所以构件不受影响。
- **已知缺口（在 0.4.3 修复）：** 0.4.2 重新抽出高清帧后，没有和同一时刻实测的缩略图核对是否为同一画面，就直接用于阅读版展示和术语建议。换页瞬间的采样，或时间戳取整、容器偏移，都可能让它显示成另一页。
- **修复与真实素材验证（`11e7fbe`，2026-11-28，Mac）：**
  - 门禁：`ruff`、`mypy --ignore-missing-imports` 通过；pytest 416 项通过；阅读回放 0 unexpected、漏图 34 项不变。
  - **按产品流程跑：** 在 zh-course 隔离副本（`.work/hd-check/`，封存的实验项目未动）上执行 `--reading-hd --provider vision`，63 张主图全部处理，用时 14.59s，被拒 0 张。其中 55 张是代表图本身；8 张为重新抽出的 1920×1080 帧，与 360×203 实测缩略图比对，变化比例均为 0.0。
  - **扩大到全部展示帧：** 阅读版展示的 107 张图全部重新抽帧并核对（不做 OCR）：82 张代表图、25 张核对一致，误拒 0、出错 0，用时 1.8s。通过帧的最大变化比例为 0.0，门槛是 0.02。
  - 诊断脚本确认：在带容器起始偏移的视频上，场景检测给换页点标的时间和 `extract_frame` 的抽帧落点一致，都是按帧时间减去容器起始时间计算，所以代表图抽帧没有偏移问题。
  - **未覆盖：** 分屏讲者持续在动的素材（如长路演）上会误拒多少帧，尚未测量；被拒的帧会保守地保留原缩略图。

## 0.4.3 准备：中文 ASR 交付配置复评（2026-11-28～29，Mac，断网）

目的：用 `v0.4.1` **实际交付**的 SenseVoice 参数（VAD 阈值 0.35、最短静音 0.25s、最短语音 0.15s、单段最长 8s），和此前从未评测过的配置默认 `whisper-large-v3-turbo` 一起重新盲评；Qwen3 作为质量上限。脚本与全部记录在本机忽略目录 `.work/asr-zh-eval/`（`reeval_v043.py`；`ab-*/blind-v043/`、`ab-*/reports/stats-v043.json`、`ab-zh-course/reports/score-v043.json`）。

- turbo 固定版本：`mlx-community/whisper-large-v3-turbo@a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb`（下载已获批准）。转写在 `sandbox-exec (deny network*)` + `HF_HUB_OFFLINE=1` 下进行，`--language zh`，在项目副本上跑，原项目未动。
- 运行统计：

| 模型 | pitch 耗时 (RTF) | zh-course 耗时 (RTF) | zh 循环 | zh 漏段 (>10s) | zh 繁体 |
|---|---|---|---|---|---|
| `course2md Qwen3-ASR-1.7B` | 78.7s (0.262) | 30.5m (0.251) | 5 次 / 40.7s | 0.0s | 0.05% |
| `SenseVoiceSmall INT8`（交付参数） | 11.5s (0.038) | 2.8m (0.023) | 4 次 / 16.1s | 60.4s | 0% |
| `whisper-large-v3-turbo` | 31.3s (0.104) | 17.0m (0.140) | **14 次 / 276.2s** | 0.0s | 0% |

- turbo 的循环里有几段是 Whisper 典型的幻觉，不是口语重复：
  - 33:27–36:01 之间，“明镜与点点栏目”重复 6 段，跨度 154s；
  - 32:27 起的一个 30s 段落内，“对”重复 223 次；
  - 另有“咱们”×37、“谢谢大家”×25。

  这些位置都不在事先定好的盲评窗口里。
- **三路盲评**：
  - 窗口与上次相同：pitch 6 个、zh-course 12 个，共 18 个，每个 12s。
  - 位置按拉丁方轮换，每个模型在甲、乙、丙各出现 6 次。实际胜出位置分布为甲 5、乙 5、丙 3，看不出位置效应。

| | 胜 | 评为“有明显错” |
|---|---|---|
| Qwen3 | **8**（pitch 2，zh 6） | 0 |
| turbo | 3（zh 3） | 0 |
| SenseVoice | 2（pitch 1，zh 1） | **2**（zh W03 1591s、W08 4258s，W03 漏词，缺“怎么写出来、怎么被构思”；W08 误识，“人的记忆”识别成“M个G”） |
| 差不多（都好） | 5 | — |

- **按预注册规则裁决**：
  - 规则 1（SenseVoice 胜场 ≥ turbo、差评 ≤ turbo、差评 ≤ Qwen3 + 1）不成立：胜场 2 < 3，差评 2 > 0。
  - 规则 2（turbo 差评 ≤ 2）成立：**`whisper-large-v3-turbo` 记为已验收的默认，保持现状。**
  - `language=auto` 不改为自动选 SenseVoice；`--language zh` 在 `auto` 下仍选 SenseVoice。
- **解读与限制**：
  - 18 个窗口里，turbo 和 SenseVoice 的胜场只差 1，统计上分不出高下。
  - 质量上限明确是 Qwen3，可以通过 `mediagist import course2md` 使用。
  - SenseVoice 比 turbo 快约 6 倍，但有 2 个窗口出现明显错误，另有 60s 漏段。
  - turbo 在盲评窗口里没有差评，但长讲座上出现了 276s 的循环和幻觉，盲评窗口没有覆盖到；这部分只体现在运行统计中。
  - 中文素材怎么选，取决于更在意速度、漏句还是幻觉。本次规则不涉及这项产品决定，不在这里改。

## 0.4.3 正式版门禁

**可交付范围：** 在 `0.4.2` 基础上的收敛版，不新增 provider 或功能。

- 高清帧同一画面核对（`11e7fbe`）：重新抽出的高清帧必须与同一时刻实测的缩略图一致，才会用于阅读版展示和术语建议；不一致的帧被拒绝，阅读版保留原缩略图。帧 OCR schema 升到 2，旧的 v1 结果需要重新生成。
- 中文 ASR：按上节复评，`whisper-large-v3-turbo` 记为已验收的默认；路由不变。
- `.gitignore` 忽略 `.coverage`；`0.4.2` 小节补了 ruff 的更正。

门禁在打 `v0.4.3` 标签的这个提交上运行（`.work/release-v043/gate.sh`）。测试结果和 wheel 的 SHA-256 在打标签之后的文档提交里补录：构件的哈希没法写进构建它的那个提交本身。

- **门禁结果（2026-11-30，Mac，在 `d357593` 上运行，标签 `v0.4.3` 指向该提交）：**
  - `ruff check src tests` 通过；`mypy src/mediagist --ignore-missing-imports` 通过（29 个源文件）。
  - `pytest` **416 项通过**，总覆盖率 **87.69%**（门槛 80%）。
  - 冻结阅读回放（`reading-4`）：15 个窗口，**0 unexpected、34 missing**，与 `11e7fbe` 时相同。
  - `tests/browser_workspace.py --browser chrome` 通过。第一次用 `.venv` 运行时因为没有 playwright，导入阶段就失败了；随后改用装有 playwright 的 `python3` 补跑，通过。
  - 门禁前后工作区没有变化。
- 构件：`dist/mediagist-0.4.3-py3-none-any.whl`（140989 字节），SHA-256 `0dacfe1e5b7a06cb6da2c94383022f021c2c733ea5aec4e16afc059608565135`。
- 观察到但不影响结果：Chrome 测试的服务端日志里有一次 `BrokenPipeError`。浏览器中途断开视频流后，`serve._serve_video` 还会尝试在已关闭的连接上回写 400 错误。

## 0.5.0 正式版门禁

**可交付范围：** 在 `0.4.3` 基础上补齐视频流断连处理（`acecffb`）、完成三套动态素材高清帧同一画面误拒率普查，并全面升级工作台精读与导出体验（三 Tab 搜索计数、播放实时高亮与跟随、倍速条与看课快捷键、阅读版就地修订转写、高清 OCR 引擎切换与不匹配温和提示、术语建议顶部直达与低风险一键勾选、导出结果卡片、`reading.md` Obsidian YAML frontmatter 与交互式离线 `reading.html`）。

- **动态分屏/人物移动素材高清帧同一画面核对实测**（`.work/hd-check/check_dynamic_materials.py`，全量展示帧重抽比对，不改核对逻辑与阈值）：
  - `full-roadshow`（5.18h 舞台路演）：`shown=1429`（`rep=1219`、`accepted=210`、`rejected=0`、`errors=0`、`max_ratio=0.0`、`wall=18.76s`）。
  - `pitch-second-pass`（5m 混合路演）：`shown=18`（`rep=16`、`accepted=2`、`rejected=0`、`errors=0`、`max_ratio=0.0`、`wall=0.14s`）。
  - `mit-skeleton`（黑板移动讲师）：`shown=144`（`rep=125`、`accepted=19`、`rejected=0`、`errors=0`、`max_ratio=0.000139`、`wall=0.99s`）。
  - 合计 1,591 帧（含 231 帧非代表重抽）**0 误拒、0 出错**。
- **真实长视频导出与校验**：在 `.work/hd-check/zh-course` 执行 `mediagist export --reading-only` 与 `mediagist verify`，产出 106 节带标准 YAML frontmatter 的 `reading.md` 与交互式 `reading.html`，`verify` 零错误通过。
- 构件：`dist/mediagist-0.5.0-py3-none-any.whl`，SHA-256 `3efe3674a0de43ceb2bf8b3d3abd7bae2ef1fffcf7dccfb6211b3f60ac2c9912`。
- 门禁：`pytest` **422 项通过**，总覆盖率 **87.98%**（门槛 80%）；`ruff check src tests`、`mypy src/mediagist --ignore-missing-imports` 通过（30 个源文件）；`python3 tests/browser_workspace.py --browser chrome`（覆盖阅读版搜索、内联修订、倍速、高清 OCR、导出卡片、离线 `reading.html` 搜索/倍速与 375px 适配）通过。

## 0.5.1 正式版门禁

**可交付范围：** 在 `0.5.0` 基础上纳入两处稳定性修复（`ec9f9c4`：修订保存/删除后阅读版重建失败隔离、`Cmd`/`Ctrl`/`Alt` 与 `contentEditable` 快捷键保护），并正式入库 [`scripts/release_gate.sh`](../scripts/release_gate.sh) 与本文件顶部的「发布规则」。

- **门禁结果（2026-11-30，Mac，在 `3858532` 上运行，标签 `v0.5.1` 指向该提交，汇总见 `.work/release-gate/v0.5.1/summary.txt`）：**
  - `ruff exit=0`（0s）；`mypy exit=0`（0s）。
  - `pytest exit=0`（58s）：**423 passed**，总覆盖率 **87.98%**（门槛 80%）。
  - `chrome exit=0`（372s）：系统 Chrome 工作台与离线导出回归通过。
  - `replay exit=0`（3s）：`windows=15, unexpected=0, missing=34, structural_errors=0`。
  - `wheel exit=0`（0s）：`tree unchanged`。
- 构件：`dist/mediagist-0.5.1-py3-none-any.whl`，SHA-256 `33ed3c0f90fa30cbfb5a78ed6a4803dd59c27c44f55328f4e14ec843e55b4426`。


## M1 / M2 / M3 准备实测结果（阶段一）

- **M1 高清 OCR `shown` 范围与工作台单节高清（未打标签，待纳入 v1.0.0）：**
  - `mediagist ocr --reading-hd --scope primary|shown` 默认 `primary`；工作台新增 `#hd-ocr-scope` 选择器与每节 `.section-hd-btn`（"识别本节画面"）。
  - `pytest --cov`：**425 passed**，总覆盖率 **88.07%**；`ruff`、`mypy` 与系统 Chrome 工作台回归通过。
  - 14 个冻结词项（`--scope shown --provider vision`）：目标时间点覆盖 `14/14`，命中 **`12/14`**（`zh-course` `8/8` 耗时 `118.39s`、`pitch-second-pass` `3/4` 耗时 `4.01s`、`mit-skeleton` `1/1` 耗时 `16.65s`、`full-roadshow` `0/1`），与此前 Apple Vision native 基线 `12/14` 一致。
  - 长路演 `full-roadshow`（`--scope shown --provider vision`）：`1429/1429` 展示帧全部处理，拒绝 `0`，耗时 **`426.6s`**（约 7.1 分钟）。
- **M2 中文 `turbo` 防幻觉离线实验与默认值采纳：**
  - `zh-course` 离线对比（`HF_HUB_OFFLINE=1` + `sandbox-exec (deny network*)`）：
    - Arm 1（`condition_on_previous_text=False, compression_ratio_threshold=2.2`）：`3440` 段，循环 **`5 次 / 251.6s`**（基线 `14 次 / 276.2s`），漏段 `0.0s`，繁体占比 `0.0005`（未过 `≤60s` 门禁）。
    - Arm 2（Arm 1 + `word_timestamps=True, hallucination_silence_threshold=2.0`）：耗时 `1256.53s`，`3057` 段，循环 **`0 次 / 0.0s`**，漏段 **`0.0s`**，繁体占比 `0.0`（**通过统计门禁**）。
    - `pitch`（5 分钟，Arm 2 参数）：耗时 `50.04s`，`126` 段，循环 `0 次 / 0.0s`，漏段 `0.0s`。
  - **18 窗盲评解盲结果（`.work/asr-zh-eval/m2-blind/m2-verdicts.json` + `key.json`，对比原 `turbo_base` / Arm 2 / `sensevoice_prod`）：**
    - 最优票数：`tie` 12、`arm2_word_ts_silence` **3**（`pitch-W04`、`pitch-W06`、`zh-course-W01`）、`turbo_base` **2**（`pitch-W03`、`zh-course-W03`）、`sensevoice_prod` **1**（`pitch-W02`）。
    - 差评（「有明显错」）：`turbo_base` **0**、`arm2_word_ts_silence` **1**（`pitch-W02` 漏 5 字「菲尼克斯一路」，但将「皇室公园」纠为「黄石公园」）、`sensevoice_prod` **3**（`zh-course-W08/W09/W12`）。
    - 决策：虽 `pitch-W02` 差评由 0 增至 1 触发预注册边界，但经用户明确批准，以 1 处局部漏词换取 `zh-course` 276.2s 幻觉循环清零（`0.0s`），已将 Arm 2 参数作为 `transcribe.MLX_WHISPER_ZH_OPTIONS` 仅限定在中文（`--language zh`）时默认启用；非中文与 `auto` 仍保持 `MLX_WHISPER_OPTIONS = {}`，不改变其耗时与已有指纹。
- **M3 准备：**
  - `docs/EVAL.md` 新增 `## 阅读版 1.0 通过线`。
  - 冻结回放 34 张漏图分类审计见 `.work/reading-missing-audit.md`。
  - 零打字逐节评审页生成器 `.work/reading-eval/build_review_sheet.py` 已在 `zh-course`（106 节）完成 Chrome 无报错验证。


## M3 独立样片流水线与副线 Qwen2.5-32B 评估（阶段二 A）

> **更正（2026-11-30）：本节 M3 部分作废，不计入 1.0 验收。**
> - `m3-talk`、`m3-roadshow` 截自开发中一直使用的 `full-roadshow` 原片（《赢在AI》路演区第六场），不是独立素材；`m3-talk` 是评委问答，不是纯讲解，所以三类中实际缺少纯讲解。
> - `reference-draft.md` 是根据流水线自己的输出起草的（引用了展示帧数、ASR 和 OCR 错字），用它衡量关键画面覆盖率是循环论证。`m3-ppt` 的输出也已经看过，同样不能再用。
> - 旧评审页的"关键画面命中""术语正确"默认就是勾选状态，而且按节计分：参考答案里的关键画面如果根本没出现在任何一节，就不会被统计到。
> - 重做方式见 `docs/EVAL.md`「阅读版 1.0 通过线」中的执行规则和 `.work/reading-eval/m3v2/m3v2.py`。旧产物保留在 `.work/reading-eval/m3/` 作为记录，不再使用。

- **M3 独立样片切分与阅读版流水线（`.work/reading-eval/m3/`，`verify` 均 0 错误通过）：**
  - `m3-ppt`（`功能医学健康管理师的职业发展—王树岩.mp4` `00:21:49–00:27:00`，5m11s，`--profile slides`）：`97` 幻灯片、`129` 转写段、`104` 展示帧 HD OCR、`3` 节；评审页 `.work/reading-eval/m3/reviews/m3-ppt-review.html`。
  - `m3-talk`（`《赢在AI 》第二季—走进杭州路演区第六场.mp4` `03:59:00–04:04:00`，5m00s，`--profile talk`）：`27` 帧、`156` 转写段、`34` 展示帧 HD OCR、`1` 节；评审页 `.work/reading-eval/m3/reviews/m3-talk-review.html`。
  - `m3-roadshow`（`《赢在AI 》第二季—走进杭州路演区第六场.mp4` `02:58:00–03:03:30`，5m30s，`--profile talk`）：`30` 帧、`146` 转写段、`34` 展示帧 HD OCR、`1` 节；评审页 `.work/reading-eval/m3/reviews/m3-roadshow-review.html`。
  - 参考答案初稿见 `.work/reading-eval/m3/reference-draft.md`，待用户修订冻结后逐节打分。
- **副线 `Qwen2.5-32B-Instruct-4bit` 隔离评估（revision `2938092373e5f97b95538884112085364c2da315`，14 文件 `18,443,113,407` 字节完整性通过）：**
  - `pitch-raw`：耗时 `1211.2s`，`13` 单元（`supported 11 / uncertain 2 / unsupported 0`），`verify_ok=true`；对照 `reference.json` 9 项必现重点仍未过 `8/9` 门禁（遗漏「有用和有趣」「情绪价值 + 实际建议」「图像分析提供养护建议」，且照搬 `职务`/`木虚草`/`机力世界模型` 等 ASR 错字）。
  - `pitch-corrected`：耗时 `991.34s` 后第 4 次请求触发冻结 `300.0s` 单次超时；`intro-raw` 未启动。
  - 结论：32B 仍未过门禁且本机推理过慢/易超时，**不进入产品主线**（详见 `.work/acceptance-20261116/v5-reeval/qwen25-32b-eval-report.md`）。


## M3 阅读版 1.0 盲态验收结果（m3v2）

按 [`docs/EVAL.md`](EVAL.md#阅读版-10-通过线) 极简盲态流程（`.work/reading-eval/m3v2/m3v2.py`：`prepare → freeze → run → sheet → score`，提交 `65419d5`）完成三段样片实测，结果如下：

| 用例 | 来源独立性 | 参考指纹 (SHA-256) | 关键画面覆盖率 | 主图命中 | 错页 | 回跳偏差 >1s | 噪声主图 | 术语 (`terms=[]`) | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `slides-xiyan`（PPT/课程） | `held_out` | `f8f2240dfecb` | **100%** (9/9) | 1/9 | **0** | **6** (`K02–K05, K08–K09`) | **0.0%** (0/3) | 未填（`null`） | **seek 未过** (`passed=false`) |
| `lecture-seal`（连续讲解） | `held_out` | `a0634fcb85de` | **100%** (4/4) | 4/4 | **0** | **0** | **0.0%** (0/4) | 未填（`null`） | **通过** (`passed=true`) |
| `mixed-roadshow2`（混合路演） | `same_source_unseen` | `c567b567fea6` | **100%** (7/7) | 7/7* | **0** | **0** | **0.0%** (0/0) | 未填（`null`） | **通过** (`passed=true`) |

> \* 注：`mixed-roadshow2` 为《赢在AI》第六场非重叠选手切片（`same_source_unseen`），`--profile talk` 下阅读版输出 1 节且主图为空（7 帧均以同期图展示，人工勾选 `primary`；总展示率 `7/7 = 100%`）。三份参考答案均未填写易错专有名词，故工作台术语修订闭环尚待在代表样片上补跑验证。`zh-course`（`meeting_01.mp4`）仅作长片成本与断点恢复验收，不计入独立覆盖率。

- **`slides-xiyan` 回跳偏差 `bad_seek=6` 根因诊断**：
  - 并非容器偏移或播放器回跳 bug：`--profile slides` 采样步长为 `3.033s`，而讲者在 `232.8s–237.4s`（4.6 秒内）连续快翻 6 页、并在 `337.6s` / `348.4s` 出现短暂停留切页，导致均匀采样落在相邻过渡帧上（偏差 `>1s`）。
  - 附带观察：第 3 节（`239.6s–336.7s`）因讲者鼠标微动产生 30 张同页高清同期图（`slide_0004`）。
- **`slides-xiyan` 隔离副本术语修订闭环实测（`.work/reading-eval/m3v2/cases/slides-xiyan/term-closure-copy`）**：
  - `mediagist terms suggest` 产出 `15` 条同音术语候选（含 `虑 → 滤`、`那 → 哪` 等）。
  - 通过 `revisions add` 修订 3 处原始识别错误（`滑东地区 → 华东地区`、`text to circle → Text-to-SQL`、`过虑 → 过滤`），执行 `export --reading-only` 与 `verify` 零错误通过；`reading.json` 与 `reading.md` 命中率由 `0/3` 升至 **`3/3 = 100%`**，原始 `transcript.json` SHA-256 逐字节不变。


## 1.0.0 正式版门禁

**可交付范围：** macOS arm64、Python 3.10+（实测 Python 3.12.11）、系统 Chrome，**阅读版（无需大模型）** 作为 1.0 主线交付，包含高清 OCR `primary|shown` 范围、工作台单节高清 OCR、中文 `turbo` 防幻觉默认参数（仅 `--language zh` 生效）、术语修订闭环及毫秒回跳；**语义整理版（`--enrich`）标为实验功能**，不纳入 1.0 已验收主线。

- **门禁结果（2026-11-30，Mac，在 `6180cb2` 上运行，标签 `v1.0.0` 指向该提交，汇总见 `.work/release-gate/v1.0.0/summary.txt`）：**
  - `ruff exit=0`（2s）；`mypy exit=0`（2s）。
  - `pytest exit=0`（136s）：**425 passed**，总覆盖率 **88.14%**（门槛 80%）。
  - `chrome exit=0`（55s）：系统 Chrome 工作台与离线导出回归通过。
  - `replay exit=0`（2s）：`windows=15, unexpected=0, missing=34, structural_errors=0`（`limits: windows=15 missing<=34`）。
  - `wheel exit=0`（1s）：`tree unchanged`。
- **构件：** `dist/mediagist-1.0.0-py3-none-any.whl`，SHA-256 `5aacbcb110ce30f4a5a7ab6d09b1ab6b87515335db22a5c23c12511ebad150d3`。
- **无缓存新 venv 从 wheel 首装全流程验证（`.work/release-gate/v1.0.0/fresh-install/`）：**
  - 在仓库源码树外（`/tmp`）以全新 `python3.12 -m venv` + `pip install --no-cache-dir dist/mediagist-1.0.0-py3-none-any.whl` 安装，`pip check` 无冲突，`mediagist.__version__ == "1.0.0"`（来自 `site-packages`）。
  - `HF_HOME`、`XDG_CACHE_HOME`、`PADDLE_PDX_CACHE_HOME`、`MEDIAGIST_SENSEVOICE_DIR` 均指向空目录，`mediagist doctor` 通过，并跑通 `process → transcribe --from-subtitles → ocr --provider vision → export --reading-only → ocr --reading-hd --scope shown --provider vision → export --reading-only → verify` 全流程（`verify` 零错误通过，产出 `reading.md` 与 `reading.html`）。


## 1.1.0 正式版门禁

**可交付范围：** 在 `1.0.0` 基础上纳入阅读版三项体验与精度优化（`reading-5` 规则与 `slides` 场景灵敏度调整）及本机磁盘清理。

- **三项优化与 M3 样片隔离复测：**
  - **连续静态同期图去重**（`reading._build_runs`）：保留与主图 `base` 的稳定性判定不变，同期图额外与上一张同期图比对去重；`slides-xiyan` 原第 3 节 `30` 张鼠标微动同页 `slide_0004` 同期图降至 **`1`** 张（全片各节最多 `7` 张）。
  - **密集同期图无主图长段切窗**（`reading._text_sections`）：无主图长段超过 `6` 张同期图时按 **`120s`（2 分钟）** 停顿感知切窗；`mixed-roadshow2` 由 `1` 节 `25` 张图拆分为 **`3`** 节（`0–120s` 6 图 42 段、`120–240s` 6 图 47 段、`240–330s` 13 图 42 段），图片与转写无遗漏。
  - **`slides` 快翻页捕获**（`SceneConfig` / `apply_profile("slides")`）：`threshold` 由 `0.3` 调至 `0.12`、`min_gap_ms` 由 `800` 调至 `500`；`slides-xiyan` 隔离复测中 6 页快翻与 2 处过渡切页全部在 **`61–830ms`（`≤ 1s`）** 内命中。
- **本机磁盘清理：** 删除 `Qwen2.5-32B-Instruct-4bit` HuggingFace 缓存（释放 **`18.68 GiB`**，保留 `whisper-large-v3-turbo`）及 `.work/` 非门禁临时目录（`fresh-install`、作废 `m3/`、`hd-check`，释放 **`1.49 GiB`**），合计释放 **`20.17 GiB`**。
- **门禁结果（2026-12-01，Mac，在 `1af5e29` 上运行，标签 `v1.1.0` 指向该提交，汇总见 `.work/release-gate/v1.1.0/summary.txt`）：**
  - `ruff exit=0`（0s）；`mypy exit=0`（1s）。
  - `pytest exit=0`（51s）：**429 passed**，总覆盖率 **88.15%**（门槛 80%）。
  - `chrome exit=0`（20s）：系统 Chrome 工作台与离线导出回归通过。
  - `replay exit=0`（1s）：`windows=15, unexpected=0, missing=34, structural_errors=0`。
  - `wheel exit=0`（1s）：`tree unchanged`。
- **构件：** `dist/mediagist-1.1.0-py3-none-any.whl`，SHA-256 `05526e3e21ab153cb3b9753d15c36916e51d2bc6e78fa40acc616949c0a44819`。


## 1.2.0 正式版门禁

**可交付范围：** 在 `1.1.0` 基础上新增阅读版高频效率能力（全片术语一键批量替换与整批撤销、段落标星/书签笔记及重点汇总导出），全部复用 `revisions/revisions.json` 稳定身份存储，原始转写保持只读。

- **新增功能与验证：**
  - **全片术语批量替换**：`revisions.preview_transcript_replace` / `apply_transcript_replace` / `delete_batch`、CLI `revisions replace` / `undo-batch`、工作台 `#reading-batch-bar`（预览命中、全片替换、撤销本批）；单测验证命中预览、不改原始 `transcript.json`、整批撤销还原。
  - **段落标星与书签笔记**：`kind="bookmark"` 稳定挂载至句段身份，`reading.ReadingMember` 附带 `starred` / `bookmark_note` / `bookmark_id`，`reading.md` 顶部生成 `## 重点书签`，离线 `reading.html` 与工作台均支持「只看标星」过滤；重建知识与阅读版不丢书签且无 `revision_orphaned`。
- **门禁结果（2026-12-01，Mac，在 `86e9ad9` 上运行，标签 `v1.2.0` 指向该提交，汇总见 `.work/release-gate/v1.2.0/summary.txt`）：**
  - `ruff exit=0`（0s）；`mypy exit=0`（0s）。
  - `pytest exit=0`（47s）：**432 passed**，总覆盖率 **87.69%**（门槛 80%）。
  - `chrome exit=0`（18s）：系统 Chrome 工作台与离线导出回归通过。
  - `replay exit=0`（3s）：`windows=15, unexpected=0, missing=34, structural_errors=0`。
  - `wheel exit=0`（0s）：`tree unchanged`。
- **构件：** `dist/mediagist-1.2.0-py3-none-any.whl`，SHA-256 `13fb1efb9d57fb6f37f33fb55602c7d1dce3f29358f6375441ae5f071db877ed`。


## 2.0.0 正式版门禁

**可交付范围：** 在 `1.2.0` 阅读版主线基础上，正式毕业**云端纯文本 `--enrich` 语义整理**（严格只发送转写与本地 OCR 文本，不上传视频、音频或图片；保留 `quote-match-v4` 逐字引文核验与原转写只读契约）。

- **关键改动与实测验证：**
  - **云端多块默认分组**（`EnrichConfig`）：`block_seconds = 60`、`block_chars = 4000`、`max_blocks_per_call = 6`、`timeout_sec = 180.0`，在保留每分钟 `slides[:4]` 画面覆盖的同时为云端模型提供跨块章节上下文。
  - **推理模型 `temperature` 自动兼容**（`OpenAICompatibleProvider`）：若云端推理端点因 `temperature` 返回 `HTTP 400`（如 Kimi 仅允许默认温度），自动缓存并省略 `temperature` 重试一次；其余 `400` 错误仍立即失败。
  - **提示词 `enrich-v6` 与礼貌页标题过滤**（`knowledge._title_candidate`）：明确仅核心数字/专有名词/主结论确实存疑时才填写 `uncertainty`，避免轻微转写同音错字掏空总览；跳过 `致谢`、`感谢聆听`、`THANK YOU·Q & A` 等礼貌性片尾标题。
  - **Kimi (`Kimi Latest`) 实测**：
    - `enrich-v5` 5 组全覆盖：诊断集 `pitch-raw` **9/9**（19/19 引文命中）、`intro-raw` **6/6**（11/11 引文命中）；独立 holdout `lecture-seal` **6/6**（14/14）、`slides-xiyan` **6/6**（10/10）、`mixed-roadshow2` **6/6**（16/16），`verify` 全部通过，0 严重错误，原转写 0 篡改。
    - `enrich-v6` 默认 `temperature=0.2` 实测复验（含自动省略 `temperature` 回退）：`slides-xiyan` 总览恢复 12 条有效结论、章节标题修正为业务主标题；`pitch-raw` 收敛为 9 个紧凑单元并保持 9/9 全覆盖。
- **门禁结果（2026-12-01，Mac，在 `82d85e5` 上运行，标签 `v2.0.0` 指向该提交，汇总见 `.work/release-gate/v2.0.0/summary.txt`）：**
  - `ruff exit=0`（0s）；`mypy exit=0`（0s）。
  - `pytest exit=0`（45s）：**435 passed**，总覆盖率 **87.75%**（门槛 80%）。
  - `chrome exit=0`（47s）：系统 Chrome 工作台与离线导出回归通过（前一次运行在 `rebuild` 后 `reload` 出现 1 次偶发 `Failed to fetch` 超时，单独复跑与本次全量门禁均一次通过）。
  - `replay exit=0`（2s）：`windows=15, unexpected=0, missing=34, structural_errors=0`。
  - `wheel exit=0`（0s）：`tree unchanged`。
- **构件：** `dist/mediagist-2.0.0-py3-none-any.whl`，SHA-256 `709c80e2613238154c3c945205e44bcc180b24ba23e6eba60463760ff351671b`。


## 2.1.0 正式版门禁

**可交付范围：** 在 `2.0.0` 云端纯文本 `--enrich` 基础上，新增可配置的 **`text`（纯文本，默认） / `multimodal`（图文多模态）** 双输入模式，打通 TOML、CLI 与本地工作台三端，并保持原转写只读与审计日志零 base64。

- **关键改动与实测验证：**
  - **图片预处理与分级核验**（`enrich_images.py`、`enrich.py`、`knowledge.py`）：单次请求按 `slide_id` 去重、长边缩放至 `1280px`、均匀抽样上限 `8` 张；优先要求口播/OCR 逐字引文，仅对实际随请求发出的关键帧允许 `quote_kind="visual"`（「画面读图」），清晰读图可带 `画面读图` 徽标进入总览。
  - **不支持图片时自动降级**：若模型端点拒绝 `image_url`（HTTP 400/422），自动降级为纯文本重试并记录 `enrichment_vision_fallback` 警告。
  - **Kimi (`Kimi Latest`) `text` vs `multimodal` 实测对比**：
    - `slides-xiyan`（`multimodal`）：`93.71s`，发送 7 张 `1280x720` 关键帧，**15/15** 全部采纳且均为 `supported`，成功从截图补回被 400 字 OCR 截断的 `Table VIII·BIRD dev EX` 数值（`70.21→73.34`）及值检索四步漏斗第 4 步 `余弦+阈值精筛`，`verify` 通过。
    - `lecture-seal`（`multimodal`）：`52.76s`，发送 5 张 `1280x720` 关键帧，**11/12** 采纳（1 条 `quote_not_found`），通过 `visual` 补回 `slide_0002` 五类进化与代表论文映射，`verify` 通过。
    - 两次实测 `enrich/call_0001.request.json` 均只记录图片元信息（无 base64），原始 `transcript.json` SHA-256 不变。
- **门禁结果（2026-12-01，Mac，在 `a370cd2` 上运行，标签 `v2.1.0` 指向该提交，汇总见 `.work/release-gate/v2.1.0/summary.txt`）：**
  - `ruff exit=0`（0s）；`mypy exit=0`（1s）。
  - `pytest exit=0`（48s）：**440 passed**，总覆盖率 **87.84%**（门槛 80%）。
  - `chrome exit=0`（18s）：系统 Chrome 工作台与离线导出回归通过。
  - `replay exit=0`（2s）：`windows=15, unexpected=0, missing=34, structural_errors=0`。
  - `wheel exit=0`（1s）：`tree unchanged`。
- **构件：** `dist/mediagist-2.1.0-py3-none-any.whl`，SHA-256 `f973b02e28e9e49a4382388174f3ddb9ccf65d6a8fa33fb5ae12cba57e5e053a`。


## 2.2.0 正式版门禁

**可交付范围：** 在 `2.1.0` 基础上完成阅读版与语义版融合（阅读版内嵌语义总览与分节要点）、离线轻量 LaTeX 公式渲染，以及多项目库置顶、标签筛选与跨项目全局搜索。

- **新增能力与验证：**
  - **阅读版融合语义整理**（`export_reading.py`、`webapp.html`）：保持 `reading.json` 确定性不变；当存在同源 `enriched` 知识包时，`reading.md`、`reading.html` 与工作台阅读版自动在顶部内嵌「语义总览」、在对应阅读分节内嵌「本节要点」（保留 `画面读图` / `待核对` 徽标），`notes.md` 与 `index.html` 保持兼容。
  - **离线轻量 LaTeX 公式渲染**（`math_render.py`、`enrich.py`、`export.py`）：零外网依赖（< 5 KB DOM 安全渲染分式、上下标、根号、希腊字母与常见算符，跳过 `<pre>`、`blockquote.quote`、原转写与金额数字，支持点击复制源码）。
  - **多项目笔记库管理**（`library.py`、`serve.py`、`webapp.html`）：支持 `.mediagist-library.json` 项目置顶与标签、标签筛选以及跨项目全局搜索（命中单元、有效转写、书签笔记并直达时间点）。
- **门禁结果（2026-12-01，Mac，在 `762e83d` 上运行，标签 `v2.2.0` 指向该提交，汇总见 `.work/release-gate/v2.2.0/summary.txt`）：**
  - `ruff exit=0`（0s）；`mypy exit=0`（0s）。
  - `pytest exit=0`（48s）：**443 passed**，总覆盖率 **87.90%**（门槛 80%）。
  - `chrome exit=0`（16s）：系统 Chrome 工作台与离线导出回归通过。
  - `replay exit=0`（2s）：`windows=15, unexpected=0, missing=34, structural_errors=0`。
  - `wheel exit=0`（1s）：`tree unchanged`。
- **构件：** `dist/mediagist-2.2.0-py3-none-any.whl`，SHA-256 `886329517705d0401b58e773cfe0dcb2a1f0e9b11069579de9b5370a76b1faa2`。
