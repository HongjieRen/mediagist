# 发布清单（3.0）

3.0 只发两个版本：**3.0.0rc1** 和 **3.0.0**。按顺序做，每一步完成后打勾；做不了的写明原因，不跳过。

推送、强推、打标签、公开仓库、在 PyPI 上配置，都由维护者本人操作。Claude 会话只准备代码和文档。

## 0. 现状（2026-12-02）

- `main` 上的代码已经是 3.0.0rc1：全历史邮箱已改写为 noreply（`27752302+HongjieRen@users.noreply.github.com`）并强推至 GitHub，首次三平台 GitHub Actions CI（[46849665361](https://github.com/HongjieRen/mediagist/actions/runs/46849665361)，10 个任务含 Windows 与 Playwright Chromium）全部通过。
- Linux（Ubuntu aarch64）与 Mac 门禁（`ruff`/`mypy`/`pytest` 505 passed 88.56%/`chrome`/`replay`/`wheel`），以及 Linux（faster-whisper + PaddleOCR，Python 3.13）和 macOS Apple Silicon（mlx-whisper + PaddleOCR，Python 3.12）带模型的无缓存首装均已通过（见 ACCEPTANCE）。
- `CHANGELOG.md` 已写上日期（`## 3.0.0rc1 (2026-12-02)`），门禁在这个提交（`7a55110`）上重跑，7 项全部通过（含 `version`），随后在同一提交上创建了附注标签 `v3.0.0rc1` 并推送至 GitHub；PyPI Pending Publisher 与 GitHub `pypi` 环境配置完成，发布工作流（[46856234430](https://github.com/HongjieRen/mediagist/actions/runs/46856234430)）通过并已发布至 PyPI `3.0.0rc1` 与 GitHub Pre-release。
- `3.0.0` 发布前不再在本仓库新增服务于 `mediagist-desktop` 的跨仓契约或新行为测试。

**各步进度**

| 步骤 | 状态 |
|---|---|
| 1. 推送并第一次跑 CI | 完成（2026-12-02） |
| 2. Mac 门禁 | 门禁完成；Mac 无缓存首装完成；未另行搭建 `course2md`/Qwen3 时间戳测试，按既定兜底方案改为中文默认优先 Whisper turbo（`course2md` 保留为手动选项） |
| 3. PyPI 与 GitHub 的一次性配置 | 完成（2026-12-02） |
| 4. 改写提交历史中的邮箱 | 完成（2026-12-02） |
| 5. 打 rc 标签 | 完成（`v3.0.0rc1` 已发布至 PyPI 与 GitHub Pre-release；`v3.0.0rc2` 已在 `efb266a` 打标并推送，本地门禁 7 项与 `main` CI 10 项全绿；待清理 PyPI 旧 `mediagist` Trusted Publisher 后重跑 `47084201240` 上架 `reelbind 3.0.0rc2`） |
| 6. 公开仓库 | 完成（2026-12-03，已设为 Public 并开启 Discussions） |
| 7. M4 内容验收 | 完成（2026-12-03，3/3 中文类别在 `3.0.0rc2` / `efb266a` 上全部通过；英文 PPT 与术语闭环未测，连同画中画/逐行动画限制记入 README） |
| 8. M5 三平台无缓存首装 | Linux、macOS 已完成带模型实装（基于 wheel），macOS PyPI 干净安装（无模型下载路径）已于 2026-12-03 通过；Windows 只靠 CI |
| 9. 发布 3.0.0 | 未做 |

## 1. 推送并第一次跑 CI

1. 按现状推送 `main`（邮箱暂不改，见第 4 步）。推送后，在 GitHub 的 Actions 页面看 `CI` 的结果。三个平台、两个 Python 版本，加上 lint 和 browser，都要变绿。
2. Windows 是第一次跑，失败很可能出在路径、编码或 ffmpeg 安装上。修复后重新提交，不能跳过 Windows。
   没有 Windows 机器，Windows 只靠 CI 验证；README 的支持矩阵里写明这一点。
3. 把这次 CI 运行的链接记到 `docs/dev/ACCEPTANCE.md`。

## 2. Mac 门禁

在 Mac 上、在要打标签的那个干净提交上运行：

```bash
sh scripts/release_gate.sh v3.0.0rc1
```

- 门禁会跑 ruff、mypy、pytest（含覆盖率）、Chrome 工作台回归、冻结回放（不允许出现意外画面，漏图不超过 34 张）和 wheel 构建。
- 结果在 `.work/release-gate/v3.0.0rc1/summary.txt`，摘要记进 ACCEPTANCE。

另外在 Mac 上做两项手动检查：

- **course2md 实跑：** `mediagist run 一段中文短片.mp4 --asr course2md`，确认转写、阅读版和 `verify` 都正常。
- **Qwen3 时间戳精度（M1 第 5 项，还没做）：** 维护者选一段有**人工**字幕的中文短片，分别用两个引擎转写，再与人工字幕对比：
  ```bash
  mediagist run clip.mp4 -o ts-c2m --asr course2md --language zh --no-ocr
  mediagist run clip.mp4 -o ts-whisper --asr whisper --language zh --no-ocr
  python scripts/ts_check.py clip.zh.srt ts-c2m ts-whisper --json .work/ts-check.json
  ```
  `ts_check.py` 只统计文字明显对应的句子，报告起点偏差的中位数和 p90。中位数在 0.5 秒以内，才在 README 里继续推荐 course2md。
  超过 0.5 秒时（已定）：`auto` 对中文改为优先 Whisper turbo，course2md 改为需要手动选择的选项（`--asr course2md`），并在两份 README 的已知限制里写明偏差。结果写进 ACCEPTANCE。
- **Mac 无缓存首装（带模型）：** 用空缓存跑一次第 8 步的脚本，接受重新下载模型。

## 3. PyPI 与 GitHub 的一次性配置

1. **PyPI。** 在 PyPI → Your account → Publishing → "Add a new pending publisher" 里填写：
   - 项目名 `mediagist`
   - Owner `HongjieRen`
   - Repository `mediagist`
   - Workflow `release.yml`
   - Environment `pypi`

   "Pending publisher" 允许项目还不存在时就配置，不需要 API token。
2. **GitHub。** 在仓库 Settings → Environments 新建 `pypi`。建议加上 "Required reviewers"（填自己），这样每次发布到 PyPI 前都要手动批准一次。

## 4. 改写提交历史中的邮箱（打 rc 标签之前，只做一次）

目的：在打 rc 标签和公开仓库之前，把历史提交里的个人邮箱换成 GitHub noreply 邮箱。改写后所有提交号都会变。放在打标签之前，是为了不去改写已经发布到 PyPI 和 GitHub Release 的标签；改写后 CI 会在强推时重跑，第 5 步会再跑一次门禁。

1. **停掉其他会话。** 先停止所有会在这个仓库里提交的 Claude 会话和其他工具。确认 `git status` 干净、所有分支都已提交。
2. **备份：**
   ```bash
   git clone --mirror . ../mediagist-backup-$(date +%Y%m%d).git
   ```
3. **查到自己的 noreply 邮箱。** 在 GitHub → Settings → Emails 里查看，格式为 `<数字ID>+HongjieRen@users.noreply.github.com`。同一页面勾选 "Keep my email addresses private" 和 "Block command line pushes that expose my email"。
4. **安装 git-filter-repo：** `brew install git-filter-repo` 或 `pipx install git-filter-repo`。
5. **准备映射文件。** 在仓库**外**写一个 mailmap 文件（例如 `../mailmap.txt`），一行即可：
   ```
   HongjieRen <数字ID+HongjieRen@users.noreply.github.com> <旧邮箱>
   ```
6. **改写：**
   ```bash
   git filter-repo --mailmap ../mailmap.txt --force
   ```
   这一步会同时改写作者、提交者和标签作者，并删除 `origin` 远程。旧提交号到新提交号的对照表保存在 `.git/filter-repo/commit-map`，请留着。
7. **检查是否改干净。** 以下两条命令都应该只输出 noreply 邮箱，或什么都不输出：
   ```bash
   git log --all --format='%an <%ae>%n%cn <%ce>' | sort -u
   git log --all -p | grep -c '旧邮箱'        # 应为 0
   ```
   标签也要检查：`git tag -l --format='%(taggeremail)' | sort -u`。
8. **推送：**
   ```bash
   git remote add origin git@github.com:HongjieRen/mediagist.git
   git push --force origin main
   git push --force --tags origin
   ```
   其他机器（例如 Ubuntu 虚拟机里挂载的仓库）上的旧克隆，要用 `git fetch && git reset --hard origin/main` 重新对齐，或者重新克隆。
9. **以后的提交都用 noreply 邮箱。**
   - 运行 `git config --global user.email 数字ID+HongjieRen@users.noreply.github.com`。
   - 告诉 Claude 会话以后提交时用这个邮箱（它们目前在命令行里显式传 `-c user.email=旧邮箱`）。
10. **提交号对照。**
    - `docs/dev/ACCEPTANCE.md` 里写到的提交号是改写前的，不改这些记录；在文件开头加一句：「2026-12 以前的提交号指改写前的历史，对照表见维护者本地的 commit-map」。
    - 提交信息里的短提交号，filter-repo 会自动替换。

## 5. 打 rc 标签

1. **CHANGELOG。** 把 `CHANGELOG.md` 里的 `## 3.0.0rc1 (unreleased)` 改为实际日期，例如 `## 3.0.0rc1 (2026-12-05)`。提交后，在这个提交上重新跑第 2 步的门禁。
2. **打标签并推送：**
   ```bash
   git tag -a v3.0.0rc1 -m "mediagist 3.0.0rc1"
   git push origin v3.0.0rc1
   ```
3. **发布工作流会依次完成：**
   - 重跑 CI；
   - 检查标签与两处版本号一致；
   - 构建并检查 sdist 和 wheel；
   - 发布到 PyPI；
   - 创建标为 pre-release 的 GitHub Release，附上文件和 CHANGELOG 中对应的这一节。
4. **验证安装：**
   ```bash
   pipx install --pip-args=--pre "mediagist[asr,ocr]"
   mediagist doctor
   ```

## 6. 公开仓库（rc 时）

公开前最后检查一遍：

- `git ls-files | grep -E '\.work/|\.env|secrets'` 应当没有输出。
- 在全部历史里搜索 API key 和 token，确认没有泄露（可以用 gitleaks：`gitleaks git .`）。
- 已知的遗留问题（决定保留，不再处理）：冻结测试数据 `tests/fixtures/reading_cases/*.json` 里有开发时用过的节目名；`docs/dev` 历史记录里的旧名称不清理。

然后在 Settings → General → Danger Zone → Change visibility 里把仓库设为 Public。

同时在 Settings → General → Features 里勾选 **Discussions**：README、CONTRIBUTING 和 PyPI 页面都链接到它。

## 7. M4 内容验收（用 PyPI 上的 rc）

- 维护者现在就可以挑素材、写清单（不看任何产物）；评审在 rc 上做。
- 按 `docs/dev/EVAL.md` 准备四段素材：纯 PPT 课程、讲者与 PPT 交替、几乎没有幻灯片，以及一段英文 PPT 讲座。每段 3–10 分钟，都没参与过开发。
- 每段先写好清单，再看产物。
- 评审只针对阅读版。云端版看时间决定；不做的话，继续标为实验功能。
- 结果写进 ACCEPTANCE。没通过的类别写进 README 的已知限制，不宣称支持。

## 8. M5 三平台无缓存首装

在 macOS、Linux、Windows 上各运行一次 `scripts/clean_install_check.py`。它会：

- 新建 venv，并让 HOME、配置目录和模型缓存都指向空目录；
- 依次走完 `doctor` → `run --subtitles` → 再跑一次（应当复用已完成的阶段）→ `run --asr none` → `revisions replace` → `export` → `verify` → `serve`（检查页面和 `/api/doctor`）；
- 把结果写进 `summary.md` 和 `summary.json`。

```bash
python scripts/clean_install_check.py --spec "mediagist[asr,ocr]" --pre --allow-downloads --video 短片.mp4
```

- `--allow-downloads` 表示同意把模型下载到空缓存里（Whisper turbo 约 1.6 GB），并跑真实的语音识别和 OCR。
- 不加这个参数时，只验证不需要模型的路径。
- 发布前可以把 `--spec` 换成 `--wheel dist/….whl --extras asr,ocr`。

另外在浏览器里打开 `reading.html`，在工作台里修订一处，记下截图。

- **Linux：** 已在 2026-12-01 完成，不带模型和带模型（faster-whisper + PaddleOCR，Python 3.13）两次，见 ACCEPTANCE。
- **macOS：** 已在 2026-12-02 完成带模型（mlx-whisper + PaddleOCR，Python 3.12，基于 wheel）的无缓存首装，见 ACCEPTANCE；发布 rc 后仍需在干净环境复测一次从 PyPI 安装。
- **Windows：** 没有机器，只靠 CI；README 写明 Windows 未做首装验证。

## 9. 发布 3.0.0

> 注：`3.0.0rc1` 之后项目已由 `mediagist` 更名为 `reelbind`。发布 `3.0.0` 前需在 PyPI 为 `reelbind` 新增 Pending Publisher（Owner `HongjieRen`、Repository `reelbind`、Workflow `release.yml`、Environment `pypi`）。

**发布标准（2026-12-01 定）**，全部满足才发 3.0.0：

- CI 三个平台全绿；
- Mac 门禁通过；
- M4 阅读版至少 3 类通过（共 4 类），没通过的写进已知限制；
- Mac 带模型的无缓存首装通过；
- Linux 不带模型、带模型（faster-whisper + PaddleOCR）的首装都通过；
- rc 阶段发现的问题都已修复。

云端语义笔记保持实验功能，不阻塞发布。


1. 修完 rc 阶段发现的问题。
2. 把版本号改为 `3.0.0`，`pyproject.toml` 和 `src/reelbind/__init__.py` 两处都要改。
3. 在 CHANGELOG 加上 `## 3.0.0 (日期)` 一节：先写相对 rc 的变化，再把 rc 那一节的内容并进来。
4. 更新两份 README：删去「安装候选版」的说明；根据 M4 的结果改写「状态」和「当前限制」。
5. 在干净提交上跑门禁（第 2 步），通过后打标签并推送：
   ```bash
   git tag -a v3.0.0 -m "reelbind 3.0.0"
   git push origin v3.0.0
   ```
6. 发布完成后，在一台干净的机器上运行 `pipx install "reelbind[asr,ocr]"`，再运行 `reelbind doctor`，确认安装正常。
