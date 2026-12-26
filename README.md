<div align="center">

<h1>agy2cdx</h1>

<p>
  <strong>AGY × Codex 自治打 Kaggle 总控 Skill · 三权分立防谎报 · Nested-CV 硬门禁 · 丝滑可控提交</strong>
</p>

<p>
  <a href="SKILL.md"><img src="https://img.shields.io/badge/Antigravity-Skill-6366F1?style=for-the-badge&logo=google&logoColor=white" alt="Antigravity Skill" /></a>
  <img src="https://img.shields.io/badge/Codex-DeepSeek_Flash_Max-F59E0B?style=for-the-badge" alt="Codex DeepSeek Flash Max" />
  <img src="https://img.shields.io/badge/Truth_Engine-Nested_CV_%2B_Lockbox-10B981?style=for-the-badge" alt="Nested CV + Lockbox" />
  <img src="https://img.shields.io/badge/Submit_Guard-PreToolUse_force__ask-E11D48?style=for-the-badge" alt="Submit Guard" />
</p>

</div>

---

一套专治 **「Gemini 异想天开/谎报军情、公开区标题党走马观花、拍脑袋调参、过拟合、数据泄漏、CV/LB 脱节、私自提交」** 的 Antigravity（AGY）总控 Skill。

它将 **AGY（策略主控）+ Codex（DeepSeek Flash max 执行与毒舌红队审计）+ 确定性验真脚本（铁面会计）** 组成**三权分立**闭环，并无缝编排 AutoDL/Colab 上的 5 个已有 Kaggle Skill，尽量减少人工介入——自动严格自审直到产出**可提交的真提升方案**（或诚实报告无提升），最终**等你指令丝滑一键提交**。

---

## 核心架构：三权分立 + 5 外部 Skill 协同

<div align="center">
  <img src="assets/architecture.svg" alt="agy2cdx Three-Branch Autonomous Kaggle Architecture" width="100%" />
</div>

### 无缝编排的 5 个外部 Skill（零重复造轮子）

| 角色 | 外部 Skill | 仓库 | 在流程中的作用 |
| :--- | :--- | :--- | :--- |
| 公开区情报 | `nvidia-kaggle-skill` | `NVIDIA/nvidia-kaggle` | 赛题信息、公开 kernels/discussions 抓取、配额检查与 Code 赛题提交 |
| 历史经验库 | `kaggle-score-climb` | `changQiangXia/KExperienceSkill` | 通过 `scripts/consult_climb.py` 一键低摩擦参考：自动串联 `recommend.py`、264 场深案例、364 条 GM 断言与技法反例，自动注入等待期构思并在未查/卡分时温和提示（仅供启发与避坑，不强制生搬硬套） |
| 高速下载 | `kaggle-download-accelerator` | `changQiangXia/KAccelerator` | 比赛数据、公开 kernel 权重/OOF（`fetch_kernel_output_version.py`）高速拉取 |
| Kaggle 运维 | `agentic-kaggle-skill` | `changQiangXia/KSkills` | Classic CSV vs Code（Notebook 离线重跑）规范与打包 |
| 混合算力 | `hybrid-compute-autodl-colab` | `changQiangXia/AgyColabAutodl` | AutoDL 保持无卡模式省钱，单卡零训练 OOF 重构与推理分流到 Colab Ultra（`L4`/`T4`）并自动释放 |

---

## 核心硬护栏一览

1. **没指令绝不交，下发额度可免确认过夜自动 Commit + Scoring**：
   - **Codex 层**：`dispatch_codex.sh` 与 `audit_codex.sh` 物理清空 `KAGGLE_API_TOKEN`、`KAGGLE_KEY`、`KAGGLE_USERNAME`、`KAGGLE_CONFIG_DIR`，并在临时 `PATH` 拦截 `kaggle submit/push/create/version`。
   - **默认严格弹窗**：未授权时，`hooks/pre_tool_guard.py` 对所有提交/推送/上传入口一律返回 **`force_ask`**（无视 Always-Allow 缓存），绝不偷交。
   - **睡前下发限额免确认（`submit_lease.py` + `PreToolUse`/`PostToolUse` 完工扣减令牌）**：当你在聊天里明确下发额度（如 *“给你 2 次 commit 机会，成功 finish 才算 1 次”* 或 *“今晚给你 3 次提交额度，允许 commit 和 commit 成功后自动提交 scoring，不用我点确认”*）或手动运行 `submit_lease.py --grant --max-submits 3`，钩子全程**免点击放行**；**严格按「成功 finish（`COMPLETE`）才扣 1 次」结算**——如果 commit 失败报错，可直接修改代码再推，**不消耗 commit 或 scoring 次数**（`PostToolUse` 自动退还，或通过 `submit_lease.py --check-kaggle-status` 按 Kaggle 真实状态结算）；**默认到期时间严格对齐最近的北京时间早上 08:00（UTC 00:00，即 Kaggle 每日额度刷新点，如凌晨 2 点授权则自动 6 小时后到期）**，用满或一到早 8 点立刻自动锁回 `force_ask`，且同一句用户指令按 SHA-256 防重放，模型绝不能私自续期！
2. **杜绝“谎报军情”与偷懒停机**：
   - `hooks/pre_tool_guard.py` 禁止 AGY 直接篡改已封存的 `locked/*` 以及机器账本 `registry/*.jsonl`、`state/loop_state.json`（`deny`）。
   - `hooks/pre_invocation_sober_anchor.py`（`PreInvocation` 钩子）+ `evaluate.py` 确定性冷静定级：专治 **“小涨一点就吹成突破 / 对线上 LB 盲目自信”**，同时**绝不用死板百分比贬低后期小幅真提升**——按统计确定性（保守下界 `ci_low` 紧致度 + 赢折率）与所处阶段定性分级（认可后期/激烈赛程中高确定性小幅提优的累积价值，但严守证据边界、彻底禁止未验证就吹“突破”或预测具体线上 LB 分数）；每回合开头自动注入真实命中率与历史 CV-LB 分差波动（`gap_std`），并在本地涨幅小于历史分差波动或探针不足 3 次时客观提示单次线上不确定性。
   - `hooks/stop_graduation_gate.py` 在活跃赛题会话中，未通过毕业门槛（或诚实预算熔断）并经由 `render_report.py` 输出机器原表前，驳回 AGY 提前停机。
3. **少造轮子 + 边缘效应精细模式 + 不劣化与微创手术门禁 + 防过拟合四段验证 + 10% 锁箱**：
   - 公开 notebook 去标题逐 cell 盲审分级（`TIER_A/B/C`），先 **0 改动精准复现** 强底座并缓存真实本地 OOF（优先利用公开权重零训练重构）；严禁对无 OOF 黑盒调参。
   - **强底座边缘效应精细模式、“原封不动明哲保身”与“化繁为简胜出（Karpathy Simplicity Win）”**：优先把已有成熟做法打磨得更细腻，避免造轮子与弄巧成拙；以**定性克制**代替死板卡行数（禁顺手重构无关代码、禁打包无关改动、后处理阶段硬拦暗改随机种子/折划分/超参）；异常暴涨红队复查线收紧至 **`0.5%`**、折胜率提高至 **`≥ 80%`**；哪怕 `+0.0001` 的微小真提升也珍惜并逐步锁定，**改不好则自动回退丢弃、100% 保留原底座原貌**；同时支持 `--simplification-mode`（`VERIFIED_SIMPLIFY`）——删掉多余步骤/复杂度且分数持平不劣化，直接判定为胜出，降低过拟合与超时风险！
   - **全中文、少黑话终审提交审批单（`render_report.py`）**：机器直接从账本生成人话中文战报（直观列清分数变化、各折是否掉分、改动占比与改对率、留存样本终审、红队挑错、耗时与 `< 1 MB` 体检、全部被拒流水账），15 秒看完直接拍板。
   - **不劣化硬门禁（每轮强制）**：严禁“拆东墙补西墙”——同时卡死 **最差折不劣化（`worst_fold_delta`）**、**5 分位预测切片不劣化（`Q1..Q5`）** 与 **Bootstrap 下行风险上限（`p_degrade ≤ 2.5%`）**；若某改动均值涨但局部劣化，强制凸阻尼衰减或回滚。
   - **微创手术门禁（`--surgical-mode`）**：自加模块与冲突行后处理必须克制、细腻、单变量——只动极少数高置信冲突行（默认 `modification_rate ≤ 5%`、外科胜率 `surgical_precision ≥ 70%`、Test/OOF 触发比例一致），**宁可少翻绝不误伤**。
   - 剥离所有公开魔法常数，所有参数走 **粗扫 → Nested CV 精搜 → ±5%/±10% 平台期与跨折方差检 → Leave-One-Out 消融** + Paired Bootstrap 95% CI（含 `--looks` Bonferroni 校正）+ 样本量 `≥ 5000` 自动切出 **10% 只读终审锁箱（Lockbox，毕业前仅开箱一次）**。
4. **线上探针定性参考标尺（`lb_ruler.py`，定性而不硬拟合）**：
   - 当已积累 `≥ 3` 次用户批准的线上提交 LB 记录后，不搞脆弱的定量回归或硬拟合权重，而是将其作为**定性探针**自动归纳四项实战规律：① 本地与线上方向一致度评级（高度一致 / 大体一致 / 存在分歧）；② 与历史线上最同频的**重点参考折（`watch_folds`）**；③ 本地与线上分差走势（稳定 vs 扩大预警）；④ 哪类改动历史上线上真有效、哪类易翻车；
   - 后续评估自动盯着 `watch_folds` 不掉分，并在中文审批单里给出直白的定性参考结论。
5. **提交防超时、`< 1 MB` 代码体积、混沌压测与权重清单锁（`runtime_budget_check.py` + `kernel_chaos_test.py` + `manifest_lock.py`）**：
   - **Kaggle 官方 `< 1 MB` 代码硬红线**：制作候选提交内核时严禁把权重、大字典/查表或 Notebook 输出塞进代码里（产物一律外挂私有 Kaggle Dataset 并清空 cell outputs），任何文件或 `submission_kernel/` 总大小 `≥ 1,048,576 bytes` 直接在毕业门禁与 `submit_kaggle.sh` 双重拦截；
   - **私有 Dataset SHA-256 产物清单锁（`manifest_lock.py`）**：生成 `< 2 KB` 的 `artifact_manifest.json` + 启动自检助手 `_verify_manifest.py`，彻底杜绝“改了本地权重忘了更新 Kaggle Dataset 版本、线上静默跑旧权重”的灾难；
   - **真机混沌压测与打包一致性（`kernel_chaos_test.py`）**：真机离线跑一遍 `submission_kernel/`，① 验证打包输出与 `best/test_pred.npy` 误差 `< 1e-5`，② 自动注入全 NaN、未见类别、极端值、乱序 ID 并放大 3× 压测，同时监控峰值 RAM，专治 `Submission Scoring Error`；
   - **耗时推演与陷阱扫描（`runtime_budget_check.py`）**：保守推演隐藏测试集耗时强制 `≤ 70%` 安全线，静态拦截离线联网、`while True`、`.iterrows()` 与缺失 `torch.no_grad()`；
   - **DeepSeek Flash max 实机解析加固与 10 秒冒烟脚本（`extract_codex_json.py` + `smoke_test_codex_live.sh`）**：自动剥离 `<think>/<reasoning>` 思考块并按 Schema 反向精准提取 JSON，开打前 10 秒一键验通本机 `codex` CLI 与 DeepSeek Flash 实机链路。
6. **擂台赛择优（至少 `3x` 选 `x`）、极简门禁与记忆防退化体系（v3 升级）**：
   - **擂台赛铁律（`arena_select.py`）+ 提交前全链路固定种子 A/B（`fixed_seed_ab.py`）**：凡是孵化 `x` 个候选（初始化加 `--target-candidates x`），强制至少孵化 **`3x` 个彼此不同且过基础核验的参赛候选**（自动拦截克隆凑数），先按“与基线独立对比 + 防退化 + 平台期 + Bonferroni 多重检验”做无顺序偏差初筛，再在 Search OOF 上两两循环捉对厮杀（10% 锁箱全程不动防泄漏），挑出前 `x` 强（当 `x ≥ 2` 且强弱在伯仲之间时优先保留差异化路线防同质化，宁缺毋滥绝不用次品凑数）；**有条件时在选定 commit 候选前，本地必跑完整端到端全链路的固定种子 A/B（`fixed_seed_ab.py`）**，同随机种子下验证全链路 B 实打实打赢 A 且与模块化结果一致，未通过则直接从擂台和提交环节硬拦截（算力真不具备则走 `--skip-unavailable` 在审批单里诚实写明原因）。
   - **长等待期并行构思与备料（`brainstorm_codex.sh` + `wait_time_parallel_protocol.md`）**：跑数小时训练 / Colab 推理 / Kaggle 云端 commit 时**绝不干等**——异步挂起后，AGY 立即在零 GPU/零目录冲突前提下与 Codex（只读模式）并行做 Search OOF 错例诊断、盲审剩余公开区笔记本、调用 `brainstorm_codex.sh` 产出 3–5 条与后台任务正交且不踩黑名单的下一轮假设（自动输出中文清单 `state/parallel_ideas_latest.md`）、提前写好并跑前防泄漏审过下一批 `tasks/*_spec.md`（若长任务在 Colab/Kaggle 跑且 AutoDL CPU 空闲，甚至可直接并行跑纯 CPU 擂台候选），备齐后干净挂起等任务唤醒。
   - **极简统一入口（`gate_exp.py`）+ AST 结构去重 + 残差方向诊断 + `source_sha256` 源码防漂移 + 原子写盘**：日常单轮迭代一条命令串联范围守卫 + 验真 + 评估 + 每 5 轮自动刷新上下文交接快照（`state/handoff_snapshot.md`）；支持跑前 AST 结构哈希去重（`--check-ast-only`，忽略注释/空行/docstring 变动，0 算力拦下重复代码）；自动计算**仅辅助诊断、绝不修改官方指标**的 Search OOF 残差高估/低估与高低尾偏差并注入 Codex 记忆与中文审批单；全链路 JSON 写入升级原子替换（`tmp -> os.replace` 防断电/OOM 坏账本），`fixed_seed_ab.py` 支持校验 `source_sha256` 杜绝评估后暗改代码，且 Codex 强制走 `> run.log 2>&1` 防刷屏污染上下文。
   - **轻量纯 CPU 并发擂台孵化器（`parallel_cpu_arena.py`）+ 4 视角软引导**：支持在过夜/后处理阶段启动 **2–3 个纯 CPU 异步并发 Worker**（硬限上限 3、强制 `CUDA_VISIBLE_DEVICES=""` 绝不抢卡），各波次动态共享最新全局 `best` 底座并通过原子锁无竞态入账，搭配 4 个柔性探索视角（精细打磨 `refine` / 换思路表征 `reframe` / 化繁为简 `simplify` / 质疑前提 `question_assumption`，按瓶颈自选绝不死板轮询），加速孵化 `3x -> x` 擂台候选池！
   - **谱系防钻牛角尖 + 搁置分支回溯 + 精准记忆注入（`handoff_snapshot.py`）**：记录每轮 `parent_exp_id` 与 `action_tag`，连续 3 轮同类型失败给出温和转向提醒（不硬卡死）；支持搁置分支归档回溯；每次派发 Codex 自动注入“父节点 + 兄弟尝试 + 定性标尺 + 负向踩坑黑名单（`registry/lessons_negative.md`）”。
   - **可选业务切片守卫 + Phase 0 辅助数据盘点 + 跑前防泄漏门禁**：按需支持 `slice_cols`（对应可选 `watch_slices` 重点业务切片，无则自动跳过）；Phase 0 跑 `data_inventory.py` 防止漏看比赛附带辅助表；仅在触及特征/训练管线时启用 `audit_codex.sh --mode pre_exec_leakage` 在烧卡前提前抓泄漏（纯后处理零额外步骤）。
7. **AutoDL 共享隧道保护与防 TCP 队头阻塞（优先通道分离满速，绝不削弱 `KAccelerator`）**：
   - **优先控制面/数据面分离（满血不限速）**：大文件下载优先走 `--bypass-proxy`（直连 / 国内镜像 / 签名直链）或独立 `AGY2CDX_DATA_PROXY`，此时 `kaggle-download-accelerator` 与 `safe_download.sh` **完全不限速（最高 16 并发）**；`PreToolUse` 绝不误杀 `KAccelerator` 脚本与普通单流下载；
   - **仅在被迫共用 AGY 隧道时温和留余量**：`safe_download.sh` 启用单任务串行锁、默认 `40M` / `≤ 8` 连接与静音日志（留出 20%~30% 控制面缓冲）；`PreToolUse` 仅硬拦真正会瞬间憋死隧道的极端多流风暴（共享隧道开 `HF_HUB_ENABLE_HF_TRANSFER=1`、无限速 `aria2c -x 12+`、`xargs -P 6+` 爬虫风暴、多路后台并发大下载）；超大权重推理优先分流 Colab Ultra 仅回传轻量 `.npy`。
8. **可迁移 `tricks_vault/`（纯净空库起步）**：
   - 零预置水货模块；只有实战跑出真提升、通过平台期检验与 Codex 红队 `AUDIT_PASS` 的 trick，才能经由 `scripts/promote_trick.py` 沉淀入库（只存搜索空间，不存死参数），供未来新比赛反复复用。

---

## AutoDL 快速部署（3 条命令）

```bash
# 1. 在 AutoDL 拉取仓库并安装为 AGY 全局 Skill
git clone https://github.com/changQiangXia/agy2cdx.git /root/autodl-tmp/agy2cdx
cd /root/autodl-tmp/agy2cdx
bash scripts/install_skill.sh

# 2. 一键挂载 AGY 硬护栏（PreToolUse 防私交/防篡改 + Stop 防偷懒）
bash scripts/install_guards.sh
# 如需查看状态或卸载：
# bash scripts/install_guards.sh --status
# bash scripts/install_guards.sh --uninstall

# 3. 探测环境与 5 个外部 Skill，并用 10 秒实机冒烟验通 Codex (DeepSeek Flash max)
bash scripts/preflight_autodl.sh
bash scripts/smoke_test_codex_live.sh
```

> 可选：如需自定义 Codex 参数或开启 AutoDL 学术加速，复制 `config/codex.env.example` 为 `config/codex.env` 后修改即可。

---

## 日常使用姿势

在 AGY 中直接下达比赛任务即可，例如：
> “用 `agy2cdx` skill 启动 Kaggle 比赛 `<competition-slug>`，工作目录放到 `/root/autodl-tmp/competitions/<slug>`。严格执行去标题盲审公开区、零训练优先重构 OOF、Nested CV 后处理寻优与红队自审，达标后停下来贴机器战报等我指令，未经允许严禁提交。”

等你收到机器直出的《终审提交审批单》并满意后：
- 直接回复：**“可以，提交吧。”** → AGY 调 `submit_kaggle.sh`，弹窗 `force_ask` 点一下允许，丝滑完成提交与锚点登记。
- Kaggle 出 LB 分后回复：**“刚才那次 LB 是 0.8421，录进去查一下 CV-LB 一致性。”** → AGY 调 `cv_lb_check.py` 自动校准（一旦发现 CV 涨 LB 跌立即触发 `CV_BROKEN` 冻结排查）。

---

## 本地自动化自检

运行端到端验证测试套件（覆盖 Hook 拦截、凭证隔离、尖峰过拟合拦截、推理一致性抓 Bug、10% Lockbox 验真、毕业门槛、机器战报与 Trick 沉淀）：

```bash
python3 tests/test_e2e_pipeline.py
```
