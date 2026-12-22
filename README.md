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
| 历史经验库 | `kaggle-score-climb` | `changQiangXia/KExperienceSkill` | 264 场历史类比检索、GM 断言、LB 噪声估计、CSV 体检 |
| 高速下载 | `kaggle-download-accelerator` | `changQiangXia/KAccelerator` | 比赛数据、公开 kernel 权重/OOF（`fetch_kernel_output_version.py`）高速拉取 |
| Kaggle 运维 | `agentic-kaggle-skill` | `changQiangXia/KSkills` | Classic CSV vs Code（Notebook 离线重跑）规范与打包 |
| 混合算力 | `hybrid-compute-autodl-colab` | `changQiangXia/AgyColabAutodl` | AutoDL 保持无卡模式省钱，单卡零训练 OOF 重构与推理分流到 Colab Ultra（`L4`/`T4`）并自动释放 |

---

## 核心硬护栏一览

1. **没指令绝不交，有指令丝滑交**：
   - **Codex 层**：`dispatch_codex.sh` 与 `audit_codex.sh` 物理清空 `KAGGLE_API_TOKEN`、`KAGGLE_KEY`、`KAGGLE_USERNAME`、`KAGGLE_CONFIG_DIR`，并在临时 `PATH` 拦截 `kaggle submit/push/create/version`。
   - **AGY 层**：`hooks/pre_tool_guard.py` 对所有提交/推送/上传入口（`kaggle competitions submit`、`kaggle kernels push`、`submit_kernel.py`、`upload_dataset.py`、`submit_kaggle.sh`）强制返回 **`force_ask`**（无视 Always-Allow 缓存）。等你发指令提交时，AGY 调用 `submit_kaggle.sh`（自动识别 Classic CSV / Code 赛题），点一次确认即丝滑提交并登记 LB 锚点。
2. **杜绝“谎报军情”与偷懒停机**：
   - `hooks/pre_tool_guard.py` 禁止 AGY 直接篡改已封存的 `locked/*` 以及机器账本 `registry/*.jsonl`、`state/loop_state.json`（`deny`）。
   - `hooks/stop_graduation_gate.py` 在活跃赛题会话中，未通过 6 条毕业门槛（或诚实预算熔断）并经由 `render_report.py` 输出机器原表前，驳回 AGY 提前停机。
3. **少造轮子 + 边缘效应精细模式 + 不劣化与微创手术门禁 + 防过拟合四段验证 + 10% 锁箱**：
   - 公开 notebook 去标题逐 cell 盲审分级（`TIER_A/B/C`），先 **0 改动精准复现** 强底座并缓存真实本地 OOF（优先利用公开权重零训练重构）；严禁对无 OOF 黑盒调参。
   - **强底座边缘效应精细模式与“原封不动明哲保身”原则**：优先把已有成熟做法打磨得更细腻，避免造轮子与弄巧成拙；以**定性克制**代替死板卡行数（禁顺手重构无关代码、禁打包无关改动、后处理阶段硬拦暗改随机种子/折划分/超参）；异常暴涨红队复查线收紧至 **`0.5%`**、折胜率提高至 **`≥ 80%`**；哪怕 `+0.0001` 的微小真提升也珍惜并逐步锁定，**但只要改不好（哪怕在最后 10% 留存样本终审才翻车），系统自动回退丢弃、100% 保留原强底座原貌**。
   - **全中文、少黑话终审提交审批单（`render_report.py`）**：机器直接从账本生成人话中文战报（直观列清分数变化、各折是否掉分、改动占比与改对率、留存样本终审、红队挑错、耗时与 `< 1 MB` 体检、全部被拒流水账），15 秒看完直接拍板。
   - **不劣化硬门禁（每轮强制）**：严禁“拆东墙补西墙”——同时卡死 **最差折不劣化（`worst_fold_delta`）**、**5 分位预测切片不劣化（`Q1..Q5`）** 与 **Bootstrap 下行风险上限（`p_degrade ≤ 2.5%`）**；若某改动均值涨但局部劣化，强制凸阻尼衰减或回滚。
   - **微创手术门禁（`--surgical-mode`）**：自加模块与冲突行后处理必须克制、细腻、单变量——只动极少数高置信冲突行（默认 `modification_rate ≤ 5%`、外科胜率 `surgical_precision ≥ 70%`、Test/OOF 触发比例一致），**宁可少翻绝不误伤**。
   - 剥离所有公开魔法常数，所有参数走 **粗扫 → Nested CV 精搜 → ±5%/±10% 平台期与跨折方差检 → Leave-One-Out 消融** + Paired Bootstrap 95% CI（含 `--looks` Bonferroni 校正）+ 样本量 `≥ 5000` 自动切出 **10% 只读终审锁箱（Lockbox，毕业前仅开箱一次）**。
4. **线上探针紧致本地标尺（`lb_ruler.py`）**：
   - 当已积累 `≥ 3` 次用户批准的线上提交 LB 记录后，将其视为探针，严格通过 **Leave-One-Probe-Out (LOPO) 交叉验证**（对比 `uniform_oof`、`mean_fold`、方差惩罚 LCB、对抗验证密度加权与强 L2 正则化分折加权，防反过拟合探针）在本地校准出最紧致的标尺 `state/lb_ruler.json` 与线上迁移噪声门槛 `min_transferable_cv_gain`；
   - 校准生效后，`evaluate.py` 强制**双标尺一致门禁**——候选模型必须同时在主 CV 与紧致标尺上提升，尽可能保证本地提升能真实转化为线上提分。
5. **提交防超时、`< 1 MB` 代码体积、混沌压测与权重清单锁（`runtime_budget_check.py` + `kernel_chaos_test.py` + `manifest_lock.py`）**：
   - **Kaggle 官方 `< 1 MB` 代码硬红线**：制作候选提交内核时严禁把权重、大字典/查表或 Notebook 输出塞进代码里（产物一律外挂私有 Kaggle Dataset 并清空 cell outputs），任何文件或 `submission_kernel/` 总大小 `≥ 1,048,576 bytes` 直接在毕业门禁与 `submit_kaggle.sh` 双重拦截；
   - **私有 Dataset SHA-256 产物清单锁（`manifest_lock.py`）**：生成 `< 2 KB` 的 `artifact_manifest.json` + 启动自检助手 `_verify_manifest.py`，彻底杜绝“改了本地权重忘了更新 Kaggle Dataset 版本、线上静默跑旧权重”的灾难；
   - **真机混沌压测与打包一致性（`kernel_chaos_test.py`）**：真机离线跑一遍 `submission_kernel/`，① 验证打包输出与 `best/test_pred.npy` 误差 `< 1e-5`，② 自动注入全 NaN、未见类别、极端值、乱序 ID 并放大 3× 压测，同时监控峰值 RAM，专治 `Submission Scoring Error`；
   - **耗时推演与陷阱扫描（`runtime_budget_check.py`）**：保守推演隐藏测试集耗时强制 `≤ 70%` 安全线，静态拦截离线联网、`while True`、`.iterrows()` 与缺失 `torch.no_grad()`；
   - **DeepSeek Flash max 实机解析加固与 10 秒冒烟脚本（`extract_codex_json.py` + `smoke_test_codex_live.sh`）**：自动剥离 `<think>/<reasoning>` 思考块并按 Schema 反向精准提取 JSON，开打前 10 秒一键验通本机 `codex` CLI 与 DeepSeek Flash 实机链路。
6. **可迁移 `tricks_vault/`（纯净空库起步）**：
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
