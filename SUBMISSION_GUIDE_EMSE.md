# 投稿指南与修改说明：*Empirical Software Engineering* (EMSE)

## 一、推荐非 OA（零费用）目标期刊对比与选定

结合论文“大规模实证软件工程研究（126,027 条 LLM 判决日志：123,131 主实验 + 2,896 专项消融 + 合约聚类统计检验 + 复现包）”的定位及您“**非 OA、不花钱**”的要求，本次选用 **Springer Nature 旗下 *Empirical Software Engineering* (EMSE)** 官方 `sn-jnl` 模板呈现。

| 期刊名称 | 出版商 | 级别 | 出版模式与费用 | LaTeX 模板 | 匹配度亮点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ***Empirical Software Engineering* (EMSE)**（本次选用） | Springer Nature | CCF B / 中科院 2 区 | **混合期刊：选传统订阅（Subscription）路径完全免费（\$0 APC、\$0 版面费、\$0 彩图费）** | `sn-jnl` (`sn-mathphys-ay`) | **高度契合**：本文直接承接的基准数据集论文 Salzano et al. (2026) 即发表于 EMSE；专注大规模实证软件工程，无硬性页数上限。 |
| *Journal of Systems and Software* (JSS) | Elsevier | CCF B / 中科院 2 区 | 混合期刊：选 Subscription 免费（\$0） | `elsarticle` | 原初稿所用模板；须额外提交 3–5 条 Highlights（每条 ≤85 字符含空格）。 |
| *Information and Software Technology* (IST) | Elsevier | CCF B / 中科院 2 区 | 混合期刊：选 Subscription 免费（\$0） | `elsarticle` | 同样偏重实证研究，强制要求 Structured Abstract + Highlights（≤85 字符）。 |
| *Automated Software Engineering* (ASE Journal) | Springer Nature | CCF B / 中科院 2–3 区 | 混合期刊：选 Subscription 免费（\$0） | `sn-jnl` | 偏重自动化软件分析与工具工程，同样适配 `sn-jnl` 模板。 |

---

## 二、EMSE 特殊投稿要求核查清单

1. **零费用确认（务必避坑）**：在 Springer Editorial Manager 投稿系统及录用后的版权流程中，出版模式务必选择 **Traditional Publishing / Subscription（传统订阅模式）**，**切勿勾选 Open Choice / Gold Open Access**，即可保证 \$0 费用（无投稿费、无审稿费、无版面费、无彩图费）。
2. **官方 LaTeX 模板与扁平目录上传**：
   * 本项目 `main.tex` 采用 Springer Nature 官方 `\documentclass[pdflatex,sn-mathphys-ay]{sn-jnl}`（EMSE 标准 **Author–Year 作者-年份**引用格式）。
   * **编译方式**：在 Overleaf 新建空白项目或打开官方 “Springer Nature LaTeX Template”，将本目录中的 `main.tex`、`references.bib` 及 6 个 `fig*.pdf` 文件直接拖入**根目录**（无需子文件夹）即可直接编译。若本地编译，请从 Springer Nature 官网下载 `sn-jnl.cls` 与 `sn-mathphys-ay.bst` 放入本目录根目录。
   * Editorial Manager 上传源文件时要求**扁平目录（Flat Directory）**，本目录已严格将全部图文件与 `.bib` 置于根目录。
3. **Structured Abstract（结构化摘要）**：EMSE 强调实证报告规范，已在 `main.tex` 中将摘要改写为标准五段式结构化摘要：**Context / Objective / Method / Results / Conclusions**（约 250 词，满足 Editorial Manager 摘要框字数限制）。
4. **审稿模式与作者署名**：
   * EMSE 默认为**单盲审稿（Single-Blind）**，稿件保留作者姓名与单位。
   * 已将 **Deguang Wang** 设为第一作者，并通过 Springer Nature 规范命令 `\author*[1]{\fnm{Xinyan} \sur{Ma}}\email{max1nyan@163.com}` 将 **Xinyan Ma** 设为通讯作者；无基金资助已按 Springer 官方标准措辞写入 `Funding` 声明。
5. **Open Science 与复现包政策（EMSE 重点关注）**：
   * EMSE 强烈要求提供公开或可供审稿访问的数据与代码复现包（Replication Package，建议上传至 **Zenodo** 获取永久 DOI，或附 GitHub 仓库链接）。
   * `main.tex` 已在文末按 Springer Nature 规范添加完整的 `\section*{Declarations}`（包含 Funding、Conflict of interest、Ethics approval、Consent for publication、Data availability、Code availability、Author contributions，并修正了原评阅意见中的 CRediT 计数错误）。

---

## 三、本次修改清单（对照评阅意见 + 深度审计发现）

### 1. 图表全面升级（6 张矢量 PDF + 300 DPI PNG）
* **Fig. 1 (`fig1_pipeline.pdf`)**：重构整体系统架构图，大幅提高字号清晰度、理顺零样本路径（Part I）与可选混合路径（Part II）的跨区箭头与标签，零重叠。
* **Fig. 2 (`fig2_cascade_degradation.pdf`)**：优化配色、标注与图例排版，精确还原高 CC 合同下 `DeepSeek-V3`（MAE=0.073）与 `GPT-OSS-20B`（$n=116$ 预算子集，MAE=0.048）的单调衰减曲线与朴素独立性坍塌对照。
* **Fig. 3 (`fig3_slicing_gains.pdf`)**：升级为**双子图**：(a) Full vs. AST-Slice $F_1$ 分组柱状图，(b) **新增 95% 合约聚类 Bootstrap 置信区间森林图**，直观展示 5/7 显著模型（Holm-$p < 0.0014$）与 2 个不显著模型及 Prompt Token 节省比例。
* **Fig. 4 (`fig4_error_correlation.pdf`)**：升级为**三子图**：(a) $D_{\mathrm{cal}}$ 与 (b) $D_{\mathrm{test}}$ 6×6 热力图（黑框高亮同模型对角线、青色虚线框高亮本文 Pareto 组合 `Llama-4 + Mistral-5`），并**(c) 新增 Calibration-to-Test 迁移散点图**（$r_{\text{15-pair}} = 0.9954$），兼顾直观对比与版面清爽。
* **Fig. 5 (`fig5_pareto_hybrid.pdf`)**：(a) 补全全部 15 对跨模型族组合点位，突出高 $F_1 > 0.60$ Pareto 前沿及本文 `Llama-4 + Mistral-5` 相对 `Mistral-5 ×2` 的成本与 FPR 优势；(b) 将 Clean LOCO 未见类别迁移由文本框升级为**嵌入式柱状子图**。
* **Fig. 6 (`fig6_per_category.pdf`)**：重绘按局部语义增益到跨函数负边界排序的对比柱状图，清晰标示 `time_manipulation` 过程内切片负边界。

### 2. 表格全面加粗规范（正文 7 张表 + 附录 4 张表）
* **Tables 1–7 与 Appendix Tables A.1, C.1–C.3**：所有**本文提出的方法/模式**（AST-Slice、Llama-4+Mistral-5 Pareto 级联、Selective RF-Conf→LLM、Early-Reject Hybrid、Hybrid RF+Sliced-LLM、Complete AST Slice）均已加粗；每个指标列/分区中的**最优数值均已加粗**（Table 3 中与最优统计持平的 Pareto 优解同时加下划线并在表注说明）。
* **二轮精修新增核心表与理论**：新增 **Model Specification & Reasoning-Token Telemetry 表**（Table 1，完整披露 8 个模型精确 API 标识、端点、执行日期与 `Mistral-5-Nano`/`GPT-OSS-20B` 隐式 `reasoning_tokens` 遥测）、**Proposition 1 闭式基率反超临界条件 $\pi^*$**（Eq. 4，统一低基率反超 +4.42 pp、主集持平与 $D_{\mathrm{ext}}$ 退化），以及 **Appendix C**（分层多模型回归与 VIF、严格 $D_{\mathrm{test}}^{\mathrm{cg}}$ 全 6 类 DASP 分项、Selective 路由带宽敏感性曲线）。

### 3. 参考文献全面更新（近 2 年占比 64%）
* 共 **25 篇**全部经核实的真实文献，其中 **2024–2026 年文献占 16 篇（64%）**：新增 FORGE (ICSE 2026)、Smart-LLaMA-DPO (ISSTA 2025)、PropertyGPT (NDSS 2025)、Access Control Benchmark (ASE 2025)、IRIS (ICLR 2025)、RouteLLM (ICLR 2025)、SmartInv (IEEE S&P 2024)、FuzzSlice (ICSE 2024)、FrugalGPT (TMLR 2024)，并修正了 LLM-SmartAudit（IEEE TSE 2025, Vol. 51）与 LLM4SA（ACM TKDD 2024, Vol. 18）的正式发表出处与 DOI。
* 其余 **9 篇**严格限定为**鼻祖级奠基概念**（Weiser 1984 Program Slicing、Heckman & Williams 2011 AWI、Luu et al. 2016 Oyente、Li et al. 2018 VulDeePecker、Wang et al. 2023 Self-Consistency）或**本文实验直接调用的工具/基线**（Slither 2019、SmartCheck 2018、Conkas 2021、GPTLens 2023）；移除了 7 篇过时的非奠基旧文献。

### 4. 评阅意见采纳与纠错处理
* **已采纳修改**：
  * Section 5.1 明确重构为**三层划分体系**（Tier 1 告警分层 / Tier 2 未见合约子集 / Tier 3 严格零重叠合约分组）；Section 6.3 与 Table 2 同步报告 $D_{\mathrm{test}}^{\mathrm{cg}}$ 严格划分对比（`0.6278 vs. 0.6344, clustered p = 0.405`）。
  * Section 1 与 Section 3 清晰前置声明 Eq.(2) 作为**定性机制透镜**而非精确预测工具（避免在 Background 提前剧透 Section 6.1 数值）。
  * Section 6.4 深化 `time_manipulation` 负边界机制解释，直接将其与原型 `1-hop callees` 钩子 0 命中导致的**过程内（intra-procedural）切片边界**关联；同时紧邻 Table 4 明确点出 $D_{\mathrm{ext}}$ 的 semi-oracle 与正负样本不对称定位属性。
  * Section 7 全面补强：新增**基于真实标签 `label` 去重的部署/构念效度披露**、**原 $D_{\mathrm{cal}}$ 选型与 $D_{\mathrm{test}}^{\mathrm{cg}}$ 至少 636 合约重叠的透明说明**、**RQ1 `GPT-OSS-20B` $n=116$ 预算子集与 `< 2 pp` 多种子方差谨慎解读（点明 `+1.82 pp`）**，以及**现代 Solidity ($\ge 0.8.0$) 跨文件代理、内置溢出检查与跨文件继承三大具体挑战**。
  * Appendix B 补全 `{target_line}`（支持单行或起止行区间）、`{vuln_type}`、`{criterion}`、`{code}` 占位符规范。
* **已主动拦截的评阅意见错误/幻觉（未引入正文）**：
  * **拒绝**原评阅意见范式重构 #3 中凭空捏造的 `in the constructor` 与 `(setIcoPeriod, pauseIco, resumeIco)` 函数名；
  * **拒绝**将 `D_test` 误标为 `calibration split`、在 Table 2 强加不存在的 Calibration/Dcg-test 独立行；
  * **拒绝**编造“GPTLens 与切片输入格式不兼容”的虚假理由（改以真实的 Token 预算限制解释）；
  * **拒绝**未经证实的“无 system prompt”断言及违背去重上限的 `0.5.x: 2 合约/142 告警` 示例。

---

## 四、投稿前确认状态

所有 `% TODO [Author]` 均已填齐定稿：
* 第一作者：`Deguang Wang`；通讯作者：`Xinyan Ma`（`max1nyan@163.com`）
* 基金声明：已按 Springer Nature 官方无基金标准措辞写入
* 复现包链接：已写入 `https://github.com/xinyanm718-svg/smart-contract-alert-triage`（录用后同步归档至 Zenodo 生成永久 DOI）
* 署名合规核查提示：二轮审稿特别提醒请确认“导师（Deguang Wang）一作、学生（Xinyan Ma，承担 8/11 项 CRediT 工作）二作兼通讯”既符合本校学位成果认定规定，也能回应 COPE/Springer Nature 关于初稿与实验主导者排序的一致性核查。
