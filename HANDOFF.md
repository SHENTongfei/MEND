# MEND 项目手稿交接文件（HANDOFF）

> 生成时间：2026-12-11 00:28 (GMT+8)
> 用途：说明所有手稿、数据、代码、图、审计文件在本地与云端的确切位置和作用。
> 当前状态：**全部声明填完、无 TO CONFIRM 占位符、gate PASS、可投稿**。

---

## 0. 一分钟速览

| 你要的东西 | 去哪里拿 |
|---|---|
| **投稿用正文 PDF（最新）** | 本地 `MEND_release\manuscript\MEND_manuscript.pdf`；云端 `https://github.com/SHENTongfei/MEND/blob/main/manuscript/MEND_manuscript.pdf` |
| **投稿用 Supplementary PDF（最新）** | 本地 `MEND_release\supplementary\supplementary.pdf`；云端同路径 `supplementary/` |
| 可编辑正文源（LaTeX） | `MEND_release\manuscript\main.tex` |
| 可编辑补充材料源 | `MEND_release\supplementary\supplementary.tex` |
| 工作稿（带全部审计痕迹） | `MEND_Biomedicines\main.tex` / `main.pdf` —— **改稿在这里改** |
| 中间数据 + 代码 + 图（供审稿） | GitHub 仓库 `SHENTongfei/MEND`（公开，无需权限） |
| 当前投稿目标期刊 | **MDPI Biology**（ISSN 2079-7737），已切换完毕 |

**当前 commit**：`7b342ee8`（2026-12-11 00:17:05 +0800），工作区干净。

---

## 1. 本地文件（Windows 机器）

工作区根目录：
`C:\Users\TS\WorkBuddy\2026-12-08-22-51-46\`

### 1.1 工作稿目录 `MEND_Biomedicines\`（编辑与编译的"主战场"）

| 文件 | 作用 |
|---|---|
| `main.tex`（84,989 B，12-11 00:16） | **正文唯一真源**。所有内容改动在这里做，改完编译出 main.pdf |
| `main.pdf`（8.68 MB，12-11 00:16） | 正文编译产物，26 页，含最新署名和全部声明 |
| `supplementary.tex`（19,690 B，12-10 19:02） | Supplementary 唯一真源，18 张表（S1–S20，编号有跳号因删过 S3/S4） |
| `supplementary.pdf`（159 KB，12-10 19:03） | 补充材料编译产物，7 页 |
| `references.bib`（63,307 B） | **参考文献数据库**，144 条左右；正文 `\cite{}` 全部指向这里的 key |
| `mdpi.cls` / `mdpi.bst` | MDPI 官方 LaTeX 模板类与参考文献样式（当前用 `[biology]` 选项） |
| `Definitions/journalnames.tex` | 期刊名/选项定义（含 biology、ISSN 2079-7737） |
| `gate_report.md` / `gate_report.json` | 最近一次 gate 检查结果（Overall: PASS，账本 251 句，0 FAIL） |
| `polish_ledger.json`（502 KB） | 逐句润色账本（251 句全量扫描，negative_hits=0） |
| `main.bbl` / `main.blg` | BibTeX 生成的参考文献渲染文件 / 日志 |
| `main.log` / `main.out` / `main.aux` | LaTeX 编译日志与辅助文件（0 Error） |
| `_execution_log.md` / `_lookback_receipts.md` | 项目执行记录与回看凭据 |
| `stage/` 子目录 | 大量中间脚本与审计材料（见 1.4） |
| `figures/` 子目录 | 所有图的源 PDF/PNG（Fig1–Fig9、FigS1） |

### 1.2 发布副本目录 `MEND_release\`（GitHub 仓库的本地克隆，投稿交付用）

| 文件 | 作用 |
|---|---|
| `manuscript\MEND_manuscript.pdf` | **投稿用正文 PDF**（与工作稿 main.pdf 字节一致） |
| `manuscript\main.tex` | 投稿用正文源（与工作稿 main.tex 字节一致） |
| `supplementary\supplementary.pdf` | 投稿用补充 PDF |
| `supplementary\supplementary.tex` | 投稿用补充源 |
| `data\intermediate\` （17 个文件） | 冻结中间结果：OOF 分数矩阵、baseline 套件、消融、融合、基因集比对等 |
| `data\processed\` （7 个 npz） | 处理后的供体矩阵（internal / ext1 / ext2 / JDM / atlas / transfer） |
| `code\` （22 个 py/txt） | 全套分析代码：build_dataset、trainer、interpret、figures、tables、stats_tests、run_all 等 |
| `figures\` （7 个 PDF） | 发表级矢量图 Fig4–Fig9 + FigS1 |
| `models\s123456_f0.pt` | 冻结模型权重样例 |
| `README.md` / `USAGE.md` / `DATA_SOURCES.md` / `COLOR_LEGEND.md` | 仓库说明、复现步骤、数据来源与致谢、配色图例 |

> **重要**：`MEND_release` 是 git 仓库（`origin = https://github.com/SHENTongfei/MEND.git`）。任何要同步到云端的改动，先在工作稿 `MEND_Biomedicines` 改好，再 `cp` 到 `MEND_release` 对应位置，`git add -A && git commit && git push`。

### 1.3 工作区根目录的其他文件

| 文件 | 作用 |
|---|---|
| `_final_figtext_Fig4~Fig9_*.txt`（6 个） | 各图的最终图注文字稿（定稿时抄进 main.tex 的 caption） |
| `_final_render\`（21 个 PNG） | 图的最终渲染预览（2x 分辨率，用于目视 QA） |
| `_xcheck_render\`（14 个 PNG） | 交叉核对用的渲染图 |
| `_number_token_scan.py` / `_number_token_candidates.txt` | 数字一致性扫描脚本与候选清单 |
| `_merge_reviews_tmp.py` / `diag_lines.py` / `diag_results.py` | 审稿意见合并与诊断脚本 |
| `.workbuddy\memory\2026-12-08.md`（47 KB） | 本项目跨会话工作日志（append-only，记录所有关键决策） |

### 1.4 `MEND_Biomedicines\stage\` 子目录（审计/脚本材料，摘要）

含 100+ 个 `.md/.py/.json`：学术审计（academic_audit_*）、常识边界核查（commonsense_*）、数字核对（number_check_*）、图注案卷（caption_dossier.md）、五方对齐（fiveway_alignment.md）、润色报告（polish_*）、各类备份（`main.tex.bak_*`）、python 工具脚本等。**这些是过程材料，不是交付物**，投稿不要用。

---

## 2. 云端文件（GitHub）

仓库：**https://github.com/SHENTongfei/MEND**（公开，无需申请权限）
当前分支：`main`，最新 commit `7b342ee8`（2026-12-11 00:17 +0800）。

云端目录结构与本地 `MEND_release\` **完全一致**（git 工作区干净、已同步），共 56 个文件：

| 云端路径 | 作用 |
|---|---|
| `/manuscript/MEND_manuscript.pdf` | 投稿正文 PDF（Data Availability 中引用的 GitHub 链接指向此仓库） |
| `/manuscript/main.tex` | 正文 LaTeX 源 |
| `/supplementary/supplementary.pdf` + `.tex` | 补充材料 PDF 与源 |
| `/data/intermediate/*.json,*.csv`（17 个） | **手稿 Data Availability 声明中明确写明的"generated during this study"中间数据**——已全部上传 |
| `/data/processed/*.npz`（7 个） | 处理后的供体表达矩阵 |
| `/code/*` | 可复现分析代码（Data Availability 里的 "analysis scripts" 即指此） |
| `/figures/*` | 发表级矢量图 |
| `/models/s123456_f0.pt` | 冻结模型样例权重 |
| `/README.md` 等 4 个 md | 仓库说明与复现指南 |

**注意**：README.md 里的标题和一句话简介仍写着旧版措辞（"testable mechanistic hypotheses" 和 "Myositis Endotyping via Neural Discrimination"），与当前手稿标题（"testable mechanistic leads" / "multi-input network decoder"）不同。这不影响投稿（审稿人看的是 manuscript/ 下的 PDF），但若要仓库与手稿完全一致，下次可顺手更新 README。

---

## 2.5 作者详细信息（含全部邮箱）

> 这一节汇总所有作者的署名顺序、头衔、角色、单位和邮箱，供投稿系统填表、邮件联系、证明作者贡献时使用。
> **邮箱一览**（6 位全部）：
> - Tongfei Shen: `timshen2-c@my.cityu.edu.hk`
> - Yurong Qin: `qinyurong@szpu.edu.cn`
> - Tahir Iqbal: `tahir@biit@gmail.com` / `tahir@qdhhc.edu.cn`
> - Tianchi Lu: `tianchilu4-c@my.cityu.edu.hk`
> - Ziao Pan: `202304211035@qdhhc.edu.cn`（共同通讯）
> - Wenji Ma: `wenjimacs@sjtu.edu.cn`（共同通讯）

| # | 作者 | 头衔 | 角色 | 单位编号与全称 | 邮箱 |
|---|---|---|---|---|---|
| 1 | **Tongfei Shen**（沈童飞） | Dr. | **共同第一作者**（†） | [1] School of Information Science and Engineering, Qingdao Huanghai University, Qingdao, China；[2] Department of Computer Science, City University of Hong Kong, Kowloon, China | timshen2-c@my.cityu.edu.hk |
| 2 | **Yurong Qin** | — | **共同第一作者**（†） | [3] School of Food and Drugs, Shenzhen Polytechnic University, Shenzhen 518055, China | qinyurong@szpu.edu.cn |
| 3 | **Tahir Iqbal** | Dr. | 普通作者（**必须第三位**） | [6] Department of Artificial Intelligence, School of Information Science and Engineering, Qingdao Huanghai University, 3111 Linghai Rd, Huangdao, Qingdao, Shandong 266427, China | tahir@biit@gmail.com；tahir@qdhhc.edu.cn |
| 4 | **Tianchi Lu** | — | 普通作者 | [4] Department of Life Sciences, The Hong Kong Polytechnic University, Hong Kong, China | tianchilu4-c@my.cityu.edu.hk |
| 5 | **Ziao Pan** | — | **共同通讯作者**（\*，倒数第二位） | [1] School of Information Science and Engineering, Qingdao Huanghai University, Qingdao, China | 202304211035@qdhhc.edu.cn |
| 6 | **Wenji Ma** | — | **共同通讯作者**（\*，最后一位） | [5] Center for Single-Cell Omics, School of Public Health, Shanghai Jiao Tong University School of Medicine, 1 Banxia Road, Pudong New Area, Shanghai 201318, China | wenjimacs@sjtu.edu.cn |

**单位编号对照（与手稿 `\address{}` 一一对应）**：

| 编号 | 单位全称 |
|---|---|
| 1 | School of Information Science and Engineering, Qingdao Huanghai University, Qingdao, China |
| 2 | Department of Computer Science, City University of Hong Kong, Kowloon, China |
| 3 | School of Food and Drugs, Shenzhen Polytechnic University, Shenzhen 518055, China |
| 4 | Department of Life Sciences, The Hong Kong Polytechnic University, Hong Kong, China |
| 5 | Center for Single-Cell Omics, School of Public Health, Shanghai Jiao Tong University School of Medicine, 1 Banxia Road, Pudong New Area, Shanghai 201318, China |
| 6 | Department of Artificial Intelligence, School of Information Science and Engineering, Qingdao Huanghai University, 3111 Linghai Rd, Huangdao, Qingdao, Shandong 266427, China |

**脚注（手稿首页原样）**：
- `*` Correspondence: wenjimacs@sjtu.edu.cn; 202304211035@qdhhc.edu.cn
- `†` These authors contributed equally to this work.（Shen 与 Qin）

**基金（to W.M.）**：National Natural Science Foundation of China, Nos. 32470682 and 32100512；Shenzhen Municipal Development and Reform Commission, Project No. XMHT20230108023。

> 注：投稿系统中若要求填 "Corresponding Author"，两位共同通讯（Pan、Ma）都要填；若只能填一位，优先 Wenji Ma（其邮箱 wenjimacs@sjtu.edu.cn 列在通讯行首位）。所有邮箱均来自作者本人提供，未编造。

---

## 3. 手稿当前状态（投稿前核对清单）

- [x] 期刊：**MDPI Biology**（`\documentclass[biology,submit,pdftex]{mdpi}`，页脚 "submitted to Biology"）
- [x] 标题：`MEND: a multi-input network decoder links health-anchored representation geometry to testable mechanistic leads in idiopathic inflammatory myopathies`
- [x] 作者（6 位，顺序固定）：
  1. Tongfei Shen $^{1,2,\dagger}$（共一）
  2. Yurong Qin $^{3,\dagger}$（共一）
  3. Tahir Iqbal $^{6}$（**必须第三位**）
  4. Tianchi Lu $^{4}$
  5. Ziao Pan $^{1,*}$（共同通讯）
  6. Wenji Ma $^{5,*}$（共同通讯）
- [x] 通讯邮箱：wenjimacs@sjtu.edu.cn；202304211035@qdhhc.edu.cn
- [x] 6 个单位全部填好（青岛黄海信科院 / 香港城大计算机 / 深圳职业技术大学食品药品学院 / 香港理工生命科学 / 上海交大医学院单细胞中心 / 青岛黄海人工智能系）
- [x] 基金：NSFC 32470682、32100512（to W.M.）+ 深圳市发改委 XMHT20230108023
- [x] Author Contributions（CRediT 角色分配）——**建议投稿前请共同作者过目确认分工属实**
- [x] Ethics / Consent：Not applicable + 完整理由（仅用公开去标识数据，原始数据已有审批与同意）
- [x] Conflicts of Interest：无 + 资助方免责句
- [x] Data Availability：所有中间数据已上传 GitHub（仓库路径写明）
- [x] Abbreviations：24 条
- [x] 引用：全部 `\cite{}`，BibTeX 数字制，连续 3+ 自动压缩为 `[3–5]`
- [x] 无 `hypothesis`、无 `reproduc*`、无显著性免责、gate PASS（0 FAIL）

---

## 4. 常用操作速查

```bash
# 进入工作稿目录
cd "C:/Users/TS/WorkBuddy/2026-12-08-22-51-46/MEND_Biomedicines"

# 编译正文（改完 main.tex 后）
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex

# 重扫润色账本（数字变动后必须做，否则 gate 会报句数不符）
cd stage && python generate_polish_ledger.py && cd ..

# 跑 gate
python C:/Users/TS/.workbuddy/skills/paper-full-pipeline/scripts/gate_runner.py --project . --final

# 同步到发布副本并推云端
cd ..
cp MEND_Biomedicines/main.tex MEND_release/manuscript/
cp MEND_Biomedicines/main.pdf MEND_release/manuscript/MEND_manuscript.pdf
cp MEND_Biomedicines/supplementary.tex MEND_release/supplementary/
cp MEND_Biomedicines/supplementary.pdf MEND_release/supplementary/
cd MEND_release && git add -A && git commit -m "..." && git push origin main
```

> 环境提示：本机用 `C:/ProgramData/anaconda3/python.exe` 跑脚本；pdflatex 用系统 MiKTeX。

---

## 5. 一句话总结

**投稿拿 `MEND_release/manuscript/MEND_manuscript.pdf` + `MEND_release/supplementary/supplementary.pdf`；改稿去 `MEND_Biomedicines/main.tex`；数据代码在 GitHub `SHENTongfei/MEND`（与本地 `MEND_release` 完全一致）；当前已全部定稿、gate PASS、可提交。**
