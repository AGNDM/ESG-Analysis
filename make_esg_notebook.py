#!/usr/bin/env python3
"""Populate the notebook skill scaffold with the executed-analysis narrative."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "output" / "jupyter-notebook" / "ESG_semantic_analysis.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().splitlines()]}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in text.strip().splitlines()]}


nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
nb["metadata"].setdefault("kernelspec", {"display_name": "Python 3", "language": "python", "name": "python3"})
nb["metadata"].setdefault("language_info", {"name": "python", "version": "3.11"})
nb["cells"] = [
    md("""
# 中日在沪制造企业 ESG 多语语义分析

**目标**：比较日企中国区、日企总部/全球与中国同行的 ESG 披露语义，并将每项判断回链到报告页码。

成功标准：样本边界透明、公司年度等权、主题分类可审计、评分不被误读为实际 ESG 绩效。
"""),
    md("""
## 实验设计

- 核心横向样本：13 份完整或最接近完整的报告。
- 纵向样本：松下中国、发那科、上汽、宁德时代的连续年度披露。
- 主题框架：10 个制造业 ESG 主题，加“其他/低置信”。
- 双轨主题模型：中英日人工审计语义锚点 + 按语言独立训练的 TF-IDF/NMF 无监督主题。
- 融合 `Analysis.ipynb`：保留关键词归一化、分词、向量空间、聚类与公司主题分布，并增加 LSA、加权 log-odds 与方法一致性检验。
- 创新指标：本地-总部 JSD、主张-证据缺口、E/S/G 密度、文体特征、语义相似度和年度趋势。

> 评分衡量披露的完整性、量化程度和证据性，不衡量企业真实 ESG 绩效。
"""),
    code("""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / 'output' / 'esg_semantic').exists():
    ROOT = ROOT.parent.parent
DATA = ROOT / 'output' / 'esg_semantic' / 'data'
FIG = ROOT / 'output' / 'esg_semantic' / 'figures'
summary = json.loads((DATA / 'run_summary.json').read_text(encoding='utf-8'))
summary
"""),
    md("""
## 1. 样本注册与边界

报告注册表显式记录地区边界、报告类型、年份、来源和排除理由。三菱电机与本田的中国官网提供的是集团层面报告，因此不能当作“中国区经营披露”。
"""),
    code("""
registry = pd.read_csv(DATA / 'document_registry.csv')
registry.groupby(['analysis_scope', 'country_group', 'disclosure_level']).size().rename('documents').reset_index()
"""),
    code("""
registry.loc[registry.analysis_scope.eq('core'), [
    'company', 'report_year', 'disclosure_level', 'industry_pair', 'report_type', 'pages', 'selection_note'
]].fillna('').sort_values(['industry_pair', 'company'])
"""),
    md("""
## 2. 文本质量审计

先判断“能否可靠提取”，再进入语义分析。乱码率和可读字符率独立保存，避免将版式噪声误判为主题。
"""),
    code("""
quality = pd.read_csv(DATA / 'text_quality_audit.csv')
quality.groupby('text_quality_status').size().rename('documents').to_frame()
"""),
    code("""
quality.sort_values(['text_quality_status', 'replacement_char_ratio'], ascending=[False, False]).head(8)
"""),
    md("""
## 3. 主题结构：引导式语义锚点

旧分析中单一主题吸收了约 74% 文本块。本分析不强迫无主题文本归类：未命中可审计语义锚点的文本进入“其他/低置信”，从而减少主题塌缩和伪解释。
"""),
    code("""
theme = pd.read_csv(DATA / 'theme_distribution.csv')
core_ids = set(registry.loc[registry.analysis_scope.eq('core'), 'document_id'])
(theme[theme.document_id.isin(core_ids)]
 .groupby('theme').chunk_count.sum()
 .sort_values(ascending=False)
 .rename('chunks').to_frame())
"""),
    code("""
display(Image(filename=str(FIG / 'theme_heatmap.png'), width=980))
"""),
    md("""
## 4. 融合 `Analysis.ipynb` 的无监督主题发现

旧 Notebook 使用 BERTopic（句向量 + UMAP + HDBSCAN）发现主题。本版保留“由语料发现主题”的核心思想，并增加可在 CPU 上稳定复现的对照：中文使用 jieba，英文使用词级 token，日文使用字符片段；三种语言分别建立 TF-IDF/NMF 模型，防止语言差异被误判为 ESG 主题。

发现主题随后映射到审计主题并计算一致性。未能映射的主题保留为“新兴/结构性主题”，不强行解释。这不是以 NMF 替代 BERTopic，而是用不同归纳偏好的模型做稳健性三角验证。
"""),
    code("""
advanced = json.loads((DATA / 'advanced_nlp_summary.json').read_text(encoding='utf-8'))
topics_nmf = pd.read_csv(DATA / 'discovered_topics_nmf.csv')
agreement = pd.read_csv(DATA / 'topic_method_agreement.csv.gz')
advanced
"""),
    code("""
topics_nmf[['language', 'topic_id', 'topic_label', 'mapped_audited_theme', 'anchor_overlap', 'topic_mass']].sort_values(
    ['language', 'topic_mass'], ascending=[True, False]
).groupby('language').head(5)
"""),
    code("""
display(Image(filename=str(FIG / 'advanced_nlp_topics_distinctive.png'), width=1050))
"""),
    md("""
### 方法一致性如何阅读

块级一致率较低并不自动意味着模型失效：NMF 会发现公司名、报告结构和战略口号等语料生成机制，而审计主题只寻找预先定义的 ESG 重大议题。真正需要人工复核的是：有明确 ESG 含义、却长期落入“未映射”的高权重主题。
"""),
    code("""
(agreement.groupby(['language', 'mapped_audited_theme'])
 .agg(chunks=('quote_id', 'size'), agreement_rate=('method_agreement', 'mean'))
 .sort_values('chunks', ascending=False).head(15).round(3))
"""),
    md("""
## 5. LSA 语义空间、聚类与相似度

沿用旧 Notebook 的“嵌入—聚类”结构，使用字符 TF-IDF + Truncated SVD 构造 LSA 文档向量，再用 MiniBatch K-Means 聚类。字符向量不能提供真正的跨语言语义对齐，因此跨语言相似度只作诊断；同语言比较才进入实质解读。
"""),
    code("""
lsa = pd.read_csv(DATA / 'document_lsa_clusters.csv')
similarity = pd.read_csv(DATA / 'document_semantic_similarity.csv')
display(lsa.sort_values(['lsa_cluster', 'language', 'company']))
display(similarity.query('same_language').nlargest(12, 'lsa_cosine')[['company_a', 'company_b', 'language_a', 'lsa_cosine']].round(3))
"""),
    md("""
## 6. 组间差异语言：加权 log-odds

为了避免“中文 vs 英日文”成为结论，本分析只在中文报告中比较日企中国区与中国企业。加权 log-odds 同时考虑词频和不确定性，比直接列高频词更适合寻找一组相对另一组更具辨识度的表达。
"""),
    code("""
distinctive = pd.read_csv(DATA / 'distinctive_phrases_zh.csv')
distinctive.groupby('group', group_keys=False).head(15)
"""),
    md("""
## 7. E/S/G 关键词密度与文本风格

融合旧 Notebook 的每千字关键词归一化，并扩展为 E/S/G 每万字密度、数字块占比、行动块占比、愿景块占比与词汇多样性代理指标。跨语言绝对密度仍受分词和写作习惯影响，主要用于同语言或同公司年度比较。
"""),
    code("""
style_metrics = pd.read_csv(DATA / 'linguistic_style_metrics.csv')
style_metrics.sort_values('action_chunks_share', ascending=False).round(3)
"""),
    md("""
## 8. 透明评分卡

六维评分使用预先固定权重；总部报告的“中国本土化”记为不适用，并按可用权重重标。不同报告类型降低置信等级，但不秘密修正分数。
"""),
    code("""
scores = pd.read_csv(DATA / 'company_scorecard.csv')
cols = ['company', 'report_year', '披露完整性', '量化与目标', '行动与结果', '治理与鉴证', '本土化', '行业重大性', '综合披露分', '置信等级']
scores[cols].round(1)
"""),
    code("""
display(Image(filename=str(FIG / 'scorecard.png'), width=900))
"""),
    md("""
## 9. 中国区与总部语义一致性

使用主题分布 Jensen-Shannon divergence。数值越接近 1，两个披露层级的议题结构越一致；一致不代表本土化充分，还需结合中国法规、地点、子公司和本地项目密度。
"""),
    code("""
alignment = pd.read_csv(DATA / 'local_global_alignment.csv')
alignment.round(3)
"""),
    code("""
display(Image(filename=str(FIG / 'local_global_alignment.png'), width=650))
"""),
    md("""
## 10. 纵向量化趋势与主张-证据缺口

纵向比较只在公司内部进行，避免把报告版式和行业差异解释为进步或退步。
"""),
    code("""
trend = pd.read_csv(DATA / 'longitudinal_metrics.csv')
trend.groupby('company').agg(
    years=('report_year', 'nunique'),
    first_year=('report_year', 'min'),
    last_year=('report_year', 'max'),
    mean_numeric_density=('numeric_per_10k', 'mean'),
    mean_claim_evidence_gap=('claim_evidence_gap', 'mean'),
).round(2)
"""),
    code("""
display(Image(filename=str(FIG / 'longitudinal_quantification.png'), width=850))
"""),
    md("""
## 11. 页码级证据与人工验证接口

每条高权重证据都有 `quote_id = document-page-chunk`。`manual_validation_sample.csv` 留出人工主题和接受/拒绝字段，供导师复核或双人编码。
"""),
    code("""
evidence = pd.read_csv(DATA / 'evidence_quotes.csv')
evidence[['quote_id', 'company', 'theme', 'evidence_stage', 'text']].head(12)
"""),
    code("""
validation = pd.read_csv(DATA / 'manual_validation_sample.csv')
validation.groupby('theme').size().rename('review_items').to_frame()
"""),
    md("""
## 结论与停止条件

- 中国企业核心报告通常具有更高的数字和行动密度，但这部分受报告类型和中文数字抽取优势影响，必须结合置信等级阅读。
- 日企中国区与总部主题结构整体接近，但“中国官网可见”不等于“中国经营边界披露”；三菱电机、本田是典型缺口。
- 行业重大议题最清晰的对照集中在动力电池供应链、工业自动化能效、机器人安全以及汽车低碳转型。
- 无监督模型说明报告结构、公司身份词和战略口号本身占据大量语义空间；只用 BERTopic/NMF 自动主题排名，可能把“写作模板”误当作 ESG 重大性。
- 中文同语种对照中，中国企业的区别性语言更偏治理、风险、供应商和产品质量；日企中国区更偏中国、事业、活动和改善，提示“制度化披露”与“项目型叙事”的风格差异。
- 下一轮最有价值的工作不是扩大 PDF 数量，而是完成 120 条人工验证并补齐日产、比亚迪、上海电气独立报告。
    """),
]
for index, cell in enumerate(nb["cells"]):
    cell["id"] = f"esg-{index:02d}"
NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Wrote {NOTEBOOK}")
