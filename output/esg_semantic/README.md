# ESG 多语语义分析交付说明

## 运行方式

```bash
uv sync
MPLCONFIGDIR=/tmp/esg-mpl-cache .venv/bin/python esg_semantic_pipeline.py \
  --model lexical-audited \
  --max-core-chunks 150 \
  --max-longitudinal-chunks 70
.venv/bin/python esg_advanced_nlp.py
.venv/bin/python make_esg_notebook.py
.venv/bin/python build_esg_brief.py
.venv/bin/python build_esg_long_report.py
```

完整报告输出为 `output/pdf/中日在沪制造企业_ESG语义分析完整报告.pdf`（18页）。正文采用“图表读数 - 事实差异 - 解释 - 决策含义”的结构，并标示具体比例、倍数和变化幅度；六页简报保留用于快速汇报。

主要编辑源为 `output/markdown/中日在沪制造企业_ESG语义分析报告.md`。它以18页PDF的章节和图表为底稿，扩写了图表读数、组间比较、公司案例、解释性观点、评分公式和行动含义。

可编辑主稿输出为 `output/editable/中日在沪制造企业_ESG语义分析_可编辑主稿.docx`。正文、标题和表格可直接在 Word 中修改；其中专门保留了旧 `Analysis.ipynb` 的 BERTopic、`topics_per_class`、关键词归一化与高频词方法，并将旧语料作为跨行业参照。

本次正式结果使用 `lexical-audited`：10 组中英日语义锚点、显式低置信类别和页码级证据。代码保留 SentenceTransformer 可选接口；安装相应依赖后可通过 `--model <model-name>` 启用。

## 数据文件

- `data/document_registry.csv`：样本边界、报告类型、年份、来源和选择说明。
- `data/text_quality_audit.csv`：逐报告文本质量与采样量。
- `data/chunks_scored.csv.gz`：带页码、主题、证据层级和评分特征的文本块。
- `data/theme_distribution.csv`：报告级主题分布。
- `data/company_scorecard.csv`：六维透明评分卡及置信等级。
- `data/local_global_alignment.csv`：中国区入口与总部主题一致性。
- `data/longitudinal_metrics.csv`：公司内部年度趋势指标。
- `data/evidence_quotes.csv`：可直接回查 PDF 页码的高信息量证据。
- `data/manual_validation_sample.csv`：120 条分层验证样本，人工字段留空供复核。
- `data/discovered_topics_nmf.csv`：按中英日分别训练的 TF-IDF/NMF 无监督主题及审计主题映射。
- `data/topic_method_agreement.csv.gz`：无监督主题与预设审计主题的文本块级一致性。
- `data/document_lsa_clusters.csv`：字符 TF-IDF、LSA 降维后的文档簇与二维坐标。
- `data/document_semantic_similarity.csv`：文档两两 LSA 余弦相似度及同语言标识。
- `data/distinctive_phrases_zh.csv`：中文报告中日企中国区与中国企业的加权 log-odds 差异短语。
- `data/linguistic_style_metrics.csv`：E/S/G 密度、行动/愿景/数字块比例及词汇多样性代理指标。
- `data/advanced_nlp_summary.json`：无监督主题、LSA 和聚类的诊断统计。
- `data/score_methodology.csv`：六维评分的公式与名义权重。
- `data/score_calculation_audit.csv`：逐公司、逐维度的原始输入、P5/P95参照、维度得分、有效权重、贡献值与最终分。
- `data/legacy_analysis_cross_sector.csv`：按旧关键词口径计算的数字/服务业与制造业跨行业参照。
- `data/legacy_analysis_summary.csv`：旧语料与当前语料的E/S/G密度摘要及旧BERTopic主题集中度。

## 解释边界

- 综合分衡量披露文本，不衡量企业真实 ESG 绩效。
- 总部/全球报告的本土化分项记为不适用，并按可用权重重标。
- 日英文本的语义锚点覆盖低于中文；跨语言结论优先使用主题结构和页码证据，而不是单一总分。
- LSA 字符向量不是真正的跨语言嵌入；跨语言相似度仅作诊断，同语言相似度才进入实质解释。
- NMF 发现的是语料中的统计结构，可能包含公司名、目录和口号；必须与审计主题及页码证据联合阅读。
- 纵向比较只在公司内部进行，避免把报告版式变化误写成绩效变化。
