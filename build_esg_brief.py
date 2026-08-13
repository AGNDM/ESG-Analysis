#!/usr/bin/env python3
"""Build a compact five-page Chinese ESG semantic analysis brief."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "esg_semantic" / "data"
FIG = ROOT / "output" / "esg_semantic" / "figures"
OUT = ROOT / "output" / "pdf" / "中日在沪制造企业_ESG语义分析简报.pdf"
W, H = A4

NAVY = colors.HexColor("#123047")
TEAL = colors.HexColor("#087E8B")
GREEN = colors.HexColor("#35A36F")
GOLD = colors.HexColor("#E9A23B")
PALE = colors.HexColor("#EEF6F6")
INK = colors.HexColor("#17222B")
MUTED = colors.HexColor("#60717D")
LIGHT = colors.HexColor("#E6ECEF")
RED = colors.HexColor("#B54A4A")

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
FONT = "STSong-Light"


def style(size=10, leading=None, color=INK, bold=False):
    return ParagraphStyle(
        "body", fontName=FONT, fontSize=size, leading=leading or size * 1.45,
        textColor=color, alignment=TA_LEFT, wordWrap="CJK", spaceAfter=0,
    )


def p(c, text, x, y_top, width, size=10, leading=None, color=INK) -> float:
    para = Paragraph(text, style(size, leading, color))
    _, h = para.wrap(width, H)
    para.drawOn(c, x, y_top - h)
    return h


def page_header(c, section, page):
    c.setFillColor(NAVY)
    c.rect(0, H - 38, W, 38, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont(FONT, 9)
    c.drawString(34, H - 24, "ESG 语义分析 | 中日制造业比较")
    c.drawRightString(W - 34, H - 24, section)
    c.setFillColor(MUTED)
    c.setFont(FONT, 8)
    c.drawString(34, 22, "资料截止：2026-08-12　|　披露评分不等于实际 ESG 绩效")
    c.drawRightString(W - 34, 22, str(page))


def title(c, text, y, subtitle=""):
    c.setFillColor(NAVY)
    c.setFont(FONT, 22)
    c.drawString(36, y, text)
    if subtitle:
        c.setFillColor(MUTED)
        c.setFont(FONT, 9)
        c.drawString(36, y - 20, subtitle)


def card(c, x, y, w, h, value, label, color=TEAL):
    c.setFillColor(colors.white)
    c.setStrokeColor(LIGHT)
    c.roundRect(x, y, w, h, 8, fill=1, stroke=1)
    c.setFillColor(color)
    c.setFont(FONT, 21)
    c.drawString(x + 14, y + h - 28, value)
    c.setFillColor(MUTED)
    c.setFont(FONT, 8.5)
    c.drawString(x + 14, y + 13, label)


def bullet(c, text, x, y, width, color=TEAL, size=10):
    c.setFillColor(color)
    c.circle(x + 4, y - 5, 3, fill=1, stroke=0)
    return p(c, text, x + 16, y, width - 16, size=size, leading=size * 1.55)


def image(c, path, x, y, w, h):
    c.drawImage(ImageReader(str(path)), x, y, width=w, height=h, preserveAspectRatio=True, anchor="c", mask="auto")


def section_label(c, text, x, y, color=TEAL):
    c.setFillColor(color)
    c.setFont(FONT, 11)
    c.drawString(x, y, text)
    c.setStrokeColor(color)
    c.setLineWidth(2)
    c.line(x, y - 5, x + 70, y - 5)


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(DATA / "company_scorecard.csv")
    alignment = pd.read_csv(DATA / "local_global_alignment.csv")
    theme = pd.read_csv(DATA / "theme_distribution.csv")
    registry = pd.read_csv(DATA / "document_registry.csv")
    trend = pd.read_csv(DATA / "longitudinal_metrics.csv")
    summary = json.loads((DATA / "run_summary.json").read_text(encoding="utf-8"))

    group = scores.groupby("disclosure_level")[["numeric_per_10k", "actions_per_10k", "claim_evidence_gap"]].mean()
    china_action = group.loc["中国企业", "actions_per_10k"]
    hq_action = group.loc["总部/全球", "actions_per_10k"]
    alignment_min, alignment_max = alignment.semantic_alignment.min(), alignment.semantic_alignment.max()
    core_theme = theme.merge(registry[["document_id", "analysis_scope", "disclosure_level"]], on="document_id")
    other_share = core_theme[(core_theme.analysis_scope == "core") & (core_theme.theme == "其他/低置信")].groupby("disclosure_level").theme_share.mean()

    c = canvas.Canvas(str(OUT), pagesize=A4)
    c.setTitle("中日在沪制造企业 ESG 语义分析简报")
    c.setAuthor("ESG Semantic Analysis Pipeline")

    # Page 1
    page_header(c, "执行摘要", 1)
    title(c, "中日在沪制造企业 ESG 语义比较", H - 82, "日企中国区 | 日企总部/全球 | 中国同行 | 研究型咨询简报")
    card(c, 36, H - 196, 158, 70, str(summary["registered_documents"]), "筛选登记报告", TEAL)
    card(c, 218, H - 196, 158, 70, f'{summary["sampled_chunks"]:,}', "带页码语义文本块", GREEN)
    card(c, 400, H - 196, 158, 70, "13", "核心横向报告", GOLD)
    section_label(c, "三个结论", 36, H - 230)
    y = H - 253
    y -= bullet(c, f"<b>披露方式差异大于简单国别差异。</b> 中国同行的行动词密度为每万字 {china_action:.1f}，日企总部/全球为 {hq_action:.1f}；但日英文本低置信占比更高，不能直接解释为实际绩效差距。", 38, y, 520) + 13
    y -= bullet(c, f"<b>本土化表现为“主题相似、边界不足”。</b> 松下、日立、三菱电机的中国入口与总部主题一致性为 {alignment_min:.2f}-{alignment_max:.2f}；其中三菱电机和本田中国官网主要提供集团报告，缺少中国经营边界。", 38, y, 520, GREEN) + 13
    y -= bullet(c, "<b>最有决策价值的是行业重大议题。</b> 动力电池聚焦矿产尽责和回收，自动化聚焦能效与风险治理，机器人聚焦安全，汽车聚焦全价值链减碳。", 38, y, 520, GOLD) + 15
    c.setFillColor(PALE)
    c.roundRect(36, 90, 522, 145, 8, fill=1, stroke=0)
    p(c, "<b>研究设计</b>", 52, 216, 490, 11, color=NAVY)
    p(c, "核心样本优先采用 2024-2025 年完整报告；历史文件只做公司内部趋势。每个公司-年度等权，不按 PDF 数量或文本块数量加权。主题分类采用中英日可审计语义锚点，并将未命中文本保留为“其他/低置信”。", 52, 192, 490, 9.2, leading=14)
    p(c, "<b>样本缺口：</b>日产中国、比亚迪、上海电气独立报告未能稳定下载；汇川 2024 与三菱电机 2022 已从官方来源补齐。缺失项不以年度报告或新闻稿伪装替代。", 52, 134, 490, 8.7, leading=13, color=RED)
    c.showPage()

    # Page 2
    page_header(c, "透明评分卡", 2)
    title(c, "披露能力画像：看分项，不看单一排名", H - 76, "六维评分预先固定权重；全球报告的“中国本土化”记为不适用")
    image(c, FIG / "scorecard.png", 36, H - 455, 522, 335)
    section_label(c, "解读", 36, H - 478)
    y = H - 500
    y -= bullet(c, "日立中国、松下中国、宁德时代和上汽处于第一组：共同特征是主题覆盖广、数字密度高，并能连接行动与结果。", 38, y, 520, size=9.2) + 8
    y -= bullet(c, "汇川的量化与气候目标较强；新时达的机器人安全与社会责任内容清晰，但报告类型不同，置信等级降为“中”。", 38, y, 520, GREEN, 9.2) + 8
    y -= bullet(c, "松下全球 Data Book、安川 Integrated Report 与完整 ESG 报告结构不同；低总分首先反映文种和报告形态，不应形成企业优劣结论。", 38, y, 520, GOLD, 9.2) + 10
    c.setFillColor(colors.HexColor("#FFF6E7"))
    c.roundRect(36, 76, 522, 82, 7, fill=1, stroke=0)
    p(c, "<b>评分口径：</b>披露完整性 20；量化与目标 25；行动与结果 20；治理与鉴证 15；本土化 10；行业重大性 10。评分只描述披露文本。总部报告按可用权重重标，并显示置信等级。", 50, 142, 494, 8.5, leading=13)
    c.showPage()

    # Page 3
    page_header(c, "主题结构", 3)
    title(c, "语义主题：公共框架之下的行业分化", H - 76, "颜色表示报告内文本块占比；“其他/低置信”用于显式承载未可靠归类内容")
    image(c, FIG / "theme_heatmap.png", 34, H - 468, 526, 350)
    section_label(c, "高信息量差异", 36, H - 490)
    y = H - 512
    y -= bullet(c, "<b>动力电池：</b>宁德时代在供应商 ESG 评分、关键矿产尽责和电池回收上形成完整证据链；松下中国在废弃物再资源化和本地公益项目上更突出。[D1 p.22; D3 p.31]", 38, y, 520, TEAL, 9) + 7
    y -= bullet(c, "<b>自动化与机器人：</b>汇川明确气候目标和三道风险防线；发那科、安川更多把产品安全、节能技术和制造能力置于叙事中心。[D4 p.22]", 38, y, 520, GREEN, 9) + 7
    y -= bullet(c, "<b>汽车：</b>上汽将公平竞争、合规和低碳制造并置，本田全球报告的社会与治理章节完整，但中国经营边界不足。[D5 p.14]", 38, y, 520, GOLD, 9) + 8
    p(c, f"语言审计：中文核心报告平均低置信占比约 {other_share.get('中国企业', 0)*100:.0f}%，日企总部/全球约 {other_share.get('总部/全球', 0)*100:.0f}%。因此正文只引用高置信、可回页码的证据。", 42, 90, 508, 8.2, leading=12.5, color=MUTED)
    c.showPage()

    # Page 4
    page_header(c, "本土化与趋势", 4)
    title(c, "本土化：不是翻译，而是披露边界与证据", H - 76, "一致性用于看议题结构；本地化密度用于看中国法规、地点、子公司和项目")
    image(c, FIG / "local_global_alignment.png", 36, H - 330, 250, 205)
    image(c, FIG / "longitudinal_quantification.png", 300, H - 330, 258, 205)
    section_label(c, "观察", 36, H - 360)
    y = H - 382
    y -= bullet(c, f"日立主题一致性最高（{alignment.loc[alignment.company_group.eq('日立'), 'semantic_alignment'].iloc[0]:.2f}），但中国报告年份为 2022，总部为 2025；差异中混有时间效应，不能只归因于本土化。", 38, y, 520, TEAL, 9.1) + 8
    y -= bullet(c, "松下中国连续报告显示量化密度波动，而非单调上升；版式变化和专题章节会改变数字密度，因此趋势只作为提示，不作为绩效曲线。", 38, y, 520, GREEN, 9.1) + 8
    y -= bullet(c, "宁德时代的完整 ESG 报告从 2019 年社会责任叙事，扩展到气候、范围排放、矿产尽责和生物多样性；证据层级逐步从行动描述走向量化目标。", 38, y, 520, GOLD, 9.1) + 8
    c.setFillColor(PALE)
    c.roundRect(36, 78, 522, 120, 8, fill=1, stroke=0)
    p(c, "<b>本土化最低要求</b>", 52, 180, 490, 10.5, color=NAVY)
    p(c, "①明确中国经营边界与纳入实体；②披露中国法规、排放因子和供应链口径；③给出中国区可核验 KPI 与目标年；④说明总部政策如何转化为本地责任人、预算和结果。仅在中国官网挂载集团报告，不满足这一最低要求。", 52, 155, 490, 9.2, leading=14)
    c.showPage()

    # Page 5
    page_header(c, "建议与方法", 5)
    title(c, "优先行动与研究边界", H - 76, "面向导师/评审：结论可复核，方法可复现，局限不隐藏")
    section_label(c, "对企业的四项建议", 36, H - 120)
    y = H - 144
    for color, text in [
        (TEAL, "<b>1. 把总部目标拆成中国区基准线。</b> 至少覆盖范围 1/2、核心范围 3、能源、水、废弃物、安全和关键供应商。"),
        (GREEN, "<b>2. 用证据阶梯替代口号。</b> 每个重大议题同时披露制度、行动、量化结果、限时目标和第三方鉴证状态。"),
        (GOLD, "<b>3. 按行业补齐关键议题。</b> 电池企业强化矿产与回收；自动化和机器人企业强化产品能效、安全和供应链韧性。"),
        (NAVY, "<b>4. 保持年度口径可追溯。</b> 对范围、因子和重述做版本说明，避免报告更名或章节拆分制造“虚假趋势”。"),
    ]:
        y -= bullet(c, text, 38, y, 520, color, 9.2) + 8
    section_label(c, "方法与局限", 36, y - 4, NAVY)
    y -= 28
    p(c, "文本按页抽取并切分，主题采用 10 类中英日语义锚点；未命中文本不强制归类。公司年度等权；中国区-总部比较使用 Jensen-Shannon divergence；评分同时输出覆盖率和置信等级。", 38, y, 520, 8.7, leading=13)
    y -= 58
    p(c, "<b>局限：</b>本次未完成 120 条双人编码，日英锚点覆盖仍低于中文；若干中国官网仅提供集团报告；日产、比亚迪、上海电气独立报告未稳定取得。后续优先补验证与缺失报告，而不是继续扩大历史 PDF 数。", 38, y, 520, 8.6, leading=13, color=RED)
    y -= 70
    section_label(c, "页码证据索引", 36, y, TEAL)
    y -= 18
    p(c, "[D1] 中国松下 2025 可持续发展报告，p.22（循环经济）　[D2] 中国日立 2022 可持续发展报告，p.21（供应链）<br/>[D3] 宁德时代 2025 ESG 报告，p.31（供应商 ESG 与矿产尽责）　[D4] 汇川技术 2024 可持续发展报告，p.22（风险治理）<br/>[D5] 上汽集团 2025 ESG 报告，p.14（公平竞争与合规）", 38, y, 520, 7.8, leading=11.5, color=MUTED)
    c.showPage()

    # Page 6: advanced NLP triangulation requested after the initial brief.
    advanced = json.loads((DATA / "advanced_nlp_summary.json").read_text(encoding="utf-8"))
    page_header(c, "NLP 方法融合", 6)
    title(c, "从“预设主题”走向“发现—验证—解释”", H - 76, "融合 Analysis.ipynb：分词、TF-IDF、主题模型、语义降维、聚类与组间差异语言")
    image(c, FIG / "advanced_nlp_topics_distinctive.png", 36, H - 385, 522, 270)
    section_label(c, "方法三角验证", 36, H - 410)
    y = H - 434
    y -= bullet(c, f"<b>无监督发现：</b>按中英日分别训练 TF-IDF/NMF，共发现 {advanced['nmf_topics']} 个主题；{advanced['mapped_topic_share']*100:.0f}% 可由审计主题解释，其余主要是公司身份、报告结构和战略口号。", 38, y, 520, TEAL, 9.1) + 8
    y -= bullet(c, f"<b>语义空间：</b>字符 TF-IDF 经 LSA 保留约 {advanced['explained_variance']*100:.0f}% 方差，K-Means 得到 {advanced['clusters']} 个文档簇，轮廓系数为 {advanced['silhouette_cosine']:.2f}；聚类同时受到语言与报告体裁影响。", 38, y, 520, GREEN, 9.1) + 8
    y -= bullet(c, f"<b>方法一致性：</b>NMF 主导主题与审计主题的块级一致率为 {advanced['chunk_method_agreement']*100:.0f}%。低一致率揭示两者回答的问题不同，不能用自动主题替代重大性判断。", 38, y, 520, GOLD, 9.1) + 10
    c.setFillColor(PALE)
    c.roundRect(36, 72, 522, 114, 8, fill=1, stroke=0)
    p(c, "<b>新增实质发现</b>", 52, 168, 490, 10.5, color=NAVY)
    p(c, "为控制语言混杂，差异词只比较中文报告。中国企业更具区别性的词集中于治理、风险、供应商、产品质量与报告期；日企中国区更偏中国、事业、活动、改善与未来。前者更接近制度化和监管式披露，后者更接近项目与关系型叙事。该结论描述文本风格，不代表管理能力高低。", 52, 143, 490, 9, leading=13.5)
    c.save()
    print(OUT)


if __name__ == "__main__":
    build()
