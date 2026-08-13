#!/usr/bin/env python3
"""Build an 18-page Chinese ESG/NLP research report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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

from esg_semantic_pipeline import configure_plotting

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output/esg_semantic/data"
FIG = ROOT / "output/esg_semantic/figures"
OUT = ROOT / "output/pdf/中日在沪制造企业_ESG语义分析完整报告.pdf"
W, H = A4
NAVY, TEAL, GREEN, GOLD = map(colors.HexColor, ["#123047", "#087E8B", "#35A36F", "#E9A23B"])
INK, MUTED, LIGHT, PALE, RED = map(colors.HexColor, ["#17222B", "#60717D", "#E6ECEF", "#EEF6F6", "#B54A4A"])
pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light")); FONT = "STSong-Light"


def sty(size=9, leading=None, color=INK):
    return ParagraphStyle("x", fontName=FONT, fontSize=size, leading=leading or size*1.5, textColor=color, alignment=TA_LEFT, wordWrap="CJK")


def para(c, text, x, top, width, size=9, leading=None, color=INK):
    q = Paragraph(text, sty(size, leading, color)); _, h = q.wrap(width, H); q.drawOn(c, x, top-h); return h


def header(c, section, page):
    c.setFillColor(NAVY); c.rect(0, H-36, W, 36, fill=1, stroke=0)
    c.setFillColor(colors.white); c.setFont(FONT, 8.5); c.drawString(34, H-23, "ESG 语义分析 | 中日制造业比较"); c.drawRightString(W-34, H-23, section)
    c.setFillColor(MUTED); c.setFont(FONT, 7.5); c.drawString(34, 20, "资料截止：2026-08-12 | 披露文本分析，不等于实际 ESG 绩效"); c.drawRightString(W-34, 20, str(page))


def title(c, text, subtitle=""):
    c.setFillColor(NAVY); c.setFont(FONT, 20); c.drawString(36, H-76, text)
    if subtitle: c.setFillColor(MUTED); c.setFont(FONT, 8.5); c.drawString(36, H-96, subtitle)


def label(c, text, y, color=TEAL):
    c.setFillColor(color); c.setFont(FONT, 10.5); c.drawString(36, y, text); c.setStrokeColor(color); c.setLineWidth(2); c.line(36, y-5, 118, y-5)


def bullet(c, text, y, color=TEAL, x=40, width=515, size=9):
    c.setFillColor(color); c.circle(x+3, y-5, 3, fill=1, stroke=0)
    return para(c, text, x+15, y, width-15, size, size*1.55)


def box(c, text, x, y, w, h, fill=PALE, size=8.7, color=INK):
    c.setFillColor(fill); c.roundRect(x, y, w, h, 7, fill=1, stroke=0); para(c, text, x+14, y+h-15, w-28, size, size*1.5, color)


def img(c, path, x, y, w, h):
    c.drawImage(ImageReader(str(path)), x, y, width=w, height=h, preserveAspectRatio=True, anchor="c", mask="auto")


def cards(c, vals, y):
    gap=12; w=(523-gap*(len(vals)-1))/len(vals)
    for i,(v,k,col) in enumerate(vals):
        x=36+i*(w+gap); c.setFillColor(colors.white); c.setStrokeColor(LIGHT); c.roundRect(x,y,w,66,7,fill=1,stroke=1)
        c.setFillColor(col); c.setFont(FONT,18); c.drawString(x+12,y+37,str(v)); c.setFillColor(MUTED); c.setFont(FONT,7.5); c.drawString(x+12,y+14,k)


def make_extra_figures(scores, style, theme, registry, chunks, quality, sim, trend):
    configure_plotting(); FIG.mkdir(parents=True, exist_ok=True)
    merged=style.merge(scores[["document_id","disclosure_level","industry_pair"]],on="document_id")
    fig,ax=plt.subplots(figsize=(10,5)); show=merged.sort_values("E_hits_per_10k")
    ax.barh(show.company,show.E_hits_per_10k,label="E",color="#087E8B"); ax.barh(show.company,show.S_hits_per_10k,left=show.E_hits_per_10k,label="S",color="#35A36F"); ax.barh(show.company,show.G_hits_per_10k,left=show.E_hits_per_10k+show.S_hits_per_10k,label="G",color="#E9A23B")
    ax.set_title("E/S/G 关键词密度（每万字）",fontweight="bold"); ax.legend(ncol=3); fig.tight_layout(); fig.savefig(FIG/"esg_density.png",bbox_inches="tight"); plt.close(fig)
    stages=pd.crosstab(chunks.company,chunks.evidence_stage,normalize="index")
    order=[x for x in ["愿景/承诺","一般叙述","行动/制度","量化结果","外部鉴证"] if x in stages]
    fig,ax=plt.subplots(figsize=(10,5)); bottom=np.zeros(len(stages)); cols=["#CBD5E1","#94A3B8","#35A36F","#087E8B","#123047"]
    for st,col in zip(order,cols): ax.bar(stages.index,stages[st],bottom=bottom,label=st,color=col); bottom+=stages[st].values
    ax.set_xticks(range(len(stages)), stages.index, rotation=35, ha="right"); ax.set_ylabel("文本块占比"); ax.set_title("证据成熟度阶梯",fontweight="bold"); ax.legend(ncol=3,fontsize=8); fig.tight_layout(); fig.savefig(FIG/"evidence_maturity.png",bbox_inches="tight"); plt.close(fig)
    core_ids=set(scores.document_id); tm=theme[theme.document_id.isin(core_ids)].merge(registry[["document_id","industry_pair"]],on="document_id").groupby(["industry_pair","theme"]).theme_share.mean().unstack(fill_value=0)
    fig,ax=plt.subplots(figsize=(11,4.8)); im=ax.imshow(tm.values,aspect="auto",cmap="YlGnBu"); ax.set_yticks(range(len(tm)),tm.index); ax.set_xticks(range(len(tm.columns)),tm.columns,rotation=35,ha="right",fontsize=8); fig.colorbar(im,ax=ax,label="行业均值"); ax.set_title("四行业主题结构",fontweight="bold"); fig.tight_layout(); fig.savefig(FIG/"industry_theme.png",bbox_inches="tight"); plt.close(fig)
    q=quality.merge(registry[["document_id","analysis_scope"]],on="document_id"); fig,ax=plt.subplots(figsize=(9,4.5)); ax.scatter(q.extracted_chars,q.readable_char_ratio,c=q.analysis_scope.map({"core":"#087E8B","longitudinal":"#E9A23B"}),alpha=.75); ax.set_xscale("log"); ax.set_xlabel("提取字符数（对数）"); ax.set_ylabel("可读字符比例"); ax.set_title("文本质量审计",fontweight="bold"); fig.tight_layout(); fig.savefig(FIG/"text_quality.png",bbox_inches="tight"); plt.close(fig)
    same=sim[sim.same_language].pivot_table(index="company_a",columns="company_b",values="lsa_cosine",aggfunc="max").fillna(0); names=sorted(set(same.index)|set(same.columns)); mat=pd.DataFrame(np.eye(len(names)),index=names,columns=names); mat.update(same); mat.update(same.T)
    fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(mat.values,cmap="Blues",vmin=0,vmax=1); ax.set_xticks(range(len(names)),names,rotation=45,ha="right",fontsize=8); ax.set_yticks(range(len(names)),names,fontsize=8); fig.colorbar(im,ax=ax,label="同语言 LSA 余弦"); ax.set_title("同语言文档语义相似度",fontweight="bold"); fig.tight_layout(); fig.savefig(FIG/"semantic_similarity.png",bbox_inches="tight"); plt.close(fig)


def build():
    OUT.parent.mkdir(parents=True,exist_ok=True)
    scores=pd.read_csv(DATA/"company_scorecard.csv"); style=pd.read_csv(DATA/"linguistic_style_metrics.csv"); theme=pd.read_csv(DATA/"theme_distribution.csv"); registry=pd.read_csv(DATA/"document_registry.csv"); chunks=pd.read_csv(DATA/"chunks_scored.csv.gz"); quality=pd.read_csv(DATA/"text_quality_audit.csv"); sim=pd.read_csv(DATA/"document_semantic_similarity.csv"); trend=pd.read_csv(DATA/"longitudinal_metrics.csv"); topics=pd.read_csv(DATA/"discovered_topics_nmf.csv"); distinct=pd.read_csv(DATA/"distinctive_phrases_zh.csv"); evidence=pd.read_csv(DATA/"evidence_quotes.csv"); align=pd.read_csv(DATA/"local_global_alignment.csv"); adv=json.loads((DATA/"advanced_nlp_summary.json").read_text()); summary=json.loads((DATA/"run_summary.json").read_text())
    make_extra_figures(scores,style,theme,registry,chunks[chunks.analysis_scope.eq("core")],quality,sim,trend)
    c=canvas.Canvas(str(OUT),pagesize=A4); c.setTitle("中日在沪制造企业 ESG 语义分析完整报告")

    # 1 Cover and executive summary
    header(c,"执行摘要",1); title(c,"中日在沪制造企业 ESG 语义分析","日企中国区 | 日企总部/全球 | 中国同行 | 18页完整研究报告")
    cards(c,[(33,"登记报告",TEAL),("3,302","带页码文本块",GREEN),(13,"核心报告",GOLD),(21,"无监督主题",NAVY)],H-190)
    label(c,"核心判断",H-225); y=H-250
    for col,tx in [(TEAL,"<b>中国区报告“数字领先”，中国企业“行动领先”。</b>日企中国区数字密度220.2/万字，为总部1.7倍；中国企业行动密度48.3，为总部3.5倍。"),(GREEN,"<b>中国区披露正在形成独立叙事。</b>松下、日立中国报告综合分高于总部，且气候/员工主题合计40.4%，并非总部报告的简单翻译。"),(GOLD,"<b>行业分化表现为不同的价值创造逻辑。</b>电池以气候和价值链为中心，自动化以员工/能效为双核，机器人以安全为核心，汽车以治理-气候-循环联动。"),(NAVY,"<b>最佳实践不是一个公司包揽所有维度。</b>日立中国领先量化，上汽领先行动，三菱电机全球领先治理，宁德时代领先行业重大性。")]: y-=bullet(c,tx,y,col)+12
    box(c,"<b>使用方式：</b>第5-13页回答“披露了什么、证据到什么程度”；第14-16页回答“NLP模型发现了什么、哪些结论稳健”；第17-18页给出趋势、行动矩阵与研究边界。",36,78,523,95,PALE,9); c.showPage()

    # 2 research questions
    header(c,"研究框架",2); title(c,"研究问题：从文本比较走向决策解释","三层比较、四行业、十主题、双轨模型")
    label(c,"四个问题",H-130); y=H-155
    qs=["日企中国区、日企总部/全球与中国同行的议题结构和证据强度有何差异？","总部政策在中国披露中是否转化为本地边界、KPI、行动和结果？","动力电池、工业自动化、工业机器人与汽车的重大议题如何分化？","预设主题与无监督主题模型在哪些地方一致，哪些地方受到语言、模板和公司身份干扰？"]
    for i,q in enumerate(qs,1): y-=bullet(c,f"<b>Q{i}.</b> {q}",y,[TEAL,GREEN,GOLD,NAVY][i-1],size=9.5)+12
    label(c,"分析逻辑",y-8,NAVY); y-=38
    box(c,"<b>样本与质量</b><br/>报告登记、去重、提取质量、边界说明",36,y-90,158,90,PALE); box(c,"<b>双轨语义</b><br/>审计锚点 + TF-IDF/NMF/LSA",218,y-90,158,90,PALE); box(c,"<b>证据解释</b><br/>主题、数字、行动、鉴证、页码",400,y-90,158,90,PALE)
    y-=125; para(c,"研究坚持公司-年度等权，不以PDF长度或文本块数量代替企业权重。综合评分衡量披露质量，不评价真实环境或社会绩效。",42,y,510,9.2,14,RED); c.showPage()

    # 3 sample
    header(c,"样本设计",3); title(c,"样本：核心横向 + 公司内部纵向","33份报告；13份核心横向，20份历史趋势")
    core=registry[registry.analysis_scope.eq("core")]; tab=core.groupby(["disclosure_level","industry_pair"]).size().unstack(fill_value=0)
    y=H-132; label(c,"核心样本构成",y); y-=28
    for level,row in tab.iterrows():
        para(c,f"<b>{level}</b>　"+"　".join(f"{k}: {v}" for k,v in row.items() if v),42,y,510,8.8,13); y-=28
    label(c,"公司与报告边界",y-2); y-=30
    for _,r in core.sort_values(["industry_pair","company"]).iterrows():
        note=(str(r.selection_note)[:42] if pd.notna(r.selection_note) else "")
        para(c,f"- {r.company} | {r.report_year} | {r.report_type} | {r.industry_pair} {(' | '+note) if note else ''}",44,y,505,7.7,11.5,MUTED); y-=18
    box(c,"<b>缺口：</b>日产中国、比亚迪、上海电气独立报告未能从可靠官方来源稳定取得。三菱电机中国入口与本田中国官网提供的是集团报告，不视为中国经营边界披露。",36,70,523,74,colors.HexColor("#FFF4F1"),8.5,RED); c.showPage()

    # 4 quality
    header(c,"数据质量",4); title(c,"先审计文本，再解释语义","32份通过自动质量门槛；1份需人工复核")
    img(c,FIG/"text_quality.png",45,H-430,505,290); label(c,"质量控制",H-458); y=H-482
    for col,tx in [(TEAL,"逐页提取并保留 document-page-chunk 标识，所有引用可回到PDF页码。"),(GREEN,"控制乱码率、可读字符比例、采样上限与重复文件，避免长报告天然占优。"),(GOLD,"扫描版、目录、表格和页眉页脚仍可能造成噪声；低置信文本显式保留，不强制分类。")]: y-=bullet(c,tx,y,col)+8
    box(c,"<b>解释后果：</b>中文可提取性和数字识别通常优于日英文排版，因此跨语言绝对密度必须与报告类型、低置信占比共同阅读。",36,74,523,76,PALE,8.8); c.showPage()

    # 5 scorecard
    header(c,"综合画像",5); title(c,"披露能力画像：看分项，不看单一排名","六维透明评分；总部报告的中国本土化为不适用")
    img(c,FIG/"scorecard.png",36,H-490,523,375); label(c,"解释",H-510); y=H-535
    for col,tx in [(TEAL,"<b>没有单一冠军，而是三种领先方式。</b>日立中国以量化与目标96.2、覆盖9/10主题领先；上汽行动与结果100；宁德时代行业重大性100，分别代表“完整型、执行型、行业聚焦型”。"),(GREEN,"<b>总部报告的优势集中在治理。</b>三菱电机全球治理与鉴证80.6，为全样本最高；但行业重大性仅2.7，说明治理体系完整不等于行业议题落得深。"),(GOLD,"<b>中国区报告不是总部报告的弱化版。</b>日立中国和松下中国综合披露分68.9、67.7，均高于各自总部；主因是本地数字、项目和结果更密集，而非主题更多。")]: y-=bullet(c,tx,y,col, size=8.7)+7
    c.showPage()

    # 6 ESG density
    header(c,"E/S/G结构",6); title(c,"E/S/G 密度：社会议题并非总是弱项","关键词每万字归一化；适合同语言或同公司比较")
    img(c,FIG/"esg_density.png",45,H-475,505,345); label(c,"结构性观察",H-500); y=H-525
    for col,tx in [(TEAL,"<b>宁德时代的E/S/G总密度最高且最均衡：</b>E 114.6、S 95.7、G 80.1；不是只强调电池减碳，而是把供应链、员工与治理并入价值链叙事。"),(GREEN,"<b>汇川是典型的S驱动型自动化企业：</b>S密度150.6，高于E的98.6和G的45.7；员工、安全与培训构成其披露中心。"),(GOLD,"<b>日企中国区的E/S表达强、G表达弱。</b>日立中国E/S分别124.1/118.4，但G仅25.7；与中国上市公司治理模板形成明显反差。")]: y-=bullet(c,tx,y,col,size=8.8)+8
    c.showPage()

    # 7 ten themes
    header(c,"十大主题",7); title(c,"公共 ESG 框架之下的公司差异","报告内文本块占比；其他/低置信不被强制解释")
    img(c,FIG/"theme_heatmap.png",34,H-505,527,390); label(c,"读图方法",H-530); y=H-552
    y-=bullet(c,"<b>日企中国区最集中在气候(20.0%)和员工安全(20.4%)，两项合计40.4%；</b>总部/全球相应为10.2%和11.8%。中国区披露把集团议题转成工厂、员工和项目语言。",y,TEAL,size=8.7)+7
    y-=bullet(c,"<b>中国企业治理主题占9.2%，约为日企中国区2.4%的3.8倍；</b>供应链尽责也高2.7个百分点。差距指向监管式和价值链式披露，而非单纯主题缺失。",y,GREEN,size=8.7)+7
    y-=bullet(c,"总部/全球“其他/低置信”均值43.8%，接近中国企业22.5%的两倍；因此热力图中总部颜色偏浅同时包含语言覆盖和报告体裁效应。",y,GOLD,size=8.7)+7
    c.showPage()

    # 8 E deep dive
    header(c,"环境议题",8); title(c,"E：从碳目标走向资源与价值链","气候能源、循环资源、污染自然三类主题")
    label(c,"行业重点",H-130); y=H-155
    items=[(TEAL,"动力电池","气候主题占20.0%，为四行业最高；循环资源7.1%也居前。价值主张已从工厂节能扩展到矿产、范围3与回收闭环。"),(GREEN,"工业自动化","气候16.7%、员工安全16.4%，形成“双核心”；产品能效和客户侧减排把环境议题直接连接收入逻辑。"),(GOLD,"工业机器人","员工安全12.5%高于气候6.3%，说明行业的首要ESG接口是人机安全、技能和可靠性，而非碳叙事。"),(NAVY,"汽车","治理11.0%、气候9.7%、循环8.0%并列成组，反映车型转型需要同时处理资本配置、制造减碳与材料循环。")]
    for col,name,tx in items: y-=bullet(c,f"<b>{name}：</b>{tx}",y,col,size=9.2)+13
    label(c,"证据提示",y-4); y-=35
    curated_environment = [
        "[中国松下 2025, p.22] 废弃物再资源化与循环经济项目，体现中国区行动和资源闭环。",
        "[宁德时代 2025, p.31] 供应商ESG、负责任矿产与电池价值链风险相连接。",
        "[汇川技术 2024, p.22] 气候风险进入三道风险防线，并与治理责任体系结合。",
        "[上汽集团 2025, p.14] 合规、公平竞争与低碳制造共同纳入经营治理叙事。",
    ]
    for tx in curated_environment: para(c,tx,42,y,510,8.1,12,MUTED); y-=32
    box(c,"<b>判断：</b>环境披露的下一步不是增加“绿色”词频，而是把基准年、边界、目标年、范围1/2/3、资本投入和减排结果连成可复核链条。",36,70,523,70,PALE,8.7); c.showPage()

    # 9 S
    header(c,"社会议题",9); title(c,"S：员工安全、技能与供应链责任","制造业社会议题的主轴不是单一公益投入")
    y=H-132; label(c,"四层社会价值链",y); y-=34
    for i,(nm,tx,col) in enumerate([("员工","职业健康、安全生产、技能转型、多元与人才保留",TEAL),("产品与客户","产品质量、功能安全、数据安全、负责任创新",GREEN),("供应链劳动者","人权尽调、劳工标准、申诉与供应商能力建设",GOLD),("社区","本地就业、教育、公益与工厂周边影响",NAVY)]):
        box(c,f"<b>{i+1}. {nm}</b><br/>{tx}",36+(i%2)*267,y-86-(i//2)*108,250,86,[PALE,colors.HexColor("#F1FAF5"),colors.HexColor("#FFF7E8"),colors.HexColor("#EEF2F8")][i],8.7)
    y-=235; label(c,"分析发现",y); y-=28
    for col,tx in [(TEAL,"<b>员工安全是唯一跨四行业都进入前两位的主题。</b>占比从机器人12.5%到动力电池16.9%，说明制造业S议题首先是运营连续性问题。"),(GREEN,"<b>汇川的S密度150.6为样本最高，</b>日立中国118.4、宁德时代95.7随后；三者都把培训、安全和员工制度与行动词结合。"),(GOLD,"<b>供应链尽责在智能制造/数字化达到8.1%，在工业自动化为6.2%。</b>这提示供应链议题已从矿产扩散到关键部件、网络与交付韧性。")]: y-=bullet(c,tx,y,col,size=8.9)+9
    c.showPage()

    # 10 G
    header(c,"治理议题",10); title(c,"G：从制度存在走向风险闭环","治理、商业道德、数据安全与鉴证")
    label(c,"治理证据链",H-130); y=H-160
    steps=[("职责","董事会/委员会/管理层责任"),("识别","重大性、风险清单与利益相关方"),("控制","政策、流程、培训、举报与审计"),("结果","事件、整改、指标、处罚与趋势"),("可信度","第三方鉴证与边界说明")]
    for i,(a,b) in enumerate(steps):
        x=36+i*104; c.setFillColor([TEAL,GREEN,GOLD,NAVY,RED][i]); c.circle(x+28,y,18,fill=1,stroke=0); c.setFillColor(colors.white); c.setFont(FONT,10); c.drawCentredString(x+28,y-4,str(i+1)); para(c,f"<b>{a}</b><br/>{b}",x,y-30,92,7.6,11,MUTED)
    label(c,"报告差异",H-330); y=H-355
    for col,tx in [(TEAL,"<b>治理出现两种高分路径：</b>三菱电机全球以制度和鉴证得80.6；宁德时代、上汽分别54.3、53.7，更多来自治理主题密度与行动结果。"),(GREEN,"<b>中国企业治理主题均值9.2%，日企中国区仅2.4%。</b>这不是总部没有治理，而是中国区报告更少把董事会、风险和内控写成本地经营证据。"),(GOLD,"<b>鉴证仍不是差异来源。</b>各组外部鉴证文本块均低于1.3%，企业之间真正拉开差距的是量化结果和行动制度，而非鉴证措辞。"),(NAVY,"<b>数据安全仍是白区。</b>各组主题占比仅0.7%-1.7%，与智能工厂和联网产品的重要性不匹配，是最值得下一轮定向检索的议题。")]: y-=bullet(c,tx,y,col,size=9)+10
    box(c,"<b>建议：</b>治理章节应披露风险所有者、升级路径、事件数量、整改周期和审计覆盖，而不是只列制度名称。",36,76,523,66,PALE,8.8); c.showPage()

    # 11 industry
    header(c,"行业对标",11); title(c,"四行业：重大议题决定可比边界","同业比较优先于简单国别比较")
    img(c,FIG/"industry_theme.png",36,H-430,523,300); label(c,"行业行动清单",H-455); y=H-480
    for col,tx in [(TEAL,"<b>动力电池的差异化不在“是否谈碳”，而在价值链长度。</b>宁德时代把气候23.3%、产品12.0%和供应链议题串联；松下中国更集中于气候22.0%和员工19.3%。"),(GREEN,"<b>工业自动化存在“员工型”和“治理型”两条路径。</b>汇川员工主题28.0%、供应链12.7%；三菱电机全球治理17.3%，同业比较不应压成单一排名。"),(GOLD,"<b>机器人行业最分化。</b>新时达产品责任和员工安全各12.1%，行业重大性95.1；安川更偏治理12.7%，发那科则员工14.7%但量化较弱。"),(NAVY,"<b>汽车形成执行与制度的互补。</b>上汽行动结果100、治理主题14.7%；本田全球人权和员工各10.0%，但行动结果仅0.8，体裁差异非常明显。")]: y-=bullet(c,tx,y,col,size=8.7)+7
    c.showPage()

    # 12 evidence maturity
    header(c,"证据成熟度",12); title(c,"从愿景到鉴证：报告证据在哪一层","愿景/一般叙述/行动制度/量化结果/外部鉴证")
    img(c,FIG/"evidence_maturity.png",38,H-465,520,335); label(c,"成熟度解释",H-490); y=H-515
    for col,tx in [(TEAL,"<b>中国企业有51.6%的文本块进入行动/制度或量化结果，</b>总部/全球仅18.1%；这正是行动密度48.3 vs 13.9的结构来源。"),(GREEN,"<b>日企中国区的量化结果占29.5%，高于中国企业25.9%，</b>但行动/制度仅19.7% vs 25.7%。其优势是“数字多”，短板是数字与制度闭环连接不足。"),(GOLD,"<b>中国区入口是明显异常值：</b>一般叙述62.7%、愿景承诺33.3%，行动和量化结果各1.3%；它更像集团信息入口，而非中国经营报告。")]: y-=bullet(c,tx,y,col,size=8.8)+8
    c.showPage()

    # 13 localization
    header(c,"本土化",13); title(c,"本土化：主题相似不等于经营边界充分","中国法规、实体、地点、KPI、责任人和结果缺一不可")
    img(c,FIG/"local_global_alignment.png",60,H-390,475,260); label(c,"三种状态",H-420); y=H-448
    for col,tx in [(TEAL,"<b>松下0.953：</b>结构最接近，但中国报告气候占22.0%、总部14.7%；中国区把集团气候议题强化为工厂和项目叙事。"),(GREEN,"<b>日立0.925：</b>中国报告员工安全21.4%，总部12.7%；相似度高的同时，本地员工议题被明显放大。"),(GOLD,"<b>三菱电机0.894：</b>差异最大，全球治理17.3%，中国入口仅0.7%；所谓本地化缺口具体落在治理责任没有进入中国边界。")]: y-=bullet(c,tx,y,col,size=9)+10
    box(c,"松下、日立、三菱电机主题一致性约0.89-0.95；但年份、语言和报告类型同时影响数值，因此一致性是筛查指标，不是本土化得分。",36,76,523,72,PALE,8.8); c.showPage()

    # 14 topics NLP
    header(c,"无监督 NLP",14); title(c,"模型发现：ESG主题之外还有“报告结构”","按中英日分别训练 TF-IDF/NMF，共21个主题")
    img(c,FIG/"advanced_nlp_topics_distinctive.png",36,H-465,523,340); label(c,"稳健性结论",H-490); y=H-515
    y-=bullet(c,f"<b>21个主题中12个({adv['mapped_topic_share']*100:.0f}%)可映射到ESG框架。</b>稳定出现的实质主题包括英文能源/排放、中文供应链/产品、中文员工/安全和日文能源。",y,TEAL,size=8.8)+8
    y-=bullet(c,"<b>另外9个主题揭示报告的“第二层结构”：</b>公司身份词、目录/委员会、战略口号与财务模板。这些不是噪声而已，它们反映企业如何组织和包装ESG叙事。",y,GREEN,size=8.8)+8
    y-=bullet(c,f"<b>23%的块级一致率支持“双轨模型”。</b>审计主题适合可比性，无监督主题适合发现叙事结构；两者交集才是高稳健insight。",y,GOLD,size=8.8)+8
    c.showPage()

    # 15 distinctive
    header(c,"叙事策略",15); title(c,"中文同语种差异：制度化披露 vs 项目型叙事","加权 log-odds；只比较中文报告以控制语言混杂")
    label(c,"中国企业区别词",H-135); y=H-160
    a=distinct[distinct.group.eq("中国企业")].head(14); para(c,"　".join(f"{r.phrase}({r.weighted_log_odds_z:.1f})" for _,r in a.iterrows()),42,y,510,10,17,INK); y-=80
    label(c,"日企中国区区别词",y); y-=25
    b=distinct[distinct.group.eq("中国区")].head(14); para(c,"　".join(f"{r.phrase}({r.weighted_log_odds_z:.1f})" for _,r in b.iterrows()),42,y,510,10,17,INK); y-=90
    label(c,"解释",y); y-=28
    for col,tx in [(TEAL,"<b>中国企业的最高区分词是治理(z=7.9)、风险(6.2)、质量(6.2)。</b>它们共同构成“责任对象-控制机制-报告期间”的制度化句法。"),(GREEN,"<b>日企中国区最高区分词是中国(z=16.7)、活动(9.0)、事业(7.3)、改善(6.9)。</b>它们共同构成“地点-项目-持续改善”的在地化句法。"),(GOLD,"<b>真正的差异不是谁谈ESG更多，而是论证方式不同：</b>中国企业用治理结构建立可信度，日企中国区用项目案例建立可信度。最佳报告应把两种方式结合。")]: y-=bullet(c,tx,y,col,size=9.2)+11
    box(c,"<b>管理启示：</b>日企中国报告可保留项目叙事优势，同时补足董事会责任、风险边界、供应链尽调和量化结果；中国企业可减少模板语言，增加因果解释与失败/整改信息。",36,72,523,82,PALE,8.7); c.showPage()

    # 16 similarity
    header(c,"语义空间",16); title(c,"文档相似度：语言与体裁是强驱动因素","字符 TF-IDF + LSA；跨语言相似度仅作诊断")
    img(c,FIG/"semantic_similarity.png",75,H-500,445,385); label(c,"诊断",H-520); y=H-545
    y-=bullet(c,f"<b>三个文档簇首先按语言/体裁分开，轮廓系数{adv['silhouette_cosine']:.2f}。</b>这说明未经多语种对齐的“高聚类质量”主要证明语言可分，而非ESG战略可分。",y,TEAL,size=8.8)+8
    y-=bullet(c,"<b>中文近邻最有业务含义：</b>宁德时代-汇川0.992，松下中国-上汽0.801，汇川-上汽0.746。共同点是完整中文报告、行动与指标密集，而非同一行业。",y,GREEN,size=8.8)+8
    y-=bullet(c,"<b>英文报告之间接近1.0是模型警报，而非战略趋同。</b>短文本和共同英文模板压过了企业差异，因此本报告不使用这些相似度形成排名。",y,GOLD,size=8.8)+8
    c.showPage()

    # 17 trend
    header(c,"纵向趋势",17); title(c,"时间变化：数字密度不是单调进步曲线","只做公司内部比较；关注口径、体裁和主题新增")
    img(c,FIG/"longitudinal_quantification.png",42,H-450,510,315); label(c,"公司趋势",H-475); y=H-500
    for col,tx in [(TEAL,"<b>宁德时代出现最清晰的量化升级：</b>数字密度从2019年的192升至2024年的267(+39%)，主张-证据缺口从0.05降至0.02。"),(GREEN,"<b>上汽的变化发生在行动而非数字：</b>2023-2024数字密度仅增1%，行动密度从41.7升至53.4(+28%)，说明报告更强调执行结果。"),(GOLD,"<b>松下中国是“先降后恢复”的U形：</b>数字密度2019年248.5、2021年83.8、2023年235.8；不能用起止点概括为持续改善。"),(NAVY,"<b>发那科量化密度稳定在39.5-46.6，行动密度长期低于6.9。</b>其披露模式稳定，但没有出现从数据表向行动叙事显著迁移。")]: y-=bullet(c,tx,y,col,size=8.7)+7
    c.showPage()

    # 18 recommendations
    header(c,"行动矩阵与边界",18); title(c,"结论转化：企业、评审与后续研究怎么做","优先补证据链，再扩大样本")
    label(c,"从本次insight导出的企业行动",H-130); y=H-155
    actions=["<b>日企中国区：</b>保留数字和项目优势，补上本地董事会/风险责任；目标是把治理主题从2.4%向中国企业9.2%的区间推进。","<b>中国企业：</b>保留51.6%的行动/量化证据优势，减少监管模板语言；增加项目因果、失败和整改解释。","<b>总部报告：</b>把成熟治理制度转译为中国实体、责任人和KPI，避免综合政策停留在一般叙述(64.9%)。","<b>行业策略：</b>围绕各自价值创造主轴设指标，而不是复制通用ESG清单：电池价值链、自动化客户减排、机器人安全、汽车生命周期。"]
    for i,a in enumerate(actions,1): y-=bullet(c,f"<b>{i}.</b> {a}",y,[TEAL,GREEN,GOLD,NAVY][i-1],size=9)+9
    label(c,"评审与研究",y-2); y-=30
    for tx in ["完成120条双人编码，计算准确率、宏平均F1、Krippendorff alpha和混淆矩阵。","补齐日产、比亚迪、上海电气独立报告，并匹配同年度、同体裁样本。","引入真正的多语种句向量，对NMF、BERTopic、审计锚点做消融实验。","把披露文本与真实指标、处罚、事故、排放和第三方评级连接，检验“说”与“做”的差距。"]: y-=bullet(c,tx,y,MUTED,size=8.6)+6
    box(c,"<b>最终边界：</b>本报告识别的是披露结构、语义主题、证据成熟度和叙事差异。任何综合分、聚类或相似度都不应被解释为企业真实ESG绩效。页码证据、数据表、Notebook和全部评分代码均已随报告交付。",36,70,523,86,colors.HexColor("#FFF4F1"),8.6,RED)
    c.save(); print(OUT)


if __name__ == "__main__": build()
