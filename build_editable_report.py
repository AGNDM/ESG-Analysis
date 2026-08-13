#!/usr/bin/env python3
"""Create transparent score audits and an editable DOCX research report."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Cm, Pt, RGBColor

ROOT=Path(__file__).resolve().parent
D=ROOT/'output/esg_semantic/data'; F=ROOT/'output/esg_semantic/figures'; OUT=ROOT/'output/editable'
OUT.mkdir(parents=True,exist_ok=True)

def pct(series):
    lo,hi=series.quantile(.05),series.quantile(.95)
    return ((series-lo)/(hi-lo)*100).clip(0,100),lo,hi

def score_audit():
    s=pd.read_csv(D/'company_scorecard.csv')
    theme=pd.read_csv(D/'theme_distribution.csv')
    gov=theme[theme.theme.isin(['治理与风险','商业道德与合规'])].groupby('document_id').theme_share.sum().to_dict()
    dims={'披露完整性':20,'量化与目标':25,'行动与结果':20,'治理与鉴证':15,'本土化':10,'行业重大性':10}
    rows=[]
    raw_map={'披露完整性':'covered_themes / 10 × 100','量化与目标':'65% × 数字密度Pctl + 35% × 目标年份密度Pctl','行动与结果':'行动词密度Pctl','治理与鉴证':'65% × 治理主题占比封顶标准化 + 35% × 鉴证密度Pctl','本土化':'中国地点/法规词密度Pctl；总部N/A','行业重大性':'行业专属词密度Pctl'}
    metrics=['numeric_per_10k','targets_per_10k','actions_per_10k','assurance_per_10k','local_per_10k','industry_per_10k']
    refs={m:(s[m].quantile(.05),s[m].quantile(.95)) for m in metrics}
    for _,r in s.iterrows():
        available=sum(w for dim,w in dims.items() if pd.notna(r[dim]))
        for dim,w in dims.items():
            val=r[dim]
            raw={
                '披露完整性':f"covered_themes={r.covered_themes:.0f}",
                '量化与目标':f"numeric_per_10k={r.numeric_per_10k:.2f}; targets_per_10k={r.targets_per_10k:.2f}",
                '行动与结果':f"actions_per_10k={r.actions_per_10k:.2f}",
                '治理与鉴证':f"governance_theme_share={gov.get(r.document_id,0):.4f}; assurance_per_10k={r.assurance_per_10k:.2f}",
                '本土化':f"local_per_10k={r.local_per_10k:.2f}" if pd.notna(val) else 'N/A for HQ/global',
                '行业重大性':f"industry_per_10k={r.industry_per_10k:.2f}",
            }[dim]
            ref={
                '披露完整性':'absolute 0-10 themes',
                '量化与目标':f"numeric P5/P95={refs['numeric_per_10k'][0]:.2f}/{refs['numeric_per_10k'][1]:.2f}; target P5/P95={refs['targets_per_10k'][0]:.2f}/{refs['targets_per_10k'][1]:.2f}",
                '行动与结果':f"P5/P95={refs['actions_per_10k'][0]:.2f}/{refs['actions_per_10k'][1]:.2f}",
                '治理与鉴证':f"governance share cap=0.25; assurance P5/P95={refs['assurance_per_10k'][0]:.2f}/{refs['assurance_per_10k'][1]:.2f}",
                '本土化':f"P5/P95={refs['local_per_10k'][0]:.2f}/{refs['local_per_10k'][1]:.2f}",
                '行业重大性':f"P5/P95={refs['industry_per_10k'][0]:.2f}/{refs['industry_per_10k'][1]:.2f}",
            }[dim]
            rows.append({'company':r.company,'document_id':r.document_id,'dimension':dim,'raw_inputs':raw,'normalization_reference':ref,'raw_formula':raw_map[dim],
                         'dimension_score':val,'nominal_weight_pct':w,'available_weight_pct':available,
                         'effective_weight_pct':(w/available*100 if pd.notna(val) else np.nan),
                         'weighted_contribution':(val*w/available if pd.notna(val) else np.nan),
                         'final_score':r['综合披露分'],'confidence':r['置信等级']})
    audit=pd.DataFrame(rows); audit.to_csv(D/'score_calculation_audit.csv',index=False,encoding='utf-8-sig')
    method=pd.DataFrame([{'dimension':k,'weight_pct':v,'formula':raw_map[k]} for k,v in dims.items()])
    method.to_csv(D/'score_methodology.csv',index=False,encoding='utf-8-sig')
    return s,audit,method

def legacy_bridge():
    old=pd.read_csv(ROOT/'esg_chunk_topics.csv'); new=pd.read_csv(D/'chunks_scored.csv.gz'); new=new[new.analysis_scope.eq('core')]
    terms={'E':['碳','碳排放','温室气体','减排','能耗','能源','可再生','环保','环境','气候','绿色','低碳','排放'],
           'S':['员工','社区','公益','安全','培训','客户','供应商','人权','多元','健康','福利','乡村振兴'],
           'G':['治理','董事会','合规','风险','审计','反腐','内控','廉洁','信息披露','监督','透明','风控']}
    old_doc=old.groupby('company').agg(chars=('char_count','sum'),E=('E_kw_hits','sum'),S=('S_kw_hits','sum'),G=('G_kw_hits','sum')).reset_index()
    rows=[]
    for company,g in new.groupby('company'):
        text=' '.join(g.text.astype(str)); chars=g.char_count.sum(); row={'company':company,'chars':chars}
        for dim,ws in terms.items(): row[dim]=sum(text.count(w) for w in ws)
        rows.append(row)
    new_doc=pd.DataFrame(rows)
    for frame,corpus in [(old_doc,'旧Analysis：数字/服务业'),(new_doc,'当前：制造业')]:
        for dim in 'ESG': frame[f'{dim}_per_10k']=frame[dim]/frame.chars*10000
        frame['corpus']=corpus
    bridge=pd.concat([old_doc,new_doc],ignore_index=True)
    bridge.to_csv(D/'legacy_analysis_cross_sector.csv',index=False,encoding='utf-8-sig')
    summary=bridge.groupby('corpus')[[f'{d}_per_10k' for d in 'ESG']].mean().round(2).reset_index()
    summary['largest_topic_share']= [pd.read_csv(ROOT/'esg_topic_summary.csv').Count.max()/len(old), np.nan]
    summary.to_csv(D/'legacy_analysis_summary.csv',index=False,encoding='utf-8-sig')
    return bridge,summary

def shade(cell,fill):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)

def table(doc,df,widths=None,font=8):
    df=df.fillna('—'); t=doc.add_table(rows=1,cols=len(df.columns)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style='Table Grid'
    for j,col in enumerate(df.columns):
        t.rows[0].cells[j].text=str(col); shade(t.rows[0].cells[j],'123047')
        for run in t.rows[0].cells[j].paragraphs[0].runs: run.font.color.rgb=RGBColor(255,255,255); run.font.bold=True; run.font.size=Pt(font)
    for _,r in df.iterrows():
        cells=t.add_row().cells
        for j,v in enumerate(r):
            cells[j].text=str(v); cells[j].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for run in cells[j].paragraphs[0].runs: run.font.size=Pt(font)
    return t

def add_title(doc,title,sub=''):
    p=doc.add_paragraph(); p.style='Title'; r=p.add_run(title); r.font.color.rgb=RGBColor(18,48,71)
    if sub: q=doc.add_paragraph(sub); q.style='Subtitle'

def insight(doc,headline,body):
    t=doc.add_table(rows=1,cols=1); t.alignment=WD_TABLE_ALIGNMENT.CENTER; shade(t.cell(0,0),'EEF6F6')
    p=t.cell(0,0).paragraphs[0]; r=p.add_run(headline+'\n'); r.bold=True; r.font.color.rgb=RGBColor(8,126,139); p.add_run(body)

def page(doc,title,sub=''):
    if len(doc.paragraphs)>0: doc.add_page_break()
    add_title(doc,title,sub)

def build_docx(scores,audit,method,bridge,legacy_summary):
    doc=Document(); sec=doc.sections[0]; sec.top_margin=Cm(1.7); sec.bottom_margin=Cm(1.6); sec.left_margin=Cm(1.8); sec.right_margin=Cm(1.8)
    styles=doc.styles; styles['Normal'].font.name='Noto Sans CJK SC'; styles['Normal'].font.size=Pt(9.5)
    add_title(doc,'中日在沪制造企业 ESG 语义分析','可编辑研究主稿 | 图表、评分公式与旧 Analysis.ipynb 方法融合版')
    doc.add_paragraph('这份DOCX是主要编辑源。所有正文、标题和表格均可修改；图表来自可复现分析流水线，可替换或重新生成。')
    insight(doc,'四个核心insight','日企中国区数字领先；中国企业行动领先；总部报告治理体系领先；行业重大性决定真正的可比边界。')
    doc.add_picture(str(F/'scorecard.png'),width=Cm(16.5))

    page(doc,'1. 研究对象与旧 Analysis 的关系','旧Notebook是跨行业参照，不与制造业样本混为一谈')
    doc.add_paragraph('Analysis.ipynb覆盖9家数字/服务业企业，当前研究覆盖13份中日制造业核心报告。旧结论不能直接移植，但其分词、每千字关键词归一化、BERTopic、topics_per_class与主题相似度步骤可用于方法复核。')
    table(doc,legacy_summary.rename(columns={'corpus':'语料','E_per_10k':'E/万字','S_per_10k':'S/万字','G_per_10k':'G/万字','largest_topic_share':'最大BERTopic占比'}).round(2))
    insight(doc,'旧模型最重要的结论是“主题塌缩”而非公司排名','旧BERTopic最大主题吸收3341/4488=74.4%的文本块，说明公共叙事和模板词压过细分主题。当前报告因此采用审计主题+NMF双轨，而没有直接沿用旧主题编号。')

    page(doc,'2. 方法流程与对应关系','每一步说明输入、输出和它解决的问题')
    method_map=pd.DataFrame([
        ['PDF逐页提取','Analysis.ipynb步骤1-2','保留页码、公司、年份、行业'],['jieba与停用词','步骤3-4','用于中文差异词和旧语料复核'],['关键词/万字归一化','步骤3、6','用于E/S/G密度和跨行业参照'],['BERTopic/topics_per_class','步骤4-5','保留为模型诊断与公司主题视角'],['审计主题锚点','当前新增','保证中日制造业可比性'],['NMF/LSA/log-odds','当前新增','发现主题、语义近邻和组间区别词'],['证据阶梯','当前新增','区分愿景、行动、数字和鉴证'] ],columns=['步骤','来源','当前用途'])
    table(doc,method_map,font=8.5)

    page(doc,'3. 评分公式：从原始指标到综合分','不再只展示结果')
    table(doc,method.rename(columns={'dimension':'维度','weight_pct':'名义权重%','formula':'计算公式'}),font=8)
    doc.add_paragraph('百分位标准化公式：Score = clip((x - P5) / (P95 - P5) × 100, 0, 100)。P5与P95在13份核心报告内计算。总部报告的“本土化”记为N/A，剩余权重由90%重新缩放至100%。')
    insight(doc,'如何读综合分','它是相对样本内的披露指数，不是绝对绩效。更适合看同一公司在哪个分项领先，以及不同公司采用了哪种披露路径。')

    page(doc,'4. 评分拆解总表','每个分数都能追溯到有效权重和贡献值')
    piv=audit.pivot(index='company',columns='dimension',values='weighted_contribution').reset_index().merge(scores[['company','综合披露分','置信等级']],on='company')
    table(doc,piv.round(1),font=6.8)
    doc.add_paragraph('完整逐行审计见 data/score_calculation_audit.csv，包括公式、维度得分、名义权重、有效权重、加权贡献和最终分。')

    page(doc,'5. 四种领先模式','综合分不是唯一叙事')
    leaders=pd.DataFrame([['日立中国','量化完整型','量化与目标96.2；覆盖9/10主题'],['上汽集团','行动执行型','行动与结果100；行动密度65.6/万字'],['宁德时代','行业价值链型','行业重大性100；E/S/G较均衡'],['三菱电机全球','治理体系型','治理与鉴证80.6，全样本最高']],columns=['公司','类型','证据'])
    table(doc,leaders,font=9); doc.add_picture(str(F/'scorecard.png'),width=Cm(16.5))

    page(doc,'6. E/S/G结构','从密度读出叙事中心')
    doc.add_picture(str(F/'esg_density.png'),width=Cm(16.5)); insight(doc,'制造业S议题不是弱项','汇川S密度150.6为样本最高；日立中国118.4。员工、安全、技能与供应链共同构成运营连续性，而不仅是公益。')

    page(doc,'7. 十大主题结构','主题占比与具体比较')
    doc.add_picture(str(F/'theme_heatmap.png'),width=Cm(16.5)); insight(doc,'中国区和中国企业采用不同可信度机制','日企中国区气候+员工占40.4%；中国企业治理占9.2%，约为日企中国区2.4%的3.8倍。前者靠项目与数字，后者靠制度与风险结构。')

    page(doc,'8. 环境议题','行业价值链比“绿色词频”更重要')
    doc.add_paragraph('动力电池气候主题20.0%、循环资源7.1%；工业自动化气候16.7%并与员工16.4%形成双核；机器人员工安全12.5%高于气候6.3%；汽车治理11.0%、气候9.7%、循环8.0%并列。')
    insight(doc,'Insight','环境价值创造路径分别是：电池价值链闭环、自动化客户侧节能、机器人安全可靠、汽车生命周期转型。')

    page(doc,'9. 社会议题','员工安全是跨行业共同主轴')
    doc.add_paragraph('员工与职业安全在四行业均进入前两位。汇川S密度150.6，日立中国118.4，宁德时代95.7；供应链尽责在智能制造/数字化占8.1%，工业自动化6.2。')
    insight(doc,'Insight','S议题与运营韧性高度重合：员工技能决定转型速度，产品安全决定市场准入，供应链劳动责任决定交付与声誉。')

    page(doc,'10. 治理议题','治理存在“体系型”和“执行型”两条路径')
    doc.add_paragraph('三菱电机全球治理与鉴证80.6，是体系型治理；宁德时代54.3、上汽53.7，更接近治理主题密度与行动结果结合的执行型治理。外部鉴证文本块各组均低于1.3%，并非当前主要区分项。')
    insight(doc,'Insight','日企中国区的机会不是复制总部治理章节，而是把责任人、升级路径、事件数量和整改周期落入中国经营边界。')

    page(doc,'11. 行业对标','同业内部也存在不同战略路径')
    doc.add_picture(str(F/'industry_theme.png'),width=Cm(16.5)); doc.add_paragraph('汇川代表员工/供应链型自动化，三菱电机全球代表治理型自动化；新时达代表产品责任型机器人，安川偏治理，发那科偏员工但量化较弱。')

    page(doc,'12. 证据成熟度','数字领先不等于闭环领先')
    doc.add_picture(str(F/'evidence_maturity.png'),width=Cm(16.5)); insight(doc,'关键读数','中国企业51.6%的文本进入行动或量化结果；总部仅18.1%。日企中国区量化结果29.5%高于中国企业25.9%，但行动/制度19.7%低于25.7%。')

    page(doc,'13. 本土化','主题对齐后的内容放大与缺失')
    doc.add_picture(str(F/'local_global_alignment.png'),width=Cm(14)); doc.add_paragraph('松下0.953：气候从总部14.7%放大到中国22.0%。日立0.925：员工安全从总部12.7%放大到中国21.4%。三菱0.894：全球治理17.3%，中国入口0.7%，差异具体落在治理责任。')

    page(doc,'14. 旧 BERTopic 结论如何被使用','保留步骤，也保留对模型失效的认识')
    old_topics=pd.read_csv(ROOT/'esg_topic_summary.csv').head(12)
    table(doc,old_topics[['topic_id','topic_name','Count','esg_bucket']],font=7.5)
    insight(doc,'主题0吸收74.4%的文本','旧结论“公共ESG叙事框架高度集中”被保留；当前报告进一步把它解释为模板词、公司身份和宽泛社会主题造成的主题塌缩。')

    page(doc,'15. topics_per_class 与公司特有主题','旧方法用于发现公司身份和业务议题')
    old_pc=pd.read_csv(ROOT/'esg_topics_per_class.csv'); show=old_pc[old_pc.topic_id.ne(0)].sort_values(['company','chunk_count'],ascending=[True,False]).groupby('company').head(2)
    table(doc,show[['company','topic_name','chunk_count','esg_bucket']],font=7)
    insight(doc,'跨行业参照','数字/服务业更容易形成数据安全、无障碍、未成年人、平台劳动者等业务特有主题；制造业则形成能效、安全、矿产和供应链主题。主题差异来自商业模式，而不只是国别。')

    page(doc,'16. 高频词与区别词','从词云升级到统计差异')
    doc.add_paragraph('旧Analysis高频词前列为风险、企业、绿色、产品、安全、技术、保护、数字、平台和用户。当前制造业差异词进一步显示：中国企业偏治理/风险/质量，日企中国区偏中国/活动/事业/改善。')
    insight(doc,'Insight','高频词回答“大家都在说什么”；加权log-odds回答“哪组更有辨识度”。两者结合后，才能区分公共ESG语言与真正的叙事策略。')

    page(doc,'17. 无监督主题与审计主题','两套模型的交集才是稳健发现')
    doc.add_picture(str(F/'advanced_nlp_topics_distinctive.png'),width=Cm(16.5)); doc.add_paragraph('21个NMF主题中12个可映射到ESG框架；块级一致率23%。无监督模型发现公司名、目录、战略口号，审计主题提供可比性。')

    page(doc,'18. 纵向变化','从数字密度到叙事升级')
    doc.add_picture(str(F/'longitudinal_quantification.png'),width=Cm(16.5)); doc.add_paragraph('宁德时代2019-2024数字密度+39%，主张-证据缺口0.05→0.02；上汽2023-2024行动密度+28%；松下中国呈U形；发那科长期稳定但行动密度低于6.9。')

    page(doc,'19. 企业行动矩阵','建议直接由数据差异导出')
    matrix=pd.DataFrame([['日企中国区','数字与项目','本地治理责任','责任人、风险事件、整改周期'],['中国企业','行动与量化','模板化解释','失败案例、因果解释、重述'],['总部/全球','治理体系','中国边界','实体、地点、KPI、负责人'],['行业报告','重大议题','通用ESG清单','价值链专属指标']],columns=['对象','已有优势','关键缺口','下一步'])
    table(doc,matrix,font=8.5)

    page(doc,'20. 编辑、复现与研究边界','DOCX是编辑源，PDF是发布版')
    doc.add_paragraph('正文可直接在Word中修改。图表PNG位于 output/esg_semantic/figures；数据表位于 output/esg_semantic/data；Notebook记录完整分析步骤。评分审计表允许复核每个维度的有效权重和贡献。')
    doc.add_paragraph('研究边界：披露分不是绩效分；旧Analysis是跨行业参照而非同一总体；BERTopic旧结果存在74.4%主题塌缩；跨语言相似度受语言和体裁驱动；120条人工编码尚待完成。')

    path=OUT/'中日在沪制造企业_ESG语义分析_可编辑主稿.docx'; doc.save(path); print(path); return path

if __name__=='__main__':
    s,a,m=score_audit(); b,ls=legacy_bridge(); build_docx(s,a,m,b,ls)
