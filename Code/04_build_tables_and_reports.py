#!/usr/bin/env python3
"""Build five APA-style evidence tables and factual reports from frozen real results."""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
LEVELS=['M0_baseline','M1_behavior','M2_student_text','M3_sequence']
LOW_PRESETS=['gemma-4-31b-high','opus-5-high','gemini-3.5-flash-low']
TITLE='The Limits of Interaction-Rich Learning Prediction: A Cross-Tutor Benchmark With Uncertainty-Aware Validation'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def md(frame):
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(str(value).replace('|','/').replace('\n',' ') for value in row)+' |' for row in frame.itertuples(index=False,name=None)])


def ci(value,low,high,decimals=3,percent=False):
    scale=100 if percent else 1
    return f'{value*scale:.{decimals}f} [{low*scale:.{decimals}f}, {high*scale:.{decimals}f}]'


def signed(value,decimals=3):
    return f'{value:+.{decimals}f}'


def display_html(frame):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(c))+'</th>' for c in frame.columns)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in frame.itertuples(index=False,name=None))+'</tbody></table>'


CSS='''body{font-family:"Times New Roman",serif;font-size:12pt;line-height:1.5;color:#111;background:white;margin:24px}h1,h2{font-size:12pt}h1{margin-bottom:0}h2{font-style:italic;font-weight:normal;margin-top:0}table{border-collapse:collapse;width:100%;border-top:1.3px solid #111;border-bottom:1.3px solid #111;margin:12px 0}th,td{border:0;text-align:center;padding:5px 8px;font-weight:normal}th{border-bottom:1px solid #111}td:first-child{text-align:left}p.note{font-size:11pt}h3{font-size:12pt;font-weight:normal}@media print{thead{display:table-header-group}tr{break-inside:avoid}body{margin:0}@page{size:A4 landscape;margin:18mm}}'''


def emit_table(folder,number,stem,title,raw,panels,note):
    raw.to_csv(folder/(stem+'.csv'),index=False)
    text=f'**Table {number}**\n\n*{title}*\n\n'
    parts=[]
    for panel,frame in panels:
        if panel:
            text+=f'**{panel}**\n\n'
            parts.append('<h3>'+html.escape(panel)+'</h3>')
        text+=md(frame)+'\n\n'
        parts.append(display_html(frame))
    text+='*Note.* '+note+'\n'
    (folder/(stem+'.md')).write_text(text,encoding='utf-8')
    body=f'<h1>Table {number}</h1><h2>{html.escape(title)}</h2>'+''.join(parts)+'<p class="note"><i>Note.</i> '+html.escape(note)+'</p>'
    (folder/(stem+'.html')).write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+CSS+'</style><body>'+body+'</body></html>',encoding='utf-8')
    return {'table':number,'stem':stem,'title':title,'note':note,'rows':len(raw),'body_html':body}


def build_tables(source,out):
    appendix=out/'07_Statistical_Appendix'
    tables=out/'06_Tables'
    tables.mkdir(parents=True,exist_ok=True)
    def load(prefix):
        matches=list(appendix.glob(prefix+'_*.csv'))
        if len(matches)!=1: raise RuntimeError(f'Ambiguous/missing appendix {prefix}: {matches}')
        return pd.read_csv(matches[0])
    a01,a03,a05,a06,a07,a08,a09=(load(p) for p in ['A01','A03','A05','A06','A07','A08','A09'])
    feature=pd.read_csv(source/'processed/early_features.csv',dtype={'student_id':'string'})
    split=pd.read_csv(source/'outputs/session_split.csv',dtype={'student_id':'string'})
    one=feature[feature.window_minutes.eq(5)].merge(split,on='student_id',validate='one_to_one')
    if len(one)!=2139 or one.student_id.duplicated().any(): raise ValueError('Invalid real cohort')
    selections=[('All retained AI sessions',one),('GRE Quantitative',one[one.instrument_id.eq('gre_quant')]),
                ('GRE Verbal',one[one.instrument_id.eq('gre_verbal')])]+[(name.title(),one[one.split.eq(name)]) for name in ['train','calibration','test']]
    sample=[]
    for label,g in selections:
        row={'group':label,'n_sessions':len(g)}
        for field in ['pretest_score_points','posttest_score_points','gain_score_points']:
            row.update({field+'_mean':g[field].mean(),field+'_sd':g[field].std(ddof=1),field+'_min':g[field].min(),field+'_max':g[field].max(),'n_missing_'+field:int(g[field].isna().sum())})
        sample.append(row)
    t1=pd.DataFrame(sample)
    d1=pd.DataFrame([{'Group':r['group'],'n':r['n_sessions'],'Pretest M':f"{r['pretest_score_points_mean']:.2f}",'Pretest SD':f"{r['pretest_score_points_sd']:.2f}",
                     'Posttest M':f"{r['posttest_score_points_mean']:.2f}",'Posttest SD':f"{r['posttest_score_points_sd']:.2f}",
                     'Gain M':f"{r['gain_score_points_mean']:.2f}",'Gain SD':f"{r['gain_score_points_sd']:.2f}"} for r in sample])
    entries=[]
    entries.append(emit_table(tables,1,'Table_1_Cohort_Characteristics','Characteristics of the Retained AI Tutoring Cohort',t1,[('',d1)],
        'The unit is an anonymous session, not a uniquely linked person. Scores range from 0 to 27; gain = posttest − pretest. Subject and split rows are overlapping partitions of the same cohort and must not be added. Split membership is identical at all four prediction times. Missing pretest/posttest/gain counts are zero. Sample SDs use n − 1. This public cohort was selected using completed assessments and whole-session participation.'))
    fixed=a01[a01.validation.eq('fixed_holdout')].sort_values(['window_minutes','model']).copy()
    d2=pd.DataFrame([{'Time (min)':int(r.window_minutes),'Model':r.model[:2],
                      'MAE [95% CI]':ci(r.mae,r.mae_ci_low,r.mae_ci_high),'RMSE':f'{r.rmse:.3f}','R²':f'{r.r2:.3f}',
                      'Coverage % [95% CI]':ci(r.coverage_90,r.coverage_ci_low,r.coverage_ci_high,1,True),
                      'Width (points)':f'{r.mean_interval_width:.2f}','Width / 27 (%)':f'{100*r.width_fraction_27:.1f}'} for r in fixed.itertuples()])
    entries.append(emit_table(tables,2,'Table_2_Fixed_Test_Performance','Fixed-Test Prediction Performance Across Four Early Windows',fixed,[('',d2)],
        'Each row uses the same 428 test sessions, with 1,283 training and 428 independent calibration sessions. M0 = pretest, subject, and form order; M1 adds early objective behavior; M2 adds train-fold TF-IDF of student text; M3 adds temporal/sequence features. All rows use the corrected supplied Ridge protocol (four inner folds, four penalties). MAE/RMSE are raw correct-answer-count points out of 27, not the standard GRE scaled score. MAE CIs use the new fixed 5,000-draw session bootstrap; original MAE CIs remain in A01. Coverage CIs are Wilson 95%; nominal coverage is 90%. Width is upper − lower after intersecting [0,27]. CIs are pointwise and conditional on fitted models.'))
    primary=a03.sort_values(['window_minutes','model','reference_model']).copy()
    d3=pd.DataFrame([{'Time (min)':int(r.window_minutes),'Contrast':r.model[:2]+' − '+r.reference_model[:2],'ΔMAE':signed(r.mae_difference),
                      'Original 95% CI':f'[{signed(r.original_ci_low)}, {signed(r.original_ci_high)}]',
                      'Δ / 27 (%)':signed(100*r.difference_fraction_27)} for r in primary.itertuples()])
    entries.append(emit_table(tables,3,'Table_3_Paired_Incremental_Validity','Paired Changes in Fixed-Test Absolute Error',primary,[('',d3)],
        'All contrasts pair the same 428 test sessions. ΔMAE = later-model absolute error − reference-model absolute error; negative values favor added information. The displayed primary intervals retain the original 2,000-draw pointwise percentile bootstrap. Independent new 5,000-draw intervals are retained alongside them in this CSV and Appendix A03. No multiplicity correction, equivalence margin, or winner selection is applied. One near-zero 5-minute M1−M0 interval changes classification across Monte Carlo streams without changing its positive point estimate; this is not treated as new confirmatory evidence.'))
    preset=[]
    for name,g in a05[a05.window_minutes.eq(30)].groupby('ai_model_preset_id',sort=True):
        m0=g[g.model.eq(LEVELS[0])].iloc[0]
        m3=g[g.model.eq(LEVELS[3])].iloc[0]
        delta=a06[a06.window_minutes.eq(30)&a06.ai_model_preset_id.eq(name)].iloc[0]
        if not (m0.n==m3.n==delta.n): raise ValueError('Unpaired target preset')
        row={'ai_model_preset_id':name,'n':int(m0.n),'window_minutes':30,'mae_difference_M3_minus_M0':delta.mae_difference,
             'paired_ci_low':delta.new_resampling_ci_low,'paired_ci_high':delta.new_resampling_ci_high,'bootstrap_draws':5000}
        for label,series in [('M0',m0),('M3',m3)]:
            for field in ['mae','mae_ci_low','mae_ci_high','rmse','r2','coverage_90','coverage_ci_low','coverage_ci_high','mean_interval_width','width_fraction_27','n_covered','n_train','n_calibration']:
                row[label+'_'+field]=series[field]
        preset.append(row)
    t4=pd.DataFrame(preset)
    d4a=pd.DataFrame([{'Held-out AI preset':r.ai_model_preset_id,'n':r.n,'M0 MAE':f'{r.M0_mae:.3f}','M3 MAE':f'{r.M3_mae:.3f}',
                       'M3 − M0':signed(r.mae_difference_M3_minus_M0),'Paired 95% CI':f'[{signed(r.paired_ci_low)}, {signed(r.paired_ci_high)}]'} for r in t4.itertuples()])
    d4b=pd.DataFrame([{'Held-out AI preset':r.ai_model_preset_id,'n':r.n,'M0 coverage (%)':f'{100*r.M0_coverage_90:.1f}',
                       'M3 coverage (%)':f'{100*r.M3_coverage_90:.1f}','M0 width':f'{r.M0_mean_interval_width:.2f}',
                       'M3 width':f'{r.M3_mean_interval_width:.2f}','M3 width / 27 (%)':f'{100*r.M3_width_fraction_27:.1f}'} for r in t4.itertuples()])
    entries.append(emit_table(tables,4,'Table_4_Cross_Preset_Transfer','Prediction Error and Interval Performance in Unseen AI Presets',t4,[('Panel A. Error and paired change',d4a),('Panel B. Coverage and resolution',d4b)],
        'Results use the 30-minute window; all 14 distinct presets are retained, including reasoning settings and the two subject-specific Sonnet versions. Each target preset is absent from its source training, tuning, and calibration. n counts target sessions; their sum is 2,139. Paired CIs are new 5,000-draw session-bootstrap intervals conditional on fitted predictions, not simultaneous or unconditional transfer intervals. Coverage targets 90%; widths are GRE points and width/27 is relative to the 27-point scale. Exact Wilson intervals and all M0–M3/windows are in A05/A09. Source-model fits share training observations, and participant overlap is incompletely identifiable.'))
    utility=[]
    for validation,label in [('fixed_holdout','Fixed test: all sessions'),('leave_preset_out_pooled','Unseen presets: session weighted')]:
        for model in [LEVELS[0],LEVELS[3]]:
            r=a09[(a09.validation==validation)&(a09.window_minutes==30)&a09.model.eq(model)&a09.grouping.eq('overall')].iloc[0]
            utility.append({**r.to_dict(),'display_group':label,'ci_basis':'Wilson','n_sessions':int(r.n),'n_presets':14})
    for instrument in ['gre_quant','gre_verbal']:
        r=a09[a09.validation.eq('leave_preset_out_pooled')&a09.window_minutes.eq(30)&a09.model.eq(LEVELS[3])&a09.grouping.eq('instrument_id')&a09.instrument_id.eq(instrument)].iloc[0]
        utility.append({**r.to_dict(),'display_group':'Unseen presets: '+('GRE Quantitative' if instrument=='gre_quant' else 'GRE Verbal'),'ci_basis':'Wilson','n_sessions':int(r.n),'n_presets':13})
    for name in LOW_PRESETS:
        r=a09[a09.validation.eq('leave_preset_out_pooled')&a09.window_minutes.eq(30)&a09.model.eq(LEVELS[3])&a09.grouping.eq('instrument_x_preset')&a09.instrument_id.eq('gre_quant')&a09.ai_model_preset_id.eq(name)].iloc[0]
        utility.append({**r.to_dict(),'display_group':'Quant / '+name,'ci_basis':'Wilson','n_sessions':int(r.n),'n_presets':1})
    for model in [LEVELS[0],LEVELS[3]]:
        r=a07[a07.window_minutes.eq(30)&a07.model.eq(model)&a07.estimand.eq('preset_macro')&a07.bootstrap_scheme.eq('preset_cluster')].iloc[0]
        utility.append({**r.to_dict(),'n':int(r.n_sessions),'display_group':'Unseen presets: equal-preset macro','grouping':'preset_macro','ci_basis':'Preset-cluster percentile','n_sessions':int(r.n_sessions),'n_presets':14})
    t5=pd.DataFrame(utility)
    d5=pd.DataFrame([{'Group (30 min)':r.display_group,'Model':r.model[:2],'n sessions':int(r.n_sessions),'Coverage % [95% CI]':ci(r.coverage_90,r.coverage_ci_low,r.coverage_ci_high,1,True),
                     'Width (points)':f'{r.mean_interval_width:.2f}','Width / 27 (%)':f'{100*r.width_fraction_27:.1f}','CI basis':r.ci_basis} for r in t5.itertuples()])
    entries.append(emit_table(tables,5,'Table_5_Interval_Coverage_and_Resolution','Coverage and Resolution of Nominal 90% Prediction Intervals',t5,[('',d5)],
        'Rows overlap and are not extra observations. Wilson CIs summarize observed covered session counts; equal-preset macro rows give each of 14 presets equal weight and use 5,000 preset-cluster resamples. n sessions is 2,139 for macro rows, but the resampling unit is the 14 presets. The three Quantitative/preset cells were highlighted after earlier results and are descriptive cases, not multiplicity-adjusted discoveries; all 26 subject×preset cells remain in A09 and Figure 4. Width/27 measures numerical resolution, not validated decision utility. Two-stage and all-window results are in A07/A08. Novel-preset distribution shift has no guaranteed 90% group-conditional coverage.'))
    (tables/'Main_Tables_APA7.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Main Tables</title><style>'+CSS+'</style><body>'+''.join('<section style="break-after:page">'+r['body_html']+'</section>' for r in entries)+'</body></html>',encoding='utf-8')
    pd.DataFrame([{'media_type':'table','label':f"Table {e['table']}",'csv_file':e['stem']+'.csv','title':e['title'],'legend':e['note'],'legend_characters':len(e['note']),'native_cell_table':True} for e in entries]).to_csv(tables/'CJAI_Table_Upload_Metadata.csv',index=False)
    for e in entries:
        if len(e['note'])>2000: raise ValueError('CJAI table legend exceeds 2000 characters')
    (tables/'Table_Formatting_and_Numbering_Notes.md').write_text('''# Table format and upload notes

Five main tables are supplied as full-precision CSV, a readable Markdown version, and editable native HTML table cells. Numbering and italic Title Case titles follow the user-requested APA 7 presentation; HTML uses top/header/bottom horizontal rules without vertical cell borders and Times New Roman. CSV has no display rounding. Display rounding is MAE/changes/R² to three decimals, widths/descriptives to two, percentages to one, and n to integers. Do not sum overlapping sample/group rows.

For CJAI upload, use native table cells rather than screenshots, omit blank rows, and take the title/legend from CJAI_Table_Upload_Metadata.csv. Its title field intentionally excludes the table number because the submission interface numbers tables automatically. APA display numbering is separate from upload metadata. This does not claim that CJAI mandates APA author-date references; its verified guide uses numbered citations. Sources: [APA table setup](https://apastyle.apa.org/style-grammar-guidelines/tables-figures/tables) and the CJAI source verification in Appendix CJAI_Official_Source_Check.json.
''',encoding='utf-8')
    # Keep all real sensitivity outcomes and their sample sizes, outside the five main tables.
    supplemental={'sensitivity_metrics.csv':'A16_All_Sensitivity_Model_Results.csv','sensitivity_sample_counts.csv':'A16b_Sensitivity_Sample_Counts.csv',
                  'sensitivity_paired_comparisons.csv':'A16c_All_Sensitivity_Paired_Contrasts.csv','irt_availability.csv':'A16d_IRT_Availability.csv'}
    for name,target in supplemental.items(): shutil.copyfile(source/'outputs/robustness'/name,appendix/target)
    cv=read_json(source/'outputs/advanced/run_manifest.json')
    metadata={'registration_status':'Unregistered secondary analysis; post hoc extensions explicitly labelled',
              'primary_Ridge':{'inner_folds':4,'candidates':4,'alphas':[0.1,1,10,100],'fixed_tasks':16,'leave_preset_out_tasks':224},
              'advanced_common_budget':{'inner_folds':3,'candidates_per_family':4,'completed_tasks':96,'grids':cv['grids']},
              'selection':'Training-only CV MAE; calibration and test do not select hyperparameters. No new fitting or model/window selection in this finalization.',
              'optimizer_amendment':cv.get('optimizer_convergence'),'split':{'train':1283,'calibration':428,'test':428},
              'primary_intervals':'Original 2000 pointwise paired draws retained; new5000 streams separately labelled.',
              'macro_bootstrap':'5000 fixed-preset cluster and preset-then-session sensitivity draws; no source-model/calibration refitting.'}
    (appendix/'CV_Budgets_and_Selection_Metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return {'t1':t1,'t2':fixed,'t3':primary,'t4':t4,'t5':t5,'a07':a07,'a08':a08,'a09':a09,'entries':entries}


def build_reports(source,out,data):
    app=out/'07_Statistical_Appendix'
    def load(prefix): return pd.read_csv(next(app.glob(prefix+'_*.csv')))
    def link(stem,label=None): return f'[{label or stem}](06_Tables/{stem}.csv)'
    t1,t2,t3,t4,t5=data['t1'],data['t2'],data['t3'],data['t4'],data['t5']
    a07,a08,a09=data['a07'],data['a08'],data['a09']
    fixed30=t2[t2.window_minutes.eq(30)].set_index('model')
    pooled30=a07[a07.window_minutes.eq(30)&a07.bootstrap_scheme.eq('preset_cluster')]
    weighted=pooled30[pooled30.estimand.eq('session_weighted')].set_index('model')
    macro=pooled30[pooled30.estimand.eq('preset_macro')].set_index('model')
    deltas30=a08[a08.window_minutes.eq(30)]
    c=t3[t3.window_minutes.eq(30)].set_index(['model','reference_model'])
    stability=load('A10')
    original_stability=stability[stability.interval_stream.eq('original_2000')&stability.grouping.eq('all')].iloc[0]
    rep=load('A14')
    repeat=load('A12b')
    truncation=load('A13').sort_values('window_minutes')
    original_audit=read_json(source/'outputs/official/INDEPENDENT_VERIFICATION_AUDIT.json')
    score=read_json(source/'processed/qa_summary.json')
    pivot=t2.pivot(index='window_minutes',columns='model',values='mae').reindex(columns=LEVELS)
    pivot.columns=[v[:2] for v in pivot.columns]
    pivot=pivot.map(lambda v:f'{v:.3f}').reset_index().rename(columns={'window_minutes':'Minutes'})
    delta_display=deltas30[['estimand','bootstrap_scheme','mae_difference','new_resampling_ci_low','new_resampling_ci_high']].copy()
    for col in ['mae_difference','new_resampling_ci_low','new_resampling_ci_high']:
        delta_display[col]=delta_display[col].map(lambda v:f'{v:+.4f}')
    lows=t5[t5.display_group.str.startswith('Quant /')]
    lowdisplay=pd.DataFrame([{'Group':r.display_group,'Covered / n':f'{int(r.n_covered)}/{int(r.n_sessions)}','Coverage % [Wilson 95% CI]':ci(r.coverage_90,r.coverage_ci_low,r.coverage_ci_high,2,True),
                             'Width (points)':f'{r.mean_interval_width:.3f}','Width / 27 (%)':f'{100*r.width_fraction_27:.2f}'} for r in lows.itertuples()])
    def save(name,text): (out/name).write_text(text.strip()+'\n',encoding='utf-8')
    cn_delta='；'.join(f"{r.model[:2]}−{r.reference_model[:2]}：{r.mae_difference:+.3f}，原95%CI [{r.original_ci_low:+.3f}, {r.original_ci_high:+.3f}]" for r in t3[t3.window_minutes.eq(30)].itertuples())
    macro_cluster=deltas30[deltas30.estimand.eq('preset_macro')&deltas30.bootstrap_scheme.eq('preset_cluster')].iloc[0]
    weighted_cluster=deltas30[deltas30.estimand.eq('session_weighted')&deltas30.bootstrap_scheme.eq('preset_cluster')].iloc[0]
    save('01_Executive_Result_Summary_CN.md',f'''# 投稿级结果摘要

建议题名：*{TITLE}*。

**结论：现有证据不支持稳定的过程信息增量预测效度。** 这表示在本数据、已检验的特征和模型配置下没有观察到稳定提升；不等同于证明任何交互或语义信息绝对无用，也不是等价性或无效性检验。

真实样本为2,139场公开主研究AI辅导会话，固定训练/独立校准/测试为1,283/428/428。14种distinct导师预设包含推理设置与学科特异版本，不应称为14个独立随机实验。全部5/10/20/30分钟和M0–M3结果均保留，未更换模型、时间窗或删除不利样本。[样本表](06_Tables/Table_1_Cohort_Characteristics.csv)

30分钟固定测试集Ridge MAE：M0={fixed30.loc[LEVELS[0],'mae']:.3f}、M1={fixed30.loc[LEVELS[1],'mae']:.3f}、M2={fixed30.loc[LEVELS[2],'mae']:.3f}、M3={fixed30.loc[LEVELS[3],'mae']:.3f}分。配对差异为{cn_delta}。原2,000次点态区间保留为主报告，新5,000次流在附录并列，均未做多重比较校正。[性能](06_Tables/Table_2_Fixed_Test_Performance.csv)；[配对增量](06_Tables/Table_3_Paired_Incremental_Validity.csv)

30分钟跨预设合并MAE：会话加权M0={weighted.loc[LEVELS[0],'mae']:.3f}、M3={weighted.loc[LEVELS[3],'mae']:.3f}，M3−M0={weighted_cluster.mae_difference:+.3f}，预设层95%CI [{weighted_cluster.new_resampling_ci_low:+.3f}, {weighted_cluster.new_resampling_ci_high:+.3f}]。预设等权宏平均M0={macro.loc[LEVELS[0],'mae']:.3f}、M3={macro.loc[LEVELS[3],'mae']:.3f}，差={macro_cluster.mae_difference:+.3f}，CI [{macro_cluster.new_resampling_ci_low:+.3f}, {macro_cluster.new_resampling_ci_high:+.3f}]。两阶段重抽样也完整提供。这些区间仍条件于原拟合，不能消除共享来源训练集、校准估计或未知人物重叠带来的依赖。[14预设主表](06_Tables/Table_4_Cross_Preset_Transfer.csv)；[重抽样](07_Statistical_Appendix/A08_Leave_Preset_Out_Pooled_Contrasts.csv)

跨预设M3覆盖率={100*weighted.loc[LEVELS[3],'coverage_90']:.1f}%，平均宽度={weighted.loc[LEVELS[3],'mean_interval_width']:.2f}分，占27题量尺的{100*weighted.loc[LEVELS[3],'width_fraction_27']:.1f}%。总体接近90%不能代表群组覆盖。数学/Gemma4、Opus5与Gemini3.5低覆盖案例的分母、Wilson区间及全部26个学科×预设格均保留；不得由此声称未见预设有90%理论保证。[区间实用性](06_Tables/Table_5_Interval_Coverage_and_Resolution.csv)

96项高级实验的原80个增量区间中，{int(original_stability.pointwise_beneficial)}项完全低于零，{int(original_stability.pointwise_worse)}项高于零，{int(original_stability.interval_includes_zero)}项跨零；孤立有利组合不构成稳定提升。英文编码器30分钟有{int(truncation[truncation.window_minutes.eq(30)].iloc[0].truncated_texts)} / 2,139段输入被256-token截断，不能否定所有语义表征。[稳定性](07_Statistical_Appendix/A10_Advanced_Contrast_Stability_Overview.csv)；[截断](07_Statistical_Appendix/A13_Encoder_Truncation_By_Window.csv)

边界：公开队列依赖整场完成/参与筛选；推断对象是保留完成者；预设与采集批次有混杂；匿名会话不能可靠链接同一人；模型预训练污染未知。本研究是未注册二次分析及明确标记的事后整理，不提供教学行为因果解释。没有新增人工编码、专家评价、问卷或实验。

数据快照、{score['assessment_answer_rows_checked']:,}条评分与本研究预测审计成功，必须与原论文strict verification未完全通过区分。原文独立核对{original_audit['passed_or_receipt_reused']}/{original_audit['validator_count_including_reused_snapshot']}项通过或复用成功记录，数值容差差异仍原样保留。论文主线应是增量效度检验、跨预设压力测试和区间可靠性；本阶段没有撰写整篇论文。[完整审计](04_Leakage_Provenance_Audit.md)
''')
    save('02_Results_Technical_EN.md',f'''# Technical Evidence for Results Writing

**Working title.** {TITLE}.

This is a results-evidence report, not a full manuscript. Descriptive performance, pointwise interval comparisons, and post hoc uncertainty sensitivities are separated. All calculations use existing real predictions; no models, windows, or difficult cases were selected to obtain a favorable outcome.

## Cohort and fixed validation

The analytic cohort contains 2,139 retained AI tutoring sessions: 1,139 Quantitative and 1,000 Verbal sessions. The common partition comprises 1,283 training, 428 independent calibration, and 428 test sessions. The 14 distinct AI presets include reasoning settings and subject-specific model versions. Anonymous session identifiers cannot establish unique-person independence. The cohort pretest mean was {t1.iloc[0].pretest_score_points_mean:.3f} (SD {t1.iloc[0].pretest_score_points_sd:.3f}); posttest mean was {t1.iloc[0].posttest_score_points_mean:.3f} (SD {t1.iloc[0].posttest_score_points_sd:.3f}). These are observational cohort summaries, not causal learning effects. {link('Table_1_Cohort_Characteristics','Table 1 source data')}

## Fixed-test accuracy and incremental validity

The four-window Ridge MAE profile is shown below; all rows use the same 428 held-out sessions. M0 contains baseline assessment information; M1 adds objective early behavior; M2 adds student TF-IDF; M3 adds temporal/sequence features. MAE/RMSE/R², new 5,000-draw MAE CIs, Wilson coverage CIs, and widths are all retained in {link('Table_2_Fixed_Test_Performance','Table 2 source data')}; original MAE CIs remain in [A01](07_Statistical_Appendix/A01_All_Baseline_Recomputed_Metrics.csv).

{md(pivot)}

At 30 minutes, M3−M0 was {c.loc[(LEVELS[3],LEVELS[0]),'mae_difference']:+.4f} points with original pointwise 95% CI [{c.loc[(LEVELS[3],LEVELS[0]),'original_ci_low']:+.4f}, {c.loc[(LEVELS[3],LEVELS[0]),'original_ci_high']:+.4f}]. The direction does not support a process-feature improvement. No stable earliest window of incremental value is established across the complete declared comparisons. A negative MAE change favors the additional information; absence of a consistently beneficial estimate does not establish equivalence or prove that the information has no value under every representation or population. {link('Table_3_Paired_Incremental_Validity','Table 3 source data')}

The primary incremental presentation retains the original 2,000-draw intervals. A separately labelled 5,000-draw stream re-estimates the same fitted-model contrasts. For 5-minute M1−M0, the original interval slightly spans zero whereas the new interval lies slightly above zero; the positive point estimate and predictions are unchanged. This Monte Carlo boundary change is not treated as new confirmatory evidence of harm, and interval streams were not selected by their sign. Complete endpoints are in [A03](07_Statistical_Appendix/A03_Primary_Fixed_Holdout_Contrasts.csv). All intervals are pointwise; the family of windows, levels, algorithms, representations, and subgroups has not received simultaneous-error control. Overlap of separate MAE CIs is not a paired test.

## Algorithm and representation stability

All 96 advanced tasks used the same held-out session membership. The common comparison supplied each of Ridge, Elastic Net, LightGBM, and CatBoost with four candidates and three inner training folds; the corrected supplied Ridge baseline used four inner folds and four penalties. These are separate fitting protocols. Comparisons of feature blocks hold algorithm family and representation fixed; a cross-family selected-model difference is not called incremental validity. All executed grids and training-only selection rules are in [CV metadata](07_Statistical_Appendix/CV_Budgets_and_Selection_Metadata.json), and the full 96 performance rows are in [A02](07_Statistical_Appendix/A02_All_Advanced_Recomputed_Metrics.csv).

Of the original 80 same-family feature contrasts, {int(original_stability.pointwise_beneficial)} pointwise CI was wholly below zero, {int(original_stability.pointwise_worse)} were wholly above zero, and {int(original_stability.interval_includes_zero)} included zero. The isolated favorable contrast was the 20-minute LightGBM TF-IDF M3−M2 comparison; it is not a replicated or multiplicity-adjusted discovery. None of the original M1−M0 or M2−M1 intervals was wholly below zero. The new full set additionally contains every M3−M0 comparison, without selecting a winner. [All 112 contrasts](07_Statistical_Appendix/A04_Advanced_All_Contrasts.csv); [stability inventory](07_Statistical_Appendix/A10_Advanced_Contrast_Stability_Overview.csv).

Direct frozen-embedding versus TF-IDF comparisons are paired within time, family, and feature level; all 32 comparisons, including unfavorable estimates, appear in [A14](07_Statistical_Appendix/A14_Representation_Comparisons.csv). They evaluate this frozen English encoder/configuration only. The 384-dimensional encoder used a 256-token maximum and no local supervised fine-tuning. Truncated text counts by 5/10/20/30 minutes were 1/22/182/450 of 2,139 per window (655/8,556 overall). Thus late text compression and unknown original pretraining contamination constrain a claim about semantic information in general. [Truncation data](07_Statistical_Appendix/A13_Encoder_Truncation_By_Window.csv); [frozen model metadata](07_Statistical_Appendix/ENCODER_METHOD_METADATA.json).

## Transfer to unseen AI presets

All target-preset sessions were absent from the corresponding source fitting, tuning, and calibration. The 30-minute session-weighted MAE was {weighted.loc[LEVELS[0],'mae']:.4f} for M0 and {weighted.loc[LEVELS[3],'mae']:.4f} for M3. Giving each of the 14 presets equal weight yielded {macro.loc[LEVELS[0],'mae']:.4f} and {macro.loc[LEVELS[3],'mae']:.4f}, respectively. These estimands answer different weighting questions and must not be interchanged. Every preset's n, MAE, paired M3−M0 change, coverage, and width is shown in {link('Table_4_Cross_Preset_Transfer','Table 4 source data')}; complete model/window data are in [A05](07_Statistical_Appendix/A05_Leave_Preset_Out_Metrics.csv) and [A06](07_Statistical_Appendix/A06_Leave_Preset_Out_Paired_Contrasts.csv).

The following new 5,000-draw sensitivities resample presets, or presets followed by sessions within each selected preset. Positive differences indicate higher M3 error. These are conditional descriptive intervals, not independent source-refitting experiments. [A08 source data](07_Statistical_Appendix/A08_Leave_Preset_Out_Pooled_Contrasts.csv)

{md(delta_display)}

At 30 minutes, both weighting conventions and both resampling schemes permit zero within their intervals. The positive pooled point estimate should therefore not be promoted to an unconditional claim of degradation for every future AI preset. Presets share source training and calibration observations; model fitting, hyperparameter-selection, and calibration-threshold uncertainty are not resampled. The released presets are not a random sample of every future tutor. Unknown repeat-person dependence also remains. Preset clustering is a sensitivity analysis and does not eliminate these dependencies. Complete aggregate metrics and interval types are in [A07](07_Statistical_Appendix/A07_Leave_Preset_Out_Pooled_Estimands.csv).

## Coverage, width, and subgroup resolution

The 30-minute unseen-preset M0 and M3 coverages were {100*weighted.loc[LEVELS[0],'coverage_90']:.2f}% and {100*weighted.loc[LEVELS[3],'coverage_90']:.2f}%; average widths were {weighted.loc[LEVELS[0],'mean_interval_width']:.3f} and {weighted.loc[LEVELS[3],'mean_interval_width']:.3f} points, or {100*weighted.loc[LEVELS[0],'width_fraction_27']:.2f}% and {100*weighted.loc[LEVELS[3],'width_fraction_27']:.2f}% of the 27-point score range. Thus near-nominal pooled coverage coexists with intervals spanning roughly half the score range. Width quantifies resolution; decision usefulness was not tested with a prospective intervention policy or a prespecified utility function. {link('Table_5_Interval_Coverage_and_Resolution','Table 5 source data')}

Three previously highlighted Quantitative/preset cells illustrate undercoverage. They are descriptive cases selected after the earlier results, not adjusted subgroup hypothesis tests. All 26 subject×preset cells remain available, including favorable and unfavorable cells. [Complete subgroup source data](07_Statistical_Appendix/A09_Calibration_Subgroups.csv)

{md(lowdisplay)}

Wilson intervals describe uncertainty in the observed covered counts under their binomial working model; they do not account for unknown same-person overlap or overlapping model fits. Marginal coverage does not establish demographic fairness or group-conditional coverage. The 90% conformal construction relies on exchangeability conditions; unseen-preset distribution shift does not carry a finite-sample 90% coverage guarantee.

## Robustness and population boundaries

The three repeated-CV seeds gave M1−M0 MAE changes of {', '.join(f'{v:+.5f}' for v in repeat.mae_difference_M1_minus_M0)} points. These are repeated resamplings of the same 2,139 sessions, not independent cohorts or three independent tests. All original sensitivity outcomes, sample restrictions, independent-gain fits, and within-subject IRT outcomes remain in [A16](07_Statistical_Appendix/A16_All_Sensitivity_Model_Results.csv) and [A16c paired contrasts](07_Statistical_Appendix/A16c_All_Sensitivity_Paired_Contrasts.csv); repeated-CV metrics appear in [A12](07_Statistical_Appendix/A12_Repeated_CV_Fold_Metrics.csv) and [A12b](07_Statistical_Appendix/A12b_Repeated_CV_Seed_Differences.csv).

The public main cohort was retained using completed assessments and whole-session participation. Early features are temporally available, but the population itself was selected using later completion. Therefore these estimates concern retained completers and do not validate prediction for all students starting tutoring. Presets overlap with collection batches, anonymous IDs do not recover cross-session people, and reported repeat-session exclusions cannot prove person-disjoint train/test sets. IRT sensitivity uses raw pretest count as its input and released posttest theta only as a retrospective within-subject target; original item calibration cannot be independently rebuilt from this release. No behavior coefficient, error comparison, or subgroup deficit is a causal effect of tutoring behavior or architecture. [Full provenance/leakage audit](04_Leakage_Provenance_Audit.md).

The official collection registry maps the retained AI sessions into six instrument-specific collections. Within each subject, every preset belongs to one collection/run, so tutor identity and collection conditions cannot be fully separated. In particular, the held-out `gemini-3.7-flash-medium` preset contains 179 sessions (87 Quantitative and 92 Verbal) from two collections that are entirely absent from its source pool; this transfer is also a complete collection shift. The other 13 presets' target collections occur in their source pools through other presets. These are metadata descriptions, not identified causal explanations for error differences. [Collection crosstab](07_Statistical_Appendix/Preset_Collection_Crosstab.csv); [source/target overlap](07_Statistical_Appendix/LOGO_Collection_Overlap.csv).

## Distinct audit layers

The fixed data snapshot, independent assessment scoring, and prediction-record checks must be distinguished from the original paper's strict numerical reproduction. The original strict verifier did not fully pass. Its independent audit retained {original_audit['passed_or_receipt_reused']}/{original_audit['validator_count_including_reused_snapshot']} passed or reused validation/bookkeeping records; 191 of 27,470 core values and 9 of 4,715 robustness checks exceeded original tolerances. Generated LaTeX tables matched approved hashes after documented CRLF-to-LF normalization. Neither approved values nor tolerances were changed to create a pass. This failure is not a discrepancy in the 115,506 independently rejudged assessment answers or in the present prediction metrics. [Original/new reconciliation](07_Statistical_Appendix/Original_Source_Reconciliation.json); [integrity summary](09_FINAL_INTEGRITY_CHECK.md).
''')
    save('03_Research_Storyline_EN.md',f'''# Research Storyline and Evidence Map

## Proposed title and scope

*{TITLE}*

The title refers to the limits observed in this adult GRE completer cohort and the tested feature/representation families. It is not a universal theorem that tutoring interactions contain no useful learning information. A more conservative alternative is *Testing the Incremental Value of AI Tutoring Interactions: A Cross-Preset Benchmark of Prediction and Uncertainty*.

## Central proposition

The contribution is a controlled empirical test of incremental predictive validity, transport, calibration, and numerical resolution. Baseline assessment information remained competitive; interaction-rich features did not deliver a stable improvement across the declared windows, families, and stress tests. Retain the isolated favorable comparison and all adverse estimates. No new foundation model, new prediction theory, human coding rubric, or pedagogical causal mechanism is claimed.

## Research questions

1. Do features available at 5/10/20/30 minutes improve held-out posttest prediction beyond pretest, subject, and assessment-form order?
2. Do objective behavior, student text, and sequence blocks add reliable information within the same algorithm family and representation protocol?
3. How do fixed-model predictions transport when an entire AI preset is excluded from source training, tuning, and calibration?
4. How do session weighting, equal-preset macro weighting, and preset/two-stage resampling change the uncertainty description?
5. Can near-90% pooled interval coverage coexist with broad intervals and lower coverage in particular subject×preset groups?

## Claim–evidence–boundary map

| Candidate claim | Evidence | Boundary |
| --- | --- | --- |
| Baseline prediction is competitive in the retained cohort | Table 2; Figure 1; full A01/A02 | This is a fixed adult GRE population, not validation among every tutoring entrant. |
| Stable incremental value was not observed | Table 3; Figure 2; A03/A04/A10; repeated CV | Absence of stable benefit is not proof of zero information, equivalence, or a general impossibility result. |
| Transfer errors vary across unseen presets | Table 4; Figure 3; all A05/A06 | Preset, cohort, subject, and collection shifts cannot be isolated as causal tutor effects. |
| Precision depends on the weighting and resampling unit | A07/A08; Table 4 and Results report | These intervals condition on existing fits and omit shared-source fitting/calibration uncertainty. |
| Marginal calibration does not establish local reliability | Table 5; Figure 4; all A09 | Wilson/preset intervals are descriptive and unadjusted; no novel-preset conditional-coverage guarantee or demographic-fairness claim. |
| The benchmark is auditable without new human annotation | Provenance audit; reconciliation; code and hashes | Original-paper strict numerical reproduction remains incomplete and is not relabelled as passed. |

## Suggested manuscript architecture for later writing

**Introduction purpose:** motivate validation of incremental process information and uncertainty, without assuming that more interaction data must improve prediction. Define the application as adult GRE retained completers.

**Methods purpose:** separate the original unregistered secondary analysis from this explicitly post hoc finalization; give immutable source versions, objective scoring checks, common partitions, causal availability, nested feature blocks, fixed candidate budgets, independent calibration, leave-preset-out design, and conditional bootstrap estimands. State the original late optimization and IRT availability corrections transparently.

**Results order:** cohort/scoring → all-window fixed-test results → same-family increments and full algorithm/representation comparison → all 14 preset stress tests with macro/weighted summaries → coverage with width and complete subgroup evidence → robustness and limitations. Use the five main tables and four main figures as the central sequence; place the full candidate/CV and sensitivity inventory in the appendix. Do not lead with the smallest held-out error among 96 tasks.

**Discussion purpose:** explain the value of a negative benchmark, the role of strong pretest information, and the observed uncertainty/transport boundaries. Offer competing explanations such as feature specification, regularization, token truncation, population selection, and measurement resolution. Do not assert a single proven cause of the null result. Prospective new-population validation or alternative representations can be future research directions, not extra work required for this delivery.

## Journal alignment and display conventions

CJAI's verified scope includes learner analytics, benchmarking, negative/null results, uncertainty quantification, and reproducibility. Alignment comes from the empirical validation question and the reusable evidence, not from an invented algorithmic innovation or an acceptance promise. The official-source check distinguishes these scope statements from submission formatting details. [Official CJAI scope](https://www.cureusjournals.com/scope/ai-augmented-research); [official author guide](https://www.cureusjournals.com/journal/ai-augmented-research/guide); [dated source verification](07_Statistical_Appendix/CJAI_Official_Source_Check.json).

APA 7 table/figure numbering, readable labels, explanatory notes, units, and consistent rounding are provided for the requested evidence package. For actual CJAI upload use the separate media metadata: the interface numbers media, table cells must remain editable, and legends/PNG dimensions obey its verified requirements. APA presentation here does not imply that CJAI requires APA author-date references; its verified citation guidance is numbered. [APA table setup](https://apastyle.apa.org/style-grammar-guidelines/tables-figures/tables); [APA figure setup](https://apastyle.apa.org/style-grammar-guidelines/tables-figures/figures).

## Statements to avoid

- “Complex interactions improve learning prediction” as the central finding.
- “Interactions have no information” or “equivalence has been established.”
- “The study was preregistered” or “all users were prospectively validated.”
- “Tutor behavior caused a score change” or “model architecture caused the subgroup deficit.”
- “Unseen presets are guaranteed 90% coverage” or “pooled coverage demonstrates fairness.”
- “The original paper was reproduced with 100% strict verification.”

This file is an argument outline and evidence chain. It does not draft a complete manuscript.
''')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=BASE.parent/'CJAI_StudentBench_Codex_Package')
    p.add_argument('--output',type=Path,default=BASE)
    a=p.parse_args()
    if read_json(a.output/'07_Statistical_Appendix/NEW_ANALYSIS_MANIFEST.json').get('complete') is not True:
        raise RuntimeError('New statistical extension has not completed')
    data=build_tables(a.source,a.output)
    build_reports(a.source,a.output,data)
    print('Built five main tables in CSV/MD/native HTML and the CN/EN evidence/storyline reports. No original file was modified.')


if __name__=='__main__':
    main()
