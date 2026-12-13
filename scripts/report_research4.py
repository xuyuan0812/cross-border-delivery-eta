# -*- coding: utf-8 -*-
"""Generate goal-4 report and supplemental audit tables from frozen experiments."""
import json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import dump,sha256_file
OUT=ROOT/'reports/research4'

def table(df,cols=None):
 if cols:df=df[cols]
 def fmt(x):
  if isinstance(x,float):return f'{x:.4f}'
  return str(x)
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+''.join('| '+' | '.join(fmt(x) for x in row)+' |\n' for row in df.itertuples(index=False,name=None))

c=pd.read_csv(OUT/'comparison.csv');g=pd.read_csv(OUT/'providers.csv');coverage=[];transfer=[];inner=[];registry=[];penalty=[]
for fold,rid in [('F1','g4-F1-v1'),('F2','g4-F2-v1')]:
 m=json.loads((ROOT/'runs'/rid/'manifest.json').read_text());base=json.loads((Path(m['base_run'])/'manifest.json').read_text())
 for name,meta in m['strategies'].items():
  if name.endswith('_raw'):continue
  if name.endswith('_R2') or name.endswith('_R3_transfer'):
   sets=[('old_delta',base['memberships']['calibration_14'],base['memberships']['calibration_candidates']),('transfer',m['memberships']['W_known'],m['memberships']['W'])]
  elif name.endswith('_R0_all'):sets=[('calibration',base['memberships']['calibration_known'],base['memberships']['calibration_candidates'])]
  elif 'counts' in meta:sets=[('calibration',dict(by_provider=meta['counts']),m['memberships']['calibration_candidates'])]
  else:sets=[('calibration',base['memberships']['calibration_14'],base['memberships']['calibration_candidates'])]
  for source,known,candidates in sets:
   for provider,n in candidates['by_provider'].items():
    k=known['by_provider'].get(provider,0);coverage.append(dict(fold=fold,strategy=name,source=source,provider=provider,candidate_n=n,known_n=k,fraction=k/n))
 for kind in ['B0','B2']:
  tr=json.loads((ROOT/'runs'/rid/(kind+'_transfer.json')).read_text())
  for provider,delta in tr['correction'].items():transfer.append(dict(fold=fold,model=kind,provider=provider,known_n=tr['counts'][provider],correction=delta,final_offset=tr['offsets'][provider],old_cutoff=tr['model_cutoffs'][0],new_cutoff=tr['model_cutoffs'][1],W_n=tr['candidate_n'],W_known=tr['known_n']))
 for strategy in ['fixed30','fixed100','age6']:
  im=m['models']['B2_I_'+strategy];bm=m['models']['B2_B_'+strategy];cov=im['selection_coverage']
  inner.append(dict(fold=fold,strategy=strategy,U_n=cov['candidate_n'],known_n=cov['known_n'],used_n=cov['used_n'],known_fraction=cov['known_n']/cov['candidate_n'],used_fraction=cov['used_n']/cov['candidate_n'],I_rounds=str(im['rounds']),B_requested=str(bm['requested_rounds']),B_actual=str(bm['rounds']),U_known_A=im['U_known_score']['A']))
 # Missing ontime penalty contribution is computed from existing aggregate counts,
 # never by adding clipped subgroup scores.
 d=pd.read_csv(ROOT/f'reports/g4-diagnostics-{fold}-v1/provider_0004.csv')
 for keys,sub in d.groupby(['model','strategy','split','dimension']):
  n=int(sub.n_evaluated.sum());late=int((sub.n_evaluated-sub.ontime_n).sum());pen=500*max(late/n-.1,0)
  for row in sub.to_dict('records'):
   row.update(fold=fold,provider_ontime_penalty=pen,ontime_penalty_allocation=pen*(row['n_evaluated']-row['ontime_n'])/late if late else 0.)
   penalty.append(row)
for path in sorted((ROOT/'runs').glob('g4-*')):
 m=json.loads((path/'manifest.json').read_text());registry.append(dict(run_id=path.name,status=m['status'],smoke=m['smoke'],adopted=path.name in ['g4-F1-v1','g4-F2-v1'],reason='v1 smoke superseded: fixed budget and W label read ordering corrected' if path.name=='g4-smoke-F1-v1' else 'completed',elapsed_seconds=m.get('elapsed_seconds')))
pd.DataFrame(coverage).to_csv(OUT/'coverage_all.csv',index=False);pd.DataFrame(transfer).to_csv(OUT/'transfer_offsets.csv',index=False);pd.DataFrame(inner).to_csv(OUT/'inner_selection.csv',index=False);pd.DataFrame(penalty).to_csv(OUT/'diagnostic_0004_all_penalties.csv',index=False);dump(OUT/'run_registry.json',registry)
# Acceptance is evaluated per fold/provider, not just on mean A.
accept=[]
for fold in ['F1','F2']:
 for kind in ['B0','B2']:
  ref=c[(c.fold==fold)&(c.strategy==kind+'_R0_14')].iloc[0];rg=g[(g.fold==fold)&(g.strategy==kind+'_R0_14')].set_index('provider')
  for mode in ['R1_old','R2','R3_old','R3_transfer']:
   name=kind+'_'+mode;r=c[(c.fold==fold)&(c.strategy==name)].iloc[0];gg=g[(g.fold==fold)&(g.strategy==name)].set_index('provider')
   da=r.A-ref.A;ds=(gg.severe_rate-rg.severe_rate).max();dr=(rg.ontime_rate-gg.ontime_rate).max()
   accept.append(dict(fold=fold,model=kind,regime=mode,delta_A=da,max_severe_increase=ds,max_ontime_decrease=dr,passes=bool(da<=10 and ds<=.01 and dr<=.01)))
pd.DataFrame(accept).to_csv(OUT/'transfer_acceptance.csv',index=False)
print(table(c,['fold','strategy','A','ME','pen_ontime','pen_severe']))
# State supplement remains a distinct preregistered extension.
state_rows=[];state_groups=[]
for fold in ['F1','F2']:
 path=ROOT/'runs'/('g4-state-'+fold+'-v1');m=json.loads((path/'manifest.json').read_text());assert m['status']=='success'
 for name,hash_value in m['artifacts'].items():assert sha256_file(path/name)==hash_value
 for model,r in json.loads((path/'results.json').read_text()).items():
  ref=c[(c.fold==fold)&(c.strategy==model+'_R0_14')].iloc[0]
  state_rows.append(dict(fold=fold,model=model,**{k:r[k] for k in ['A','B','ME','pen_ontime','pen_severe','pred_mean','true_mean','MAE']},delta_A=r['A']-ref.A))
  for provider,stats in r['groups'].items():state_groups.append(dict(fold=fold,model=model,provider=provider,**stats))
pd.DataFrame(state_rows).to_csv(OUT/'state_comparison.csv',index=False);pd.DataFrame(state_groups).to_csv(OUT/'state_providers.csv',index=False)
report=(ROOT/'scripts/research4_report_intro.md').read_text()
cols=['fold','strategy','A','B','ME','pen_ontime','pen_severe']
report+='\n## 成熟度对照\n\n'+table(pd.read_csv(OUT/'maturity.csv'),cols)
report+='\n完整覆盖表见coverage_all.csv：逐策略、来源、服务商候选数/已知数及比例；旧偏移与R2迁移来源分开列出，不混用分母。偏移及完整逐商指标见providers.csv，风险策略额外差和组支持数在运行calibration JSON的extra中。\n'
report+='\n## 重训迁移对照\n\n'+table(pd.read_csv(OUT/'migration.csv'),cols)
report+='\n预登记接受条件：每折A相比R0+14增加≤10，且任一服务商严重超时增加≤1个百分点、准时率下降≤1个百分点。判定逐折如下；R3即使达标也仍是离线敏感性。\n\n'+table(pd.DataFrame(accept))
report+='\nW与原校准、外层的日期不同。固定30轮滚动B2与目标C模型的轮数（F1为1/1、F2为36/56）也不同。可用W标签仍偏向快件，因此R2只检验这条有限修正规则，不支持“已纠正所有选择偏差”或模型年龄效应的因果结论。逐商修正量与W覆盖见transfer_offsets.csv。\n'
report+='\n## 内层敏感性\n\n'+table(pd.DataFrame(inner))+'\n'+table(pd.read_csv(OUT/'inner.csv'),cols)
report+='\n内层固定轮数的U_known分数只是诊断，没有用于再挑轮数。原B2全U_known早停结果为F1 1/1轮、F2 36/56轮；完整U已知覆盖分别39.29%、47.21%。新age6的实际使用数及各服务商数记录在model_records.json。较少轮数与完成件筛选、时间变化和目标差异相关，不能直接归结为单一原因。\n'
report+='\n## 0004风险候选\n\n'+table(pd.read_csv(OUT/'risk.csv'),cols)+'\n目的州补充候选：\n\n'+table(pd.DataFrame(state_rows))
report+='\n渠道CH_0080与模式MC_0001在0004中均占100%，所以两个分层差为零，与参考相同是预期的无效分层结果。目的州候选不按外层误差选州。全体服务商变化见providers.csv和state_providers.csv，完整A始终含整体ME及其他7家服务商。\n'
report+='\n## 可用比例、尾部与构成诊断\n\n'
for fold in ['F1','F2']:
 known=pd.read_csv(ROOT/f'reports/g4-diagnostics-{fold}-v1/q_known.csv',dtype={'strategy':str,'group':str});future=pd.read_csv(ROOT/f'reports/g4-diagnostics-{fold}-v1/diagnostic_future/q_all.csv',dtype={'strategy':str,'group':str})
 age=known[(known.model=='B0')&(known.strategy=='14')&(known.dimension=='age_days')]
 report+=fold+'：B0+14在Q按年龄分组，残差为y−T。\n\n'+table(age,['group','n_candidates','n_known','known_fraction','residual_q90','residual_q97','severe_rate'])
 records=[]
 for label,df in [('C前已知',known),('事后完整，仅诊断',future)]:
  r=df[(df.model=='B0')&(df.strategy=='14')&(df.dimension=='provider')&(df.group=='LSP_0004')].iloc[0].to_dict();r['label_scope']=label;records.append(r)
 report+='\n同一0004 Q队列的选择偏差诊断：\n\n'+table(pd.DataFrame(records),['label_scope','n_candidates','n_known','known_fraction','residual_q90','residual_q97','severe_rate'])
 d=pd.DataFrame(penalty);z=d[(d.fold==fold)&(d.model=='B0')&(d.strategy=='14')&(d.split=='V')&(d.dimension=='state')].sort_values('n_candidates',ascending=False).head(5)
 report+='\n0004外层样本量最大的5个目的州（描述性排序，不参与本轮组选择）：\n\n'+table(z,['group','n_candidates','q_candidate_share','v_candidate_share','ontime_rate','severe_rate','ontime_penalty_allocation','severe_penalty_allocation'])
report+='''\n这些诊断支持已完成件筛选会遮蔽同批尾部，但成熟期策略同时改变订单日期与构成，不能把不同策略的全部分差归因于选择偏差。原文件只含已妥投且在标签范围内订单，文件外未收录的慢件仍未知。州占比变化与州内时效变化也未被随机化隔离，不能宣称目的州造成超时。\n\n按日期、渠道、模式、州的完整诊断保存在reports/g4-diagnostics-F1-v1与F2-v1；q_known与diagnostic_future明确分开。diagnostic_0004_all_penalties.csv补足准时与严重两项罚分分配；对每一维度的分配分别加和才等于该服务商罚分，不能跨维度重复相加。\n\n## 复现命令与产物\n\n```sh\n.venv/bin/python -m unittest discover -v\n.venv/bin/python -m f4.research4 --fold F1 --run-id new-g4-smoke --smoke\n.venv/bin/python -m f4.research4 --fold F1 --run-id new-g4-F1\n.venv/bin/python -m f4.research4 --fold F2 --run-id new-g4-F2\n.venv/bin/python scripts/state_research4.py --fold F1 --run-id new-state-smoke --smoke\n.venv/bin/python scripts/state_research4.py --fold F1 --run-id new-state-F1\n.venv/bin/python scripts/state_research4.py --fold F2 --run-id new-state-F2\n.venv/bin/python scripts/diagnose_research4.py --fold F1 --out reports/new-diagnostics-F1\n.venv/bin/python scripts/diagnose_research4.py --fold F2 --out reports/new-diagnostics-F2\n.venv/bin/python scripts/summarize_research4.py\n.venv/bin/python scripts/report_research4.py\n```\n\n运行ID和输出目录必须不存在。汇总器默认采用本轮g4-F1-v1/g4-F2-v1；可用--f1/--f2指定新运行。报告脚本的参考运行及补充州运行目前显式固定为本次ID；比较新运行时同步修改这些映射。报告正文模板在scripts/research4_report_intro.md。所有依赖沿用项目.venv，无全局安装。每次完整运行核验源SHA256，原始CSV、既有运行未改写。\n\ncomparison.csv包含主实验完整A/B/ME/罚分/均值/MAE/残差P90/P97；providers.csv含逐商覆盖、有效偏移范围与罚分；dates.csv含逐日完整评分；model_records.json含训练截止、ID指纹、轮数和耗时。州实验各模型结果及逐日逐商信息另在runs/g4-state-*/results.json。源代码快照、依赖/配置/源指纹、模型保存加载一致性和预测文件哈希保存在各运行manifest。原训练接口所记source_pool是监督拟合来源，不能误读为更改了规格中的历史来源池；本轮未构造历史特征。\n'''
(ROOT/'docs/04_校准迁移与尾部诊断报告.md').write_text(report)
# Additional reproducible resource and per-strategy support records.
timing=[]
for fold,rid in [('F1','g4-F1-v1'),('F2','g4-F2-v1')]:
 m=json.loads((ROOT/'runs'/rid/'manifest.json').read_text())
 for tag,meta in m['models'].items():timing.append(dict(fold=fold,model=tag,cutoff=meta['cutoff'],fit_n=meta['fit_membership']['n'],fit_seconds=meta['fit_seconds'],requested_rounds=str(meta['requested_rounds']),actual_rounds=str(meta['rounds']),offline=meta['offline']))
pd.DataFrame(timing).to_csv(OUT/'training_times.csv',index=False)
with (ROOT/'docs/04_校准迁移与尾部诊断报告.md').open('a') as fp:
 fp.write('\n## 模型规模与训练耗时\n\n'+table(pd.DataFrame(timing)))
# Cross-window stability and effects on all other providers.
changes=[]
for fold in ['F1','F2']:
 for name in c[c.fold==fold].strategy:
  kind=name.split('_')[0];ref=g[(g.fold==fold)&(g.strategy==kind+'_R0_14')].set_index('provider');cur=g[(g.fold==fold)&(g.strategy==name)].set_index('provider')
  other=cur.index!='LSP_0004'
  changes.append(dict(fold=fold,strategy=name,delta_A=float(c[(c.fold==fold)&(c.strategy==name)].A.iloc[0]-c[(c.fold==fold)&(c.strategy==kind+'_R0_14')].A.iloc[0]),delta_ME=float(c[(c.fold==fold)&(c.strategy==name)].ME.iloc[0]-c[(c.fold==fold)&(c.strategy==kind+'_R0_14')].ME.iloc[0]),delta_0004_penalty=float((cur.pen_ontime+cur.pen_severe-ref.pen_ontime-ref.pen_severe).loc['LSP_0004']),delta_other_penalty=float((cur.pen_ontime+cur.pen_severe-ref.pen_ontime-ref.pen_severe)[other].sum())))
pd.DataFrame(changes).to_csv(OUT/'penalty_changes.csv',index=False)
clocks=[]
for fold,rid in [('F1','g4-F1-v1'),('F2','g4-F2-v1')]:
 m=json.loads((ROOT/'runs'/rid/'manifest.json').read_text());C=pd.Timestamp(m['times']['C'])
 for name,meta in m['strategies'].items():
  clocks.append(dict(fold=fold,strategy=name,model_cutoff=meta['model_cutoff'],model_age_at_V_start_days=(C-pd.Timestamp(meta['model_cutoff'])).total_seconds()/86400,calibration_cutoff=meta.get('calibration_cutoff'),calibration_source='paired W and original Q14' if name.endswith('_R2') or name.endswith('_R3_transfer') else 'none' if name.endswith('_raw') else 'Q known at C',prediction_source_pool='pool_C for V, no history features',offline=meta.get('offline',False)))
pd.DataFrame(clocks).to_csv(OUT/'information_clocks.csv',index=False)
# Count completed-label coverage in the original selection subsets alongside new policies.
selection_providers=[]
for fold,rid in [('F1','g4-F1-v1'),('F2','g4-F2-v1')]:
 m=json.loads((ROOT/'runs'/rid/'manifest.json').read_text())
 for tag,meta in m['models'].items():
  if '_I_' not in tag:continue
  cv=meta['selection_coverage']
  for provider,n in cv['candidate_by_provider'].items():selection_providers.append(dict(fold=fold,strategy=tag,provider=provider,candidate_n=n,known_n=cv['known_by_provider'].get(provider,0),used_n=cv['used_by_provider'].get(provider,0),known_fraction=cv['known_by_provider'].get(provider,0)/n,used_fraction=cv['used_by_provider'].get(provider,0)/n))
pd.DataFrame(selection_providers).to_csv(OUT/'inner_coverage_providers.csv',index=False)
# Keep all supplementary run outcomes in registry without editing run manifests.
reg=json.loads((OUT/'run_registry.json').read_text())
for path in sorted((ROOT/'runs').glob('g4-state-*')):
 m=json.loads((path/'manifest.json').read_text())
 for record in reg:
  if record['run_id']==path.name:record.update(adopted=not m['smoke'],reason='preregistered state extension after channel/mode degeneracy',elapsed_seconds=m.get('elapsed_seconds'))
for fold in ['F1','F2']:
 path=ROOT/'reports'/('g4-diagnostics-'+fold+'-v1');m=json.loads((path/'manifest.json').read_text());reg.append(dict(run_id=path.name,status=m['status'],smoke=False,adopted=True,reason='diagnostic only; future-label outputs isolated'))
dump(OUT/'run_registry.json',reg)
with (ROOT/'docs/04_校准迁移与尾部诊断报告.md').open('a') as fp:fp.write('\n'+(ROOT/'scripts/research4_conclusions.md').read_text())
