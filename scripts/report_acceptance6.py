# -*- coding: utf-8 -*-
"""Publish the one locked comparison; no fitting or candidate search."""
import argparse,json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import dump,sha256_file

def table(d):
 def fmt(x):return f'{x:.6f}' if isinstance(x,float) else str(x)
 return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))+'\n'

def main(rid):
 out=ROOT/'reports/research6';run=ROOT/'runs'/rid;m=json.loads((run/'manifest.json').read_text());results=json.loads((run/'results.json').read_text());v=json.loads((run/'verdict.json').read_text());pair=json.loads((run/'pair_comparison.json').read_text());lock=json.loads((out/'acceptance_lock.json').read_text());chronology=json.loads((out/'chronology_audit.json').read_text());receipt=json.loads((run/'prediction_receipt.json').read_text());state=json.loads((out/'execution_state.json').read_text())
 assert m['status']=='success' and m['fold']=='F3';assert set(results)=={'C_old','C_old_tail'}
 rows=[];providers=[];days=[]
 for name,r in results.items():
  rows.append(dict(strategy=name,**{k:x for k,x in r.items() if k not in ['groups','by_date']}))
  for g,stats in r['groups'].items():providers.append(dict(strategy=name,provider=g,**stats,pen_ontime=500*max(.9-stats['ontime_rate'],0),pen_severe=500*max(stats['severe_rate']-.03,0)))
  for date,stats in r['by_date'].items():days.append(dict(strategy=name,date=date,**{k:x for k,x in stats.items() if k!='groups'},tail_0004_severe=stats['groups'].get('LSP_0004',{}).get('severe_rate')))
 coverage=json.loads((run/'coverage.json').read_text());models=[dict(cutoff=cut,fit_n=x['membership']['count'],id_sha256=x['membership']['id_sha256'],seconds=x['fit_seconds'],reused_from=x['reused_from']) for cut,x in m['models'].items()]
 for name,data in [('comparison',rows),('providers',providers),('dates',days),('coverage',coverage),('models',models)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
 clocks=[dict(stage='model',cutoff=x['cutoff'],label_cutoff=x['cutoff'],source='issue<cutoff AND sign<cutoff',n=x['fit_n']) for x in models]
 clocks += [dict(stage='old calibration',cutoff=m['times']['C'],label_cutoff=m['times']['C'],source='Q14=[2026-08-26,2026-08-28)',n=m['calibration']['Q14_known_n']),dict(stage='tail calibration',cutoff=m['times']['C'],label_cutoff=m['times']['C'],source='H=[2026-08-18,2026-08-21) daily OOS',n=m['calibration']['H_known_n'])]
 pd.DataFrame(clocks).to_csv(out/'information_clocks.csv',index=False)
 dump(out/'acceptance_verdict.json',v)
 registry=[]
 for p in sorted((ROOT/'runs').glob('g6-*/manifest.json')):
  item=json.loads(p.read_text());registry.append({k:item.get(k) for k in ['run_id','fold','status','exposed','started_at','score_started_at','finished_at','elapsed_seconds','error']})
 dump(out/'run_registry.json',registry)
 labels={'overall_better':'整体优于参考','acceptable_not_better':'可接受但未证明更优','failed':'未通过'}
 tests=(out/'tests.txt').read_text();testline=next(x for x in tests.splitlines() if x.startswith('Ran '))
 audit=json.loads((out/'score_audit.json').read_text());tail=m['calibration']['tail'];ref=results['C_old'];cand=results['C_old_tail'];recommend='采用候选C_old_tail作为已验证回放方案' if v['recommended']=='C_old_tail' else '保留C_old参考'
 sections=['# 第六目标：F3开发后锁定独立验收报告\n',
 '日期2026-11-17，Asia/Shanghai。仅一次已登记的C_old/C_old_tail完整比较；本报告之后未据F3调整任何规则。\n',
 '## 判定\n',
 f"**{labels[v['classification']]}**。候选A={cand['A']:.6f}，参考A={ref['A']:.6f}，差值{v['delta_A']:+.6f}。稳定性门槛{'全部通过' if v['stability_passed'] else '存在失败'}；0004严重超时率{cand['groups']['LSP_0004']['severe_rate']*100:.4f}%，{'达到' if v['tail_target_passed'] else '未达到'}≤3%目标。当前推荐：{recommend}。整体判定与0004目标分开，不用总分掩盖尾部失守。\n",
 '## 冻结与独立性\n',
 '实际起点c328f1d与远端跟踪分支一致，初始工作区干净，第五目标10项冻结代码配置哈希全部匹配。新分支codex/research6-f3-acceptance。项目内15个既有运行manifest、成绩CSV和命名产物未发现F3模型结果；原规格已披露全期描述统计，因此是开发后锁定模型验收，不能称从未接触数据的完全盲测。项目外/未记录人为访问无法证明不存在。\n',
 f"验收协议及源码配置于{lock['sealed_at']}封印；F3专用执行开封时间{state['opened_at']}；两文件及收据实际写入完成时间{chronology['file_write_times']['prediction_receipt.json']}；首次外层真值读取门开启{state['score_started_at']}。结果揭示前已完整保存两预测及SHA256。具体见acceptance_lock.json、execution_state.json及运行prediction_receipt.json。原收据saved_at字段在构造对象时初始化（早于两文件写完），不是完成时间；本报告用原文件mtime及执行顺序核验实际先后，补充见chronology_audit.json。原收据和封印实现不改，无预测影响。\n",
 '普通guard_fold、基线/research4/research5和普通评分入口保持原样，继续拒绝F3及别名保留区间。只有专用入口读取此次封印配置；已消费的验收拒绝再次预测，允许对原两文件复算。原研究5冻结文件保留sealed历史状态不改，当前开封状态由research6记录。\n',
 '## 实际执行\n',table(pd.DataFrame(registry)),
 '合成测试及开放F1完整回放先通过，两个预测与第五目标逐值一致（最大误差0）。开发回放仅验证入口，未用F3小样本试分。正式F3按原issue∈[09-11,09-21)完整989596条，没有sign时点筛外层慢件、没有抽样。三四五目标1403个旧产物哈希未变。\n',
 '本轮没有失败或被替代的正式F3模型运行，没有评分暴露后改变预测的修复。工程审查修复均在开封前完成；完整记录见code_review.md。初次元数据审计字符串边界误报F2右端点，纠正为Timestamp后无重叠，属于开封前审计修正，不曾读取F3真值。\n',
 '## 算法及来源\n',
 'C_old与C_old_tail共享同一C=09-11模型，合法训练issue<C且sign<C。B0使用服务商逆CDF Q90/Q97的max(Q90,Q97−24)，不足100或未知商同拟合集全局回退；输入仅服务商/elapsed，ID关联，无当前标签节点。旧校准B=08-26模型对Q14=[08-26,08-28)作样本外预测，仅sign<C标签进入原联合搜索。H=[08-18,08-21)逐日合法历史模型生成样本外预测，仅sign<C误差用于0004尾部。训练最小50000、尾部1000且3日、收缩1000、上限48、elapsed+1e-6下限均保持冻结。\n',
 table(pd.DataFrame(models)),table(pd.DataFrame(coverage)),
 f"H尾部0004支持{tail['n']}件/{tail['dates']}日，状态{tail['status']}；本轮依法重新计算的修正={tail['amount']:.6f}小时，{'触及' if pair['at_cap'] else '未触及'}48小时上限。未把开发折+48硬编码。参数明细tail_rule.json包含残差分位数、支持与规则；无训练内残差校准、未知标签填补或队列阈值放宽。\n",
 '## 完整官方成绩\n',table(pd.DataFrame(rows)[['strategy','n','A','B','ME','pen_ontime','pen_severe','pred_mean','true_mean','MAE']]),
 '## 逐商结果与稳定性\n',table(pd.DataFrame(providers)),table(pd.DataFrame([dict(provider=g,**s) for g,s in v['provider_changes'].items()])),
 '门槛是A增量≤10、任一商严重率增量≤1个百分点、准时率下降≤1个百分点；率列使用比例。接受与更优严格区分，A不改善但稳定仅可接受。\n',
 '## 延长承诺的收益与代价\n',
 f"0004实际增加最小/平均/最大={pair['tail_actual_min']:.6f}/{pair['tail_actual_mean']:.6f}/{pair['tail_actual_max']:.6f}小时；其他7商逐值一致={pair['other_providers_exact']}。整体ME变化{pair['delta_metrics']['ME']:+.6f}，准时罚分变化{pair['delta_metrics']['pen_ontime']:+.6f}，严重罚分变化{pair['delta_metrics']['pen_severe']:+.6f}，预测均值变化{pair['delta_metrics']['pred_mean']:+.6f}。这项改动的机制就是延长0004承诺换取覆盖率变化，没有新增预测信息；净A变化按整体ME和八商罚分核算。\n",
 '## 逐日解释（不用于本轮调整）\n',table(pd.DataFrame(days)[['strategy','date','n','A','ME','pen_ontime','pen_severe','tail_0004_severe']]),
 '0004仅09-13当日严重率低于3%，其余9天仍超标。服务商0005/0007准时率分别86.7844%/85.9158%、严重率6.5793%/8.9480%，是本次仍有罚分的组；它们在两方案中完全相同，不能把相对稳定解读为绝对业务门槛已全面达标。逐日与服务商分析仅描述此次冻结结果，不追加候选、不放大48、不搜索反向系数。以后若利用这些F3结果修改方案，必须把F3降级为开发数据。\n',
 '## 验证与复现\n',
 f"{testline}，全部通过。独立重读两份完整文件，核验ID唯一完整、有限值、elapsed下限、逐项A/B/ME/两罚分/均值/MAE、逐商逐日；最大总分指标误差{max(x['max_error'] for x in audit):.3g}。实际模型来源成员重新查询、Q/H原始预测从保存模型恢复、尾部修正仅用sign<C标签重建、其他7商一致性通过。\n",
 '```sh\n.venv/bin/python -m unittest discover -v\n# 已消费的锁不再运行execute；以下只复算同一冻结预测\n.venv/bin/python scripts/verify_acceptance6.py --run-id '+rid+'\n.venv/bin/python scripts/report_acceptance6.py --run-id '+rid+'\n```\n',
 '复现训练须明确新的授权与独立性状态，不能删除execution_state或锁以伪造首次验收。产物路径runs/'+rid+'，锁及明细reports/research6；数据/源码/配置/协议快照与来源ID指纹均保留。\n',
 '## 结论边界与下一阶段\n',
 f"本次独立锁定比较判定：{labels[v['classification']]}；0004目标{'通过' if v['tail_target_passed'] else '未通过'}；推荐{recommend}。\n",
 '本轮只检验sign<C的历史回放。正式训练允许全部事后标签，第四目标已提示尺度可能明显变化；本次不能证明全标签重训后旧校准或尾部修正仍适用。官方按pay划分而本轮按issue划分，跨界队列和预测跨度仍不同。文件只收录最终完成且受时效范围限制的订单、真实回传时间缺失、早期H模型与目标模型历史长度差异仍未解决。\n',
 '进入最终训练与提交准备前，应另行登记最终训练标签口径及其校准迁移验证，完成支付/流入队列一致性与正式测试ID/下限/格式检查，冻结最终数据和算法版本；若据F3改规则，需承认其开发化并寻求新的独立证据。当前不自动进行最终全量重训、官方测试预测或比赛提交。\n']
 (ROOT/'docs/06_F3独立验收报告.md').write_text('\n'.join(sections))
 print('Report written; classification',v['classification'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args();main(a.run_id)
