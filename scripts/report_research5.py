# -*- coding: utf-8 -*-
"""Create the final goal-5 report from immutable runs and audited tables."""
import json
import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import dump,sha256_file
from f4.research5 import OffsetRule
OUT=ROOT/'reports/research5'

def table(frame):
 def fmt(v):
  if isinstance(v,float):return f'{v:.4f}'
  return str(v)
 return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))+'\n'

def main():
 comp=pd.read_csv(OUT/'comparison.csv');prov=pd.read_csv(OUT/'providers.csv');coverage=pd.read_csv(OUT/'coverage.csv');models=pd.read_csv(OUT/'models.csv');days=pd.read_csv(OUT/'dates.csv')
 selection=json.loads((OUT/'selection.json').read_text());selected=selection['selected'];assert selected=='C_old_tail','Rewrite interpretation if different study runs are selected'
 freeze=json.loads((OUT/'candidate_freeze.json').read_text())
 freeze.update(rule_version='research5-v1:C_old_tail',
  training_cutoff='C; issue<C AND sign<C; expanding full legal history',
  old_calibration=dict(model_cutoff='B=C-16d',queue='[C-16d,C-14d), sign<C',method='existing JointCalibrator with config calibration; no training residuals'),
  tail_calibration=dict(queue='[C-24d,C-21d), sign<C',prediction='daily start model fitted only issue<start AND sign<start; target IDs excluded',formula='clip(n/(n+1000) * max(0, inverseCDF_Q97(y-max(H_fresh_raw+old_delta_g,elapsed+1e-6))-24),0,48) for LSP_0004 only',support='n>=1000 and >=3 issue dates; otherwise zero',fit_support='each historical fit >=50000 labels, else pair skips block'),
  application='T=max(C_model_raw+old_delta_g+(tail_amount if provider==LSP_0004 else 0),elapsed+1e-6)',
  unknown_provider='same-fit global B0 promise plus global old calibration fallback; zero tail',
  proposed_F3_acceptance=dict(comparison='one locked candidate versus C_old reference, separate authorization required',gates=freeze['config']['gates'],better='A improves versus reference AND all stability gates pass',tail_target='LSP_0004 severe <=3%; disclose failure even if aggregate A improves',no_retuning='if changed using F3 scores, F3 becomes development'),
  unresolved=['F2 0004 severe >3%','tail correction at +48h cap in both folds','file truncation','event-time proxy','pay vs issue cohort','final full-label refit scale shift','early history size vs target model'],
  code_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in [ROOT/'f4/research5.py',ROOT/'f4/models.py',ROOT/'f4/calibration.py',ROOT/'f4/splits.py',ROOT/'f4/scoring.py',ROOT/'config/research5.json',ROOT/'config/baselines.json',ROOT/'config/experiment.json',ROOT/'docs/05_实验协议.md',ROOT/'requirements.lock.txt']})
 dump(OUT/'candidate_freeze.json',freeze)
 lines=['# 第五目标：刷新校准配对与候选冻结报告\n',
 '2026-11-17。F1/F2已反复用于开发，不是新独立验证集。F3继续封存；本轮没有正式提交或最终全标签重训。\n',
 '## 结论与唯一候选\n',
 '**唯一待冻结候选：C_old_tail，即B0在C用当时可知标签刷新、沿用原Q14偏移，再给0004叠加预登记成熟样本外尾部修正。** 两折A为131.8231/141.5039，相对B0 R1的136.8874/147.9282分别降低5.0643/6.4243；平均A由142.4078降至136.6635，最差折由147.9282降至141.5039。两折全部8商稳定性门槛通过。原B0 R1保留为验收比较参考，不删除、不重写。\n',
 '这满足预登记的开发候选替换条件，可以冻结规则后另行申请F3的一次比较；**不等于已经通过F3，也不等于尾部问题解决**。0004严重超时率由4.3109%/5.6772%降至2.8556%/4.0924%，仅F1达到3%，F2仍失守。\n',
 '## 协议、执行与完整性\n',
 '协议docs/05_实验协议.md及config/research5.json在运行前登记。每折13项总对照，4项复用参考＋9项新增，低于12新增上限；无B2、新超参数搜索、事后追加候选或反向R2修正。Git起点d468914，初始干净，当前分支codex/research5-paired-refresh。代码、配置、依赖、数据源、官方评分快照及哈希保存在新运行内。\n']
 registry=json.loads((OUT/'run_registry.json').read_text());lines.append(table(pd.DataFrame(registry)))
 lines+=['冒烟完整覆盖新校准与尾部规则；正式外层分别466,926/502,935条，与冻结成员指纹一致。仅历史队列第三天各补训一个B0，其余5个截止模型/折均从已验证产物恢复；不存在重复训练B/C/中间模型。模型恢复再预测与原B/C原始文件逐值一致。完整预测先落盘后评分，26组落盘预测独立复算；原582个基线与第四目标文件未变。\n',
 '## 所有逐折成绩\n',table(comp[['fold','strategy','A','B','ME','pen_ontime','pen_severe','pred_mean','true_mean','MAE']]),
 'B/M/C分别为原B、C−7天、C刷新。raw=无偏移；old=原Q14；fresh=H逐日刷新样本外残差校准；fixed=相同H订单的首日固定模型残差校准；tail=同一个0004尾部修正。不是拼接两折重算A。\n',
 '## 刷新时点的配对证据\n',
 '保持同一V与同一旧偏移，B→M→C的A两折均逐步下降：F1 292.62→145.41→136.89，F2 227.49→154.65→147.93；不加偏移的raw也两折单调改善。因此这里有目标模型刷新方案的直接配对证据。但截止越晚同时增加订单、成熟标签和历史长度，不能分离各因素因果，也不能推出任意刷新间隔均有效。M_old虽总分接近C_old，逐商门槛仍不通过。\n',
 '所有模型从文件8月1日起扩展拟合；无迭代轮数差异。目标B/M/C预测时模型年龄分别16–21/7–12/0–5天，H_fresh为0–1天，H_fixed为0–3天。目标C拟合2621059/3148743条，历史模型规模如下。\n',table(models),
 '## 成熟队列、覆盖与校准配对\n',
 '新H=[C−24,C−21)：F1为08-08至08-11，F2为08-13至08-16，年龄21–24天，原Q21仍为空。固定与刷新校准使用完全相同H_known ID，排除训练ID，每个历史模型仅用其截止前可知标签，C时未知标签完全不加载用于校准。没有用C模型的训练内误差。\n',table(coverage[coverage.source.isin(['H','Q14'])]),
 'H已知355625/356706、321978/322774；0004为10953/11268（97.2045%）、8929/9153（97.5527%），高于Q14的87.1175%/90.1998%。每家服务商与0004均覆盖3天，无样本不足跳过。比例是文件内队列已知率，不是无偏删失概率，未填补未知标签。\n',
 '在同一H订单配对下，C_fresh比C_fixed更好：F1 A降低20.1055、F2降低7.7267，支持刷新历史预测器比固定早期模型更贴近目标尺度。但C_fresh仍明显落后C_old，A为243.4799/162.6406。它几乎消除了尾部罚分，却把ME抬至243.4799/162.2039；早期模型偏短的绝对残差迁移到较成熟C模型上，形成过长承诺。这个方向与结果一致，但训练历史、订单时段与预测跨度未完全匹配，不能证明唯一原因。OOF合法性并不保证尺度可迁移。\n',
 '原old与fresh比较还改变了校准日期、成熟度和预测器，不能把差异纯归因于成熟度。未对失败新校准改搜索范围或追加候选。\n',
 '## 0004尾部规则与消融\n',
 '以H_fresh预测加旧Q14偏移后的残差为证据，修正a=clip[n/(n+1000)×max(0,Q97(z)−24),0,48]，要求至少1000件且覆盖3日，否则0。只有0004加a。F1/F2残差Q97为238.4757/206.2662小时，支持10953/8929件；两折都触及预登记+48小时上限。没有因为F2仍失守扩大上限。\n',table(prov[(prov.provider=='LSP_0004')&prov.strategy.isin(['B_old','B_old_tail','M_old','C_old','C_old_tail','C_fresh'])][['fold','strategy','n','ontime_rate','severe_rate','offset','residual_q97']]),
 '消融保留了仅刷新B_old→C_old、仅尾部B_old→B_old_tail、组合B_old→C_old_tail；同一尾部规则也用于C_fresh_tail并表现更差。组合优于仅刷新，但主体收益仍来自模型刷新。尾部修正并未改善基础预测信息，只是延长0004承诺换取罚分减少。\n',
 '相对C_old，C_old_tail只改变0004，其他7商预测及覆盖率完全相同。F1整体预测均值/ME增加1.4904小时，严重超时罚分减少6.5547；F2增加1.4995小时，严重超时罚分减少7.9239；准时罚分仍为0。按官方完整A计算净收益5.0643/6.4243，并非掩盖其他组退化。两折+48上限都被触及，改善仍有尺度外推成分，不能称48小时已最优。\n',
 '逐日候选与参考对照（0004严重超时率列为比例）：\n',table(days[days.strategy.isin(['C_old','C_old_tail'])][['fold','strategy','date','A','ME','pen_severe','tail_0004_severe']]),
 '完整渠道/模式/目的州及服务商构成在composition.csv，按H、H_known、V分别统计。历史与外层日期不同，不能把构成差异当作随机化已控制；本轮没有按V重新选择子组。\n',
 '## 候选选择与冻结内容\n']
 gate=[]
 for name,r in selection['candidates'].items():gate.append(dict(strategy=name,acceptable=r['acceptable'],replace=r['replace'],mean_A=r['mean_A'],worst_A=r['worst_A']))
 lines.append(table(pd.DataFrame(gate)))
 lines+=['通过门槛不等于更优；只有C_old_tail同时通过每折A不增超10、任何商严重率不增超1pp、准时率不降超1pp，并改善平均及最差A。冻结机器可读规则见reports/research5/candidate_freeze.json，包含代码配置SHA256。\n',
 '待冻结候选输入只有服务商与elapsed，pkg_no仅关联；C模型使用issue<C且sign<C的全部合法历史，服务商逆CDF分位数及全局回退不变。旧偏移仍由B=C−16模型预测[C−16,C−14)订单，C时只用已知标签、原预算联合校准；H为[C−24,C−21)，每天起点合法模型预测当天，训练不足50000跳过该块；尾部支持不足1000/3天回退0。新服务商使用同期全局B0与旧全局偏移，额外尾部为0。最终下限elapsed+1e-6。正式冻结应冻结算法与日期相对规则，不把本轮得到的+48常数硬套所有未来窗口。\n',
 '若另行授权F3：只运行锁定C_old_tail与C_old参考的一次比较，先保存预测哈希再评分。稳定性沿用上述门槛；只有A改善且全部门槛通过才称优于参考，另单列0004≤3%目标，未达必须标明。F3结果若用于修改模型或候选，立即降级为开发。当前F3保护无改动、未调用训练预测评分。\n',
 '## 限制与最终全量训练的差异\n',
 '1. 本轮检验的是严格sign<C的历史回放；正式训练允许所有最终标签。第四目标R3已显示这会改变承诺尺度，本轮没有解决最终全标签重训的校准迁移。\n2. 外层按issue分组，官方按pay队列；已有交集差异仍在，本轮未做支付队列新模型成绩。\n3. 文件仅收录最终完成且在时效范围内的订单；更成熟H也不能恢复文件外慢件。实际回传时钟未知，仍以事件时间代理。\n4. H历史模型短且早，C模型历史长，不能严格视为同分布；两折都触及尾部上限、F2仍超3%，迁移不确定性仍存在。\n5. F1/F2多次开发选型，规则可冻结，但独立泛化仍待另行授权的锁定验收。\n',
 '## 验证与复现\n',
 '69项测试通过，覆盖未来标签、严格边界、实际训练ID重合、支持量与配置阈值、未知回退、保存加载、候选预算、稳定性选择、F3先于IO保护。新增配置驱动执行；模型最小支持、回退阈值和刷新间隔有行为测试。\n',
 '汇总曾发现NumPy布尔值被JSON工具转为字符串，已以失败反例修复为原生bool并重跑测试；影响仅选择记录序列化，选择算法与模型预测均未变，未重训或覆盖冻结运行。run快照保留原运行代码，candidate_freeze记录最终修复版。\n',
 '26组完整外层预测独立按ID重关联复算全部官方指标，最大误差1.9895196601282805e-13；12个模型截止成员重查及历史预测从保存模型重算通过；582个旧文件哈希未变。见independent_score_audit.json、model_source_audit.json、prior_unchanged.json。源码审查发现低支持块验证器误加载不存在模型，已新增失败反例并修复，完整验收重跑；当前两折支持充足、分数不变。处理记录见code_review.md。\n',
 '```sh\n.venv/bin/python -m unittest discover -v\n.venv/bin/python -m f4.research5 --fold F1 --run-id NEW-smoke --smoke\n.venv/bin/python -m f4.research5 --fold F1 --run-id NEW-F1\n.venv/bin/python -m f4.research5 --fold F2 --run-id NEW-F2\n.venv/bin/python scripts/summarize_research5.py --f1 NEW-F1 --f2 NEW-F2\n.venv/bin/python scripts/verify_research5.py --f1 NEW-F1 --f2 NEW-F2\n.venv/bin/python scripts/report_research5.py\n```\n',
 '所有run-id必须新建；不要为了复现再次运行已可核验的旧实验。汇总/验证支持显式新运行ID，报告读取reports/research5表；报告解读针对本轮固定结果，若新研究改变结果须重新撰写，脚本会检查所选候选。当前唯一候选为C_old_tail，原B0 R1保留参考。已完成所有必做项；没有失败或被替代模型运行，没有数据/资源导致的必做项未完成。到此停止，不自动进入F3。\n']
 (ROOT/'docs/05_刷新校准配对与候选冻结报告.md').write_text('\n'.join(lines))
 print('Report and candidate freeze written')
if __name__=='__main__':main()
