import json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import open_cache,dump
from f4.splits import load_config,predicates
from f4.scoring import guard_fold
from f4.calibration import official_metrics
from f4.models import empirical_quantile

RUNS={'F1':'full-F1-v2','F2':'full-F2-v1'}
OUT=ROOT/'reports/baselines';OUT.mkdir(exist_ok=True)
rows=[];groups=[];days=[];coverage=[];diagnostics={};checks=[]
con=open_cache(ROOT/'cache/data.duckdb');config=load_config()
for fold,run_id in RUNS.items():
    guard_fold(fold,config);path=ROOT/'runs'/run_id
    manifest=json.loads((path/'manifest.json').read_text());assert manifest['status']=='success' and not manifest['smoke']
    res=json.loads((path/'results.json').read_text());p=predicates(config['folds'][fold])
    diagnostics[fold]={}
    for key in ['inner_fit','inner_known','base_fit','calibration_known','calibration_14','outer']:
        frame=con.execute('SELECT lgs_company_nm,y_total_hours,remaining_hours,elapsed_hours FROM train WHERE '+p[key]).fetchdf()
        diagnostics[fold][key]=dict(n=len(frame),total_mean=float(frame.y_total_hours.mean()),remaining_mean=float(frame.remaining_hours.mean()),elapsed_mean=float(frame.elapsed_hours.mean()),total_p90=empirical_quantile(frame.y_total_hours,.9),total_p97=empirical_quantile(frame.y_total_hours,.97))
    mature_pred=p['calibration_candidates']+" AND issue_time < TIMESTAMP '"+str(pd.Timestamp(config['folds'][fold]['C'])-pd.Timedelta(days=14))+"'"
    mature_counts=dict(con.execute('SELECT lgs_company_nm,count(*) FROM train WHERE '+mature_pred+' GROUP BY 1').fetchall())
    diagnostics[fold]['mature14_candidates']=dict(n=sum(mature_counts.values()),by_provider=mature_counts)
    truth=con.execute('SELECT pkg_no,lgs_company_nm,y_total_hours,elapsed_hours FROM train WHERE '+p['outer']).fetchdf()
    for baseline,strategies in res.items():
        for strategy,result in strategies.items():
            rows.append(dict(fold=fold,run_id=run_id,baseline=baseline,strategy=strategy,**{k:result[k] for k in ['n','A','B','ME','pen_ontime','pen_severe','pred_mean','true_mean','MAE']},base_train_seconds=manifest['training_seconds'][baseline]['base'],inner_workflow_seconds=manifest['training_seconds'][baseline]['inner']))
            for g,values in result['groups'].items():groups.append(dict(fold=fold,baseline=baseline,strategy=strategy,provider=g,**values))
            for day,values in result['by_date'].items():days.append(dict(fold=fold,baseline=baseline,strategy=strategy,date=day,**{k:v for k,v in values.items() if k!='groups'}))
            # Independent artifact round-trip and ID join; reproduce official metrics.
            pred=pd.read_csv(path/f'{baseline}_V_{strategy}.csv.gz',dtype={'pkg_no':str},float_precision='round_trip')
            assert not pred.pkg_no.duplicated().any() and set(pred.pkg_no)==set(truth.pkg_no)
            merged=truth.merge(pred,on='pkg_no',validate='one_to_one')
            got=official_metrics(merged.lgs_company_nm,merged.y_total_hours,merged.pred_hours)
            errors={k:abs(got[k]-result[k]) for k in ['A','B','ME','pen_ontime','pen_severe','MAE','pred_mean']}
            assert max(errors.values())<1e-8,errors
            assert (merged.pred_hours>=merged.elapsed_hours+1e-6).all()
            checks.append(dict(fold=fold,baseline=baseline,strategy=strategy,max_roundtrip_metric_error=max(errors.values()),n=len(pred),floor_count=int((merged.pred_hours==merged.elapsed_hours+1e-6).sum())))
    for subset,values in manifest['availability'].items():
        for g,stats in values['by_provider'].items():coverage.append(dict(fold=fold,subset=subset,provider=g,**stats))
con.close()
for name,data in [('comparison',rows),('providers',groups),('dates',days),('coverage',coverage)]:pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
dump(OUT/'distribution_diagnostics.json',diagnostics);dump(OUT/'artifact_score_verification.json',checks)
print(pd.DataFrame(rows)[['fold','baseline','strategy','A','ME','pen_ontime','pen_severe','MAE']].to_string(index=False))
print(json.dumps(diagnostics,indent=2))

# Render factual tables without optional tabulate or a spreadsheet dependency.
def md_table(columns, records):
    def fmt(v):
        if isinstance(v,float):return f'{v:.4f}'
        return str(v)
    return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+''.join('| '+' | '.join(fmt(r[c]) for c in columns)+' |\n' for r in records)

frames={name:pd.read_csv(OUT/(name+'.csv'),dtype={'strategy':str}) for name in ['comparison','providers','dates','coverage']}
comparison=frames['comparison'];providers=frames['providers'];dates=frames['dates'];coverage_frame=frames['coverage']
score_table=md_table(['fold','baseline','strategy','A','B','ME','pen_ontime','pen_severe'],comparison.to_dict('records'))
error_table=md_table(['fold','baseline','strategy','pred_mean','true_mean','MAE'],comparison.to_dict('records'))
train_table=md_table(['fold','baseline','inner_workflow_seconds','base_train_seconds'],comparison[comparison.strategy=='raw'].to_dict('records'))
daily_table=md_table(['fold','baseline','strategy','min','max'],dates.groupby(['fold','baseline','strategy']).A.agg(['min','max']).reset_index().to_dict('records'))
group_table=md_table(['fold','provider','n','ontime_rate','severe_rate','offset'],providers[(providers.baseline=='B0')&(providers.strategy=='14')].to_dict('records'))
coverage_table=md_table(['fold','subset','provider','known','candidates','fraction'],coverage_frame.to_dict('records'))
selection=[];membership=[];distribution=[];all_manifests={}
for fold,run_id in RUNS.items():
    m=json.loads((ROOT/'runs'/run_id/'manifest.json').read_text());all_manifests[fold]=m
    for b,s in m['selection'].items():selection.append(dict(fold=fold,baseline=b,leaves=s['params']['num_leaves'],min_leaf=s['params']['min_data_in_leaf'],rounds='/'.join(map(str,s['rounds'])),U_known_A=s['score_known']['A']))
    for k,v in m['memberships'].items():membership.append(dict(fold=fold,set=k,n=v['count']))
    for k in ['inner_fit','inner_known','base_fit','calibration_known','calibration_14','outer']:
        v=diagnostics[fold][k];distribution.append(dict(fold=fold,set=k,n=v['n'],total_mean=v['total_mean'],remaining_mean=v['remaining_mean'],p90=v['total_p90'],p97=v['total_p97']))
report='''# 第三目标：F1/F2完整开发折基线实验报告

日期：2026-11-16。评分越低越好。结论仅来自开发折，不能称独立验收或正式测试成绩。

## 1 执行结论

完整成功：`full-F1-v2`（466,926个外层包裹）与`full-F2-v1`（502,935个外层包裹）。每折完成B0/B1/B2，分别保存raw、全体Q_known校准all、14天成熟子集校准14，共18组正式对照。

当前较稳的参考是 **B0＋14天校准**：F1 A=292.6200、F2 A=227.4944，折算术均分260.0572，最差折292.6200。B1＋14天为382.7851/199.6024（均分291.1937）；B2＋14天为383.3377/195.6561（均分289.4969）。B2在F2领先B0约31.84，但F1落后约90.72，尚不能取代B0作为稳定参考。这里的均分是两个折分数的算术平均，未拼接F1/F2重算分数。

14天校准在三类基线、两折上均优于各自raw及all。全体校准并非总有益：B0 F2从raw 258.1926恶化为449.9617。B1原始MAE最低但A极差，说明平均误差不能代替尾部承诺目标。

下一步应首先加强**校准与标签可用性偏差处理**，同时审查内层选参对已完成件的依赖；暂不优先扩大模型搜索或展开43节点历史特征。依据是：不改基础模型，仅更换预登记校准队列就使各折A下降约195–287分（F1）及201–222分（F2，相对all）；服务商尾部覆盖仍持续失守。成熟期改变也改变订单日期，故这些差异支持“校准迁移/选择偏差值得优先研究”，不能证明全部收益都由删失偏差单独造成。

## 2 范围、协议与信息边界

协议见[03_实验协议.md](03_实验协议.md)，配置为`config/baselines.json`。I拟合候选、完整预测U；只有sign<B的U_known用于早停和候选选择；B按完整L_B重拟合。同一个B模型和编码器预测Q/V；C仅用sign<C的Q_known误差校准。全部V预测文件落盘并记录哈希后才读取外层完整真值。

B0以同阶段拟合集合按服务商计算总时效逆CDF P90/P97，承诺max(P90,P97−24)；经验分位数是排序后ceil(q*n)位置。组不足100或未知组回退同拟合集全局值。B1预测剩余均值，B2预测剩余Q90/Q97并裁非负、消除交叉；剩余预测转总承诺时加elapsed，所有策略最终施加elapsed+1e-6下限。

B1/B2的28个特征：货品数、重量、elapsed三项数值；17项匿名静态属性（除pkg_no和邮编），均按无序类别处理；pay/issue各4项时间派生（星期、小时、月内日、距8月1日天数）。词表仅在L_I/L_B分别学习，未知=-1；不使用当前标签、签收、剩余真值和43节点。pkg_no只关联。无历史环节工程。

校准允许正负偏移，n>=100以n/(n+1000)收缩起点，n<100固定回退全局；两个起点（收缩分位数、零），±240/12小时粗搜两遍，±12/1小时细搜两遍，±1/0.25小时一遍。每步按整体ME加所有服务商罚分评估，包含下限截断。有限坐标搜索不宣称全局最优，所有基线使用相同规则和最大预算；去重使实际评分调用数略有差异。实际所有校准服务商样本均超过100，回退路径由合成测试覆盖。21天子集两折均为0，明确不可运行，没有更早模型队列。

F3保持封存：没有F3模型训练、预测或评分；未生成正式测试提交、未最终全量重训、未更改日期/成员/历史来源池语义。外层晚于E签收仍保留：F1 438,379件，F2 476,563件。不能按是否及时完成标签筛掉这些慢件。

## 3 实际运行及审查

- `smoke-v1`：成功，按流入日期×服务商每层最多30条，只检验流程。
- `full-F1-v1`：成功，但独立审查发现快速校准阈值的浮点边界隐患，因此弃用于最终对照，所有文件原样保留。
- `smoke-v2`：加入边界原公式校正后成功。
- `full-F1-v2`、`full-F2-v1`：最终正式完整结果，分别约56.59秒、79.87秒（含哈希、读取、训练、预测、校准、保存和评分）。无失败的正式运行；无本轮范围内未完成实验。初次LightGBM导入曾因缺OpenMP失败，在模型实验前解决并留档。

重要修复：`y-b<=delta`与官方`y<=b+delta`在IEEE浮点边界不总等价，严重超时同理。新增反例先失败，再在二分阈值附近按官方原式校正；36项测试通过。最终校准解再次完整调用未改动官方score核验。最终18个外层预测文件独立重新加载、按ID关联并评分，与结果记录最大差小于1e-8；详见`reports/baselines/artifact_score_verification.json`。这是文件复算证据，不是额外泛化实验。

独立审查没有发现信息泄漏、成员缩减、Q/V偷偷重训或F3绕过。两个轻微审计限制：`training_seconds.inner`包含保存加载和完整U预测，下表称“内层流程”；`coarse_boundary_hits`只代表最终偏移是否达到/超出初始粗搜半径，不能当作逐步边界轨迹。本次该最终诊断均为空。代码审查未代替实际运行；最终结果已另行核实。

## 4 完整成员与覆盖偏差

'''+md_table(['fold','set','n'],membership)+'''
全体Q_known覆盖Q：F1 87.28%、F2 91.33%；14天已知子集仅覆盖完整Q的24.30%、21.97%。14天日期条件本身对应候选233,617/198,661条，其中已知229,976/196,763条，完成比例98.44%/99.04%；仍非100%，不能视为尾部完全成熟。

内层U_known仅覆盖完整U的39.29%/47.21%，因此早停、选参分数有明显完成件选择偏差。逐服务商的候选数、可知标签数与覆盖率如下（calibration_14的分母始终是完整Q，便于比较样本损失）：

'''+coverage_table+'''
## 5 选参与分布诊断

B1按剩余MSE早停，B2按各自pinball早停；最多300轮、patience30。两候选结构按U_known的未校准官方A选择，平分取较小叶数。未使用外层结果改参数或轮数。

'''+md_table(['fold','baseline','leaves','min_leaf','rounds','U_known_A'],selection)+'''
F1的三类LightGBM输出均只选择1轮，B阶段确实有31/63叶的树，非训练失败。F2的B1为15轮，B2为36/56轮。单轮选择与窗口间分布不稳、内层完成件筛选相一致，但仅凭这次实验不能确定其因果或断言更多树无用。

'''+md_table(['fold','set','n','total_mean','remaining_mean','p90','p97'],distribution)+'''
全体Q_known的总时效均值仅157.27/157.57小时；14天子集为167.31/168.88，更接近外层170.01/170.57。尾部分位数仍偏低：14天P97为291.66/295.05小时，而外层315.91/312.10。基模型冻结于外层开始前16天，校准与外层订单日期不同；时间变化、已完成件选择和文件截断可共同导致迁移误差，不能将差距全归因于模型容量。

## 6 逐折完整成绩

raw=原始承诺；all=全体Q_known联合校准；14=14天已知子集联合校准。所有罚分使用完整官方A公式；pen_ontime和pen_severe分别为准时/严重超时罚分。

'''+score_table+'''
同一批结果的预测/真实均值与MAE（小时）：

'''+error_table+'''
B0 F1从raw到14：ME变差15.41小时，但两项罚分合计减少415.22，最终A下降399.81。B0 F2从raw到all：ME改善30.87，但两项罚分增加222.63，A反而上升191.77。这直接展示了只看均值或MAE会选错方案。

B2相对B1的raw具有明显尾部优势；校准后两者F1几乎相同、F2 B2仅领先3.95，不能凭“分位数模型”这一名称断定大幅优胜。B0跨折更稳，B2在F2有改善潜力，两者都应作为下一阶段对照保留。

## 7 服务商失守与日期表现

当前稳定参考B0＋14的逐商结果（比率以0–1表示，offset为小时）：

'''+group_table+'''
LSP_0004最突出：B0＋14的准时率F1/F2为77.78%/84.38%，严重超时15.84%/11.55%，均远离90%/3%。B2＋14仍为73.88%/85.57%、19.55%/10.75%。它不是仅一个模型的偶发问题。

在三类基线各自14天校准下，LSP_0001、0002、0003、0004、0008在两折都超过3%严重超时阈值；B0/B1的0006也两折超过。0005在这些策略中两折均达标。完整的3模型×3策略×2折×8服务商共144行（含样本数、准时率、严重率、偏移）见`reports/baselines/providers.csv`，不能把这里只展示的B0表误认为其余结果未保存。

按issue日期单独评分的日A范围如下；日分数同样包含当日全部服务商与整体ME，不应相加代替整折分数。90个日明细（含A/B/ME/罚分/均值/MAE）见`reports/baselines/dates.csv`，各运行results.json还含每天的逐商率。

'''+daily_table+'''
训练及内层流程耗时（秒；不含数据读取和特征编码，B2 base为两模型训练之和；inner还含保存加载及U预测）：

'''+train_table+'''
## 8 可复用接口、产物与复现

- `f4.features.FeatureEncoder`：fit/transform/save/load，严格输入白名单与拟合词表。
- `f4.models.FixedQuantiles`：B0 fit/predict/save/load；`fit_booster/load_booster/promise`供B1/B2训练、加载和承诺转换。
- `f4.calibration.JointCalibrator`：fit/predict，诊断中保存配置、回退、偏移、两起点搜索结果与校准内得分；这些优化内成绩不是泛化成绩。
- `f4.baselines`：F1/F2受保护运行器。每个runs/<ID>/包括I/B编码器、所有候选及B模型、完整U/Q/V预测、校准JSON、results、manifest、日志和源码快照。manifest含源文件SHA256、代码/配置/规格/依赖SHA256、成员数量与ID指纹、训练参数与轮数、预测SHA256及状态。
- `reports/baselines/comparison.csv`：18行主表；providers.csv、dates.csv、coverage.csv补充全部细项。
- `reports/baselines/run_registry.json`：成功、修正前保留及最终采用情况；`reports/baselines/code_review.md`和`reports/baselines_tests.txt`保存审查/测试证据。

在项目目录执行（所有依赖只在.venv，macOS ARM OpenMP也只在.venv/native）：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python scripts/setup_openmp.py
.venv/bin/python -m unittest discover -v
.venv/bin/python -m f4.baselines --fold F1 --run-id reproduce-smoke-01 --smoke
.venv/bin/python -m f4.baselines --fold F1 --run-id reproduce-F1-01
.venv/bin/python -m f4.baselines --fold F2 --run-id reproduce-F2-01
.venv/bin/python scripts/summarize_baselines.py
```

run-id必须为新目录，重复ID直接拒绝，不能覆盖已有结果。summarize脚本默认汇总本报告采用的full-F1-v2/full-F2-v1；比较复现运行时显式修改脚本顶部RUNS映射。每个重要运行自动调用open_cache(...,verify_sources=True)，复用缓存并核验原文件内容，不重新搭建基础设施。当前环境Python3.9.6、LightGBM4.6.0、24GiB/12核，训练4线程并顺序运行；锁定依赖与实际pip freeze一致。脚本setup_openmp.py仅适用于本次macOS ARM环境。

预测以17位有效数字保存；精确复算使用pandas read_csv(...,dtype={'pkg_no':str},float_precision='round_trip')，保留ID和浮点值，再调用未改动官方score。源码指纹和快照用于审计，目录非Git仓库，未创建Git提交。不同硬件/库版本可能有浮点差别，不宣称跨平台位级一致；本机模型保存加载预测已逐一精确验证。

## 9 停止点与下一步建议

本轮开发折对照已完成，到此停止，不进入F3验收或正式提交。下一轮若获授权，优先预登记校准成熟度/删失处理及服务商0004尾部迁移诊断，沿用B0＋14作为稳定参考；同步检验内层完成件偏差对轮数选择的影响。更丰富静态模型和历史特征属于后续候选，目前无实验证据证明应先于校准问题投入。不能用本轮结果宣称14天普遍最优，也不能把两折开发结果包装为独立验证。
'''
(ROOT/'docs/03_基线实验报告.md').write_text(report)
