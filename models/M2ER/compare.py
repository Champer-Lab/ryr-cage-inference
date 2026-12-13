"""Compare only newly generated segments; shared old draws never inflate efficiency."""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model_comparison.model_specs import MODELS
from model_comparison.bayes_core import diagnostics
from model_comparison.pmmh_core import atomic_json,now
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'comparison';OUT.mkdir(exist_ok=True);SPEC=MODELS['M2ER'];KEYS=['z','panels','pf_seeds','accepted','kind','pf_called','zero_likelihood','step_seconds']
LABELS=['Cas9 fitness','gRNA fitness','RYR I fitness','Parental contribution ratio','gRNA embryo resistance','RYR embryo resistance','G0 multiplier']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fp(c):return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
def ess_rows(chains,n):
 z=np.array([c['z'][:n] for c in chains]);physical=SPEC.from_z(z);d=diagnostics(physical)
 rows=[]
 for j,r in enumerate(d):
  q=np.quantile(physical[:,:,j],[.025,.5,.975]);rows.append(dict(parameter=SPEC.parameter_names[j],median=float(q[1]),q025=float(q[0]),q975=float(q[2]),**r))
 return rows,physical

def main():
 plan=json.loads((ROOT/'run.json').read_text());arms={};full={};configs={};integrity=[];counts={};curves=[]
 for arm in ['mixture','gaussian']:
  arms[arm]=[];full[arm]=[];configs[arm]=[]
  for i in range(3):
   folder=ROOT/'results'/arm;cfg=json.loads((folder/f'settings_chain_{i}.json').read_text());configs[arm].append(cfg)
   path=folder/f'chain_{i}.npz'
   with np.load(path) as s:
    assert str(s['config_sha256'])==fp(cfg);d={k:s[k].copy() for k in KEYS}
   with np.load(ROOT/f'input/chain_{i}.npz') as s:old={k:s[k].copy() for k in KEYS}
   n0=len(old['z']);assert n0==cfg['continuation']['original_iterations']
   for k in KEYS:np.testing.assert_array_equal(d[k][:n0],old[k])
   assert np.isfinite(d['z']).all() and np.isfinite(d['panels']).all()
   rejects=np.flatnonzero(~d['accepted'][1:])+1
   for k in ['z','panels','pf_seeds']:np.testing.assert_array_equal(d[k][rejects],d[k][rejects-1])
   for rel,h in cfg['source_hashes'].items():assert sha(ROOT/rel)==h
   for rel,h in cfg['experiment_source_hashes'].items():assert sha(ROOT/rel)==h
   extension={k:d[k][n0:] for k in KEYS};extension['initial_z']=old['z'][-1];arms[arm].append(extension);full[arm].append(d)
   if arm=='gaussian':assert np.all(extension['kind']==0)
   else:
    with np.load(ROOT/f'control/chain_{i}.npz') as control:
     n=min(len(d['z']),len(control['z']))
     for k in ['z','panels','pf_seeds','accepted','kind','pf_called','zero_likelihood']:np.testing.assert_array_equal(d[k][:n],control[k][:n])
   integrity.append(dict(arm=arm,chain=i,original_history_unchanged=True,rejection_state_retention=True,pure_gaussian_kinds_valid=arm=='gaussian',checkpoint_sha256=sha(path)))
  counts[arm]=[len(c['z']) for c in arms[arm]]
 for i in range(3):
  for key in ['priors','parameter_names','prior_lower','prior_upper','prior_types','proposal_mean','proposal_covariance','particles_per_panel','guide_strength','rng_version','seed','warmup','threads','cpu_affinity','continuation','source_hashes']:
   assert configs['mixture'][i][key]==configs['gaussian'][i][key],key
 same_steps=min(min(v) for v in counts.values());summaries={};all_rows=[]
 if same_steps<100:raise RuntimeError('Insufficient new samples for comparison')
 for arm,ch in arms.items():
  n=min(counts[arm]);rows,physical=ess_rows(ch,n);cov=np.asarray(configs[arm][0]['proposal_covariance']);chol=np.linalg.cholesky(cov)
  jump_sums=[];times=[];chain_info=[]
  for i,c in enumerate(ch):
   dz=np.diff(np.vstack([c['initial_z'],c['z']]),axis=0);squared=np.sum(np.linalg.solve(chol,dz.T)**2,axis=0)
   step_seconds=float(c['step_seconds'].sum());jump_sums.append(float(squared.sum()));times.append(step_seconds)
   # Scheduled panel cost is an upper bound if a zero-likelihood evaluation
   # short-circuits; exact PF proposal calls are stored separately.
   requested=0;particles=0;cnt=configs[arm][i]['particles_per_panel']
   for kind,called in zip(c['kind'],c['pf_called']):
    if not called:continue
    panels=SPEC.affected_panels(int(kind)-2) if kind>=2 else range(6)
    requested+=len(panels);particles+=sum(cnt[p] for p in panels)
   chain_info.append(dict(chain=i,new_steps=len(c['z']),acceptance=float(c['accepted'].mean()),pf_proposal_calls=int(c['pf_called'].sum()),zero_likelihood=int(c['zero_likelihood'].sum()),mean_step_seconds=float(c['step_seconds'].mean()),transition_seconds=step_seconds,ESJD_whitened=float(squared.mean()),scheduled_panel_pf_calls=requested,scheduled_particle_evaluations=particles))
  pf_calls=sum(int(c['pf_called'][:n].sum()) for c in ch)
  for r in rows:
   r.update(arm=arm,comparison='equal_allocated_time',common_steps_per_chain=n,bulk_ESS_per_allocated_hour=r['ess_bulk']*3600/plan['arm_budget_seconds'],tail_ESS_per_allocated_hour=r['ess_tail']*3600/plan['arm_budget_seconds'],bulk_ESS_per_1000_PF_proposals=r['ess_bulk']*1000/pf_calls,tail_ESS_per_1000_PF_proposals=r['ess_tail']*1000/pf_calls)
   all_rows.append(r)
  fixed,_=ess_rows(ch,same_steps);fixed_time=max(float(c['step_seconds'][:same_steps].sum()) for c in ch)
  for r in fixed:
   r.update(arm=arm,comparison='equal_iterations',common_steps_per_chain=same_steps,bulk_ESS_per_transition_hour=r['ess_bulk']*3600/fixed_time,tail_ESS_per_transition_hour=r['ess_tail']*3600/fixed_time)
  # Combined histories are posterior diagnostics only, never efficiency scores.
  warmup=configs[arm][0]['warmup'];nall=min(len(d['z'])-warmup for d in full[arm]);combined=diagnostics(np.array([SPEC.from_z(d['z'][warmup:warmup+nall]) for d in full[arm]]))
  passed=lambda rs:all(x['rhat']<1.01 and x['ess_bulk']>=400 and x['ess_tail']>=400 for x in rs)
  summaries[arm]=dict(new_steps_by_chain=counts[arm],common_new_steps=n,chain_metrics=chain_info,new_segment_diagnostics=rows,new_segment_passed=passed(rows),matched_iterations=fixed,matched_iteration_transition_seconds=fixed_time,combined_history_diagnostics=combined,combined_history_passed=passed(combined),aggregate_ESJD_per_allocated_second=sum(jump_sums)/plan['arm_budget_seconds'],aggregate_ESJD_per_transition_second=sum(jump_sums)/sum(times))
  for fraction in [.25,.5,.75,1.]:
   available=[min(len(c['z']),int(np.searchsorted(np.cumsum(c['step_seconds']),plan['arm_budget_seconds']*fraction,side='right'))) for c in ch];nc=min(available)
   if nc<100:continue
   cr,_=ess_rows(ch,nc)
   curves.extend(dict(arm=arm,allocated_seconds=plan['arm_budget_seconds']*fraction,common_steps=nc,**r) for r in cr)
 result=dict(completed=now(),method='equal wall-clock three-chain proposal benchmark, same original extended-state checkpoints',budget_seconds=plan['budget_seconds'],arm_budget_seconds=plan['arm_budget_seconds'],integrity=integrity,common_iteration_count=same_steps,arms=summaries,ESS_history=curves,old_history_excluded_from_efficiency=True)
 atomic_json(OUT/'comparison.json',result)
 fields=list(all_rows[0])
 with (OUT/'new_segment_diagnostics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(all_rows)
 # Trace, ACF, and marginal comparisons use new samples only.
 for kind in ['trace','acf','marginal']:
  fig,axs=plt.subplots(7,2,figsize=(14,19),layout='constrained')
  for j in range(7):
   for column,arm in enumerate(['mixture','gaussian']):
    ax=axs[j,column]
    for i,c in enumerate(arms[arm]):
     x=SPEC.from_z(c['z'])[:,j]
     if kind=='trace':ax.plot(np.arange(len(x))[::5],x[::5],lw=.5,alpha=.7,label=f'Chain {i+1}')
     elif kind=='acf':
      v=x-x.mean();ft=np.fft.rfft(v,n=1<<(2*len(v)-1).bit_length());ac=np.fft.irfft(ft*ft.conjugate())[:min(1001,len(v))];ax.plot(ac/ac[0] if ac[0]>0 else ac,label=f'Chain {i+1}',lw=.8)
     else:ax.hist(x,bins=40,density=True,histtype='step',lw=1,label=f'Chain {i+1}')
    ax.set_title(arm+' — '+LABELS[j],fontsize=10);ax.spines[['right','top']].set_visible(False)
  axs[0,0].legend();fig.savefig(OUT/f'{kind}.png',dpi=150);plt.close(fig)
 fig,axs=plt.subplots(2,1,figsize=(12,7),layout='constrained');x=np.arange(7)
 for ax,key in zip(axs,['bulk_ESS_per_allocated_hour','tail_ESS_per_allocated_hour']):
  for offset,arm,color in [(-.18,'mixture','#777777'),(.18,'gaussian','#2678ad')]:ax.bar(x+offset,[r[key] for r in summaries[arm]['new_segment_diagnostics']],width=.35,label=arm,color=color)
  ax.set_xticks(x,LABELS,rotation=25,ha='right');ax.set_ylabel(key);ax.legend();ax.spines[['right','top']].set_visible(False)
 fig.savefig(OUT/'ESS_per_hour.png',dpi=180);plt.close(fig)
 lines=['# M2ER：原混合提议与纯高斯随机游走对照','',f'完成：{now()}。两组都在 node1 顺序运行，三链各分配 30、30、28 线程；总预算 6 小时。','', '唯一有意改变的是提议核：高斯版本将原混合核中占 20% 的联合高斯随机游走用于每一步，保留原冻结协方差和 2.38/√7 尺度。模型、先验、PF、粒子数、引导、坐标、初始参数、PF 种子、当前似然和 RNG 状态均相同。两组从原 17,000 步检查点分叉，不从彼此的结果接续。','', '## 如何比较','', '**主要效率指标只使用本次新增片段，排除共享的历史 17,000 步。** 不额外丢弃某个核的起始段，因为它们从完全相同的已有后验状态启动；新增段也单独检查 R-hat。相同总时间比较 ESS/分配小时，相同步数比较混合程度。ESS/h 不是模型证据，不说明模型更接近真实生物过程。','', '正式后验诊断另外保留原 1000 步 burn-in；合并历史的 ESS 不能用来衡量此次核效率。短片段、多链不一致或不同运行时系统负载都会限制效率结论；本轮没有对高斯步长重新调参。','', '|核|各链新增步数|各链接受率|最小主体 ESS|最小尾部 ESS|最大 R-hat|新增段全部通过|','|---|---|---|---:|---:|---:|---|']
 for arm,s in summaries.items():
  rr=s['new_segment_diagnostics'];rates=', '.join(f'{x["acceptance"]:.3f}' for x in s['chain_metrics'])
  lines.append(f'|{arm}|{s["new_steps_by_chain"]}|{rates}|{min(r["ess_bulk"] for r in rr):.1f}|{min(r["ess_tail"] for r in rr):.1f}|{max(r["rhat"] for r in rr):.5f}|{s["new_segment_passed"]}|')
 lines+=['','## 同等时间下各参数效率','', '|参数|混合核主体 ESS/h|高斯核主体 ESS/h|混合核尾部 ESS/h|高斯核尾部 ESS/h|','|---|---:|---:|---:|---:|']
 for j,label in enumerate(LABELS):
  a=summaries['mixture']['new_segment_diagnostics'][j];b=summaries['gaussian']['new_segment_diagnostics'][j]
  lines.append(f'|{label}|{a["bulk_ESS_per_allocated_hour"]:.1f}|{b["bulk_ESS_per_allocated_hour"]:.1f}|{a["tail_ESS_per_allocated_hour"]:.1f}|{b["tail_ESS_per_allocated_hour"]:.1f}|')
 lines+=['','![每小时 ESS](comparison/ESS_per_hour.png)','','## 相同步数对照','',f'每条链均取本次新增片段的前 {same_steps} 步。','', '|参数|混合核主体 ESS|高斯核主体 ESS|混合核尾部 ESS|高斯核尾部 ESS|','|---|---:|---:|---:|---:|']
 for j,label in enumerate(LABELS):
  a=summaries['mixture']['matched_iterations'][j];b=summaries['gaussian']['matched_iterations'][j];lines.append(f'|{label}|{a["ess_bulk"]:.1f}|{b["ess_bulk"]:.1f}|{a["ess_tail"]:.1f}|{b["ess_tail"]:.1f}|')
 lines+=['','## 计算成本与核查','', '高斯联合提议对所有参数同时提议，因此每个先验内提议重新估计六个笼子的 PF。原混合核的部分单参数提议只涉及三个笼子，这是核结构带来的计算成本差异。comparison.json 同时记录实际 PF 提议次数、平均步耗时和标准化平方跳跃距离；scheduled_panel_pf_calls 是计划评估次数，零似然提前退出时可能高于实际完成次数。','', '两组原链前缀和模型文件哈希全部通过核查。原混合核重跑的前段与此前一小时对照的同序列状态完全一致。所有拒绝步骤保持参数、似然及种子不变；高斯组新增步骤全部使用高斯提议。','', '![新增段轨迹](comparison/trace.png)','','![新增段 ACF](comparison/acf.png)','','![新增段边缘分布](comparison/marginal.png)','','完整数据：[comparison.json](comparison/comparison.json)。本次不计算贝叶斯因子，因为两组是同一个统计模型、同一个目标后验。']
 (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'completed':now(),'counts':counts,'comparison_file':str(OUT/'comparison.json')}),flush=True)
if __name__=='__main__':main()
