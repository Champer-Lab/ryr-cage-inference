"""Three-chain rank R-hat, bulk/tail ESS, marginal quantiles, and traces."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import SPEC
from model_comparison.bayes_core import diagnostics
from model_comparison.pmmh_core import atomic_json,now
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results/M1ER/diagnostics'

def main():
    OUT.mkdir(exist_ok=True);chains=[]
    for i in range(3):
        with np.load(ROOT/f'results/M1ER/chain_{i}.npz') as d:chains.append(SPEC.from_z(d['z'][int(d['warmup']):]))
    n=min(map(len,chains))
    if n<100:raise RuntimeError('Insufficient retained states for diagnostics')
    values=np.array([x[:n] for x in chains]);diag=diagnostics(values);rows=[]
    for j,name in enumerate(SPEC.parameter_names):
        q=np.quantile(values[:,:,j],[.025,.5,.975]);rows.append(dict(parameter=name,q025=float(q[0]),median=float(q[1]),q975=float(q[2]),**diag[j]))
    passed=all(r['rhat']<1.01 and min(r['ess_bulk'],r['ess_tail'])>=400 for r in rows)
    atomic_json(OUT/'diagnostics.json',{'time':now(),'model':'M1ER','formal_rule_passed':passed,'used_per_chain':n,'retained_lengths':list(map(len,chains)),'parameters':rows})
    with (OUT/'parameters.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(3,2,figsize=(13,9),layout='constrained')
    for j,ax in enumerate(axes.flat):
        for i,ch in enumerate(chains):ax.plot(np.arange(len(ch))[::5],ch[::5,j],lw=.45,alpha=.65,label=f'Chain {i+1}')
        ax.set_title(SPEC.parameter_names[j],fontsize=9);ax.set_xlabel('Retained iteration')
    axes[0,0].legend();fig.savefig(OUT/'traces.png',dpi=170);plt.close(fig)
    lines=['# M1ER三链结果','',f'诊断规则通过：{passed}；每链取前{n}个预热后状态进行比较。',
        '预运行和旧M1样本未并入后验。固定预算完成不代表收敛；未通过诊断时，以下区间仅为探索性样本分位数。','',
        '|参数|中位数|2.5%–97.5%分位数|R-hat|bulk ESS|tail ESS|','|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f'|{r["parameter"]}|{r["median"]:.4f}|{r["q025"]:.4f}–{r["q975"]:.4f}|{r["rhat"]:.4f}|{r["ess_bulk"]:.1f}|{r["ess_tail"]:.1f}|')
    lines+=['','![三链轨迹](traces.png)'];(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
