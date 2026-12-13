"""Rank/folded split R-hat, bulk/tail ESS, parameter correlations, ACF and traces."""
from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import SPECS
from model_comparison.bayes_core import diagnostics
from model_comparison.pmmh_core import atomic_json,now
ROOT=Path(__file__).resolve().parent

def main(name):
 spec=SPECS[name];out=ROOT/'results'/name/'diagnostics';out.mkdir(exist_ok=True);chains=[]
 for i in range(3):
  with np.load(out.parent/f'chain_{i}.npz') as d:chains.append(spec.from_z(d['z'][int(d['warmup']):]))
 n=min(map(len,chains))
 if n<100:
  atomic_json(out/'diagnostics.json',dict(time=now(),model=name,formal_rule_passed=False,used_per_chain=n,retained_lengths=list(map(len,chains)),reason='fewer than 100 retained states'));return
 values=np.array([x[:n] for x in chains]);diag=diagnostics(values);rows=[]
 for j,param in enumerate(spec.parameter_names):
  q=np.quantile(values[:,:,j],[.025,.5,.975]);rows.append(dict(parameter=param,q025=float(q[0]),median=float(q[1]),q975=float(q[2]),**diag[j]))
 passed=all(r['rhat']<1.01 and min(r['ess_bulk'],r['ess_tail'])>=400 for r in rows)
 atomic_json(out/'diagnostics.json',dict(time=now(),model=name,formal_rule_passed=passed,used_per_chain=n,retained_lengths=list(map(len,chains)),parameters=rows))
 with (out/'parameters.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 flat=values.reshape(-1,len(spec.parameter_names));corr=np.corrcoef(flat,rowvar=False);np.savetxt(out/'correlation.csv',corr,delimiter=',',header=','.join(spec.parameter_names),comments='')
 atomic_json(out/'correlation.json',dict(parameters=spec.parameter_names,matrix=corr.tolist(),RYR_background_pearson=float(corr[2,6])))
 for kind in ['traces','acf']:
  fig,axes=plt.subplots(4,2,figsize=(13,11),layout='constrained')
  for j,ax in enumerate(axes.flat):
   if j>=len(spec.parameter_names):ax.axis('off');continue
   for i,ch in enumerate(chains):
    if kind=='traces':ax.plot(np.arange(len(ch))[::5],ch[::5,j],lw=.45,alpha=.65,label=f'Chain {i+1}')
    else:
     x=ch[:,j]-ch[:,j].mean();F=np.fft.rfft(x,n=1<<(2*len(x)-1).bit_length());ac=np.fft.irfft(F*np.conjugate(F))[:min(len(x),1001)];ax.plot(ac/ac[0] if ac[0]>0 else ac,lw=.8,label=f'Chain {i+1}')
   ax.set_title(spec.parameter_names[j],fontsize=9);ax.set_xlabel('Retained iteration' if kind=='traces' else 'Lag')
  axes[0,0].legend();fig.savefig(out/f'{kind}.png',dpi=160);fig.savefig(out/f'{kind}.pdf');plt.close(fig)
 fig,ax=plt.subplots(figsize=(6,5));ax.scatter(flat[::max(1,len(flat)//6000),2],flat[::max(1,len(flat)//6000),6],s=3,alpha=.15);ax.set_xlabel('RYR I per-copy fitness');ax.set_ylabel(spec.parameter_names[6]);fig.tight_layout();fig.savefig(out/'RYR_background_joint.png',dpi=180);fig.savefig(out/'RYR_background_joint.pdf');plt.close(fig)
 lines=[f'# {name} 三链结果','',f'预设诊断门槛通过：{passed}；每链共同保留 {n} 步。','', '所有参数 R-hat < 1.01、主体 ESS ≥ 400、5%/95% 尾部 ESS ≥ 400。未通过时以下区间仅是尚未验收的样本分位数。','', '|参数|中位数|2.5%–97.5%|R-hat|bulk ESS|tail ESS|','|---|---:|---:|---:|---:|---:|']
 for r in rows:lines.append(f'|{r["parameter"]}|{r["median"]:.4g}|{r["q025"]:.4g}–{r["q975"]:.4g}|{r["rhat"]:.4f}|{r["ess_bulk"]:.1f}|{r["ess_tail"]:.1f}|')
 lines+=['',f'RYR 与背景系数 Pearson 相关系数：{corr[2,6]:.4f}。相关系数小也不能排除非线性依赖。','','![轨迹](traces.png)','','![ACF](acf.png)','','![RYR与背景](RYR_background_joint.png)']
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',choices=SPECS,required=True);a=p.parse_args();main(a.model)
