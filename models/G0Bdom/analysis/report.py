"""Report G0Bdom diagnostics and fixed-median predictions without pooling models."""
from pathlib import Path
import sys,json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from model import SPEC
from gene_drive_pf.model import load_data

def main():
    folder=ROOT/'results/G0Bdom';out=folder/'figures';out.mkdir(exist_ok=True)
    d=json.loads((folder/'diagnostics/diagnostics.json').read_text())
    cfg=json.loads((folder/'settings_0.json').read_text())
    audit=json.loads((folder/'formal_noise_audit.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'font.size':10})
    lines=['# G0Bdom：完全显性的背景适合度','',
        '在 Bdom 基础上新增六笼共享的 G0 释放个体适合度倍数，仅用于 G0→G1，不遗传。独立背景位点，bb、Bb、BB 的相对繁殖适合度为 1、s、s。释放个体为 Bb，参照个体为 bb。其余遗传、观测模型及先验沿用 Bcopy/Bhet；所有世代进入似然，胚胎转换从 G0→G1 开始。','',
        '## 方法','',
        '三链固定提议 PMMH；粒子滤波采用亲本贡献引导、荧光精确条件抽样、重要性校正和 RYR 超几何观测概率。拒绝时保留旧参数及PF状态。先导样本只训练提议，正式样本另丢弃每链前2000步。各链先取共同可用长度，再汇总样本；保留所有重复状态。','',
        f'正式各笼粒子数：{cfg["particles_per_panel"]}；引导强度0.35；校准噪声目标通过：{audit["passed"]}。粒子数与提议在正式采样前冻结。',
        '粒子硬上限为每笼8192、总计24576；未满足噪声目标时不自动突破上限。','',
        '先验：C、D、RYR-I每拷贝适合度 log-uniform(0.25,4)；亲本贡献比例 log-uniform(0.01,5)；两个胚胎 resistance 为 Uniform(0,1)；背景携带者适合度 s 为 log-uniform(0.25,10)；G0 倍数 log-uniform(0.25,40)。','',
        '## 结果及限制','',
        f'预设参数诊断通过：**{d["formal_rule_passed"]}**；每链共同保留 {d.get("used_per_chain",0)} 个正式样本。标准为全部参数 R-hat<1.01，主体和尾部ESS均至少400。',
        '未通过诊断时，分位数和预测均为暂定结果；分布图平滑不能替代诊断。','',
        '|参数|中位数|2.5%–97.5%|R-hat|主体ESS|尾部ESS|','|---|---:|---:|---:|---:|---:|']
    for r in d.get('parameters',[]):
        lines.append(f'|{r["parameter"]}|{r["median"]:.5f}|{r["q025"]:.5f}–{r["q975"]:.5f}|{r["rhat"]:.4f}|{r["ess_bulk"]:.1f}|{r["ess_tail"]:.1f}|')
    if d.get('parameters'):
        pieces=[]
        for i in range(3):
            with np.load(folder/f'chain_{i}.npz') as a:pieces.append(SPEC.from_z(a['z'][int(a['warmup']):]))
        n=min(map(len,pieces));flat=np.concatenate([x[:n] for x in pieces])
        labels=['Cas9 per-copy fitness','gRNA per-copy fitness','RYR-I per-copy fitness',
            'Parental contribution ratio','gRNA embryo resistance','RYR embryo resistance','Background carrier fitness s','G0 release multiplier']
        fig,axes=plt.subplots(4,2,figsize=(12,11),layout='constrained')
        for j,ax in enumerate(axes.flat):
            if j>=len(SPEC.parameter_names):ax.axis('off');continue
            r=d['parameters'][j]
            ax.hist(flat[:,j],bins=50,density=True,color='#b7d3e9',edgecolor='#356d98',linewidth=.5)
            for q in (r['q025'],r['q975']):ax.axvline(q,color='#356d98',ls='--',lw=.9)
            ax.axvline(r['median'],color='#164e78',lw=1.4)
            ax.set(title=f'{labels[j]}\n{r["median"]:.3f} [{r["q025"]:.3f}, {r["q975"]:.3f}]',xlabel='Parameter value',ylabel='Density')
        fig.suptitle('G0Bdom | marginal posterior distributions'+(' (provisional)' if not d['formal_rule_passed'] else ''))
        for ext in ['png','pdf']:fig.savefig(out/f'posterior.{ext}',dpi=180)
        plt.close(fig)
        lines+=['','![后验分布](results/G0Bdom/figures/posterior.png)','[PDF](results/G0Bdom/figures/posterior.pdf)']
    for stem,title in [('traces','参数轨迹'),('acf','自相关')]:
        lines+=['',f'![{title}](results/G0Bdom/diagnostics/{stem}.png)',f'[PDF](results/G0Bdom/diagnostics/{stem}.pdf)']
    if (folder/'predictive.npz').exists():
        with np.load(folder/'predictive.npz') as a:
            latent=a['latent'].copy();observed=a['observed'].copy();theta=a['physical'][0].copy()
        ms,mt,cohort,ryr=load_data(ROOT/'data/observations.npz')
        truth=np.full((6,cohort.shape[1],4),np.nan)
        for c in range(6):
            for t in range(cohort.shape[1]):
                for j,col in [(0,1),(1,0)]:
                    if mt[c,t,col]>0:truth[c,t,j]=ms[c,t,col]/mt[c,t,col]
                if np.all(ryr[c,t]>=0) and ryr[c,t].sum()>0:truth[c,t,2:]=ryr[c,t,1:]/ryr[c,t].sum()
        lines+=['','## 随机预测','',
            f'固定边缘后验中位数：{theta.tolist()}。共{len(latent)}次从G0开始的无条件随机模拟，各笼展示前20条；不同笼合并绘图。Drive蓝色实线，control灰黑虚线；观测为深色折线和点，不画全零系列或95%轮廓。预测不包含参数不确定性。']
        metrics=[]
        for j,label in enumerate(['Cas9','gRNA','RYR_I','RYR_R']):
            fig,ax=plt.subplots(figsize=(7.5,4.3),layout='constrained')
            for c in range(6):
                if np.nanmax(latent[:,c,:,j])==0 and np.nanmax(truth[c,:,j])==0:continue
                style='-' if c<3 else '--'
                for rep in range(min(20,len(latent))):
                    ax.plot(range(cohort.shape[1]),latent[rep,c,:,j],color='#76b5dc' if c<3 else '#9d9d9d',ls=style,lw=.65,alpha=.35)
                mask=np.isfinite(truth[c,:,j]);ax.plot(np.arange(cohort.shape[1])[mask],truth[c,mask,j],color='#126397' if c<3 else '#161616',ls=style,lw=1.6,marker='o',ms=3)
            ax.set(title=f'G0Bdom | {label}',xlabel='Generation',ylabel='Carrier frequency' if j<2 else 'Allele frequency',ylim=(-.02,1.02))
            ax.legend(handles=[Line2D([],[],color='#126397',marker='o',label='Drive observed'),Line2D([],[],color='#76b5dc',label='Drive simulated'),Line2D([],[],color='#161616',ls='--',marker='o',label='Control observed'),Line2D([],[],color='#9d9d9d',ls='--',label='Control simulated')],fontsize=8,frameon=False)
            for ext in ['png','pdf']:fig.savefig(out/f'{label}_20_paths.{ext}',dpi=180)
            plt.close(fig);lines+=['',f'![{label}](results/G0Bdom/figures/{label}_20_paths.png)',f'[PDF](results/G0Bdom/figures/{label}_20_paths.pdf)']
            for group,sl in [('drive',slice(0,3)),('control',slice(3,6))]:
                for period,ts in [('G1',slice(1,2)),('G2-G12',slice(2,None))]:
                    y=truth[sl,ts,j];mask=np.isfinite(y);v=observed[:,sl,ts,j][:,mask];y=y[mask]
                    if not len(y) or (np.all(y==0) and np.all(v==0)):continue
                    residual=np.nanmean(v,axis=0)-y
                    metrics.append(dict(observable=label,group=group,period=period,
                        RMSE=float(np.sqrt(np.mean(residual**2))),MAE=float(np.mean(abs(residual)))))
        with (folder/'prediction_errors.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=metrics[0].keys());w.writeheader();w.writerows(metrics)
        lines+=['','误差针对固定参数下200次模拟观测的均值计算，不等于似然或模型证据。']
    lines+=['','## 可复现文件','',
        '[模型及运行说明](README.md) · [运行状态](LIVE_STATUS.md) · [正式设置](results/G0Bdom/settings_0.json) · [PF噪声校准](results/G0Bdom/formal_noise_audit.json)。',
        '没有混入旧模型后验样本。最终对照为 simple、G0、Bdom、G0+Bdom；本次运行结束先报告链诊断，边际似然需使用各模型匹配的正式链另行核验。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
