"""Rebuild summaries, diagnostic figures and fixed-median predictive checks."""
from pathlib import Path
import argparse,csv,json,sys
import numpy as np
from common import ROOT,load_chains,write_json,LABELS,sha
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True)
    ap.add_argument('--force-simulations',action='store_true');args=ap.parse_args()
    r,source,spec,cfgs,z,ll,meta=load_chains(args.model)
    from model_comparison.bayes_core import diagnostics
    from gene_drive_pf.model import load_data,load_kernel
    out=ROOT/'derived'/args.model;figdir=ROOT/'figures'/args.model
    out.mkdir(parents=True,exist_ok=True);figdir.mkdir(parents=True,exist_ok=True)
    values=spec.from_z(z);flat=values.reshape(-1,values.shape[-1]);dd=diagnostics(values)
    parameters=[]
    for j,p in enumerate(spec.parameter_names):
        q=np.quantile(flat[:,j],[.025,.5,.975])
        parameters.append(dict(parameter=p,label=LABELS[p],q025=q[0],median=q[1],q975=q[2],**dd[j]))
    passed=all(x['rhat']<1.01 and min(x['ess_bulk'],x['ess_tail'])>=400 for x in parameters)
    theta=np.median(flat,axis=0)
    index={p:i for i,p in enumerate(spec.parameter_names)}
    def qu(x):return np.quantile(x,[.025,.5,.975]).tolist()
    derived={'RYR_WT_WT':[1.,1.,1.],'RYR_WT_R':[1.,1.,1.],'RYR_R_R':[0.,0.,0.]}
    if 'RYR_I_per_copy_fitness' in index:
        f=flat[:,index['RYR_I_per_copy_fitness']];derived.update(RYR_WT_I=qu(f),RYR_I_I=qu(f*f),RYR_I_R=qu(f))
    else:
        derived.update(RYR_WT_I=qu(flat[:,2]),RYR_I_I=qu(flat[:,3]),RYR_I_R=qu(flat[:,3]))
    if r['kind']=='background':
        f=flat[:,index['background_B_carrier_fitness']];derived.update(background_bb=[1.,1.,1.],background_Bb=qu(f),
            background_BB=qu(f*f) if args.model=='Bcopy' else ([1.,1.,1.] if args.model=='Bhet' else qu(f)))
    if r['kind']=='background':
        b=flat[:,index['background_B_carrier_fitness']]
        extra_summary=dict(probability_b_gt_9=float(np.mean(b>9)),b_quantiles=qu(b))
        if args.model=='G0Bdom':
            a=flat[:,index['shared_all_cages_G0_gRNA_carrier_factor']]
            extra_summary.update(a_b_correlation=float(np.corrcoef(a,b)[0,1]),
                log_a_log_b_correlation=float(np.corrcoef(np.log(a),np.log(b))[0,1]),
                ab_quantiles=qu(a*b), probability_a_gt_1=float(np.mean(a>1)))
        write_json(out/'additional_summary.json',extra_summary)
    # Additional burn-in is diagnostic only; official sample selection is unchanged.
    sensitivity=[]
    for extra in [0,2000,5000]:
        if values.shape[1]-extra<100:continue
        d=diagnostics(values[:,extra:]);sensitivity.append(dict(extra_discard=extra,
          max_rhat=max(t['rhat'] for t in d),min_bulk_ess=min(t['ess_bulk'] for t in d),
          min_tail_ess=min(t['ess_tail'] for t in d),parameters=d))
    summary=dict(id=args.model,name=r['name'],parameters=parameters,priors=spec.prior_rows(),
        diagnostics_passed=passed,chain_metadata=meta,common_retained_per_chain=z.shape[1],
        sample_count=len(flat),particles_per_panel=cfgs[0]['particles_per_panel'],
        guide_strength=cfgs[0]['guide_strength'],max_rhat=max(x['rhat'] for x in dd),
        min_bulk_ess=min(x['ess_bulk'] for x in dd),min_tail_ess=min(x['ess_tail'] for x in dd),
        derived_genotype_fitness=derived,median_theta=theta.tolist(),burnin_sensitivity=sensitivity,
        simulation_parameter_rule='componentwise marginal posterior median, fixed across all 200 replicates')
    write_json(out/'summary.json',summary)
    with (out/'parameters.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=parameters[0].keys());w.writeheader();w.writerows(parameters)
    corr=np.corrcoef(flat,rowvar=False);write_json(out/'correlation.json',dict(parameters=spec.parameter_names,matrix=corr.tolist()))
    np.savetxt(out/'correlation.csv',corr,delimiter=',',header=','.join(spec.parameter_names),comments='')
    cov=np.cov(flat,rowvar=False);write_json(out/'covariance.json',dict(parameters=spec.parameter_names,matrix=cov.tolist()))
    np.savetxt(out/'covariance.csv',cov,delimiter=',',header=','.join(spec.parameter_names),comments='')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    def save(fig,stem):
        for ext in ['png','pdf']:fig.savefig(figdir/f'{stem}.{ext}',dpi=160)
        plt.close(fig)
    colors=['#145f8f','#7a919d','#b18a66']
    for kind in ['posterior','traces','acf']:
        fig,axes=plt.subplots(4,2,figsize=(12,11),layout='constrained')
        for j,ax in enumerate(axes.flat):
            if j>=len(parameters):ax.axis('off');continue
            par=parameters[j]
            if kind=='posterior':
                ax.hist(flat[:,j],bins=50,density=True,color='#b7d3e9',edgecolor='#356d98',lw=.4)
                ax.axvline(par['median'],color='#164e78',lw=1.4)
                for q in [par['q025'],par['q975']]:ax.axvline(q,color='#356d98',ls='--',lw=.9)
                ax.set(xlabel='Parameter value',ylabel='Density',title=f'{par["label"]}\n{par["median"]:.3f} [{par["q025"]:.3f}, {par["q975"]:.3f}]')
            else:
                for c,ch in enumerate(values):
                    if kind=='traces':
                        step=max(1,len(ch)//3500);ax.plot(np.arange(len(ch))[::step]+meta[c]['burnin'],ch[::step,j],lw=.55,alpha=.75,color=colors[c],label=f'Chain {c+1}')
                    else:
                        x=ch[:,j]-ch[:,j].mean();ff=np.fft.rfft(x,n=1<<(2*len(x)-1).bit_length());ac=np.fft.irfft(ff*np.conjugate(ff))[:min(1001,len(x))]
                        ax.plot(ac/ac[0] if ac[0]>0 else ac,color=colors[c],lw=.85,label=f'Chain {c+1}')
                ax.set(title=par['label'],xlabel='Saved iteration' if kind=='traces' else 'Lag',ylabel='Parameter value' if kind=='traces' else 'Autocorrelation')
        if kind!='posterior':axes[0,0].legend(frameon=False,fontsize=8)
        fig.suptitle(r['name']+' | '+kind+(' (provisional)' if not passed else ''))
        save(fig,kind)
    short=[p['label'].replace(' fitness','').replace('embryo resistance','ER').replace('Parental contribution ratio','Contribution ratio') for p in parameters]
    fig,ax=plt.subplots(figsize=(9,8),layout='constrained');im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r')
    ax.set_xticks(range(len(short)),short,rotation=55,ha='right');ax.set_yticks(range(len(short)),short)
    for i in range(len(short)):
        for j in range(len(short)):ax.text(j,i,f'{corr[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(corr[i,j])>.6 else '#26323d')
    fig.colorbar(im,ax=ax,label='Pearson correlation');ax.set_title(r['name']);save(fig,'correlation')
    pairs=[(2,3)] if args.model in ['M4','M5'] else [(2,index['parental_contribution_ratio_rho'])]
    if r['kind']=='background':pairs.append((2,index['background_B_carrier_fitness']))
    if args.model=='G0Bdom':pairs.extend([(6,7),(2,7)])
    if args.model in ['M2ER','M5']:pairs.append((2,len(parameters)-1))
    cols=min(2,len(pairs)); rows=(len(pairs)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(6*cols,4.7*rows),squeeze=False,layout='constrained')
    for ax in list(axes.flat)[len(pairs):]:ax.axis('off')
    for ax,(i,j) in zip(axes.flat,pairs):
        h=ax.hexbin(flat[:,i],flat[:,j],gridsize=50,mincnt=1,cmap='Blues',bins='log')
        ax.set(xlabel=parameters[i]['label'],ylabel=parameters[j]['label']);fig.colorbar(h,ax=ax,label='Sample count')
        if r['id'] in ['M4','M5'] and (i,j)==(2,3):
            xx=np.linspace(0,4,200);ax.plot(xx,xx,color='#444',ls='--',lw=.8,label='y = x')
            ax.plot(xx,xx**2,color='#a57b3e',ls=':',lw=1.,label='y = x²');ax.set(xlim=(0,4),ylim=(0,4));ax.legend(frameon=False,fontsize=8)
    fig.suptitle(r['name']+' | selected joint distributions');save(fig,'joint')
    if r['id']=='M5':
        fig=plt.figure(figsize=(8,6));ax=fig.add_subplot(projection='3d');ix=np.linspace(0,len(flat)-1,min(6000,len(flat)),dtype=int)
        ax.scatter(flat[ix,2],flat[ix,3],flat[ix,7],s=3,alpha=.18,color='#26779e',rasterized=True)
        ax.set(xlabel='RYR WT/I fitness',ylabel='RYR I/I fitness',zlabel='G0 multiplier',title='M5 | joint posterior samples')
        save(fig,'RYR_G0_joint_3D')
    kernel=load_kernel(source/'data/transition_kernel.npz');data=load_data(source/'data/observations.npz')
    ms,mt,sizes,ryr=data;truth=np.full((6,13,4),np.nan)
    for c in range(6):
        for t in range(13):
            for j,k in [(0,1),(1,0)]:
                if mt[c,t,k]>0:truth[c,t,j]=ms[c,t,k]/mt[c,t,k]
            if np.all(ryr[c,t]>=0) and ryr[c,t].sum()>0:truth[c,t,2:]=ryr[c,t,1:]/ryr[c,t].sum()
    cache=out/'predictive.npz';original=out/'prediction_source.npz'
    if cache.exists() and not args.force_simulations:
        with np.load(cache) as a:latent=a['latent'].copy();observed=a['observed'].copy();assert np.allclose(a['theta'],theta)
    elif original.exists() and not args.force_simulations:
        with np.load(original) as a:
            latent=a['latent'].copy()
            observed=a['simulated_observations'].copy() if 'simulated_observations' in a else a['observed'].copy()
            prior_theta=a['theta'] if 'theta' in a else a['physical'][0]
            assert np.allclose(prior_theta[:len(theta)],theta)
            if 'physical' in a:assert np.allclose(a['physical'],a['physical'][0]),'Expected fixed-median simulations, not posterior draws'
            seeds=a['seeds'].copy()
        np.savez_compressed(cache,latent=latent,observed=observed,theta=theta,seeds=seeds,truth=truth,source_sha256=np.array(sha(original)))
    else:
        latent,observed,seeds=simulate_predictions(r,theta,kernel,data)
        np.savez_compressed(cache,latent=latent,observed=observed,theta=theta,seeds=seeds,truth=truth)
    truth[:,0]=latent[0,:,0,:4]
    latent=latent[:,:,:,:4];observed=observed[:,:,:,:4]
    assert len(latent)==200 and np.all((latent>=0)&(latent<=1))
    metrics=[];pointwise=[]
    for j,label in enumerate(['Cas9','gRNA','RYR_I','RYR_R']):
        fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained')
        for c in range(6):
            if np.max(latent[:,c,:,j])==0 and np.nanmax(truth[c,:,j])==0:continue
            col='#76b5dc' if c<3 else '#9d9d9d';style='-' if c<3 else '--'
            for rep in range(20):ax.plot(range(13),latent[rep,c,:,j],color=col,ls=style,lw=.65,alpha=.3)
            mask=np.isfinite(truth[c,:,j]);ax.plot(np.arange(13)[mask],truth[c,mask,j],color='#126397' if c<3 else '#161616',ls=style,lw=1.5,marker='o',ms=3)
        ax.set(title=r['name']+' | '+label,xlabel='Generation',ylabel='Carrier frequency' if j<2 else 'Allele frequency',ylim=(-.02,1.02))
        ax.legend(handles=[Line2D([],[],color='#126397',marker='o',label='Drive observed'),Line2D([],[],color='#76b5dc',label='Drive simulated'),Line2D([],[],color='#161616',ls='--',marker='o',label='Control observed'),Line2D([],[],color='#9d9d9d',ls='--',label='Control simulated')],fontsize=8,frameon=False)
        save(fig,label+'_20_paths')
        for group,sl in [('drive',slice(0,3)),('control',slice(3,6))]:
            periods={'G1':[1],'G2-G4':list(range(2,5)),'G5-G12':list(range(5,13)),'G2-G12':list(range(2,13)),'G1-G12':list(range(1,13))}
            periods.update({f'G{t}':[t] for t in range(1,13)})
            for period,ts in periods.items():
                y=truth[sl][:,ts,j];mask=np.isfinite(y);v=observed[:,sl][:,:,ts,j][:,mask];y=y[mask]
                if not len(y) or (np.all(y==0) and np.all(v==0)):continue
                e=np.mean(v,axis=0)-y
                metrics.append(dict(model=args.model,observable=label,group=group,period=period,n=len(y),RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(abs(e))),bias=float(e.mean())))
            for c in range(*sl.indices(6)):
                for t in range(1,13):
                    if not np.isfinite(truth[c,t,j]):continue
                    p=observed[:,c,t,j].mean()
                    if p==0 and truth[c,t,j]==0 and np.all(latent[:,c,:,j]==0):continue
                    pointwise.append(dict(model=args.model,observable=label,group=group,cage=c+1,generation=t,observed=float(truth[c,t,j]),predicted=float(p),residual=float(p-truth[c,t,j])))
    for filename,rows in [('prediction_errors.csv',metrics),('pointwise_residuals.csv',pointwise)]:
        with (out/filename).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(args.model,'finished: diagnostic pass',passed,'samples',len(flat),flush=True)

def simulate_predictions(r,theta,kernel,data):
    from numba import njit
    from gene_drive_pf.model import draw_multinomial,offspring_probability,random_round,sample_contribution_gametes,split_sexes
    from model_comparison.full_pf import _initial_main_state,_fitness_main
    ms,mt,sizes,ryr=data;mi=['M1ER','M2ER','M4','M5','Bcopy','Bhet','Bdom','G0Bdom'].index(r['id'])
    rng=np.random.default_rng(202612094000+mi);obsrng=np.random.default_rng(202612095000+mi)
    if r['kind']=='background':
        from predictive import simulate
        from model import SPECS
        seeds=rng.integers(1,2**31-1,200,dtype=np.int64);lat=[];obs=[]
        for seed in seeds:
            a,b=simulate(theta,SPECS[r['id']].model_code,kernel,data,int(seed));lat.append(a);obs.append(b)
        return np.array(lat),np.array(obs),seeds
    if r['id'] in ['M4','M5']:
        from model_comparison.forward_simulator import simulate
        from model_comparison.model_specs import MODELS
        mode=MODELS[r['id']].model_code;physical=theta
    else:
        @njit
        def simulate(theta,mode,k,sizes,panel,seed):
            np.random.seed(seed);gametes,features,active,pairs,viable,_,_,targets,flags,_=k
            states=np.zeros((13,2,len(features)),dtype=np.int32);states[0]=_initial_main_state(panel,len(features))
            for t in range(1,13):
                state=states[t-1];fitness=_fitness_main(theta,features,k[6],0,panel,t)
                f=np.zeros(gametes.shape[2]);fa=f.copy();male=f.copy()
                for sex in range(2):
                    if not sample_contribution_gametes(state,sex,random_round(theta[3]*state[sex].sum()),fitness,gametes,active,f,fa,male):raise ValueError('No reproductive parent')
                probability=offspring_probability(f,fa,male,theta[4],theta[5],targets,flags,pairs,viable)
                if probability.sum()<=0:raise ValueError('No viable offspring')
                states[t]=split_sexes(draw_multinomial(sizes[panel,t],probability))
            return states
        mode=0;physical=np.r_[theta,1.] if r['id']=='M1ER' else theta
    seeds=rng.integers(1,2**31-1,(200,6),dtype=np.int64);lat=[];obs=[]
    for rep in range(200):
        states=np.stack([simulate(physical,mode,kernel,sizes,c,int(seeds[rep,c])) for c in range(6)])
        assert np.array_equal(states.sum(axis=(2,3)),sizes)
        pooled=states.sum(axis=2);carrier=pooled@(kernel[1][:,:2]>0).astype(np.int64);rpool=pooled@kernel[6]
        latent=np.concatenate([carrier/sizes[:,:,None],rpool[...,1:]/(2*sizes[:,:,None])],axis=-1)
        observed=np.full_like(latent,np.nan);observed[:,0]=latent[:,0]
        for c in range(6):
            for t in range(1,13):
                for j in range(2):
                    n=int(mt[c,t,1-j]);total=int(sizes[c,t]);count=int(carrier[c,t,j])
                    if n>0:observed[c,t,j]=obsrng.hypergeometric(count,total-count,n)/n
                if ryr[c,t,0]>=0:observed[c,t,2:]=obsrng.multivariate_hypergeometric(rpool[c,t],int(ryr[c,t].sum()))[1:]/ryr[c,t].sum()
        lat.append(latent);obs.append(observed)
    return np.array(lat),np.array(obs),seeds

if __name__=='__main__':main()
