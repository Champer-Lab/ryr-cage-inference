"""Three-chain, two-fold, support-corrected THAMES on saved PMMH states.

Only auxiliary support draws run fresh PFs. Posterior reciprocal moments use
the saved extended-state likelihood estimates, never newly evaluated ones.
"""
from pathlib import Path
import argparse,hashlib,json,math,multiprocessing as mp,os,socket,sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import beta

ROOT=Path(__file__).resolve().parents[1]
SOURCES={'G0Bdom':ROOT}

def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,path)

def init_worker(source,model,threads):
    sys.path.insert(0,source)
    from numba import set_num_threads
    from gene_drive_pf.model import load_data,load_kernel
    from model import SPECS
    from background_parallel import panel_loglik
    # Each worker owns four physical cores and their SMT siblings on node1.
    if socket.gethostname()=='c62e9283ab07' and threads==8:
        worker_index=(mp.current_process()._identity[0]-1)%11
        physical=list(range(4*worker_index,4*worker_index+4))
        os.sched_setaffinity(0,physical+[x+44 for x in physical])
    set_num_threads(threads)
    global SPEC,KERNEL,DATA,PANEL
    SPEC=SPECS[model];PANEL=panel_loglik
    KERNEL=load_kernel(Path(source)/'data/transition_kernel.npz')
    DATA=load_data(Path(source)/'data/observations.npz')

def support_job(task):
    z,counts,guide,seed=task
    if not np.isfinite(SPEC.log_prior_z(z)):return (0,0)
    theta=SPEC.from_z(z)
    seeds=np.random.default_rng(seed).integers(1,2**63-1,6,dtype=np.int64)
    for panel,P in enumerate(counts):
        ll=PANEL(theta,SPEC.model_code,KERNEL,DATA,P,int(seeds[panel]),panel,guide)
        if ll==-np.inf:return (1,0)
        if not np.isfinite(ll):raise FloatingPointError('Invalid auxiliary PF log likelihood')
    return (1,1)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=list(SOURCES),required=True)
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--support-draws',type=int,default=256);args=ap.parse_args()
    assert args.workers*args.threads<=len(os.sched_getaffinity(0))
    source=SOURCES[args.model];sys.path.insert(0,str(source))
    from model import SPECS
    from model_comparison.bayes_core import ellipse_fit,ellipse_draw,ellipse_logh,log_mean_mcse
    spec=SPECS[args.model];out=ROOT/'results'/args.model/'evidence';out.mkdir(exist_ok=True)
    diag=json.loads((out.parent/'diagnostics/diagnostics.json').read_text())
    if not diag['formal_rule_passed']:raise RuntimeError('Posterior diagnostics failed; do not promote a Bayes factor')
    configs=[];zs=[];lls=[];hashes={};saved_hashes={};started=time.time()
    for c in range(3):
        p=source/f'results/{args.model}/chain_{c}.npz'
        cfgpath=p.with_name(f'settings_{c}.json');cfg=json.loads(cfgpath.read_text());configs.append(cfg)
        with np.load(p) as d:
            w=int(d['warmup']);zs.append(d['z'][w:].copy());lls.append(d['panels'][w:].sum(axis=1))
            if 'config_sha256' in d:
                # M1ER checkpoints record the hash of the settings file bytes.
                assert str(d['config_sha256'])==hashlib.sha256(cfgpath.read_bytes()).hexdigest()
        hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        saved_hashes[str(cfgpath)]=hashlib.sha256(cfgpath.read_bytes()).hexdigest()
    for c in configs:
        assert c['particles_per_panel']==configs[0]['particles_per_panel'] and c['guide_strength']==configs[0]['guide_strength']
        assert c['priors']==spec.prior_rows()
        assert c['G0_multiplier']=='estimated shared log-uniform(0.25,40)' and c['embryo_rates_apply_from_G0'] and c['all_generations_in_likelihood']
    n=min(map(len,zs));z=np.array([a[:n] for a in zs]);ll=np.array([a[:n] for a in lls])
    assert np.isfinite(ll).all()
    from model_comparison.bayes_core import diagnostics
    dd=diagnostics(spec.from_z(z))
    assert all(x['rhat']<1.01 and min(x['ess_bulk'],x['ess_tail'])>=400 for x in dd)
    atomic(out/'posterior_diagnostics.json',dict(passed=True,parameters=dd,used_per_chain=n))
    lp=np.array([[spec.log_prior_z(row) for row in ch] for ch in z]);assert np.isfinite(lp).all()
    assert n>=3000, 'Need sufficient samples for separated two-fold evidence';gap=1000;half=(n-gap)//2;segments=(np.arange(half),np.arange(n-half,n))
    counts=configs[0]['particles_per_panel'];guide=configs[0]['guide_strength'];rows=[]
    atomic(out/'inputs.json',{'source':str(source),'source_chain_sha256':hashes,'settings_sha256':saved_hashes,
        'retained_available_per_chain':[len(a) for a in zs],'retained_used_per_chain':n,
        'particles_per_panel':counts,'guide_strength':guide,'support_draws_per_fold_radius':args.support_draws,
        'workers':args.workers,'threads_per_worker':args.threads,'host':socket.gethostname(),
        'prior_rows':spec.prior_rows(),'fixed_G0_multiplier':None,'adapter':'eight-parameter dominant background plus shared G0 effect; F1 Bb released founders','data_sha256':{f:hashlib.sha256((source/'data'/f).read_bytes()).hexdigest()
            for f in ['observations.npz','transition_kernel.npz','model_constants.json']}})
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),
            initializer=init_worker,initargs=(str(source),args.model,args.threads)) as pool:
        # The baseline is computed first; radius checks cannot change its choice.
        for factor in [1.0,.8,1.2]:
            for fold in [0,1]:
                train=z[:,segments[fold]].reshape(-1,z.shape[-1]);idx=segments[1-fold]
                mean,chol,radius,logvolume=ellipse_fit(train,factor)
                lw=[];inside=[]
                for c in range(3):
                    weights,mask=ellipse_logh(z[c,idx],ll[c,idx],lp[c,idx],mean,chol,radius,logvolume)
                    lw.append(weights);inside.append(mask)
                lw=np.array(lw);inside=np.array(inside);moment=log_mean_mcse(lw,chains=3)
                peak=lw[np.isfinite(lw)].max();terms=np.exp(lw-peak);chain_means=terms.mean(axis=1)
                # Supplement the original sqrt(n)-batch estimate with longer blocks.
                batch_se={}
                for batch in [250,500,1000]:
                    B=terms.shape[1]//batch
                    if B>=8:
                        bm=terms[:,:B*batch].reshape(3,B,batch).mean(axis=2)
                        se=np.sqrt(np.var(bm,axis=1,ddof=1).sum()/B/9)/terms.mean()
                        batch_se[str(batch)]=float(se)
                moment['original_logmean_mcse']=moment['mcse']
                moment['mcse']=max([moment['mcse']]+list(batch_se.values()))
                moment['long_batch_logmean_mcse']=batch_se
                seed=202612100100+spec.model_code*10000+fold*100+int(round(factor*10))
                rng=np.random.default_rng(seed);points=ellipse_draw(rng,mean,chol,radius,args.support_draws)
                seeds=rng.integers(1,2**63-1,args.support_draws,dtype=np.int64)
                cache=out/f'support_fold_{fold}_radius_{factor:.1f}.npz'
                print(f'{args.model} fold={fold} radius={factor:.1f} reciprocal moment ready; support starts',flush=True)
                if cache.exists():
                    with np.load(cache) as d:
                        assert np.array_equal(points,d['points']) and np.array_equal(seeds,d['seeds'])
                        assert np.array_equal(counts,d['counts']) and float(d['guide'])==guide
                        flags=d['flags'].copy()
                else:
                    tasks=[(p,counts,guide,int(s)) for p,s in zip(points,seeds)];flags=[]
                    for number,flag in enumerate(pool.map(support_job,tasks,chunksize=1),1):
                        flags.append(flag)
                        if number%32==0:
                            status={'model':args.model,'fold':fold,'radius_factor':factor,
                                'support_done':number,'support_total':args.support_draws,'elapsed_seconds':time.time()-started}
                            atomic(out/'status.json',status);print(json.dumps(status),flush=True)
                    flags=np.asarray(flags,dtype=np.int8)
                    with cache.with_suffix('.tmp').open('wb') as f:
                        np.savez_compressed(f,points=points,seeds=seeds,flags=flags,counts=np.array(counts),guide=guide,
                            mean=mean,chol=chol,radius=radius,logvolume=logvolume)
                    os.replace(cache.with_suffix('.tmp'),cache)
                success=int(flags[:,1].sum());eligible=int(flags[:,0].sum());N=len(flags)
                if success==0:raise RuntimeError('No positive support mass')
                support=success/N
                lo=float(beta.ppf(.025,success,N-success+1));hi=float(beta.ppf(.975,success+1,N-success)) if success<N else 1.
                support_error=max(math.sqrt((1-support)/(N*support)),(math.log(hi)-math.log(lo))/(2*1.96))
                row={'fold':fold,'radius_factor':factor,'training_draws':len(train),'estimating_draws':int(lw.size),
                    'chains':3,'gap_per_chain':n-2*half,'inside_fraction':float(inside.mean()),
                    'support_draws':N,'prior_eligible':eligible,'positive_pf':success,'support_mass':support,
                    'support_binomial_95_interval':[lo,hi],'support_log_mcse':support_error,
                    'logZ':float(math.log(support)-moment['logmean']),
                    'mcse':float(math.hypot(moment['mcse'],support_error)),'inverse_moment':moment,
                    'per_chain_logZ_same_ellipse':(math.log(support)-peak-np.log(chain_means)).tolist()}
                rows.append(row);atomic(out/'evidence_partial.json',rows)
                print(f"FINISHED {args.model} fold={fold} radius={factor:.1f} logZ={row['logZ']:.6f} mcse={row['mcse']:.4f} support={success}/{N}",flush=True)
    baseline=[r for r in rows if r['radius_factor']==1.]
    radius_means={str(r):float(np.mean([a['logZ'] for a in rows if a['radius_factor']==r])) for r in [.8,1.,1.2]}
    result={'model':args.model,'method':'three-chain two-fold support-corrected THAMES on saved PMMH extended states',
        'logZ':float(np.mean([r['logZ'] for r in baseline])),
        'mcse_max_fold':max(r['mcse'] for r in baseline),'half_difference':abs(baseline[0]['logZ']-baseline[1]['logZ'])/2,
        'radius_means':radius_means,'radius_range':float(np.ptp(list(radius_means.values()))),
        'source_chain_sha256':hashes,'retained_used_per_chain':n,'estimates':rows,'seconds':time.time()-started,'evidence_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'posterior_likelihoods_recomputed':False,'all_repeated_and_outside_ellipse_states_retained':True,
        'mcse_note':'Maximum two-fold logZ MCSE, including support Monte Carlo and longer batch-mean checks; not divided by sqrt(2).'}
    result['numerical_checks_pass']=bool(result['mcse_max_fold']<=.5 and
        result['half_difference']<=max(.5,2*result['mcse_max_fold']) and result['radius_range']<=max(1.,3*result['mcse_max_fold']) and
        all(r['inverse_moment']['ess']>=100 and r['inverse_moment']['max_normalized_term']<.05 for r in baseline))
    atomic(out/'evidence.json',result);atomic(out/'status.json',{'model':args.model,'state':'completed','logZ':result['logZ'],'numerical_checks_pass':result['numerical_checks_pass']})
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
