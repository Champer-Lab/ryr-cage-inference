"""Recompute support-corrected reciprocal evidence from frozen extended states."""
import argparse, json, math
import numpy as np
from scipy.stats import beta
from common import ROOT,load_chains,write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args()
    r,source,spec,cfgs,z,ll,meta=load_chains(a.model)
    from model_comparison.bayes_core import ellipse_fit,ellipse_draw,ellipse_logh,log_mean_mcse
    old=json.loads((ROOT/r['evidence_dir']/'archived_evidence.json').read_text())
    hashes=old['source_chain_sha256'];hashes=list(hashes.values()) if isinstance(hashes,dict) else hashes
    assert sorted(hashes)==sorted(x['sha256'] for x in r['chains'])
    lp=np.array([[spec.log_prior_z(x) for x in c] for c in z]);assert np.isfinite(lp).all()
    n=z.shape[1];half=(n-1000)//2;segments=[np.arange(half),np.arange(n-half,n)];rows=[]
    for factor in [1.,.8,1.2]:
        for fold in [0,1]:
            train=z[:,segments[fold]].reshape(-1,z.shape[-1]);idx=segments[1-fold]
            mean,chol,radius,volume=ellipse_fit(train,factor)
            cache=ROOT/r['evidence_dir']/f'support_fold_{fold}_radius_{factor:.1f}.npz'
            with np.load(cache) as d:
                if 'mean' in d:
                    for x,k in [(mean,'mean'),(chol,'chol'),(radius,'radius'),(volume,'logvolume')]:
                        assert np.allclose(x,d[k],rtol=1e-12,atol=1e-12),(a.model,k)
                    mean=d['mean'].copy();chol=d['chol'].copy();radius=float(d['radius']);volume=float(d['logvolume'])
                    assert np.array_equal(d['counts'],cfgs[0]['particles_per_panel'])
                    assert float(d['guide'])==cfgs[0]['guide_strength']
                else:
                    assert a.model=='M4'
                    seed=2026125000+100*fold+[.8,1.,1.2].index(factor)
                    rng=np.random.default_rng(seed);points=ellipse_draw(rng,mean,chol,radius,len(d['flags']))
                    seeds=rng.integers(1,2**63-1,len(points),dtype=np.int64)
                    assert np.allclose(points,d['points'],rtol=1e-12,atol=1e-12)
                    assert np.array_equal(seeds,d['seeds'])
                flags=d['flags'].copy()
            lw=[];inside=[]
            for c in range(3):
                w,mask=ellipse_logh(z[c,idx],ll[c,idx],lp[c,idx],mean,chol,radius,volume)
                lw.append(w);inside.append(mask)
            lw=np.array(lw);moment=log_mean_mcse(lw,chains=3)
            peak=lw[np.isfinite(lw)].max();terms=np.exp(lw-peak);batch_se={}
            for b in [250,500,1000]:
                B=terms.shape[1]//b
                if B>=8:
                    bm=terms[:,:B*b].reshape(3,B,b).mean(axis=2)
                    batch_se[str(b)]=float(np.sqrt(np.var(bm,axis=1,ddof=1).sum()/B/9)/terms.mean())
            moment['original_logmean_mcse']=moment['mcse'];moment['long_batch_logmean_mcse']=batch_se
            moment['mcse']=max([moment['mcse']]+list(batch_se.values()))
            success=int(flags[:,1].sum());N=len(flags);support=success/N;assert success>0
            lo=float(beta.ppf(.025,success,N-success+1));hi=float(beta.ppf(.975,success+1,N-success)) if success<N else 1.
            se=max(math.sqrt((1-support)/(N*support)),(math.log(hi)-math.log(lo))/(2*1.96))
            rows.append(dict(fold=fold,radius_factor=factor,logZ=math.log(support)-moment['logmean'],
                mcse=math.hypot(moment['mcse'],se),inverse_moment=moment,support_mass=support,
                support_draws=N,positive_pf=success,prior_eligible=int(flags[:,0].sum()),support_binomial_95_interval=[lo,hi],
                inside_fraction=float(np.mean(inside)),training_draws=len(train),estimating_draws=lw.size))
    base=[x for x in rows if x['radius_factor']==1.];means={str(f):float(np.mean([x['logZ'] for x in rows if x['radius_factor']==f])) for f in [.8,1.,1.2]}
    out=dict(model=a.model,logZ=float(np.mean([x['logZ'] for x in base])),mcse_max_fold=max(x['mcse'] for x in base),
        half_difference=abs(base[0]['logZ']-base[1]['logZ'])/2,radius_means=means,radius_range=float(np.ptp(list(means.values()))),
        estimates=rows,retained_used_per_chain=n,source_chain_sha256=hashes,posterior_likelihoods_recomputed=False,
        method='two-fold support-corrected reciprocal evidence on saved PMMH extended states',
        note='MCSE includes longer batch checks; it does not account for nonstationarity or model misspecification.')
    out['difference_from_archive']=out['logZ']-old['logZ']
    assert abs(out['difference_from_archive'])<1e-6,(a.model,out['difference_from_archive'])
    out['numerical_checks_pass']=bool(out['mcse_max_fold']<=.5 and out['half_difference']<=max(.5,2*out['mcse_max_fold']) and out['radius_range']<=max(1.,3*out['mcse_max_fold']) and all(x['inverse_moment']['ess']>=100 and x['inverse_moment']['max_normalized_term']<.05 for x in base))
    write_json(ROOT/'derived'/a.model/'evidence.json',out)
    print(a.model,'logZ',out['logZ'],'MCSE',out['mcse_max_fold'],'archive difference',out['difference_from_archive'],flush=True)

if __name__=='__main__':main()
