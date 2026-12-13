"""Validate nesting, calibrate PF noise, and freeze a fresh pilot proposal."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from model import SPEC,Evaluator
from model_comparison.inference import configure_threads
from model_comparison.model_specs import M2ER
from model_comparison.full_pf import _fitness_main
from gene_drive_pf.model import load_kernel,transform_haplotypes
from model_comparison.pmmh_core import atomic_json,now

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results/M1ER'
AFFINITIES=[list(range(6))+list(range(16,22)),list(range(6,11))+list(range(22,27)),list(range(11,16))+list(range(27,32))]

def hashes():
    paths=list(ROOT.glob('*.py'))+list((ROOT/'model_comparison').glob('*.py'))+list((ROOT/'gene_drive_pf').glob('*.py'))+list((ROOT/'data').glob('*'))+list((ROOT/'input').glob('*'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths) if p.is_file()}

def validate(config):
    z=SPEC.to_z(SPEC.start);np.testing.assert_allclose(SPEC.from_z(z),SPEC.start)
    expected=SPEC.log_prior_z(z)-np.log(np.log(40/.25))
    np.testing.assert_allclose(M2ER.log_prior_z(np.r_[z,0]),expected)
    kernel=load_kernel(ROOT/'data/transition_kernel.npz');theta=np.r_[SPEC.start,1.]
    expected=theta[0]**kernel[1][:,0]*theta[1]**kernel[1][:,1]*theta[2]**kernel[1][:,2]
    for panel in range(6):
        for generation in (1,2,12):
            np.testing.assert_allclose(_fitness_main(theta,kernel[1],kernel[6],0,panel,generation),expected)
    counts=np.zeros(len(kernel[8]));source=np.flatnonzero(kernel[8].all(axis=1))[0];counts[source]=1
    np.testing.assert_allclose(transform_haplotypes(counts,0.,0.,kernel[7],kernel[8]),counts)
    converted=transform_haplotypes(counts,1.,1.,kernel[7],kernel[8])
    np.testing.assert_allclose(converted[kernel[7][source,3]],1.)
    small=dict(config,particles_per_panel=[128]*6);ev=Evaluator(small);seeds=np.arange(713,719,dtype=np.int64)
    a=ev(z,seeds,range(6),np.zeros(6));b=ev.base(np.r_[z,0.],seeds,range(6),np.zeros(6))
    np.testing.assert_array_equal(a,b)
    atomic_json(OUT/'validation.json',{'time':now(),'nesting_and_prior':'passed','no_G0_effect':'passed',
        'embryo_endpoints':'passed','same_seed_PF_equivalence':'passed','small_PF_loglik':a.tolist()})

def audit(config,center,label):
    rng=np.random.default_rng(2026120561 if label=='initial' else 2026120562);records=[]
    for attempt in range(3):
        evaluator=Evaluator(config);values=[];tick=time.monotonic()
        for repeat in range(12):
            seeds=rng.integers(1,2**63-1,6,dtype=np.int64)
            values.append(evaluator(center,seeds,range(6),np.zeros(6)))
        values=np.asarray(values);variance=np.array([np.var(values[:,j],ddof=1) if np.isfinite(values[:,j]).all() else np.inf for j in range(6)])
        total=float(np.var(values.sum(axis=1),ddof=1)) if np.isfinite(values).all() else np.inf
        records.append({'particles':config['particles_per_panel'],'panel_variances':variance.tolist(),'total_variance':total,
            'loglik':values.tolist(),'seconds':time.monotonic()-tick})
        atomic_json(OUT/f'{label}_noise_audit.json',{'time':now(),'attempts':records,'target_total_variance':3.,'passed':total<=3})
        print(label,'noise audit',attempt,'variance',total,'counts',config['particles_per_panel'],flush=True)
        if total<=3:return config
        if attempt<2:
            factors=np.clip(variance/.4,1.,4.)
            config=dict(config,particles_per_panel=[int(np.ceil(n*f/32)*32) for n,f in zip(config['particles_per_panel'],factors)])
    raise RuntimeError('PF noise calibration did not reach target; refusing to start uncalibrated formal chains')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['initial','formal']);args=ap.parse_args()
    base={'threads':32,'cpu_affinity':list(range(32)),'particles_per_panel':[1024,8192,8192,256,1024,512],'guide_strength':.35}
    configure_threads(base)
    if args.stage=='initial':
        validate(base)
        old=[]
        for i in range(3):
            with np.load(ROOT/f'input/M1_chain_{i}.npz') as d:old.append(d['z'][int(d['warmup']):])
        pooled=np.concatenate(old);mean=np.r_[np.mean(pooled,axis=0),0.,0.]
        covariance=np.zeros((6,6));covariance[:4,:4]=np.cov(pooled,rowvar=False);covariance[4:,4:]=np.eye(2)
        starts=[np.r_[np.median(old[i],axis=0),SPEC.to_z([1,1,1,.2,p,q])[4:]] for i,(p,q) in enumerate(((.2,.2),(.5,.5),(.8,.8)))]
        base=audit(base,mean,'initial');warmup=400
    else:
        previous=json.loads((OUT/'pilot_settings_0.json').read_text());base['particles_per_panel']=previous['particles_per_panel']
        pieces=[];starts=[]
        for i in range(3):
            with np.load(OUT/f'pilot_chain_{i}.npz') as d:
                if len(d['z'])<800:raise RuntimeError('Pilot did not complete 800 steps')
                pieces.append(d['z'][400:]);starts.append(d['z'][-1])
        pooled=np.concatenate(pieces);mean=pooled.mean(axis=0);raw=np.cov(pooled,rowvar=False)
        covariance=.95*raw+.05*np.diag(np.diag(raw))+np.diag([1e-5]*3+[1e-4,.01,.01])
        base=audit(base,mean,'formal');warmup=2000
    np.linalg.cholesky(covariance)
    prefix='pilot_' if args.stage=='initial' else ''
    for i in range(3):
        config=dict(base,model='M1ER',threads=len(AFFINITIES[i]),cpu_affinity=AFFINITIES[i],seed=2026120570+i+(100 if not prefix else 0),
            mean=mean.tolist(),covariance=covariance.tolist(),initial_z=starts[i].tolist(),warmup=warmup,
            max_steps=800 if prefix else None,priors=SPEC.prior_rows(),source_hashes=hashes(),
            G0_multiplier=1.,embryo_rates_apply_from_G0=True,all_generations_in_likelihood=True,
            proposal='fixed 60% conditional t7, 20% independent t7, 20% Gaussian joint random walk')
        atomic_json(OUT/f'{prefix}settings_{i}.json',config)
    print(args.stage,'settings frozen',flush=True)

if __name__=='__main__':main()
