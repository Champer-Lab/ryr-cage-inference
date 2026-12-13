"""Bounded pre-formal PF calibration and proposal training for Bdom.

No PF adaptation or proposal training occurs in the formal posterior chains.
Hitting a computational cap is reported, never silently called a passed audit.
"""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
from model import SPEC, Evaluator
from background_parallel import panel_loglik
from model_comparison.inference import configure_threads
from model_comparison.pmmh_core import atomic_json, now

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/Bdom'
AFFINITIES=[list(range(0,15))+list(range(44,59)),
            list(range(15,30))+list(range(59,74)),
            list(range(30,44))+list(range(74,88))]
INITIAL_COUNTS=[1024,2048,2048,256,512,512]
PANEL_CAP=8192
TOTAL_CAP=24576
TARGET_TOTAL_VARIANCE=3.

def hashes():
    paths=list(ROOT.glob('*.py'))
    for directory in ['model_comparison','gene_drive_pf','data','input','tests','analysis']:
        paths += [p for p in (ROOT/directory).glob('*') if p.is_file()]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}

def calibrate(base, points, stage, deadline):
    rng=np.random.default_rng(20261209300+(stage=='formal'))
    repetitions=8 if stage=='initial' else 12
    attempts=[]
    counts=list(base['particles_per_panel'])
    passed=False
    reason='maximum calibration rounds reached'
    for attempt in range(4):
        ev=Evaluator(SPEC,base)
        probes=[]
        began=time.monotonic()
        for point_index,z in enumerate(points):
            values=np.full((repetitions,6),np.nan)
            timings=np.full_like(values,np.nan)
            theta=SPEC.from_z(z)
            for rep in range(repetitions):
                for p in range(6):
                    if time.time()>deadline:
                        raise TimeoutError('Calibration time limit; frozen settings not written')
                    seed=int(rng.integers(1,2**63-1))
                    tick=time.monotonic()
                    values[rep,p]=panel_loglik(theta,3,ev.kernel,ev.data,
                        counts[p],seed,p,base['guide_strength'])
                    timings[rep,p]=time.monotonic()-tick
            finite=np.isfinite(values)
            variances=np.array([np.var(values[:,p],ddof=1)
                if finite[:,p].all() else np.inf for p in range(6)])
            total=float(np.var(values.sum(axis=1),ddof=1)) if finite.all() else np.inf
            probe=dict(point=point_index,z=z.tolist(),physical=theta.tolist(),
                repetitions=repetitions,panel_variances=variances.tolist(),
                total_variance=total,zero_counts=(~finite).sum(axis=0).tolist(),
                mean_panel_seconds=timings.mean(axis=0).tolist(),
                loglik=values.tolist())
            probes.append(probe)
            print(json.dumps(dict(stage=stage,attempt=attempt,point=point_index,
                particles=counts,total_variance=total,panel_variances=variances.tolist(),
                zero_counts=probe['zero_counts']),allow_nan=True),flush=True)
        worst=max(p['total_variance'] for p in probes)
        panel_worst=np.max([p['panel_variances'] for p in probes],axis=0)
        passed=bool(worst<=TARGET_TOTAL_VARIANCE)
        attempts.append(dict(particles=counts.copy(),probes=probes,
            max_total_variance=worst,seconds=time.monotonic()-began))
        if passed:
            reason='noise target met at all audited points'
        atomic_json(OUT/f'{stage}_noise_audit.json',dict(time=now(),stage=stage,
            attempts=attempts,target_total_variance=TARGET_TOTAL_VARIANCE,
            passed=passed,panel_cap=PANEL_CAP,total_cap=TOTAL_CAP,
            selected_counts=counts,reason=reason,
            note='Empirical variance audit from finite repetitions, not an exact bound. Counts remain fixed during formal PMMH.'))
        if passed:break
        if attempt==3:break
        # At most a doubling per panel per round; highest-noise panels first.
        new=counts.copy()
        for p in np.argsort(-panel_worst):
            if panel_worst[p]<=.5:continue
            room=TOTAL_CAP-sum(new)
            increment=min(counts[p],PANEL_CAP-counts[p],room//32*32)
            if increment>0:new[p]+=int(increment)
        if new==counts:
            reason='hard particle cap reached; residual noise reported'
            break
        if time.time()+1.25*(time.monotonic()-began)*max(np.array(new)/counts)>deadline:
            reason='calibration time budget reached; retaining last evaluated counts'
            break
        counts=new
        base=dict(base,particles_per_panel=counts)
    report=dict(time=now(),stage=stage,attempts=attempts,
        target_total_variance=TARGET_TOTAL_VARIANCE,passed=passed,
        panel_cap=PANEL_CAP,total_cap=TOTAL_CAP,selected_counts=counts,
        reason=reason,note='Any unmet target is explicitly retained. No particle expansion in formal sampling.')
    atomic_json(OUT/f'{stage}_noise_audit.json',report)
    return counts,passed

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['initial','formal'])
    ap.add_argument('--deadline',required=True,type=float);a=ap.parse_args()
    if not json.loads((ROOT/'validation.json').read_text())['passed']:
        raise RuntimeError('Validation required')
    base=dict(threads=30,cpu_affinity=AFFINITIES[0],
              particles_per_panel=INITIAL_COUNTS,guide_strength=.35)
    configure_threads(base)
    if a.stage=='initial':
        old=json.loads((ROOT/'input/previous_proposal_summaries.json').read_text())['summaries']
        mean=np.mean([x['mean_z'] for x in old],axis=0)
        covariance=np.mean([np.array(x['cov_z'])+np.outer(np.array(x['mean_z'])-mean,
             np.array(x['mean_z'])-mean) for x in old],axis=0)
        covariance[6,6]=max(covariance[6,6],.3**2)
        center=SPEC.to_z(SPEC.start)
        starts=[center.copy() for _ in range(3)]
        for z,s in zip(starts,(3.,5.,8.)):z[6]=np.log(s)
        # Audit three candidate Bdom points, not only a single old-model median.
        points=[center,starts[0],starts[2]]
        prefix='pilot_';warmup=600;steps=1200
    else:
        base['particles_per_panel']=json.loads((OUT/'pilot_settings_0.json').read_text())['particles_per_panel']
        pieces=[];starts=[];training=[]
        for i in range(3):
            with np.load(OUT/f'pilot_chain_{i}.npz') as d:
                if len(d['z'])<400:raise RuntimeError('Too few pilot steps to train a formal proposal')
                discard=min(600,len(d['z'])//2)
                pieces.append(d['z'][discard:].copy());starts.append(d['z'][-1].copy())
                training.append(dict(chain=i,total=len(d['z']),discarded=discard,retained=len(d['z'])-discard))
        pooled=np.concatenate(pieces)
        mean=pooled.mean(axis=0);covariance=np.cov(pooled,rowvar=False)
        center=np.median(pooled,axis=0)
        points=[center,*starts]
        prefix='';warmup=2000;steps=None
        atomic_json(OUT/'proposal_training.json',dict(training=training,
            posterior_samples_include_pilot=False,mean=mean.tolist(),
            calibration_points=[p.tolist() for p in points]))
    covariance=.95*covariance+.05*np.diag(np.diag(covariance))+np.diag([1e-5]*3+[1e-4,.01,.01,.001])
    np.linalg.cholesky(covariance)
    counts,noise_passed=calibrate(base,points,a.stage,a.deadline)
    for i in range(3):
        cfg=dict(base,particles_per_panel=counts,model='Bdom',model_code=3,
            threads=len(AFFINITIES[i]),cpu_affinity=AFFINITIES[i],
            seed=20261209310+i+(100 if a.stage=='formal' else 0),
            mean=mean.tolist(),covariance=covariance.tolist(),initial_z=starts[i].tolist(),
            warmup=warmup,max_steps=steps,priors=SPEC.prior_rows(),
            parameter_names=SPEC.parameter_names,source_hashes=hashes(),
            initial_background='both drive and control release F1 Bb; reference bb',
            background_fitness='bb=1, Bb=BB=s',
            background_linkage='independent assortment from all three observed loci, both sexes',
            G0_multiplier=1.,embryo_rates_apply_from_G0=True,all_generations_in_likelihood=True,
            background_prior_upper=10.,old_samples_used_only_for_initial_proposal=True,
            proposal='fixed 60% conditional t7, 20% independence t7, 20% Gaussian joint random walk',
            rng_version='seedsequence-block32-v1',noise_audit_passed=noise_passed,
            particle_cap_per_panel=PANEL_CAP,particle_cap_total=TOTAL_CAP,
            fresh_PF_initialization=True)
        path=OUT/f'{prefix}settings_{i}.json'
        if path.exists():raise RuntimeError('Refuse to overwrite frozen settings')
        atomic_json(path,cfg)
    print(a.stage,'settings frozen',counts,'noise target met:',noise_passed,flush=True)

if __name__=='__main__':main()
