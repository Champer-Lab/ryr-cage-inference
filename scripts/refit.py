"""Portable fresh PMMH run using the archived fixed proposal and PF settings.

Never writes into frozen model directories. New runs are deliberately separate
from the archived results; a seed alone does not reproduce wall-time stopping.
"""
import argparse,json,os,time
import numpy as np
from common import ROOT,load_chains,write_json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--chain',type=int,choices=range(3),default=0)
    ap.add_argument('--steps',type=int,required=True);ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--out',type=str,required=True);ap.add_argument('--check-only',action='store_true');a=ap.parse_args()
    from pathlib import Path
    r,source,spec,configs,z,ll,meta=load_chains(a.model)
    cfg=dict(configs[a.chain]);cpus=sorted(os.sched_getaffinity(0));assert 0<a.threads<=len(cpus)
    cfg.update(threads=a.threads,cpu_affinity=cpus[:a.threads],iterations=a.steps,max_steps=a.steps)
    from model_comparison.inference import configure_threads
    configure_threads(cfg)
    if r['kind']=='simple':
        from model import Evaluator
        evaluator=Evaluator(cfg)
    elif r['kind']=='background':
        from model import Evaluator
        evaluator=Evaluator(spec,cfg)
    else:
        from model_comparison.inference import Evaluator
        evaluator=Evaluator(spec,cfg)
    if r['kind']=='uvt':
        from uvt_kernel import Chain,Geometry
        chain=Chain(cfg,Geometry(json.loads((source/'config/geometry.json').read_text())),spec,evaluator)
    else:
        from model_comparison.pmmh_core import Chain
        chain=Chain(np.asarray(cfg.get('proposal_mean',cfg.get('mean'))),np.asarray(cfg.get('proposal_covariance',cfg.get('covariance'))),cfg['seed'],evaluator,spec.affected_panels,spec.log_prior_z)
    out=Path(a.out).resolve();assert not out.exists(),'Use a new output directory; archived samples are never overwritten.'
    out.mkdir(parents=True);write_json(out/'settings.json',cfg)
    if a.check_only:
        write_json(out/'validation.json',dict(passed=True,scope='source hashes, saved settings, evaluator and proposal construction; no PF or new sampling'))
        print(a.model,'portable construction passed');return
    if r['kind']=='uvt':chain.initialize()
    else:chain.initialize(np.asarray(cfg['initial_z']))
    keys=['z','panels','pf_seeds','accepted','kind','pf_called','zero_likelihood','step_seconds'];history={k:[] for k in keys}
    if r['kind']=='uvt':history['y']=[]
    started=time.monotonic()
    def save():
        values={k:np.asarray(v) for k,v in history.items()}
        temp=out/'chain.tmp'
        with temp.open('wb') as f:np.savez_compressed(f,**values,warmup=cfg['warmup'],rng_state=json.dumps(chain.rng.bit_generator.state),seconds=time.monotonic()-started)
        temp.replace(out/'chain.npz')
    for i in range(a.steps):
        start=time.monotonic();kind,accepted,called,zero=chain.step()
        row=dict(z=chain.z.copy(),panels=chain.panels.copy(),pf_seeds=chain.seeds.copy(),accepted=accepted,kind=kind,pf_called=called,zero_likelihood=zero,step_seconds=time.monotonic()-start)
        if r['kind']=='uvt':row['y']=chain.y.copy()
        for k,v in row.items():history[k].append(v)
        if (i+1)%100==0:save();print(a.model,a.chain,i+1,flush=True)
    save()
    write_json(out/'completion.json',dict(steps=a.steps,seconds=time.monotonic()-started,formal_burnin=cfg['warmup'],source_model=r['model_dir'],note='Fresh run with original fixed proposal; not automatically pooled with archived chains.'))

if __name__=='__main__':main()
