"""Re-evaluate one saved cage PF using its exact parameter/random state."""
import argparse,json,time
import numpy as np
from common import ROOT,load_chains,write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--panel',type=int,default=0);p.add_argument('--threads',type=int,default=1);a=p.parse_args()
    from numba import set_num_threads
    set_num_threads(a.threads)
    r,source,spec,cfgs,z,ll,meta=load_chains(a.model);cfg=cfgs[0]
    if r['kind']=='simple':
        from model import Evaluator
        evaluator=Evaluator(cfg)
    elif r['kind']=='background':
        from model import Evaluator
        evaluator=Evaluator(spec,cfg)
    else:
        from model_comparison.inference import Evaluator
        evaluator=Evaluator(spec,cfg)
    with np.load(ROOT/r['chain_dir']/'chain_0.npz') as d:
        z0=d['z'][-1];seeds=d['pf_seeds'][-1];expected=d['panels'][-1]
    tick=time.monotonic();value=evaluator(z0,seeds,[a.panel],np.zeros(6))[a.panel]
    assert np.isfinite(value) and abs(value-expected[a.panel])<1e-9,(a.model,value,expected[a.panel])
    out=dict(model=a.model,panel=a.panel,expected=float(expected[a.panel]),recomputed=float(value),difference=float(value-expected[a.panel]),passed=True,threads=a.threads,seconds=time.monotonic()-tick)
    write_json(ROOT/'validation'/f'checkpoint_{a.model}.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
