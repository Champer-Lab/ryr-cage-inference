"""Optional expensive replay of frozen auxiliary PF draws; never overwrites them."""
import argparse,json
import numpy as np
from common import ROOT,load_chains,write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--threads',type=int,default=1);p.add_argument('--limit',type=int);a=p.parse_args()
    from numba import set_num_threads
    set_num_threads(a.threads)
    r,source,spec,cfgs,z,ll,meta=load_chains(a.model);cfg=cfgs[0]
    if r['kind']=='simple':
        from model import Evaluator
        ev=Evaluator(cfg)
    elif r['kind']=='background':
        from model import Evaluator
        ev=Evaluator(spec,cfg)
    else:
        from model_comparison.inference import Evaluator
        ev=Evaluator(spec,cfg)
    total=0
    for cache in sorted((ROOT/r['evidence_dir']).glob('support_fold_*.npz')):
        with np.load(cache) as d:
            for point,seed,expected in zip(d['points'],d['seeds'],d['flags']):
                flag=[0,0]
                if np.isfinite(spec.log_prior_z(point)):
                    flag[0]=1;seeds=np.random.default_rng(int(seed)).integers(1,2**63-1,6,dtype=np.int64)
                    result=ev(point,seeds,range(6),np.zeros(6));flag[1]=int(np.isfinite(result).all())
                assert np.array_equal(flag,expected),(cache,total,flag,expected)
                total+=1
                if total%16==0:print(a.model,'verified support draws',total,flush=True)
                if a.limit and total>=a.limit:break
        if a.limit and total>=a.limit:break
    write_json(ROOT/'validation'/f'support_replay_{a.model}.json',dict(passed=True,checked=total,complete=a.limit is None))

if __name__=='__main__':main()
