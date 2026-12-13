from pathlib import Path
import json,hashlib,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def registry():return json.loads((ROOT/'model_registry.json').read_text())
def entry(key):return next(r for r in registry() if r['id']==key)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
        if isinstance(x,np.integer):return int(x)
        if isinstance(x,np.ndarray):return clean(x.tolist())
        return x
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2)+'\n')

def load_model(key):
    r=entry(key);source=ROOT/r['model_dir'];sys.path.insert(0,str(source))
    if r['kind'] in ['simple','background']:
        import model
        spec=model.SPECS[key] if hasattr(model,'SPECS') else model.SPEC
    else:
        import model_comparison.model_specs as specs
        spec=specs.M2ER if key=='M2ER' else specs.MODELS[key]
    return r,source,spec

def load_chains(key,verify=True):
    r,source,spec=load_model(key);folder=ROOT/r['chain_dir'];zs=[];lls=[];meta=[];cfgs=[]
    for i in range(3):
        p=folder/f'chain_{i}.npz';cfgpath=folder/r['settings'][i]
        cfg=json.loads(cfgpath.read_text());cfgs.append(cfg)
        if verify:
            assert sha(p)==r['chains'][i]['sha256'],p
        with np.load(p) as a:
            w=int(a['warmup']);zs.append(a['z'][w:].copy());lls.append(a['panels'][w:].sum(axis=1))
            if 'config_sha256' in a and verify:
                saved=str(a['config_sha256'])
                # Historical runners used either literal file bytes or sorted JSON.
                assert saved in [sha(cfgpath),hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()],(key,'settings digest')
            meta.append(dict(chain=i+1,iterations=len(a['z']),burnin=w,retained=len(zs[-1]),
                acceptance=float(a['accepted'][w:].mean()),mean_step_seconds=float(a['step_seconds'].mean()) if 'step_seconds' in a else None))
    n=min(map(len,zs));z=np.array([x[:n] for x in zs]);ll=np.array([x[:n] for x in lls])
    assert np.isfinite(ll).all()
    assert all(c['particles_per_panel']==cfgs[0]['particles_per_panel'] for c in cfgs)
    assert cfgs[0]['priors']==spec.prior_rows()
    return r,source,spec,cfgs,z,ll,meta

LABELS={
 'Cas9_C_per_copy_fitness':'Cas9 per-copy fitness',
 'gRNA_D_per_copy_fitness':'gRNA per-copy fitness',
 'RYR_I_per_copy_fitness':'RYR-I per-copy fitness',
 'RYR_WT_I_fitness':'RYR WT/I fitness','RYR_I_I_fitness':'RYR I/I fitness',
 'parental_contribution_ratio_rho':'Parental contribution ratio',
 'embryo_gRNA_WT_to_R':'gRNA embryo resistance',
 'embryo_RYR_WT_to_R':'RYR embryo resistance',
 'shared_all_cages_G0_gRNA_carrier_factor':'G0 release fitness multiplier',
 'background_B_per_copy_fitness':'Background B per-copy fitness',
 'background_Bb_fitness':'Background Bb fitness',
 'background_B_carrier_fitness':'Background B-carrier fitness'}
