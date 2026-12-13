"""Independent transition calculation, rejection retention and exact checkpoint restore."""
import sys,json,hashlib,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from gaussian_kernel import GaussianChain
from model_comparison.model_specs import MODELS
from model_comparison.pmmh_core import atomic_json,now

def main():
 spec=MODELS['M2ER'];cfg=json.loads((ROOT/'input/settings_chain_0.json').read_text());C=np.asarray(cfg['proposal_covariance']);L=np.linalg.cholesky(C);scale=2.38/np.sqrt(7)
 class Evaluator:
  def __init__(self):self.indices=[]
  def __call__(self,z,seeds,indices,retained):
   self.indices.append(tuple(indices));return -.5*np.arange(1,7)*float(np.dot(z,z))/7
 def new(seed,evaluator):
  chain=GaussianChain(np.asarray(cfg['proposal_mean']),C,seed,evaluator,spec.affected_panels,spec.log_prior_z)
  z=np.asarray(cfg['initial_z']);seeds=np.arange(1,7,dtype=np.int64);panels=evaluator(z,seeds,range(6),np.zeros(6));rng=np.random.default_rng(seed)
  chain.restore(z,panels,seeds,rng.bit_generator.state)
  return chain
 ev=Evaluator();chain=new(9901,ev);rng=np.random.default_rng(9901);z=chain.z.copy();panels=chain.panels.copy();seeds=chain.seeds.copy();lp=spec.log_prior_z(z);accepts=rejects=0
 for i in range(400):
  proposed=z+scale*(L@rng.normal(size=7));newlp=spec.log_prior_z(proposed);acc=called=False
  if np.isfinite(newlp):
   newseeds=rng.integers(1,2**63-1,6,dtype=np.int64);newpanels=ev(proposed,newseeds,range(6),panels);called=True
   acc=bool(np.log(rng.random())<min(0.,sum(newpanels)-sum(panels)+newlp-lp))
   if acc:z,panels,seeds,lp=proposed,newpanels,newseeds,newlp
  result=chain.step();assert result==(0,acc,called,False)
  for x,y in [(chain.z,z),(chain.panels,panels),(chain.seeds,seeds)]:np.testing.assert_array_equal(x,y)
  assert json.dumps(chain.rng.bit_generator.state)==json.dumps(rng.bit_generator.state)
  accepts+=int(acc);rejects+=int(not acc)
 assert accepts>0 and rejects>0
 assert all(ix==tuple(range(6)) for ix in ev.indices)
 restored=new(22,Evaluator());restored.restore(chain.z,chain.panels,chain.seeds,json.loads(json.dumps(chain.rng.bit_generator.state)))
 for i in range(20):
  assert chain.step()==restored.step()
  for x,y in [(chain.z,restored.z),(chain.panels,restored.panels),(chain.seeds,restored.seeds)]:np.testing.assert_array_equal(x,y)
 # Data, likelihood code, priors, input checkpoints, and covariance remain frozen.
 manifest=json.loads((ROOT/'input_manifest.json').read_text())
 for rel,digest in manifest.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
 for i in range(3):
  a=json.loads((ROOT/f'input/settings_chain_{i}.json').read_text());b=json.loads((ROOT/f'control/settings_chain_{i}.json').read_text())
  for k in ['priors','parameter_names','proposal_covariance','particles_per_panel','guide_strength','rng_version','warmup','source_hashes']:assert a[k]==b[k],k
  for rel,digest in a['source_hashes'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
 atomic_json(ROOT/'validation.json',dict(completed=now(),passed=True,independent_transition_check_steps=400,accepts=accepts,rejects=rejects,checkpoint_replay_steps=20,full_panel_refresh=True,unchanged_biological_source_and_inputs=True,scale=scale,proposal_covariance_multiplier=scale**2))
 print('Gaussian transition and unchanged-input validation passed',flush=True)
if __name__=='__main__':main()
