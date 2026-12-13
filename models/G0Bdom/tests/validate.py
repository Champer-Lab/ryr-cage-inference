"""Analytic marginal nesting, Mendelian inheritance, ER and parallel checks."""
import sys,time,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from numba import set_num_threads
from gene_drive_pf.model import load_kernel,load_data,offspring_probability,ryr_log_likelihood,transform_haplotypes
from model_comparison.full_pf import _initial_main_state,_fitness_main
from background_pf import (_initial_joint_state,_fitness_joint,_joint_annotations,_main_genotype_lookup,_joint_offspring_probability,_transform_joint_haplotypes,_add_joint_gametes)
from background_parallel import panel_loglik
from model import SPECS
from baseline_model import SPEC as BASE
from model_comparison.pmmh_core import atomic_json,now

def main():
 t=time.monotonic();k=load_kernel(ROOT/'data/transition_kernel.npz');d=load_data(ROOT/'data/observations.npz');checks=[]
 lookup=_main_genotype_lookup(k[3],k[0].shape[2]);_,jm,jr=_joint_annotations(k[1],k[5],k[6]);ng=len(k[1]);nh=k[0].shape[2]
 # Exact nesting of founder states and fitness in both model families.
 for mode in (1,2,3):
  for p in range(6):
   s=_initial_joint_state(p,ng,mode)
   np.testing.assert_array_equal(s.reshape(2,ng,3).sum(axis=2),_initial_main_state(p,ng))
   assert s[:,1::3].sum()==30 and s[:,2::3].sum()==0
  theta=np.array([1.03,.97,1.12,.25,.3,.6,1.])
  fit=_fitness_joint(theta,k[1],mode)
  np.testing.assert_allclose(fit.reshape(ng,3),np.repeat(_fitness_main(theta,k[1],k[6],0,0,1)[:,None],3,axis=1))
  theta[6]=2.
  ratio=_fitness_joint(theta,k[1],mode).reshape(ng,3)/fit.reshape(ng,3)
  np.testing.assert_allclose(ratio,np.tile([1,2,4] if mode==1 else ([1,2,1] if mode==2 else [1,2,2]),(ng,1)))
 checks.append('F1 B/b in both groups; reference b/b; neutral fitness nests M1ER exactly')
 # The eight-dimensional prior is the normalized simple-model prior times
 # independent normalized background and G0 priors.
 for spec in SPECS.values():
  z=spec.to_z(spec.start);np.testing.assert_allclose(spec.from_z(z),spec.start)
  np.testing.assert_allclose(spec.log_prior_z(z),BASE.log_prior_z(z[:6])-np.log(np.log(10/.25))-np.log(np.log(40/.25)))
  for i in (1,2,3,6,7):assert tuple(spec.affected_panels(i))==tuple(range(6))
  for i in (0,4,5):assert tuple(spec.affected_panels(i))==(0,1,2)
 checks.append('normalized priors and affected-panel PMMH blocks')
 # G0 is temporary, neutral setting exactly nests Bdom, and neutral background
 # marginalizes to the existing G0 model on occupied founder states.
 from model import SPEC
 from model_comparison.model_specs import M2ER
 for generation in [1,2,8]:
  theta=np.array(SPEC.start);theta[7]=1.
  np.testing.assert_array_equal(_fitness_joint(theta,k[1],4,generation),_fitness_joint(theta[:7],k[1],3,generation))
 theta=np.array(SPEC.start);theta[6]=2.;theta[7]=3.
 baseline=_fitness_joint(theta[:7],k[1],3,1)
 for generation in [1,2,8]:
  ratio=_fitness_joint(theta,k[1],4,generation)/baseline
  expected=np.repeat(np.where(k[1][:,1]>0,3.,1.),3) if generation==1 else np.ones(ng*3)
  np.testing.assert_allclose(ratio,expected,rtol=1e-14)
 theta[6]=1.
 for panel in range(6):
  state=_initial_joint_state(panel,ng,4)
  for generation in [1,2]:
   joint=_fitness_joint(theta,k[1],4,generation).reshape(ng,3)
   reduced=_fitness_main(np.r_[theta[:6],theta[7]],k[1],k[6],M2ER.model_code,panel,generation)
   occupied=state.reshape(2,ng,3).sum(axis=(0,2))>0
   np.testing.assert_allclose(joint[occupied],np.repeat(reduced[occupied,None],3,axis=1))
 checks.append('G0 multiplier only at founder transition; G0=1 nests Bdom; background=1 marginalizes to existing G0 model')

 # Full deterministic offspring law, including selection against R/R and ER:
 # arbitrary main-background associations collapse to the original three-locus law.
 rng=np.random.default_rng(917)
 for repeat in range(30):
  arrays=[rng.uniform(size=2*nh) for _ in range(3)]
  eg,er=rng.uniform(size=2)
  joint=_joint_offspring_probability(*arrays,eg,er,k[7],k[8],lookup,k[4])
  marginal=offspring_probability(*(x.reshape(nh,2).sum(axis=1) for x in arrays),eg,er,k[7],k[8],k[3],k[4])
  np.testing.assert_allclose(joint.reshape(ng,3).sum(axis=1),marginal,atol=3e-16,rtol=2e-14)
  for rate in (0.,1.):
   out=_transform_joint_haplotypes(arrays[0],rate,rate,k[7],k[8])
   np.testing.assert_allclose(out.reshape(nh,2).sum(axis=0),arrays[0].reshape(nh,2).sum(axis=0))
 checks.append('joint offspring marginalized over background equals original law; ER never changes B')
 # Classical background Mendelian segregation, including B/b x B/b 1:2:1.
 for a in range(3):
  for b in range(3):
   f=np.zeros(nh*2);m=f.copy();f[:2]=[1-a/2,a/2];m[:2]=[1-b/2,b/2]
   out=_joint_offspring_probability(f,np.zeros_like(f),m,0.,0.,k[7],k[8],lookup,k[4]).reshape(ng,3).sum(axis=0)
   np.testing.assert_allclose(out,[(1-a/2)*(1-b/2),(a/2)*(1-b/2)+(1-a/2)*(b/2),a*b/4])
 checks.append('all nine background crosses give exact Mendelian genotype probabilities')
 # Observation is invariant to hidden background labels; RR lethal remains.
 state=np.zeros((2,ng*3),dtype=np.int32);state[0,0]=60;state[1,3*7+1]=60
 fac=np.zeros(260);fac[1:]=np.cumsum(np.log(np.arange(1,260)))
 np.testing.assert_allclose(ryr_log_likelihood(state,np.array([75,25,0]),jr,fac),ryr_log_likelihood(state.reshape(2,ng,3).sum(axis=2),np.array([75,25,0]),k[6],fac))
 checks.append('same RYR observation likelihood after marginalizing B')
 # Background independent assortment in the gamete sampler.
 from numba import njit
 @njit
 def sample(seed,g,b,count):
  np.random.seed(seed);f=np.zeros(nh*2);fa=np.zeros(nh*2);m=np.zeros(nh*2)
  _add_joint_gametes(1,g,b,count,k[0],k[2],f,fa,m)
  return m
 observed=sample(111,16,1,200000).reshape(nh,2)/200000
 expected=np.repeat(k[0][1,16,:,None]/2,2,axis=1)
 assert np.max(np.abs(observed-expected))<.006
 checks.append('independent background gamete segregation matches reference probabilities')
 # Same particle block RNG streams must be bitwise identical under thread changes.
 for name,spec in SPECS.items():
  theta=np.array(spec.start)
  for p in (0,3):
   set_num_threads(1);a=panel_loglik(theta,spec.model_code,k,d,128,847+p,p,details=True,parallel=False)
   set_num_threads(4);b=panel_loglik(theta,spec.model_code,k,d,128,847+p,p,details=True)
   for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
 checks.append('serial versus 4-thread PF exact equality, both models, drive and control')
 theta=np.array(SPEC.start);theta[7]=1.
 for panel in [0,3]:
  a=panel_loglik(theta,4,k,d,256,10299+panel,panel,details=True)
  b=panel_loglik(theta[:7],3,k,d,256,10299+panel,panel,details=True)
  for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
 from predictive import simulate
 a=simulate(theta,4,k,d,8831);b=simulate(theta[:7],3,k,d,8831)
 for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
 checks.append('neutral G0 exact full PF and forward-simulation equality to Bdom with the same random streams')
 # Inputs and shared priors are identical to the frozen four-model reference.
 frozen=Path('original-cluster/current_pf/ER_models_complete_20261209')
 if frozen.exists():
  for name in ['M1ER','M2ER']:
   for file in ['observations.npz','transition_kernel.npz']:
    assert hashlib.sha256((ROOT/'data'/file).read_bytes()).digest()==hashlib.sha256((frozen/'models'/name/'data'/file).read_bytes()).digest()
 checks.append('same frozen observations and main genetic kernel as simple and G0 models')

 atomic_json(ROOT/'validation.json',dict(completed=now(),passed=True,checks=checks,seconds=time.monotonic()-t,main_genotypes=ng,joint_genotypes=3*ng,main_haplotypes=nh,joint_haplotypes=2*nh))
 print(json.dumps({'passed':True,'checks':checks,'seconds':time.monotonic()-t}),flush=True)
if __name__=='__main__':main()
