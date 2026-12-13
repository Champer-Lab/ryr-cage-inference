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
 # The seven-dimensional normalized prior reduces to the M1ER density times
 # the normalized log-uniform background density. No G0 parameter exists.
 for spec in SPECS.values():
  z=spec.to_z(spec.start);np.testing.assert_allclose(spec.from_z(z),spec.start)
  np.testing.assert_allclose(spec.log_prior_z(z),BASE.log_prior_z(z[:6])-np.log(np.log(10/.25)))
  for i in (1,2,3,6):assert tuple(spec.affected_panels(i))==tuple(range(6))
  for i in (0,4,5):assert tuple(spec.affected_panels(i))==(0,1,2)
 checks.append('normalized priors and affected-panel PMMH blocks')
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
 atomic_json(ROOT/'validation.json',dict(completed=now(),passed=True,checks=checks,seconds=time.monotonic()-t,main_genotypes=ng,joint_genotypes=3*ng,main_haplotypes=nh,joint_haplotypes=2*nh))
 print(json.dumps({'passed':True,'checks':checks,'seconds':time.monotonic()-t}),flush=True)
if __name__=='__main__':main()
