"""Unconditional cage replicates, including the unchanged observation process."""
from pathlib import Path
import argparse,json
import numpy as np
from numba import njit
from background_pf import (_initial_joint_state,_fitness_joint,_guided_joint_gametes,_joint_offspring_probability,_main_genotype_lookup)
from gene_drive_pf.model import load_kernel,load_data,random_round,draw_multinomial,split_sexes
from model import SPECS
from baseline_model import SPEC as BASE
ROOT=Path(__file__).resolve().parent
@njit(cache=True)
def record(state,features,ryr_counts,nd,ny):
 pooled=state.sum(axis=0);total=pooled.sum();v=np.zeros(7)
 for j in range(len(pooled)):
  g=j//3;count=pooled[j]
  v[0]+=count*(features[g,0]>0);v[1]+=count*(features[g,1]>0)
  v[2]+=count*ryr_counts[g,1]/2;v[3]+=count*ryr_counts[g,2]/2
  v[4]+=count*(j%3)/2;v[5]+=count*(j%3==1);v[6]+=count*(ryr_counts[g,1]>0)
 latent=v/total;observed=latent.copy()
 # Fluorescence C is the full parent cohort; missing D values are a
 # without-replacement subset of this same cohort.
 if nd>=0 and nd<total:
  observed[1]=np.random.hypergeometric(int(v[1]),int(total-v[1]),nd)/nd if nd>0 else np.nan
 if ny>0:
  nWT=int(round(2*total-2*v[2]-2*v[3]));nI=int(round(2*v[2]));nR=int(round(2*v[3]))
  yWT=np.random.hypergeometric(nWT,nI+nR,ny);remaining=ny-yWT
  yI=np.random.hypergeometric(nI,nR,remaining) if remaining>0 else 0
  observed[2]=yI/ny;observed[3]=(remaining-yI)/ny
 else:
  observed[2]=np.nan;observed[3]=np.nan
 return latent,observed
@njit(cache=True)
def simulate(theta,mode,k,data,seed):
 np.random.seed(seed);ms,mt,cohort,ryr=data;T=cohort.shape[1]
 latent=np.full((6,T,7),np.nan);obs=latent.copy();lookup=_main_genotype_lookup(k[3],k[0].shape[2])
 for p in range(6):
  state=_initial_joint_state(p,len(k[1]),mode)
  latent[p,0],obs[p,0]=record(state,k[1],k[6],int(mt[p,0,0]),int(ryr[p,0].sum()))
  for t in range(1,T):
   fit=_fitness_joint(theta,k[1],mode,t)
   f=np.zeros(k[0].shape[2]*2);fa=f.copy();m=f.copy();valid=True
   for sex in range(2):
    if state[sex].sum()<=0:valid=False;break
    ok,_=_guided_joint_gametes(state,sex,random_round(theta[3]*state[sex].sum()),fit,k[1],k[0],k[2],np.zeros(2,dtype=np.int64),np.ones(2,dtype=np.int64),np.full(3,-1,dtype=np.int64),0.,f,fa,m)
    if not ok:valid=False;break
   if not valid:break
   prob=_joint_offspring_probability(f,fa,m,theta[4],theta[5],k[7],k[8],lookup,k[4])
   if prob.sum()<=0:break
   state=split_sexes(draw_multinomial(cohort[p,t],prob))
   latent[p,t],obs[p,t]=record(state,k[1],k[6],int(mt[p,t,0]),int(ryr[p,t].sum()))
 return latent,obs

def run(name,number=200):
 folder=ROOT/'results'/name if name!='M1ER' else ROOT/'comparison/M1ER';folder.mkdir(exist_ok=True,parents=True)
 spec=SPECS[name] if name!='M1ER' else BASE;pieces=[]
 for c in range(3):
  path=ROOT/f'results/{name}/chain_{c}.npz' if name!='M1ER' else ROOT/f'input/M1ER_chain_{c}.npz'
  with np.load(path) as d:
   pieces.append(d['z'][int(d['warmup']):])
 n=min(map(len,pieces))
 if n<100:raise RuntimeError('Too few posterior states for predictions')
 states=np.concatenate([x[:n] for x in pieces]);rng=np.random.default_rng(2026120720+(SPECS[name].model_code if name!='M1ER' else 0));ix=np.full(number,-1,dtype=np.int64);median=np.median(spec.from_z(states),axis=0);physical=np.tile(median,(number,1))
 if name=='M1ER':physical=np.column_stack([physical,np.ones(number)])
 seeds=rng.integers(1,2**31-1,number,dtype=np.int64);k=load_kernel(ROOT/'data/transition_kernel.npz');data=load_data(ROOT/'data/observations.npz');latent=[];obs=[]
 for theta,seed in zip(physical,seeds):
  a,b=simulate(theta,SPECS[name].model_code if name!='M1ER' else 1,k,data,int(seed));latent.append(a);obs.append(b)
 np.savez_compressed(folder/'predictive.npz',latent=latent,observed=obs,physical=physical,seeds=seeds,posterior_indices=ix,parameter_rule=np.array('componentwise marginal posterior medians'),names=np.array(['Cas9_carrier','gRNA_D_carrier','RYR_I_allele','RYR_R_allele','background_B_allele','background_Bb','RYR_I_carrier']))
 print(name,'saved',number,'unconditional six-cage replicates',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['M1ER',*SPECS],required=True);p.add_argument('--number',type=int,default=200);a=p.parse_args();run(a.model,a.number)
