"""Pure joint Gaussian random-walk PMMH in unchanged log/logit coordinates.

The Gaussian component of the original fixed mixture is now used every step.
The original covariance and 2.38/sqrt(d) scale are unchanged. No adaptation,
Student-t draws, coordinate proposals or independence proposals are used.
"""
import numpy as np
from model_comparison.pmmh_core import Chain
class GaussianChain(Chain):
 def step(self):
  proposed=self.z+self.rw_scale*(self.rw_chol@self.rng.normal(size=len(self.z)))
  proposed_lp=self.log_prior(proposed)
  accepted=called=zero=False
  if np.isfinite(proposed_lp):
   seeds=self.rng.integers(1,2**63-1,size=6,dtype=np.int64)
   panels=self.evaluator(proposed,seeds,range(6),self.panels)
   called=True
   if np.isnan(panels).any() or np.isposinf(panels).any():raise FloatingPointError('Invalid PF estimate')
   zero=bool(np.isneginf(panels).any())
   # q(z'|z)=q(z|z'); transformed prior already includes Jacobians.
   log_alpha=panels.sum()-self.panels.sum()+proposed_lp-self.lp
   accepted=bool(np.log(self.rng.random())<min(0.,log_alpha))
   if accepted:
    self.z=proposed;self.lp=proposed_lp;self.panels=panels;self.seeds=seeds
  return 0,accepted,called,zero
