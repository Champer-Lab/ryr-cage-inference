"""M1ER: exactly the copied M2ER model with the G0 multiplier fixed at one."""
from dataclasses import replace
import numpy as np
from model_comparison.model_specs import M2ER
from model_comparison.inference import Evaluator as FullEvaluator

SPEC = replace(M2ER, name='M1ER', description='M1 plus two embryo resistance rates; no G0 effect',
    **{key:getattr(M2ER,key)[:6] for key in
       ('parameter_names','prior_types','lower','upper','start','pilot_scale')})

class Evaluator:
    def __init__(self, config):
        self.base = FullEvaluator(M2ER, config)

    def __call__(self,z,seeds,indices,retained):
        # The seventh parameter is log(G0 multiplier). It is fixed, not inferred.
        return self.base(np.r_[z,0.],seeds,indices,retained)
