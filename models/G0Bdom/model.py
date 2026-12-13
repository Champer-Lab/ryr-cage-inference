"""Bdom plus one nonheritable, shared G0 release fitness multiplier."""
from dataclasses import replace
from pathlib import Path
import numpy as np
from baseline_model import SPEC as BASE
from model_comparison.model_specs import LOG
from gene_drive_pf.model import load_kernel, load_data
from background_parallel import panel_loglik

ROOT = Path(__file__).resolve().parent
SPEC = replace(BASE, name='G0Bdom', model_code=4,
    description='Bdom plus shared nonheritable G0 multiplier; all generations included',
    parameter_names=BASE.parameter_names+('background_B_carrier_fitness','shared_all_cages_G0_gRNA_carrier_factor'),
    prior_types=BASE.prior_types+(LOG,LOG), lower=BASE.lower+(.25,.25),
    upper=BASE.upper+(10.,40.), start=(1.,1.,1.05,.32,.36,.30,2.2,2.2),
    pilot_scale=BASE.pilot_scale+(.4,.5))
SPECS = {'G0Bdom': SPEC}

class Evaluator:
    def __init__(self, spec, config):
        self.spec, self.config = spec, config
        self.kernel = load_kernel(ROOT/'data/transition_kernel.npz')
        self.data = load_data(ROOT/'data/observations.npz')

    def __call__(self, z, seeds, indices, retained):
        result = retained.copy()
        theta = self.spec.from_z(z)
        for p in indices:
            result[p] = panel_loglik(theta, self.spec.model_code, self.kernel,
                self.data, self.config['particles_per_panel'][p], int(seeds[p]),
                p, self.config['guide_strength'])
            if np.isnan(result[p]) or result[p] == np.inf:
                raise FloatingPointError('Invalid PF likelihood')
            if result[p] == -np.inf:
                break
        return result
