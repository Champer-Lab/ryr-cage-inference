"""Re-evaluate one saved cage PF using its exact parameter/random state."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ryr_cage import Evaluator
from ryr_cage.archive import ROOT, load_chains, write_json


def main() -> None:
    """Recompute one archived panel likelihood and write a validation record.

    The archived chain 0 final parameter vector, particle-filter seeds and
    expected panel value are used so no stochastic state is invented.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--panel", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    from numba import set_num_threads

    # Pin Numba worker count before evaluating the selected panel.
    set_num_threads(args.threads)
    # Load the archived chain settings and exact saved particle-filter state.
    row, _source, spec, cfgs, _z, _ll, _meta = load_chains(args.model)
    cfg = cfgs[0]
    evaluator = Evaluator(spec, cfg)
    with np.load(ROOT / row["chain_dir"] / "chain_0.npz") as data:
        # Use the final saved parameter vector, seeds and expected panel estimate.
        z0 = data["z"][-1]
        seeds = data["pf_seeds"][-1]
        expected = data["panels"][-1]
    tick = time.monotonic()
    # Re-evaluate only the requested panel while reusing no cached likelihood.
    value = evaluator(z0, seeds, [args.panel], np.zeros(6))[args.panel]
    assert np.isfinite(value) and abs(value - expected[args.panel]) < 1e-9, (
        args.model,
        value,
        expected[args.panel],
    )
    output = dict(
        model=args.model,
        panel=args.panel,
        expected=float(expected[args.panel]),
        recomputed=float(value),
        difference=float(value - expected[args.panel]),
        passed=True,
        threads=args.threads,
        seconds=time.monotonic() - tick,
    )
    # Persist validation evidence under validation/ and echo it to stdout.
    write_json(ROOT / "validation" / f"checkpoint_{args.model}.json", output)
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
