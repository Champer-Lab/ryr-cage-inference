"""Optional expensive replay of frozen auxiliary PF draws; never overwrites them."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ryr_cage import Evaluator
from ryr_cage.archive import ROOT, load_chains, write_json


def main() -> None:
    """Recompute archived support-draw flags and write a replay validation.

    The replay is bounded by ``--limit`` when supplied and never modifies the
    archived support caches.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    from numba import set_num_threads

    # Configure worker threads for the auxiliary particle-filter replay.
    set_num_threads(args.threads)
    # Load archived settings, specification and support-cache locations.
    row, _source, spec, cfgs, _z, _ll, _meta = load_chains(args.model)
    cfg = cfgs[0]
    evaluator = Evaluator(spec, cfg)
    total = 0
    for cache in sorted(
        (ROOT / row["evidence_dir"]).glob("support_fold_*.npz")
    ):
        # Each cache stores ellipse points, per-point seeds and expected flags.
        with np.load(cache) as data:
            for point, seed, expected in zip(
                data["points"], data["seeds"], data["flags"], strict=False
            ):
                flag = [0, 0]
                if np.isfinite(spec.log_prior_z(point)):
                    # First flag records prior eligibility of the ellipse point.
                    flag[0] = 1
                    # Derive six panel seeds deterministically from the stored seed.
                    seeds = np.random.default_rng(int(seed)).integers(
                        1, 2**63 - 1, 6, dtype=np.int64
                    )
                    # Second flag records whether all six PF panels are finite.
                    result = evaluator(point, seeds, range(6), np.zeros(6))
                    flag[1] = int(np.isfinite(result).all())
                assert np.array_equal(flag, expected), (
                    cache,
                    total,
                    flag,
                    expected,
                )
                total += 1
                if total % 16 == 0:
                    print(args.model, "verified support draws", total, flush=True)
                if args.limit and total >= args.limit:
                    break
        if args.limit and total >= args.limit:
            break
    write_json(
        ROOT / "validation" / f"support_replay_{args.model}.json",
        dict(passed=True, checked=total, complete=args.limit is None),
    )


if __name__ == "__main__":
    main()
