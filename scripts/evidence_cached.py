"""Recompute support-corrected reciprocal evidence from frozen extended states.

Each radius/fold pair fits an ellipsoid to one half of each chain and evaluates
the reciprocal moment on the other half. Support probability is estimated from
the cached auxiliary PF draws; log evidence combines log support mass minus
the logarithm of the reciprocal mean.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ryr_cage.archive import ROOT, load_chains, write_json


def main() -> None:
    """Recompute one model's evidence and verify agreement with its archive.

    This is an archive-replay consistency check: it expects existing support
    caches and asserts that the recomputed log evidence differs from the
    archived record by less than ``1e-6``. It is not a fresh-evidence
    generator for new chains.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    # Load the archived three-chain retained states and settings.
    row, _source, spec, cfgs, z, ll, _meta = load_chains(args.model)
    from ryr_cage.inference.bayes import (
        ellipse_draw,
        ellipse_fit,
        ellipse_logh,
        log_mean_mcse,
    )

    # Load the archived evidence record used as a numerical regression anchor.
    old: dict[str, Any] = json.loads(
        (ROOT / row["evidence_dir"] / "archived_evidence.json").read_text()
    )
    # Confirm that the archived evidence came from these exact chain hashes.
    hashes = old["source_chain_sha256"]
    hashes = list(hashes.values()) if isinstance(hashes, dict) else hashes
    assert sorted(hashes) == sorted(chain["sha256"] for chain in row["chains"])
    # Evaluate transformed prior density at every retained draw.
    lp = np.array([[spec.log_prior_z(x) for x in chain] for chain in z])
    assert np.isfinite(lp).all()
    # Common retained length across all three chains.
    n = z.shape[1]
    # Leave a 1000-draw gap between the two disjoint half-chain segments.
    half = (n - 1000) // 2
    segments = [np.arange(half), np.arange(n - half, n)]
    rows: list[dict[str, Any]] = []
    # Evaluate baseline radius and two robustness radii across both folds.
    for factor in [1.0, 0.8, 1.2]:
        for fold in [0, 1]:
            # Fit on one half and estimate reciprocal moment on the other half.
            train = z[:, segments[fold]].reshape(-1, z.shape[-1])
            idx = segments[1 - fold]
            # Fit ellipse center, Cholesky factor, radius and log volume.
            mean, chol, radius, volume = ellipse_fit(train, factor)
            cache = (
                ROOT
                / row["evidence_dir"]
                / f"support_fold_{fold}_radius_{factor:.1f}.npz"
            )
            with np.load(cache) as data:
                if "mean" in data:
                    # Newer cache format stores the fitted ellipse explicitly.
                    for value, key in [
                        (mean, "mean"),
                        (chol, "chol"),
                        (radius, "radius"),
                        (volume, "logvolume"),
                    ]:
                        assert np.allclose(
                            value, data[key], rtol=1e-12, atol=1e-12
                        ), (args.model, key)
                    mean = data["mean"].copy()
                    chol = data["chol"].copy()
                    radius = float(data["radius"])
                    volume = float(data["logvolume"])
                    assert np.array_equal(
                        data["counts"], cfgs[0]["particles_per_panel"]
                    )
                    # Cache must match the archived guide strength.
                    assert float(data["guide"]) == cfgs[0]["guide_strength"]
                else:
                    # Older caches only stored flags; regenerate the point
                    # cloud and confirm it reproduces the stored points/seeds.
                    seed = (
                        2026125000
                        + 100 * fold
                        + [0.8, 1.0, 1.2].index(factor)
                    )
                    rng = np.random.default_rng(seed)
                    points = ellipse_draw(
                        rng, mean, chol, radius, len(data["flags"])
                    )
                    seeds = rng.integers(
                        1, 2**63 - 1, len(points), dtype=np.int64
                    )
                    assert np.allclose(
                        points, data["points"], rtol=1e-12, atol=1e-12
                    )
                    assert np.array_equal(seeds, data["seeds"])
                flags = data["flags"].copy()
            # Evaluate reciprocal log weights for each archived chain.
            lw = []
            inside = []
            for chain_index in range(3):
                weights, mask = ellipse_logh(
                    z[chain_index, idx],
                    ll[chain_index, idx],
                    lp[chain_index, idx],
                    mean,
                    chol,
                    radius,
                    volume,
                )
                lw.append(weights)
                inside.append(mask)
            lw = np.array(lw)
            # Estimate log mean reciprocal weight and delta-method MCSE.
            moment: dict[str, Any] = log_mean_mcse(lw, chains=3)
            # Shift by the maximum finite log weight for stable exponentiation.
            peak = lw[np.isfinite(lw)].max()
            terms = np.exp(lw - peak)
            batch_se: dict[str, float] = {}
            # Long-batch checks ensure the reported MCSE is not dominated by
            # short-lag autocorrelation.
            for batch in [250, 500, 1000]:
                # Number of full batches at this batch length.
                batches = terms.shape[1] // batch
                if batches >= 8:
                    # Average stabilized weights within each batch.
                    batch_means = (
                        terms[:, : batches * batch]
                        .reshape(3, batches, batch)
                        .mean(axis=2)
                    )
                    # Combined within/between-chain relative standard error.
                    batch_se[str(batch)] = float(
                        np.sqrt(
                            np.var(batch_means, axis=1, ddof=1).sum()
                            / batches
                            / 9
                        )
                        / terms.mean()
                    )
            # Keep the short-batch estimate for audit while taking max MCSE.
            moment["original_logmean_mcse"] = moment["mcse"]
            moment["long_batch_logmean_mcse"] = batch_se
            moment["mcse"] = max(
                [moment["mcse"], *list(batch_se.values())]
            )
            # Support mass counts draws that passed prior and positive-PF checks.
            success = int(flags[:, 1].sum())
            support_count = len(flags)
            assert success > 0
            support = success / support_count
            # Jeffreys-style beta intervals for binomial support probability.
            lo = float(
                beta.ppf(
                    0.025, success, support_count - success + 1
                )
            )
            hi = (
                float(
                    beta.ppf(
                        0.975, success + 1, support_count - success
                    )
                )
                if success < support_count
                else 1.0
            )
            # Conservative support MCSE combines binomial and interval widths.
            support_error = max(
                math.sqrt((1 - support) / (support_count * support)),
                (math.log(hi) - math.log(lo)) / (2 * 1.96),
            )
            # Estimate log evidence as log(support) minus log reciprocal mean.
            rows.append(
                dict(
                    fold=fold,
                    radius_factor=factor,
                    logZ=math.log(support) - moment["logmean"],
                    mcse=math.hypot(moment["mcse"], support_error),
                    inverse_moment=moment,
                    support_mass=support,
                    support_draws=support_count,
                    positive_pf=success,
                    prior_eligible=int(flags[:, 0].sum()),
                    support_binomial_95_interval=[lo, hi],
                    inside_fraction=float(np.mean(inside)),
                    training_draws=len(train),
                    estimating_draws=lw.size,
                )
            )
    base = [item for item in rows if item["radius_factor"] == 1.0]
    # Mean log evidence at each radius factor for robustness checks.
    means: dict[str, float] = {
        str(factor): float(
            np.mean(
                [
                    item["logZ"]
                    for item in rows
                    if item["radius_factor"] == factor
                ]
            )
        )
        for factor in [0.8, 1.0, 1.2]
    }
    # Final baseline estimate averages the two fold estimates at radius 1.0.
    output: dict[str, Any] = dict(
        model=args.model,
        logZ=float(np.mean([item["logZ"] for item in base])),
        mcse_max_fold=max(item["mcse"] for item in base),
        half_difference=abs(base[0]["logZ"] - base[1]["logZ"]) / 2,
        radius_means=means,
        radius_range=float(np.ptp(list(means.values()))),
        estimates=rows,
        retained_used_per_chain=n,
        source_chain_sha256=hashes,
        posterior_likelihoods_recomputed=False,
        method="two-fold support-corrected reciprocal evidence on saved PMMH extended states",
        note=(
            "MCSE includes longer batch checks; it does not account for "
            "nonstationarity or model misspecification."
        ),
    )
    # Regression check against the committed archive evidence.
    output["difference_from_archive"] = output["logZ"] - old["logZ"]
    assert abs(output["difference_from_archive"]) < 1e-6, (
        args.model,
        output["difference_from_archive"],
    )
    # Numerical acceptance rules guard MCSE, fold gap, radius stability and ESS.
    output["numerical_checks_pass"] = bool(
        output["mcse_max_fold"] <= 0.5
        and output["half_difference"]
        <= max(0.5, 2 * output["mcse_max_fold"])
        and output["radius_range"]
        <= max(1.0, 3 * output["mcse_max_fold"])
        and all(
            item["inverse_moment"]["ess"] >= 100
            and item["inverse_moment"]["max_normalized_term"] < 0.05
            for item in base
        )
    )
    # Write only the derived evidence summary; archived caches stay untouched.
    write_json(ROOT / "derived" / args.model / "evidence.json", output)
    print(
        args.model,
        "logZ",
        output["logZ"],
        "MCSE",
        output["mcse_max_fold"],
        "archive difference",
        output["difference_from_archive"],
        flush=True,
    )


if __name__ == "__main__":
    main()
