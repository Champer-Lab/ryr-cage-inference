"""Rebuild summaries, diagnostic figures and fixed-median predictive checks."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plotting.plates import (
    model_diagnostics_01_posterior,
    model_diagnostics_02_traces,
    model_diagnostics_03_autocorrelation,
    model_diagnostics_04_correlation,
    model_diagnostics_05_joint,
    model_predictive_01_paths,
)
from ryr_cage.archive import LABELS, ROOT, load_chains, sha, write_json
from ryr_cage.types import AnyArray, FloatArray, Int64Array, Kernel, ObservationData


def main() -> None:
    """Run archived-chain diagnostics, summaries, plots and predictive checks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--force-simulations", action="store_true")
    args = parser.parse_args()
    # Load verified archived chains trimmed to their common post-burn-in prefix.
    row, source, spec, cfgs, z, _ll, meta = load_chains(args.model)
    from ryr_cage.genetics.transmission import load_data, load_kernel
    from ryr_cage.inference.bayes import diagnostics

    # Create/retain output locations for derived tables and diagnostic figures.
    out = ROOT / "derived" / args.model
    out.mkdir(parents=True, exist_ok=True)
    # Map unconstrained draws to physical parameters for summaries and plots.
    values = spec.from_z(z)
    flat = values.reshape(-1, values.shape[-1])
    # Rank-normalized split R-hat and bulk/tail ESS diagnostics.
    dd = diagnostics(values)
    # Summarize each physical parameter with its posterior interval and
    # rank-normalized convergence diagnostics.
    parameters: list[dict[str, Any]] = []
    for j, parameter in enumerate(spec.parameter_names):
        # Equal-tailed 95% interval plus posterior median for each parameter.
        quantiles = np.quantile(flat[:, j], [0.025, 0.5, 0.975])
        parameters.append(
            dict(
                parameter=parameter,
                label=LABELS[parameter],
                q025=quantiles[0],
                median=quantiles[1],
                q975=quantiles[2],
                **dd[j],
            )
        )
    # Official diagnostic pass requires R-hat < 1.01 and both ESS >= 400.
    passed = all(
        item["rhat"] < 1.01
        and min(item["ess_bulk"], item["ess_tail"]) >= 400
        for item in parameters
    )
    # Componentwise marginal medians define the fixed predictive parameter vector.
    theta = np.median(flat, axis=0)
    index = {p: i for i, p in enumerate(spec.parameter_names)}

    def qu(x: AnyArray) -> list[float]:
        """Return posterior 2.5%, 50% and 97.5% quantiles as a list.

        Args:
            x: One-dimensional posterior sample array.

        Returns:
            List of three floats.
        """
        # Evaluate the three posterior summary quantiles for a derived quantity.
        return np.quantile(x, [0.025, 0.5, 0.975]).tolist()

    derived: dict[str, Any] = {
        "RYR_WT_WT": [1.0, 1.0, 1.0],
        "RYR_WT_R": [1.0, 1.0, 1.0],
        "RYR_R_R": [0.0, 0.0, 0.0],
    }
    # Derive genotype fitness summaries under the model's dominance structure.
    if "RYR_I_per_copy_fitness" in index:
        # Per-copy multiplicative model: WT/I and I/R = fI, I/I = fI^2.
        f = flat[:, index["RYR_I_per_copy_fitness"]]
        derived.update(
            RYR_WT_I=qu(f),
            RYR_I_I=qu(f * f),
            RYR_I_R=qu(f),
        )
    else:
        # Legacy direct genotype fitness parameters are reported without transform.
        derived.update(
            RYR_WT_I=qu(flat[:, 2]),
            RYR_I_I=qu(flat[:, 3]),
            RYR_I_R=qu(flat[:, 3]),
        )
    if row["kind"] == "background":
        f = flat[:, index["background_B_carrier_fitness"]]
        derived.update(
            background_bb=[1.0, 1.0, 1.0],
            background_Bb=qu(f),
            background_BB=qu(f),
        )
    if row["kind"] == "background":
        # Background B-carrier fitness applies to Bb and BB under dominance.
        b = flat[:, index["background_B_carrier_fitness"]]
        extra_summary = dict(
            probability_b_gt_9=float(np.mean(b > 9)),
            b_quantiles=qu(b),
        )
        if args.model == "G0+Bdom":
            # G0 multiplier and background fitness can be strongly correlated.
            a = flat[:, index["shared_all_cages_G0_gRNA_carrier_factor"]]
            extra_summary.update(
                a_b_correlation=float(np.corrcoef(a, b)[0, 1]),
                log_a_log_b_correlation=float(
                    np.corrcoef(np.log(a), np.log(b))[0, 1]
                ),
                ab_quantiles=qu(a * b),
                probability_a_gt_1=float(np.mean(a > 1)),
            )
        write_json(out / "additional_summary.json", extra_summary)

    # Additional burn-in is diagnostic only; official sample selection is unchanged.
    sensitivity: list[dict[str, Any]] = []
    # Recompute diagnostics after discarding extra saved iterations.
    for extra in [0, 2000, 5000]:
        if values.shape[1] - extra < 100:
            continue
        d = diagnostics(values[:, extra:])
        sensitivity.append(
            dict(
                extra_discard=extra,
                max_rhat=max(item["rhat"] for item in d),
                min_bulk_ess=min(item["ess_bulk"] for item in d),
                min_tail_ess=min(item["ess_tail"] for item in d),
                parameters=d,
            )
        )
    # Persist a compact JSON summary with quantiles, diagnostics and metadata.
    summary: dict[str, Any] = dict(
        id=args.model,
        name=row["name"],
        parameters=parameters,
        priors=spec.prior_rows(),
        diagnostics_passed=passed,
        chain_metadata=meta,
        common_retained_per_chain=z.shape[1],
        sample_count=len(flat),
        particles_per_panel=cfgs[0]["particles_per_panel"],
        guide_strength=cfgs[0]["guide_strength"],
        max_rhat=max(item["rhat"] for item in dd),
        min_bulk_ess=min(item["ess_bulk"] for item in dd),
        min_tail_ess=min(item["ess_tail"] for item in dd),
        derived_genotype_fitness=derived,
        median_theta=theta.tolist(),
        burnin_sensitivity=sensitivity,
        simulation_parameter_rule=(
            "componentwise marginal posterior median, fixed across all 200 replicates"
        ),
    )
    write_json(out / "summary.json", summary)
    # Write posterior parameter rows as a simple CSV table.
    with (out / "parameters.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=parameters[0].keys())
        writer.writeheader()
        writer.writerows(parameters)
    # Save posterior correlation and covariance matrices in JSON and CSV forms.
    corr = np.corrcoef(flat, rowvar=False)
    write_json(
        out / "correlation.json",
        dict(parameters=spec.parameter_names, matrix=corr.tolist()),
    )
    np.savetxt(
        out / "correlation.csv",
        corr,
        delimiter=",",
        header=",".join(spec.parameter_names),
        comments="",
    )
    cov = np.cov(flat, rowvar=False)
    write_json(
        out / "covariance.json",
        dict(parameters=spec.parameter_names, matrix=cov.tolist()),
    )
    np.savetxt(
        out / "covariance.csv",
        cov,
        delimiter=",",
        header=",".join(spec.parameter_names),
        comments="",
    )
    # Persist the retained physical draws for the publication-figure plates.
    np.savez_compressed(
        out / "posterior_chains.npz",
        values=values.astype(np.float32),
        burnin=np.array([item["burnin"] for item in meta], dtype=np.int64),
        total_iterations=np.array(
            [item["iterations"] for item in meta], dtype=np.int64
        ),
        parameters=np.array(spec.parameter_names, dtype="U64"),
        step_seconds=np.array(
            [float(item["mean_step_seconds"] or 0.0) for item in meta],
            dtype=np.float64,
        ),
        acceptance=np.array(
            [float(item["acceptance"]) for item in meta], dtype=np.float64
        ),
    )
    kernel = load_kernel(source / "data" / "transition_kernel.npz")
    data = load_data(source / "data" / "observations.npz")
    # Unpack corrected observation arrays for truth and predictive simulation.
    ms, mt, _sizes, ryr = data
    # Assemble the observed frequency matrix used by predictive plots and
    # residual diagnostics; unobserved entries stay NaN.
    truth = np.full((6, 13, 4), np.nan)
    for cage in range(6):
        for generation in range(13):
            # Marker columns are stored Cas9-first in data but plotted gRNA-first.
            for observable, marker in [(0, 1), (1, 0)]:
                if mt[cage, generation, marker] > 0:
                    truth[cage, generation, observable] = (
                        ms[cage, generation, marker]
                        / mt[cage, generation, marker]
                    )
            if (
                np.all(ryr[cage, generation] >= 0)
                and ryr[cage, generation].sum() > 0
            ):
                # Convert sequenced counts to RYR-I and RYR-R frequencies.
                truth[cage, generation, 2:] = (
                    ryr[cage, generation, 1:] / ryr[cage, generation].sum()
                )
    cache = out / "predictive.npz"
    original = out / "prediction_source.npz"
    # Reuse a fixed-median simulation cache only when its parameter vector
    # matches the current posterior median; otherwise generate free draws.
    if cache.exists() and not args.force_simulations:
        # Reuse cached fixed-median simulations only if theta matches exactly.
        with np.load(cache) as array:
            latent = array["latent"].copy()
            observed = array["observed"].copy()
            assert np.allclose(array["theta"], theta)
    elif original.exists() and not args.force_simulations:
        # Migrate the older prediction-source archive into the current cache.
        with np.load(original) as array:
            latent = array["latent"].copy()
            observed = (
                array["simulated_observations"].copy()
                if "simulated_observations" in array
                else array["observed"].copy()
            )
            prior_theta = (
                array["theta"] if "theta" in array else array["physical"][0]
            )
            assert np.allclose(prior_theta[: len(theta)], theta)
            if "physical" in array:
                assert np.allclose(
                    array["physical"], array["physical"][0]
                ), "Expected fixed-median simulations, not posterior draws"
            seeds = array["seeds"].copy()
        np.savez_compressed(
            cache,
            latent=latent,
            observed=observed,
            theta=theta,
            seeds=seeds,
            truth=truth,
            source_sha256=np.array(sha(original)),
        )
    else:
        # Generate 200 deterministic forward replicates at the median theta.
        latent, observed, seeds = simulate_predictions(row, theta, kernel, data)
        np.savez_compressed(
            cache,
            latent=latent,
            observed=observed,
            theta=theta,
            seeds=seeds,
            truth=truth,
        )
    # Replace the latent G0 truth with the first replicate's latent G0 state and
    # truncate latent/observed arrays to the four plotted observables.
    truth[:, 0] = latent[0, :, 0, :4]
    latent = latent[:, :, :, :4]
    observed = observed[:, :, :, :4]
    assert len(latent) == 200 and np.all((latent >= 0) & (latent <= 1))
    metrics: list[dict[str, Any]] = []
    pointwise: list[dict[str, Any]] = []
    # Plot paths and aggregate prediction errors separately for drive and
    # control groups across predeclared generation windows.
    for j, label in enumerate(["Cas9", "gRNA", "RYR_I", "RYR_R"]):
        # Aggregate predictive errors for the faceted path plates.
        for group, subset in [
            ("drive", slice(0, 3)),
            ("control", slice(3, 6)),
        ]:
            periods = {
                "G1": [1],
                "G2-G4": list(range(2, 5)),
                "G5-G12": list(range(5, 13)),
                "G2-G12": list(range(2, 13)),
                "G1-G12": list(range(1, 13)),
            }
            periods.update({f"G{t}": [t] for t in range(1, 13)})
            # Aggregate predictive errors over predeclared generation windows.
            for period, generations in periods.items():
                y = truth[subset][:, generations, j]
                mask = np.isfinite(y)
                values = observed[:, subset][:, :, generations, j][:, mask]
                y = y[mask]
                if not len(y) or (np.all(y == 0) and np.all(values == 0)):
                    continue
                error = np.mean(values, axis=0) - y
                # RMSE, MAE and signed bias summarize mean simulated - observed.
                metrics.append(
                    dict(
                        model=args.model,
                        observable=label,
                        group=group,
                        period=period,
                        n=len(y),
                        RMSE=float(np.sqrt(np.mean(error**2))),
                        MAE=float(np.mean(abs(error))),
                        bias=float(error.mean()),
                    )
                )
            for cage in range(*subset.indices(6)):
                # Pointwise residual compares mean predicted frequency to data.
                for generation in range(1, 13):
                    if not np.isfinite(truth[cage, generation, j]):
                        continue
                    predicted = observed[:, cage, generation, j].mean()
                    if (
                        predicted == 0
                        and truth[cage, generation, j] == 0
                        and np.all(latent[:, cage, :, j] == 0)
                    ):
                        continue
                    pointwise.append(
                        dict(
                            model=args.model,
                            observable=label,
                            group=group,
                            cage=cage + 1,
                            generation=generation,
                            observed=float(truth[cage, generation, j]),
                            predicted=float(predicted),
                            residual=float(
                                predicted - truth[cage, generation, j]
                            ),
                        )
                    )
    for filename, rows in [
        ("prediction_errors.csv", metrics),
        ("pointwise_residuals.csv", pointwise),
    ]:
        # Write per-window metrics and per-cage/generation residuals.
        with (out / filename).open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    data_root = ROOT / "derived"
    figure_root = ROOT / "figures"
    for module in (
        model_diagnostics_01_posterior,
        model_diagnostics_02_traces,
        model_diagnostics_03_autocorrelation,
        model_diagnostics_04_correlation,
        model_diagnostics_05_joint,
    ):
        module.generate_model(data_root, figure_root, args.model)
    model_predictive_01_paths.generate_model(
        data_root, figure_root, args.model
    )
    print(
        args.model,
        "finished: diagnostic pass",
        passed,
        "samples",
        len(flat),
        flush=True,
    )


def simulate_predictions(
    row: dict[str, Any],
    theta: FloatArray,
    kernel: Kernel,
    data: ObservationData,
    *,
    replicates: int = 200,
) -> tuple[FloatArray, FloatArray, Int64Array]:
    """Simulate fixed-parameter predictive trajectories for one model.

    Args:
        row: Registry row for the model.
        theta: Fixed posterior-median physical parameter vector.
        kernel: Precomputed transition kernel tuple.
        data: Corrected observation arrays tuple.
        replicates: Number of six-cage replicate simulations to draw.

    Returns:
        Tuple ``(latent, observed, seeds)`` with simulation draws, observation
        noise draws, and the deterministic seed array.
    """
    # Import compiled kernels lazily so CLI help stays lightweight.
    from numba import njit

    from ryr_cage.forecast import simulate as simulate_background
    from ryr_cage.genetics.transmission import (
        draw_multinomial,
        offspring_probability,
        random_round,
        sample_contribution_gametes,
        split_sexes,
    )
    from ryr_cage.inference.full_pf import _fitness_main, _initial_main_state
    from ryr_cage.inference.specs import MODELS

    _ms, mt, sizes, ryr = data
    # Preserve the archived forecast seeds; the indices came from an earlier
    # model ordering and are now fixed per model id.
    model_index = {"Simple": 0, "G0-separate": 1, "Bdom": 6, "G0+Bdom": 7}[row["id"]]
    # Separate deterministic RNG streams for latent trajectories and observation noise.
    rng = np.random.default_rng(202612094000 + model_index)
    obsrng = np.random.default_rng(202612095000 + model_index)
    if row["kind"] == "background":
        # Background models use the shared unconditional four-locus simulator.
        seeds = rng.integers(1, 2**31 - 1, replicates, dtype=np.int64)
        latent = []
        observed = []
        for seed in seeds:
            # Simulate one complete six-cage replicate with fixed theta.
            latent_run, observed_run = simulate_background(
                theta,
                MODELS[row["id"]].model_code,
                kernel,
                data,
                int(seed),
            )
            latent.append(latent_run)
            observed.append(observed_run)
        return np.array(latent), np.array(observed), seeds

    # Main three-locus models use a compact compiled simulator below.
    @njit
    def simulate(
        theta: FloatArray,
        mode: int,
        k: Kernel,
        sizes: AnyArray,
        panel: int,
        seed: int,
    ) -> AnyArray:
        """Simulate one three-locus cage trajectory without observation noise.

        Args:
            theta: Physical parameter vector.
            mode: Integer model code.
            k: Precomputed transition kernel tuple.
            sizes: Cohort-size matrix.
            panel: Cage/panel index.
            seed: Root seed for this cage trajectory.

        Returns:
            Full adult-state trajectory with shape ``(13, 2, genotypes)``.
        """
        # Seed the compiled RNG for this cage trajectory.
        np.random.seed(seed)
        # Unpack kernel arrays used by each generation transition.
        gametes, features, active, pairs, viable, _, _, targets, flags, _ = k
        # Allocate G0-to-G12 sex-by-genotype state history.
        states = np.zeros((13, 2, len(features)), dtype=np.int32)
        # Initialize deterministic founder state for this cage.
        states[0] = _initial_main_state(panel, len(features))
        # Advance through twelve observed generation transitions.
        for t in range(1, 13):
            # Read previous adult state and generation-specific fitness.
            state = states[t - 1]
            fitness = _fitness_main(theta, features, k[6], 0, panel, t)
            # Allocate female inactive/active and male gamete accumulators.
            inactive = np.zeros(gametes.shape[2])
            active_female = inactive.copy()
            male = inactive.copy()
            for sex in range(2):
                # Sample unguided parental contributions and gametes for this sex.
                if not sample_contribution_gametes(
                    state,
                    sex,
                    random_round(theta[3] * state[sex].sum()),
                    fitness,
                    gametes,
                    active,
                    inactive,
                    active_female,
                    male,
                ):
                    raise ValueError("No reproductive parent")
            # Combine gametes into normalized viable offspring probabilities.
            probability = offspring_probability(
                inactive,
                active_female,
                male,
                theta[4],
                theta[5],
                targets,
                flags,
                pairs,
                viable,
            )
            if probability.sum() <= 0:
                raise ValueError("No viable offspring")
            # Draw adult cohort at observed size and split by sex.
            states[t] = split_sexes(
                draw_multinomial(sizes[panel, t], probability)
            )
        return states

    mode = 0
    # Simple omits the G0 multiplier in its own parameter vector, while the
    # shared three-locus simulation kernel expects seven physical values.
    physical = np.r_[theta, 1.0] if row["id"] == "Simple" else theta
    # One independent root seed per replicate and cage.
    seeds = rng.integers(1, 2**31 - 1, (replicates, 6), dtype=np.int64)
    latent = []
    observed = []
    for replicate in range(replicates):
        # Simulate all six cages for this replicate.
        states = np.stack(
            [
                simulate(
                    physical,
                    mode,
                    kernel,
                    sizes,
                    cage,
                    int(seeds[replicate, cage]),
                )
                for cage in range(6)
            ]
        )
        # Verify conservation of each cage/generation adult cohort size.
        assert np.array_equal(states.sum(axis=(2, 3)), sizes)
        # Pool sexes and compute marker carrier counts and RYR allele copies.
        pooled = states.sum(axis=2)
        carrier = pooled @ (kernel[1][:, :2] > 0).astype(np.int64)
        rpool = pooled @ kernel[6]
        # Convert latent genotype states to the seven observable summaries.
        latent_run = np.concatenate(
            [
                carrier / sizes[:, :, None],
                rpool[..., 1:] / (2 * sizes[:, :, None]),
            ],
            axis=-1,
        )
        observed_run = np.full_like(latent_run, np.nan)
        # G0 has no observation noise in the archived prediction convention.
        observed_run[:, 0] = latent_run[:, 0]
        # Apply the unchanged observation process: hypergeometric fluorescence
        # subsampling and multivariate-hypergeometric RYR amplicon sampling.
        for cage in range(6):
            for generation in range(1, 13):
                # Apply hypergeometric subsampling to each fluorescence marker.
                for marker in range(2):
                    count_n = int(mt[cage, generation, 1 - marker])
                    total = int(sizes[cage, generation])
                    positive = int(carrier[cage, generation, marker])
                    if count_n > 0:
                        observed_run[cage, generation, marker] = (
                            obsrng.hypergeometric(
                                positive, total - positive, count_n
                            )
                            / count_n
                        )
                if ryr[cage, generation, 0] >= 0:
                    # Apply multivariate hypergeometric sampling to sequenced RYR.
                    observed_run[cage, generation, 2:] = (
                        obsrng.multivariate_hypergeometric(
                            rpool[cage, generation],
                            int(ryr[cage, generation].sum()),
                        )[1:]
                        / ryr[cage, generation].sum()
                    )
        latent.append(latent_run)
        observed.append(observed_run)
    return np.array(latent), np.array(observed), seeds


if __name__ == "__main__":
    main()
