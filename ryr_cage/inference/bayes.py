"""Numerics shared by PMMH and support-corrected THAMES.

The module intentionally contains only deterministic array operations: prior
density evaluation, Student-t proposals, rank-normalized diagnostics, and the
elliptical-support reciprocal-moment helpers used for evidence estimation.

Diagnostics follow the rank-normalized split-R-hat framework and Geyer's
initial-positive-sequence effective sample size. Evidence helpers implement
Student-t proposals and an elliptical reciprocal-importance region.
"""
from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln, ndtri
from scipy.stats import rankdata

from ..types import AnyArray, BoolArray, FloatArray


def regular_cov(cov: npt.ArrayLike, floor: float = 1e-5) -> FloatArray:
    """Symmetrically floor the eigenvalues of a covariance matrix.

    Args:
        cov: Square symmetric covariance matrix (or scalar promoted to 2-D).
        floor: Minimum eigenvalue retained in the regularized matrix.

    Returns:
        Regularized covariance matrix with the same shape.
    """
    # Eigen-decompose the symmetric covariance matrix.
    values, vectors = np.linalg.eigh(np.atleast_2d(cov))
    # Reconstruct using eigenvalues floored at a small positive value.
    return (vectors * np.maximum(values, floor)) @ vectors.T


def student_logpdf(
    z: npt.ArrayLike, mean: FloatArray, chol: FloatArray, df: float = 7.0
) -> float:
    """Evaluate a multivariate Student-t log density.

    Args:
        z: Point whose density is evaluated.
        mean: Location vector.
        chol: Lower-triangular Cholesky factor of the scale matrix.
        df: Degrees of freedom.

    Returns:
        Scalar log density.
    """
    # Whiten the offset by the Cholesky factor and form quadratic form x^T x.
    x = np.linalg.solve(chol, np.asarray(z) - mean)
    # Dimension determines the multivariate Student-t normalizer.
    d = len(mean)
    # Evaluate the log density using log|chol| and log1p for stability.
    return float(
        gammaln((df + d) / 2)
        - gammaln(df / 2)
        - 0.5 * d * math.log(df * math.pi)
        - np.log(np.diag(chol)).sum()
        - 0.5 * (df + d) * math.log1p(float(x @ x) / df)
    )


def student_draw(
    rng: np.random.Generator, mean: FloatArray, chol: FloatArray, df: float = 7.0
) -> FloatArray:
    """Draw one multivariate Student-t variate.

    Args:
        rng: NumPy random generator with ``normal`` and ``chisquare`` methods.
        mean: Location vector.
        chol: Lower-triangular Cholesky factor of the scale matrix.
        df: Degrees of freedom.

    Returns:
        One-dimensional draw with the same length as ``mean``.
    """
    # Standard normal scaled by the inverse square root of chi-square / df.
    return mean + chol @ rng.normal(size=len(mean)) / math.sqrt(
        rng.chisquare(df) / df
    )


def split_chains(x: npt.ArrayLike) -> FloatArray:
    """Split each chain into its first and last halves for split diagnostics.

    Args:
        x: Array with shape ``(chains, draws)``.

    Returns:
        Array with shape ``(2 * chains, draws // 2)``.
    """
    # Convert to floating point and split at the midpoint of each chain.
    x = np.asarray(x, float)
    n = x.shape[1] // 2
    # Concatenate first halves and last halves as separate split chains.
    return np.concatenate((x[:, :n], x[:, -n:]), axis=0)


def basic_rhat(x: FloatArray) -> float:
    """Compute the classical Gelman-Rubin R-hat statistic.

    Args:
        x: Array with shape ``(chains, draws)``.

    Returns:
        Scalar R-hat estimate. Degenerate constant chains return ``1.0``.
    """
    # Read the number of draws per chain from the array shape.
    _m, n = x.shape
    # Average within-chain variance.
    within = np.var(x, axis=1, ddof=1).mean()
    # Zero within-chain variance is degenerate; distinguish constant from stuck.
    if within <= 0:
        return 1.0 if np.ptp(x) == 0 else float("inf")
    # Between-chain variance scaled by draws per chain.
    between = n * np.var(x.mean(axis=1), ddof=1)
    # Classical Gelman-Rubin R-hat = sqrt(var_hat / W).
    return float(np.sqrt(((n - 1) * within / n + between / n) / within))


def rank_normal(x: FloatArray) -> FloatArray:
    """Apply the rank-based inverse normal transformation.

    Args:
        x: Array of draws; ranks are taken over all entries jointly.

    Returns:
        Array with the same shape containing normal scores.
    """
    # Rank all draws jointly, convert rank to probability, then inverse-normal CDF.
    return ndtri(
        (rankdata(x.ravel(), method="average").reshape(x.shape) - 0.375)
        / (x.size + 0.25)
    )


def ess_basic(x: FloatArray) -> float:
    """Estimate multichain effective sample size with paired autocorrelations.

    Args:
        x: Array with shape ``(chains, draws)``.

    Returns:
        Positive ESS estimate bounded by the total number of draws. Returns
        zero for constant sequences or sequences with fewer than four draws.
    """
    # Shape is (chains, draws); short or constant input has no useful ESS.
    m, n = x.shape
    if n < 4 or np.ptp(x) == 0:
        return 0.0
    # Center each chain independently before autocovariance computation.
    centered = x - x.mean(axis=1, keepdims=True)
    # Zero-padded FFT length avoids circular autocorrelation wraparound.
    nfft = 1 << (2 * n - 1).bit_length()
    # Compute autocovariance by inverse FFT of squared spectral magnitudes.
    f = np.fft.rfft(centered, n=nfft, axis=1)
    acov = np.fft.irfft(f * np.conjugate(f), n=nfft, axis=1)[:, :n] / n
    # Within-chain variance uses the unbiased scaling and averaged chains.
    within = acov[:, 0].mean() * n / (n - 1)
    # Marginal variance combines within-chain and between-chain components.
    varplus = (n - 1) * within / n + np.var(x.mean(axis=1), ddof=1)
    if varplus <= 0:
        return 0.0
    # Autocorrelation at lag zero is exactly one.
    rho = 1 - (within - acov.mean(axis=0)) / varplus
    rho[0] = 1.0
    # Geyer's initial positive sequence uses nonnegative adjacent pairs and
    # enforces monotonicity of the pair sums.
    pairs: list[float] = []
    # Pair adjacent autocorrelations until the first nonpositive pair.
    for lag in range(0, n - 1, 2):
        # Sum of the next adjacent pair of autocorrelations.
        val = rho[lag] + rho[lag + 1]
        if val < 0:
            break
        # Truncate the sequence at the previous pair sum to enforce monotonicity.
        pairs.append(min(val, pairs[-1]) if pairs else val)
    # Integrated autocorrelation time tau = -1 + 2 * sum(initial positive pairs).
    tau = max(1.0, -1 + 2 * sum(pairs))
    # ESS is total draws divided by tau, clipped to available draw count.
    return float(min(m * n, m * n / tau))


def diagnostics(chains: npt.ArrayLike) -> list[dict[str, float]]:
    """Compute rank/folded split R-hat, bulk ESS and tail ESS per parameter.

    Args:
        chains: Array with shape ``(chains, draws, parameters)`` in physical
            coordinates.

    Returns:
        List of dictionaries, one per parameter, with keys ``rhat``,
        ``ess_bulk`` and ``ess_tail``.
    """
    # Convert chains to shape (3, draws, parameters).
    a = np.asarray(chains, float)
    result: list[dict[str, float]] = []
    # Compute diagnostics independently for each parameter column.
    for j in range(a.shape[2]):
        # Split chains into first and second halves.
        x = split_chains(a[:, :, j])
        # Rank-normalize draws to make R-hat insensitive to monotone transforms.
        z = rank_normal(x)
        # Folded rank-normalized draws detect differences in variance.
        folded = rank_normal(np.abs(x - np.median(x)))
        # Tail indicators mark draws at or beyond the 5% and 95% quantiles.
        qlo, qhi = np.quantile(x, [0.05, 0.95])
        # Report worst of rank/folded R-hat and bulk/tail ESS.
        result.append(
            {
                "rhat": max(basic_rhat(z), basic_rhat(folded)),
                "ess_bulk": ess_basic(z),
                "ess_tail": min(
                    ess_basic((x <= qlo).astype(float)),
                    ess_basic((x >= qhi).astype(float)),
                ),
            }
        )
    return result


def ellipse_fit(
    samples: npt.ArrayLike, radius_factor: float = 1.0
) -> tuple[FloatArray, FloatArray, float, float]:
    """Fit an ellipsoidal importance region to reference draws.

    Args:
        samples: Array with shape ``(draws, dimension)``.
        radius_factor: Scale multiplier applied to the base radius
            ``sqrt(d + 1)``.

    Returns:
        Tuple ``(mean, chol, radius, log_volume)`` describing the fitted
        ellipsoid.
    """
    # Convert reference draws to shape (samples, dimension).
    z = np.asarray(samples, float)
    d = z.shape[1]
    # Fit mean and regularized covariance to the reference segment.
    mean = z.mean(axis=0)
    cov = regular_cov(np.cov(z, rowvar=False))
    # Cholesky factor defines the whitening transform for the ellipsoid.
    chol = np.linalg.cholesky(cov)
    # Base radius sqrt(d+1) is scaled by the requested radius factor.
    radius = math.sqrt(d + 1) * radius_factor
    # Closed-form log volume of a d-dimensional ellipsoid.
    log_volume = (
        d / 2 * math.log(math.pi)
        + d * math.log(radius)
        + np.log(np.diag(chol)).sum()
        - gammaln(d / 2 + 1)
    )
    return mean, chol, radius, float(log_volume)


def ellipse_draw(
    rng: np.random.Generator,
    mean: FloatArray,
    chol: FloatArray,
    radius: float,
    number: int,
) -> FloatArray:
    """Draw points uniformly from an ellipsoid.

    Args:
        rng: NumPy random generator.
        mean: Ellipsoid center.
        chol: Lower-triangular Cholesky factor of the ellipsoid shape matrix.
        radius: Ellipsoid radius in whitened coordinates.
        number: Number of points to draw.

    Returns:
        Array with shape ``(number, dimension)``.
    """
    # Sample directions uniformly on the unit sphere in d dimensions.
    d = len(mean)
    unit = rng.normal(size=(number, d))
    # Normalize each direction vector to unit length.
    unit /= np.linalg.norm(unit, axis=1)[:, None]
    # Radius is U^(1/d) * R, yielding uniform volume sampling inside the ball.
    unit *= rng.uniform(size=number)[:, None] ** (1 / d) * radius
    # Map whitened points back through the Cholesky factor and mean.
    return mean + unit @ chol.T


def ellipse_logh(
    z: AnyArray,
    loglik: npt.ArrayLike,
    logprior: npt.ArrayLike,
    mean: FloatArray,
    chol: FloatArray,
    radius: float,
    logvolume: float,
) -> tuple[FloatArray, BoolArray]:
    """Evaluate reciprocal-importance weights inside an ellipsoid.

    Args:
        z: Array with shape ``(draws, dimension)``.
        loglik: Saved log-likelihood estimate for each draw.
        logprior: Prior log density, either scalar or one value per draw.
        mean: Ellipsoid center.
        chol: Ellipsoid Cholesky factor.
        radius: Ellipsoid radius in whitened coordinates.
        logvolume: Log volume of the ellipsoid.

    Returns:
        Tuple ``(h, inside)`` where ``h`` is ``-inf`` outside the ellipsoid and
        ``inside`` is a boolean membership mask.
    """
    # Compute whitened coordinates relative to the ellipse center.
    scaled = np.linalg.solve(chol, (np.asarray(z) - mean).T).T
    # Membership uses the squared Mahalanobis radius threshold.
    inside = np.sum(scaled * scaled, axis=1) < radius * radius
    # Start with zero reciprocal weight outside the ellipsoid.
    h = np.full(len(z), -np.inf)
    # Prior may be scalar or one value per draw; select inside values only.
    prior = np.asarray(logprior)
    selected_prior = prior if prior.ndim == 0 else prior[inside]
    # Reciprocal weight h = -log(volume) - loglik - logprior inside support.
    h[inside] = -logvolume - np.asarray(loglik)[inside] - selected_prior
    return h, inside


def log_mean_mcse(logvalues: npt.ArrayLike, chains: int) -> dict[str, float]:
    """Estimate a log mean and its Monte Carlo standard error.

    Args:
        logvalues: Log-weight array reshaped to ``(chains, -1)``. Non-finite
            terms are retained as zero-weight contributions where appropriate.
        chains: Number of independent chains.

    Returns:
        Dictionary with ``logmean``, ``mcse``, ``ess``, and
        ``max_normalized_term``. If no finite term exists, returns ``-inf``
        log mean and infinite standard error.
    """
    # Reshape log weights to (chains, draws) and identify finite entries.
    a = np.asarray(logvalues).reshape(chains, -1)
    finite = np.isfinite(a)
    if not finite.any():
        return {"logmean": float("-inf"), "mcse": float("inf"), "ess": 0.0}
    # Log-sum-exp scaling: subtract the maximum finite log weight.
    peak = a[finite].max()
    v = np.exp(a - peak)
    mean = v.mean()
    # At least eight long batches per chain; increase batch length with n.
    n = a.shape[1]
    batch = max(10, int(math.sqrt(n)))
    count = n // batch
    # Batch means estimate the within-chain Monte Carlo variance.
    means = v[:, : count * batch].reshape(chains, count, batch).mean(axis=2)
    # Within/between variance contributions give the relative standard error.
    within = (np.var(means, axis=1, ddof=1) / count).sum() / chains**2
    between = np.var(v.mean(axis=1), ddof=1) / chains if chains > 1 else 0.0
    # Delta-method relative MCSE of the mean scaled by 1/mean.
    se = math.sqrt(max(within, between)) / mean
    # Return log mean, conservative MCSE, ESS and dominant-term diagnostic.
    return {
        "logmean": float(peak + math.log(mean)),
        "mcse": float(se),
        "ess": ess_basic(split_chains(v)),
        "max_normalized_term": float(v.max() / v.sum()),
    }
