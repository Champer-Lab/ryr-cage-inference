"""Unit checks for the shared numerics; no data files are needed."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ryr_cage.inference import bayes as bc  # noqa: E402
from ryr_cage.inference import pmmh as pm  # noqa: E402


def test_imports_expose_the_expected_objects() -> None:
    """Shared numerics expose proposal, ellipse and MCSE helpers."""
    for name in ('student_logpdf', 'student_draw', 'ellipse_fit', 'ellipse_logh',
                 'ellipse_draw', 'log_mean_mcse', 'regular_cov'):
        assert hasattr(bc, name), name
    assert hasattr(pm, 'Chain')


def test_student_logpdf_is_symmetric() -> None:
    """The multivariate Student-t log density is symmetric around its mean."""
    mean = np.array([0.3, -1.0, 2.0])
    chol = np.diag([0.5, 1.0, 1.5])
    offset = np.array([0.7, -0.4, 1.1])
    assert bc.student_logpdf(mean + offset, mean, chol) == pytest.approx(
        bc.student_logpdf(mean - offset, mean, chol), rel=0, abs=1e-12)


def test_student_draw_has_the_requested_shape() -> None:
    """A Student-t draw preserves the mean-vector dimension."""
    rng = np.random.default_rng(1)
    draws = bc.student_draw(rng, np.zeros(3), np.eye(3))
    assert draws.shape == (3,)
    assert np.isfinite(draws).all()


def test_regular_cov_floors_the_spectrum() -> None:
    """Covariance regularization replaces rank-deficient eigenvalues."""
    cov = np.array([[1.0, 1.0], [1.0, 1.0]])
    regularised = bc.regular_cov(cov, floor=1e-3)
    assert np.linalg.eigvalsh(regularised).min() >= 1e-3 - 1e-12


def test_ellipse_fit_matches_the_closed_form() -> None:
    """Fitted ellipsoid radius and log-volume match the analytic formula."""
    rng = np.random.default_rng(2)
    samples = rng.normal(size=(4000, 3))
    mean, chol, radius, logvolume = bc.ellipse_fit(samples, radius_factor=1.0)
    assert mean.shape == (3,)
    assert np.allclose(chol, np.tril(chol))
    assert (np.diag(chol) > 0).all()
    assert radius == pytest.approx(math.sqrt(4))
    expected = (1.5 * math.log(math.pi) + 3 * math.log(radius)
                + np.log(np.diag(chol)).sum() - math.lgamma(2.5))
    assert logvolume == pytest.approx(expected, rel=0, abs=1e-12)


def test_ellipse_logh_zeroes_outside_points() -> None:
    """Reciprocal weights are finite inside the ellipse and zero outside."""
    mean, chol, radius, logvolume = np.zeros(2), np.eye(2), 2.0, 1.0
    z = np.array([[0.0, 0.0], [50.0, 50.0]])
    values, inside = bc.ellipse_logh(z, np.array([0.0, 0.0]), 0.0, mean, chol, radius, logvolume)
    assert inside.tolist() == [True, False]
    assert values[0] == pytest.approx(-logvolume)
    assert values[1] == -np.inf


def test_log_mean_mcse_is_zero_for_constant_terms() -> None:
    """Constant log weights yield their constant mean and zero MCSE."""
    terms = np.full((3, 120), -2.0)
    result = bc.log_mean_mcse(terms, chains=3)
    assert result['logmean'] == pytest.approx(-2.0, abs=1e-12)
    assert result['mcse'] == pytest.approx(0.0, abs=1e-12)
