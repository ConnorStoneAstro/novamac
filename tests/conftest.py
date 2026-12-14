import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CASKADE_BACKEND", "jax")

import pytest  # noqa: E402

import novamac  # noqa: E402,F401  (pins the backend / precision before anything else imports jax)
from novamac.testing import make_random_prior, make_synthetic_inputs  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: longer end-to-end runs, skipped by default (pytest -m slow)")


@pytest.fixture(scope="session")
def prior_dir(tmp_path_factory):
    """A random 16x16 host prior checkpoint (untrained: exercises the code paths only)."""
    return make_random_prior(tmp_path_factory.mktemp("prior"), size=16)


@pytest.fixture(scope="session")
def synthetic():
    """(inputs, truth) of the model-consistent synthetic cutouts on the 16x16 grid."""
    return make_synthetic_inputs(size=16)


# Settings for a quick run on a CPU with the random 16x16 test prior (sigma in
# [0.01, 10]): four chains, two leapfrog steps per transition, chunks of 8
# steps with every chunk saved, a ladder of three levels from rho = 1 down to
# 0.05 with at most 48 cycles each and a pacing window of two chunks, and a
# hold of four chunks of which the first two adapt the step sizes and the
# last two are draws. The setup calibrations (prior energy offset, the tie's
# mean shift, the reverse diffusion between levels) use a handful of noise
# levels, samples and steps. The WCS prior is one data pixel wide. Every block
# but the PSF is free from the start; the PSF waits for t <= 0.3, so it is
# released when the first chain reaches the last level (t = 0.23), as with
# the default settings on a trained prior.
FAST_SETTINGS = dict(
    num_chains=4,
    num_integration_steps=2,
    nuisance_integration_steps=2,
    chunk_steps=8,
    save_every=8,
    tether_levels=3,
    tether_cycles=48,
    tether_rho_start=1.0,
    tether_rho_end=0.05,
    tether_pace_blocks=2,
    tether_lower_steps=2,
    tether_shift_samples=2,
    tether_shift_sigmas=3,
    hold_steps=32,
    hold_adapt_chunks=2,
    hold_settle_chunks=2,
    prior_offset_sigmas=8,
    prior_widths={"wcs": None},
    release_t={"psf": 0.3},
    verbose=False,
)
