"""The diffusion-time schedule, with and without mid-anneal plateaus."""

import numpy as np
import pytest

from novamac.inference import Novamac
from novamac.sampler import build_schedule, lagging_chains, ramp_chunks


def test_schedule_without_plateau():
    ts, starts = build_schedule(0.6, 4, 10, 3)
    assert len(starts) == 0 and len(ts) == 17
    assert np.all(ts[:4] == 0.6) and np.all(ts[-3:] == 0) and np.all(np.diff(ts[4:14]) < 0)
    assert ts[13] == 0


def test_schedule_with_plateau():
    ts, starts = build_schedule(0.6, 4, 10, 3, plateau_at=0.5, plateau_steps=5)
    assert len(ts) == 4 + 10 + 5 + 3 and len(starts) == 1
    p0 = int(starts[0])
    plateau = ts[p0 : p0 + 5]
    assert np.all(plateau == plateau[0]) and plateau[0] <= 0.3 and ts[p0 - 1] == plateau[0], "pauses at the first step at or below plateau_at * t_start"
    assert ts[p0 - 2] > 0.3
    assert np.all(np.diff(ts[p0 + 5 : 4 + 15]) < 0) and ts[4 + 14] == 0 and np.all(ts[-3:] == 0)
    without, _ = build_schedule(0.6, 4, 10, 3)
    assert np.array_equal(np.delete(ts, np.arange(p0, p0 + 5)), without), "the plateau only inserts steps"


def test_schedule_with_several_plateaus():
    fractions = [0.2, 0.8, 0.5]  # any order
    ts, starts = build_schedule(0.6, 4, 10, 3, plateau_at=fractions, plateau_steps=5)
    assert len(ts) == 4 + 10 + 3 * 5 + 3 and len(starts) == 3
    assert np.all(np.diff(starts) > 0), "plateaus in anneal order (highest t first)"
    for p0, frac in zip(starts, sorted(fractions, reverse=True)):
        plateau = ts[p0 : p0 + 5]
        assert np.all(plateau == plateau[0]) and plateau[0] <= frac * 0.6 + 1e-12 and ts[p0 - 1] == plateau[0]
        assert ts[p0 - 2] > frac * 0.6
    without, _ = build_schedule(0.6, 4, 10, 3)
    inserted = np.concatenate([np.arange(p0, p0 + 5) for p0 in starts])
    assert np.array_equal(np.delete(ts, inserted), without), "the plateaus only insert steps"


def test_plateau_needs_a_time():
    with pytest.raises(ValueError):
        build_schedule(0.6, 4, 10, 3, plateau_at=None, plateau_steps=5)
    with pytest.raises(ValueError):
        build_schedule(0.6, 4, 10, 3, plateau_at=[0.5, 1.5], plateau_steps=5)


def test_lagging_chains_restart_after_persisting():
    counts = np.zeros(4, dtype=int)
    ll = np.array([-100.0, -3000.0, -150.0, -2200.0])  # chains 1 and 3 more than 2000 behind chain 0
    lagging, counts = lagging_chains(ll, counts, gap=2000.0, persist=2)
    assert not lagging.any() and list(counts) == [0, 1, 0, 1], "one chunk behind is not enough"
    lagging, counts = lagging_chains(ll, counts, gap=2000.0, persist=2)
    assert list(lagging) == [False, True, False, True] and list(counts) == [0, 0, 0, 0], "second chunk: restart, counts reset"
    ll = np.array([-100.0, -3000.0, -150.0, -1000.0])
    lagging, counts = lagging_chains(ll, counts, gap=2000.0, persist=2)
    assert not lagging.any() and list(counts) == [0, 1, 0, 0], "a chain back within the gap is cleared"
    # the top chain never lags, however far the others are
    lagging, counts = lagging_chains(np.array([-1e5, -1e5 - 5000]), np.array([5, 5]), gap=2000.0, persist=2)
    assert list(lagging) == [False, True]


def test_accept_copy_is_a_metropolis_test():
    from novamac.sampler import accept_copy

    # a source with the higher density is always taken
    accepted, log_alpha = accept_copy(-100.0, -5000.0, u=0.999)
    assert accepted and log_alpha == 4900.0
    # a source below the chain's density is taken with probability exp(log_alpha)
    accepted, log_alpha = accept_copy(-110.0, -100.0, u=np.exp(-10.0) * 0.5)
    assert accepted and log_alpha == -10.0
    accepted, _ = accept_copy(-110.0, -100.0, u=np.exp(-10.0) * 2.0)
    assert not accepted
    # a finite source always replaces a non-finite chain, never the reverse
    assert accept_copy(-100.0, -np.inf, u=0.999)[0]
    assert not accept_copy(-np.inf, -100.0, u=1e-9)[0]


def test_ramp_chunks_classify_whole_chunks_and_reject_mixed_ones():
    # warmup 8, four ramp segments of 8 around three plateaus of 16, hold 8: every chunk of 8 is pure
    ts, starts = build_schedule(1.0, 8, 32, 8, plateau_at=[0.75, 0.5, 0.25], plateau_steps=16)
    ts_prev = np.concatenate([[ts[0]], ts[:-1]])
    bounds = [(s, s + 8) for s in range(0, len(ts), 8)]
    ramp = ramp_chunks(ts, ts_prev, bounds)
    assert len(ramp) == len(bounds) and ramp.sum() == 4
    assert not ramp[0] and not ramp[-1], "warmup and hold are not ramps"
    for p0 in starts:
        assert ramp[(p0 - 8) // 8] and not ramp[p0 // 8] and not ramp[p0 // 8 + 1], "a ramp chunk precedes each plateau"
    # below_t keeps only the ramps that start (the t they ramp down from) at or below it:
    # the ramps from 0.5 and from 0.25, not those from 1.0 and 0.75
    low = ramp_chunks(ts, ts_prev, bounds, below_t=0.6)
    assert low.sum() == 2 and np.all(low <= ramp)
    assert all(ts_prev[s0] <= 0.6 for (s0, _), r in zip(bounds, low) if r)
    assert all(ts_prev[s0] > 0.6 for (s0, _), r, r0 in zip(bounds, low, ramp) if r0 and not r)
    # a plateau that is not a whole number of chunks mixes a chunk
    ts, _ = build_schedule(1.0, 8, 32, 8, plateau_at=[0.75, 0.5, 0.25], plateau_steps=12)
    ts_prev = np.concatenate([[ts[0]], ts[:-1]])
    with pytest.raises(ValueError, match="mixes"):
        ramp_chunks(ts, ts_prev, [(s, min(s + 8, len(ts))) for s in range(0, len(ts), 8)])


def test_default_schedule_has_whole_chunk_ramps_and_plateaus():
    """The production defaults (t = 1 start, five ramps of 128 around plateaus
    of 512, 512, 1024 and 1024 steps) must land every plateau on a chunk boundary: 1 - 3328/4352 is not
    bit-identical to 4/17, which once started that plateau one step late."""
    ts, starts = build_schedule(
        1.0, Novamac.warmup_steps, Novamac.anneal_steps, Novamac.hold_steps, Novamac.plateau_at, Novamac.plateau_steps
    )
    ramp = Novamac.anneal_steps // (len(Novamac.plateau_at) + 1)
    lengths = np.broadcast_to(Novamac.plateau_steps, len(Novamac.plateau_at))  # one per plateau, hottest first
    expected = Novamac.warmup_steps + ramp * np.arange(1, len(lengths) + 1) + np.concatenate([[0], np.cumsum(lengths)[:-1]])
    assert np.array_equal(starts, expected), "every plateau starts right after a whole ramp"
    ts_prev = np.concatenate([[ts[0]], ts[:-1]])
    n = Novamac.chunk_steps
    bounds = [(s, min(s + n, len(ts))) for s in range(0, len(ts), n)]
    pred = ramp_chunks(ts, ts_prev, bounds, Novamac.ramp_predictor_below)  # raises on a mixed chunk
    # predictor-only: exactly the ramp chunks that start at t <= ramp_predictor_below
    ramping = ts < ts_prev
    expected_pred = [ramping[s0:s1].all() and ts_prev[s0] <= Novamac.ramp_predictor_below for s0, s1 in bounds]
    assert np.array_equal(pred, expected_pred) and pred.sum() > 0


def test_plateaus_can_have_their_own_lengths():
    """plateau_steps as a sequence: one length per plateau in anneal order
    (highest t first), whatever the order plateau_at is given in."""
    ts, starts = build_schedule(1.0, 8, 32, 8, plateau_at=[0.25, 0.75, 0.5], plateau_steps=[8, 8, 16])
    assert len(ts) == 8 + 32 + 32 + 8
    assert list(starts) == [8 + 8, 8 + 16 + 8, 8 + 24 + 16]
    for p0, n, frac in zip(starts, (8, 8, 16), (0.75, 0.5, 0.25)):
        assert np.all(ts[p0 : p0 + n] == ts[p0 - 1]) and np.isclose(ts[p0], frac) and ts[p0 + n] < ts[p0]
    same, same_starts = build_schedule(1.0, 8, 32, 8, plateau_at=[0.75, 0.5, 0.25], plateau_steps=[16, 16, 16])
    ref, ref_starts = build_schedule(1.0, 8, 32, 8, plateau_at=[0.75, 0.5, 0.25], plateau_steps=16)
    assert np.array_equal(same, ref) and np.array_equal(same_starts, ref_starts)
    with pytest.raises(ValueError):
        build_schedule(1.0, 8, 32, 8, plateau_at=[0.75, 0.5, 0.25], plateau_steps=[16, 16])
