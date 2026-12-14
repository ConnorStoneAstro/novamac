"""
The books of the self-paced tether (tether.NovamacTether with tether_pace):
which level of the ladder every chain is at, and when it goes down or up.
Plain numpy and nothing else of the package, so that the same rules can be
run on a toy problem (the file can be loaded on its own).
"""

import numpy as np


def _robust_sigma(values):
    """1.4826 x the median absolute deviation about the median (a Gaussian's standard deviation)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


class LevelPacer:
    """
    Which level every chain is at when the chains set their own pace down the
    ladder (tether_pace; see the module docstring). Plain numpy; it only
    keeps the books, the sampler moves the states.

    update(loglik, accept) takes one block's mean plain log likelihood and
    its lowest step acceptance per chain and returns the changes of level it
    decides, a list of (chain, from, to, reason) with to = from + 1 (down),
    a level above (up) or n_levels (the chain has finished the last level; it
    stays there, `done`). `level` is already updated on return.

    A chain at a level, n blocks into its visit:
      frozen   its acceptance was below `stuck_acceptance` (or its log
               likelihood not finite) in each of the last `window` blocks
      settled  n >= window and the mean of its last window / 2 blocks is not
               above the mean of the window / 2 before by more than the
               level's block noise; or n has reached the level's max_blocks.
               The block noise is the robust scatter, over the chains at the
               level, of the change of the block mean from the block before,
               / sqrt(2) (the scatter about the median, so a rise the chains
               share does not count); it is kept from the last block in
               which at least half the chains were there, and borrowed from
               the nearest level above until then.
    and of a level:
      band     median and robust standard deviation of the block means in
               the level's pool: the last `window` blocks of every chain
               that left the level settled and inside the band, plus those
               of the chains settled there now. It exists once at least
               half the chains have been judged at the level or wait to be
               (whatever the verdicts: were it to need that many chains
               INSIDE it, the last few chains of a level that many have
               failed would wait for ever).
    Decisions: frozen -> up. Settled with the band not there yet -> wait.
    Settled and no lower than n_sigma below the band's median -> down (its
    window joins the pool). Settled below that -> up (its window does not).
    A chain that should go up but is at the top level, or has gone up
    `max_rises` times already, is let through instead and marked `flagged`.
    A rise is by `rise_levels` levels (1; as far as the top level if there
    are fewer above).
    """

    def __init__(self, n_levels, n_chains, max_blocks, window=4, n_sigma=6.0, max_rises=2, stuck_acceptance=0.1, rise_levels=1):
        self.n_levels, self.n_chains = int(n_levels), int(n_chains)
        self.max_blocks = np.broadcast_to(np.asarray(max_blocks, dtype=int), (self.n_levels,)).copy()
        self.window, self.half = int(window), max(int(window) // 2, 1)
        if self.window < 2 or np.any(self.max_blocks < 1):
            raise ValueError("LevelPacer needs window >= 2 and max_blocks >= 1")
        self.n_sigma, self.max_rises, self.stuck_acceptance = float(n_sigma), int(max_rises), float(stuck_acceptance)
        self.quorum = (self.n_chains + 1) // 2
        self.rise_levels = max(int(rise_levels), 1)
        self.level = np.zeros(self.n_chains, dtype=int)
        self.done = np.zeros(self.n_chains, dtype=bool)
        self.flagged = np.zeros(self.n_chains, dtype=bool)
        self.rises = np.zeros(self.n_chains, dtype=int)
        self.stuck = np.zeros(self.n_chains, dtype=int)
        self.hist = [[] for _ in range(self.n_chains)]  # block means of the chain's present visit
        self.pool = [[] for _ in range(self.n_levels)]  # block means of the windows that passed, per level
        self.pool_windows = np.zeros(self.n_levels, dtype=int)  # how many windows that is
        self.judged = np.zeros(self.n_levels, dtype=int)  # how many settled visits have been judged at the level, whatever the verdict
        self.noise = np.full(self.n_levels, np.nan)
        self.band = np.full((self.n_levels, 2), np.nan)  # the last median and sigma used, per level (for the log)

    def block_noise(self, level):
        """The block noise of `level`, or of the nearest level above that has one (nan: none yet)."""
        for k in range(int(level), -1, -1):
            if np.isfinite(self.noise[k]):
                return float(self.noise[k])
        return np.nan

    def update(self, loglik, accept):
        loglik, accept = np.asarray(loglik, dtype=np.float64), np.asarray(accept, dtype=np.float64)
        ok = np.isfinite(loglik)
        self.stuck = np.where(ok & (accept >= self.stuck_acceptance), 0, self.stuck + 1)
        for c in range(self.n_chains):
            self.hist[c].append(loglik[c] if ok[c] else np.nan)
        for k in range(self.n_levels):
            change = [self.hist[c][-1] - self.hist[c][-2] for c in np.flatnonzero(self.level == k) if len(self.hist[c]) >= 2]
            if np.sum(np.isfinite(change)) >= self.quorum:
                self.noise[k] = _robust_sigma(change) / np.sqrt(2.0)

        events = []
        for k in range(self.n_levels):
            here = [c for c in np.flatnonzero((self.level == k) & ~self.done)]
            if not here:
                continue
            can_rise = lambda c: k > 0 and self.rises[c] < self.max_rises  # noqa: E731
            frozen = [c for c in here if self.stuck[c] >= self.window]
            for c in frozen:
                if can_rise(c):
                    events.append((c, k, max(k - self.rise_levels, 0), f"up: frozen (acceptance below {self.stuck_acceptance:g} for {self.stuck[c]} blocks)"))
            rising = {e[0] for e in events if e[1] == k}
            noise = self.block_noise(k)
            settled = []
            for c in here:
                h = self.hist[c]
                if c in rising:
                    continue
                capped = len(h) >= self.max_blocks[k]
                flat = len(h) >= self.window and np.isfinite(noise) and np.mean(h[-self.half :]) - np.mean(h[-self.window : -self.half]) < noise
                if capped or flat:
                    settled.append(c)
            if not settled or self.judged[k] + len(settled) < self.quorum:
                continue  # nobody to judge, or no band yet: the settled ones wait
            values = np.concatenate([np.asarray(self.pool[k], dtype=np.float64)] + [np.asarray(self.hist[c][-self.window :]) for c in settled])
            med, sig = float(np.nanmedian(values)), _robust_sigma(values)
            self.band[k] = med, sig
            self.judged[k] += len(settled)
            for c in settled:
                window = self.hist[c][-self.window :]
                low = (float(np.mean(window)) - med) / max(sig, 1e-300)
                target = k + 1 if k + 1 < self.n_levels else self.n_levels
                if low >= -self.n_sigma:
                    self.pool[k].extend(window)
                    self.pool_windows[k] += 1
                    events.append((c, k, target, f"down: settled after {len(self.hist[c])} blocks at {low:+.1f} sigma of the band"))
                elif can_rise(c) and c not in frozen:
                    events.append((c, k, max(k - self.rise_levels, 0), f"up: settled at {low:+.1f} sigma of the band (median {med:.1f}, sigma {sig:.2f})"))
                else:
                    self.flagged[c] = True
                    events.append((c, k, target, f"down: LET THROUGH at {low:+.1f} sigma of the band (" + ("top level" if k == 0 else f"{self.rises[c]} rises used") + ")"))
        for c, k, to, _ in events:
            if to < k:
                self.rises[c] += 1
            if to >= self.n_levels:
                self.done[c] = True
            else:
                self.level[c] = to
                self.hist[c] = []
            self.stuck[c] = 0
        return events


__all__ = ["LevelPacer"]
