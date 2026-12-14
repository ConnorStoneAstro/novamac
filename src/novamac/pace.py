"""
The books of the self-paced ladder: which level of the tether every chain is
at, and when it goes down (Novamac.sample moves the states). Plain numpy and
nothing else of the package, so the same rules can be run on a toy problem
(the file can be loaded on its own).

Why the chains pace themselves: how long a level needs depends on the
object (a bright, structured host takes many more cycles at the low levels
than a faint one) and on the chain. A chain stays at a level while its log
likelihood is still rising and leaves when it has stopped, so the run
spends its cycles where they are needed, with a cap per level as the upper
bound.
"""

import numpy as np


def _robust_sigma(values):
    """1.4826 x the median absolute deviation about the median (a Gaussian's standard deviation)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


class LevelPacer:
    """
    Which level every chain is at. It only keeps the books.

    update(loglik) takes one block's plain log likelihood per chain (a block
    is one chunk of cycles) and returns the changes of level it decides, a
    list of (chain, from, to, reason) with to = from + 1, or n_levels when
    the chain has finished the last level (it stays there, `done`). `level`
    is already updated on return.

    A chain at a level, n blocks into its visit, is
      settled  when n >= window and the mean of its last window / 2 blocks is
               not above the mean of the window / 2 before by more than the
               level's block noise; or when n has reached the level's
               max_blocks. The block noise is the robust scatter, over the
               chains at the level, of the change of the block value from
               the block before, / sqrt(2) (the scatter about the median, so
               a rise the chains share does not count); it is kept from the
               last block in which at least half the chains were there, and
               borrowed from the nearest level above until then.
    and a level has a
      band     median and robust standard deviation of the block values in
               the level's pool: the last `window` blocks of every chain
               that left the level settled and inside the band, plus those
               of the chains settled there now. It exists once at least half
               the chains have been judged at the level or wait to be
               (whatever the verdicts: were it to need that many chains
               INSIDE it, the last few chains of a level that many have
               failed would wait for ever).
    A settled chain waits until the band exists and then goes down. One
    that lies more than n_sigma below the band's median goes down all the
    same, marked `flagged` (its window does not join the pool): a chain
    that has settled in a worse place is not healed by more cycles at the
    level it settled at, and copying a healthy chain over it would hide the
    failure, so it is taken to the end of the run and judged there against
    the other chains.
    """

    def __init__(self, n_levels, n_chains, max_blocks, window=4, n_sigma=6.0):
        self.n_levels, self.n_chains = int(n_levels), int(n_chains)
        self.max_blocks = np.broadcast_to(np.asarray(max_blocks, dtype=int), (self.n_levels,)).copy()
        self.window, self.half = int(window), max(int(window) // 2, 1)
        if self.window < 2 or np.any(self.max_blocks < 1):
            raise ValueError("LevelPacer needs window >= 2 and max_blocks >= 1")
        self.n_sigma = float(n_sigma)
        self.quorum = (self.n_chains + 1) // 2
        self.level = np.zeros(self.n_chains, dtype=int)
        self.done = np.zeros(self.n_chains, dtype=bool)
        self.flagged = np.zeros(self.n_chains, dtype=bool)
        self.hist = [[] for _ in range(self.n_chains)]  # block values of the chain's present visit
        self.pool = [[] for _ in range(self.n_levels)]  # block values of the windows that passed, per level
        self.judged = np.zeros(self.n_levels, dtype=int)  # how many settled visits have been judged at the level, whatever the verdict
        self.noise = np.full(self.n_levels, np.nan)
        self.band = np.full((self.n_levels, 2), np.nan)  # the last median and sigma used, per level (for the log)

    def block_noise(self, level):
        """The block noise of `level`, or of the nearest level above that has one (nan: none yet)."""
        for k in range(int(level), -1, -1):
            if np.isfinite(self.noise[k]):
                return float(self.noise[k])
        return np.nan

    def update(self, loglik):
        loglik = np.asarray(loglik, dtype=np.float64)
        for c in range(self.n_chains):
            self.hist[c].append(loglik[c] if np.isfinite(loglik[c]) else np.nan)
        for k in range(self.n_levels):
            change = [self.hist[c][-1] - self.hist[c][-2] for c in np.flatnonzero(self.level == k) if len(self.hist[c]) >= 2]
            if np.sum(np.isfinite(change)) >= self.quorum:
                self.noise[k] = _robust_sigma(change) / np.sqrt(2.0)

        events = []
        for k in range(self.n_levels):
            here = [c for c in np.flatnonzero((self.level == k) & ~self.done)]
            if not here:
                continue
            noise = self.block_noise(k)
            settled = []
            for c in here:
                h = self.hist[c]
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
                    events.append((c, k, target, f"down: settled after {len(self.hist[c])} blocks at {low:+.1f} sigma of the band"))
                else:
                    self.flagged[c] = True
                    events.append((c, k, target, f"down: LET THROUGH at {low:+.1f} sigma of the band (median {med:.1f}, sigma {sig:.2f})"))
        for c, k, to, _ in events:
            if to >= self.n_levels:
                self.done[c] = True
            else:
                self.level[c] = to
                self.hist[c] = []
        return events


__all__ = ["LevelPacer"]
