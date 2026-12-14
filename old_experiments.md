# Old experiments

Written on 2026-12-14. This file lists the sampler options that were tried in novamac and then removed, with what was found and why each was dropped. It also holds the dated test results that stood behind some of the current settings. Both used to sit in docstrings and code comments; they were moved here so that the code documents only the current implementation. The removed code is recoverable from commit `a3d79c5` on branch `tether-pt` ("Checkpoint before the cleanup"). This is not a complete history; the full record is in the project chat history.

**The settled design, for orientation.** There is one sampler, the *annealed tether*, and it is `Novamac.sample`; its settings are the class defaults of `Novamac`. Each chain holds two copies of the scene (in ln I): `x`, which the likelihood renders, and `z`, which the diffusion prior sees at noise level `rho`. A Gaussian *tether* (tie) of a width set by `rho` holds `x` to the denoised `z`. `rho` goes down a ladder of 8 geometric *levels* from 50 to `tether_rho_end` (0.14745 for the Euclid priors), and the likelihood is softened along the ladder by an extra variance rho^2 diag(J J^T). A *cycle* is one joint HMC move of (x, z) plus one HMC move of the non-scene parameters; a *block* is 32 cycles, after which the sky levels and fluxes are redrawn exactly and the step sizes adapt. Chains start from the stacked templates and are self-paced: each moves down a level when its own log likelihood has stopped rising (at most 512 cycles per level, 1024 on the last). The tie is centred with the "excess" mean shift and the mass matrix is set at level changes only. The last level is above the prior's smallest noise level (0.051 for the Euclid priors); the prior's reverse diffusion takes z the rest of the way, and the *hold* starts from that z: 768 steps of plain HMC on the posterior, the step size adapting for 16 blocks, with a state saved every 64 steps. 16 chains.

**Reading the entries.** Statements without a mark come from the comments and docstrings at `a3d79c5`. Statements marked *(notes, date)* come from the dated project notes kept alongside the chat history. Words used below:

- *Mock NNN*: a simulated Rubin-like transient cutout set. The scenes were redrawn for each new prior, so a number is only comparable within runs of the same date range.
- *log L*: the plain log likelihood of a chain's state, in nats. *Draw log L* is its value over the saved posterior draws.
- *Tweedie estimate* D(x): the prior's denoised version of a noisy scene, x + sigma^2 x score.
- *Hole* and *void*: scene defects. A hole pixel is more than one e-fold below its 7x7 neighbourhood median; a void is a dark blob or band far below the true background.
- *Toy*: a small Gaussian-mixture inverse problem with an exact posterior (`pnp_toy`, outside the package). Its error measure is the total variation (TV) distance of the mode weights; the best any sampler can reach is about 0.01 to 0.07 depending on the case.

---

## 1. The original annealed sampler (the old `Novamac.sample`)

**What it was.** A predictor-corrector annealed HMC on a single copy of the scene. A *warmup* ran HMC at a start noise level to find the step size. An *anneal* then took the diffusion time t from t_start to 0: *ramps* moved the scene down in noise with the prior's reverse diffusion (the predictor), and *plateaus* at fixed t ran HMC on the annealed target. That target was the prior at noise sigma(t) times the likelihood evaluated on the Tweedie estimate of the scene and broadened by (exp(v) - 1) x diag(J J^T), with v the denoiser's residual variance (the PiGDM form). A hold at t = 0 produced the draws. The method is described in the module docstrings of `inference.py` and `hmc.py` at `a3d79c5`.

**Why it was replaced.** The tether evaluates the prior and the likelihood each only in its own domain and needs no Tweedie estimate inside the likelihood, which the annealed scheme could not avoid *(notes, 2026-12-02)*. On the four mocks the annealed sampler found hardest (028, 011, 013, 029), the guided tether on the same noise levels gave a draw log L 19 to 27 nats higher on all four and cut the chains lying more than 15 nats below the median from 5 / 4 / 5 / 5 to 0 / 1 / 0 / 0, with the fluxes unchanged *(notes, 2026-12-03)*. The settled design then had 0 hole or void chains in 64 on those mocks at 14 to 17 minutes of sampling *(notes, 2026-12-11)*.

The entries below are the settings used only by this sampler. Where an entry gives no reason for dropping, the setting simply went with the sampler.

### Start noise level and noised start (`sigma_start`, `start_noise`)
- **What it was.** The run started with the initial scene plus Gaussian noise of sigma(t_start) in ln I. `sigma_start = None` meant t = 1, the prior's largest noise.
- **What was found.** With the likelihood on the noisy scene itself, a start above sigma of about 2 froze the chains; with the Tweedie-denoised likelihood a t = 1 start worked on the early priors. Starting from the true scene did not help, because the t = 1 start noise erases the initial scene *(notes, 2026-11-03)*. For a prior with sigma_max 664 the t = 1 start was impossible: the float32 box |ln I| <= 80 clipped 91% of the start pixels and the denoiser returned garbage, so runs used `sigma_start` 30 and then 10 *(notes, 2026-11-07/08)*.
- **Why dropped.** Replaced by the initialized start: x begins at the clean initial scene and is never noised; only z carries the level's noise.

### Schedule: warmup, anneal and plateaus (`warmup_steps`, `anneal_steps`, `plateau_at`, `plateau_steps`)
- **What it was.** Step counts of the warmup and anneal, the fractions of t_start at which the anneal paused, and the steps at each pause. Last defaults: warmup 512, anneal 640 (five ramps of 128), plateaus at 0.8 / 0.6 / 0.4 / 0.2 of t_start with 512 / 512 / 1024 / 1024 steps.
- **What was found.** A ramp breaks the scene's fit to the data and a plateau's HMC heals it fast, so steps were moved from the anneal to a few long plateaus. Halving the two hottest plateaus left the fluxes and the hold unchanged against four plateaus of 1024 on four mocks (2026-11), for 15% less run time; the third plateau made up what the first two left undone. Earlier schedules had one plateau, five plateaus of 1024 and 16 plateaus of 256. A 2048-step anneal did not help the mocks that were failing at the time *(notes, 2026-10-30)*, and halving the anneal or the plateau steps left the flux accuracy identical *(notes, 2026-11-05)*.
- **Why dropped.** Replaced by the ladder of levels with self-paced chains.

### Predictor on or off and its noise (`predictor`, `predictor_noise`)
- **What it was.** `predictor = False` left HMC alone to follow the moving target. `predictor_noise` set the noise fraction of the reverse diffusion step (1 the reverse SDE, 0 the probability-flow ODE).
- **What was found.** Without the predictor the corrector could not follow sigma(t) down the anneal: log density of -1e7 and zero acceptance within a few blocks of each change of t. Putting the likelihood score into the predictor overflowed float32, because that score in ln I goes as exp(x); the likelihood therefore entered only through the Metropolis-corrected step.
- **Why dropped.** The predictor step survives as the reverse-diffusion steps that take z from one level to the next.

### Predictor-only ramps (`ramp_predictor_only`, `ramp_predictor_below`)
- **What it was.** On a ramp only the predictor ran (no HMC, no non-scene move), so the likelihood acted on the plateaus and the hold alone. `ramp_predictor_below` limited this to ramps starting at or below a given t.
- **What was found.** 30% less wall time (36 to 54 minutes against 51 to 74). At large sigma a full-noise predictor hop throws a bright-host scene far from the data (log L of -180k to -1.5M on hard mocks above t of 0.7) and a 256-step plateau did not fully recover it; below t of about 0.65 a ramp cost under 300 nats *(notes, 2026-11-03)*. The limit was first set to 0.6, then to 1 (every ramp) once the plateaus were long enough to recover. The last ramp (0.2 to 0) still broke the scene, which the hold then had to heal *(notes, 2026-11-06)*.

### Re-noising the scene (`renoise_scene`, `renoise_every`)
- **What it was.** Every 256 steps each chain was proposed a fresh noise realisation: the Tweedie estimate noised back up to sigma(t), accepted with the exact Metropolis ratio. Meant to free a chain stuck on a poor noise realisation.
- **What was found.** Accepted in 30 of 624 proposals (10 to 13% for t >= 0.7, none below t = 0.5), later 7 of 624. It refreshes the noise but does not rescue a bad clean scene, because the reverse proposal density of a far-off state is tiny *(notes, 2026-11-02/03)*.
- **Why dropped.** No separate decision is recorded. In the tether x is never noised, so there is nothing to redraw (inferred).

### Likelihood on the Tweedie-denoised scene (`tweedie`)
- **What it was.** `tweedie = True` evaluated the likelihood on x + sigma_t^2 x score; `False` evaluated it on the noisy scene.
- **What was found.** On the noisy scene the likelihood squeezes the noise out wherever the data constrain it and leaves it in the PSF margin, which shows as a box the size of the cutout. Through the denoiser the likelihood is insensitive to the noise and the annealed states stay noised versions of the posterior.
- **Why dropped.** The dependence on the Tweedie estimate inside the likelihood was the main reason for moving to the tether (see above).

### Denoiser Jacobian in the force (`tweedie_jacobian`, `tweedie_jacobian_sigma`)
- **What it was.** How the likelihood force was passed back through the denoiser: "identity", "scalar" (the Jacobian of a Gaussian prior of scale s) or "exact" (a Hessian-vector product of the prior per evaluation). The Metropolis test used the exact density in every case.
- **What was found.** The identity overstates the likelihood force at large sigma_t by sigma_t^2 / s^2 (likelihood to prior force ratio near 100 at t = 1, step sizes 1e-5). The scalar form gave step sizes of 1e-3 to 1e-4 at t near 1 on the hard mocks, in place of 1e-5 to 1e-6, and brought the chains to the true likelihood by step 3000 to 5500 instead of 7000 to 8500 *(notes, 2026-11-03)*. No run of "exact" in this sampler is recorded.

### Measured residual variance (`tweedie_variance`, `tweedie_variance_samples`, `_sigmas`, `_steps`)
- **What it was.** The denoiser's residual variance, used by the broadening and the scalar Jacobian, measured on the prior's own samples in place of the Gaussian formula sigma^2 s^2 / (sigma^2 + s^2): "pixel" (mean squared error of a scene pixel) or "data" (the value that reproduces the error of the rendered images).
- **What was found.** "pixel" broke the anneal on mocks 005 / 010 / 017 / 028: scene step sizes 10 to 100 times smaller through the plateaus and the hold starting 350 to 1,300 nats low. The denoiser's errors are correlated under a PSF footprint, so the per-pixel value is far too small for what the data see. "data" was neutral: same hold-start level, same fluxes, same run time *(notes, 2026-12-01)*.
- **Why dropped.** No gain over the formula. The "pixel" measure of `calibrate_tweedie_variance` survives as the input of the excess mean shift; the "data" measure was removed.

### Mean correction (`mean_correction`)
- **What it was.** The likelihood rendered the scene at x - v_t / 2. The data constrain the local mean of exp(x), which for scatter v is exp(mu + v / 2); without the shift the log level is pushed down by v / 2 inside the data footprint only (a dark box).
- **What was found.** It was part of the first design. It was switched off in a trial that also released every block from the start (mock 000, 2026-10-28), in which the flux bias fell, and it stayed off afterwards *(notes)*. The two changes were not separated.
- **Why dropped.** Reason not recorded. The tether's excess mean shift is the same idea applied to the tie.

### Delayed likelihood (`likelihood_t`, `likelihood_step_factor`)
- **What it was.** The likelihood could be switched on only after the warmup or below a given t; until then the target was the prior alone.
- **What was found.** On real data a prior-only warmup collapsed the chains: the prior carried the scene away from the data and the likelihood was then too stiff. It was not used after that.

### Mass refresh (`mass_refresh`)
- **What it was.** The scene's inverse mass and diag(J J^T) were recomputed from the chains' denoised scenes at the end of the warmup and at the start of every plateau, shared by the chains (per-pixel median).
- **What was found.** The setup values describe the blurred initial stack, whose cores are far fainter than the sharp scene (diag(J J^T) rises 16 to 130 times at a bright core). Per-chain updates every block could ratchet a region brighter and were unstable. Refreshing at every plateau gave the same outcome as a single refresh *(notes, 2026-11-27)*.
- **Why dropped.** The idea is kept in the tether as "mass set at level changes only".

### Block release by curvature probes (`release_latest_t`, `release_mass_ratio`, `release_probe_every`)
- **What it was.** A non-scene block could be held at its initial value until the data constrained it: its curvature was probed every few blocks and it was released once the curvature-based variance fell below a fraction of the prior variance, or at a latest t.
- **What was found.** Probing coordinate by coordinate ran the GPU out of memory, hence one Hessian-vector product per group of decoupled coordinates. Holding the point-source flux frozen at a low initial estimate made the scene grow a blob at the transient position, the scene being the only free parameter; in a trial with every block free from the start the blob was gone in all chains *(notes, 2026-10-28, mock 000)*. `release_latest_t` was empty by default afterwards.
- **Why dropped.** Unused once blocks were free from the start; no separate decision on the probe criterion is recorded. Release at a fixed level (`release_t`) is kept and used for the PSF block.

### Restart of lagging chains (`restart_lagging_chains`, `restart_loglik_gap`, `restart_from_t`, `restart_chunks`)
- **What it was.** A chain that fell behind on the data was replaced by, or proposed, the state of the best chain. Three forms: a rule on step size, acceptance and outlier density; a rule on a log L gap of 2000; and a Metropolis-tested copy on the full annealed density.
- **What was found.** The first rule overwrote the chain with the highest density in 7 of 31 restarts *(notes, 2026-10-30)*. The likelihood-gap rule once copied a chain in a wrong "hole" state into all the others. With the Metropolis copy, restarted chains still share their past with the source, leaving about 2 independent chains on the hard mocks *(notes, 2026-11-03)*. With long plateaus it hardly ever fired.
- **Why dropped.** Off by default from 2026-11-06: a bad chain seen through to the end can be judged and rejected, whereas a copied one hides the failure.

### Minor switches and test modes
- **`nuisance_hmc = False`** (one HMC for every coordinate). One shared step size starved the non-scene blocks: the scene's coupled curvature pins it near 1e-3. The separate non-scene step is now the only form.
- **`nuisance_full_gradient`, `scene_full_gradient`, `reuse_prior_score`.** A/B switches for exact savings: gradients taken with respect to one block only, and the prior's value and score reused while the scene has not moved. The non-scene-only gradient cut the step time from 247 / 356 ms to 222 / 303 ms (mocks 010 / 000, 4 chains) *(notes, 2026-11-04)*; no separate timing of the other two is recorded. The cheaper forms are kept; the switches are not.
- **`likelihood = False`, `pflow_reference_steps`, `prior_only_from_noise`, `freeze_non_scene`** (test modes). Prior-only runs and runs with every non-scene block frozen, to separate "the scene sampling is wrong" from "the block releases break it". No results are recorded.
- **`initial_step_clip`, `min_step_size`.** Clip of the per-chain initial step sizes about the chain median, and the step size below which a chain was reported as collapsed. No test notes; reason not recorded.

---

## 2. The parallel-tempering tether (`tether_pt.py`, `NovamacTetherPT`)

**What it was.** Replica exchange of the tether over its noise level. The chains were grouped into ladders of K levels from a top level down to the cold level (the prior's smallest noise); every slot ran the tether's cycle at its level, then neighbouring levels attempted an exchange. The cold slots' states were the samples and there was no hold. It came from the toy, where it brought all eight test cases into the floor band at the annealed tether's wall time per cycle *(notes, 2026-12-08)*.

**Why it was dropped.** It worked on mock 000 and was adopted as the working configuration on 2026-12-10, then stalled on a bright host the same day (last entry). The cost of an exchange grows as the square of the host's signal to noise, so it was judged workable on bright hosts only with hundreds of levels. Its lesson, that a chain should choose when to change level, went into the self-paced annealed tether *(notes, 2026-12-10)*. All `pt_*` settings went with it.

### The exchange: carry, pin and drift (`pt_substeps`, `pt_pin`, `pt_drift`, `pt_aim`, `pt_closure`, `pt_keep_every`)
- **What it was.** The state going up had z noised; the state coming down had z denoised by `pt_substeps` reverse steps, so the prior's density cancelled from the test. x was *carried* with its tie by a per-pixel linear map. Where the data hold a pixel (a Gaussian stand-in of strength `pt_pin` x the diagonal curvature) x stayed put and z was guided, and z followed the change of the mean shift there (`pt_drift`).
- **What was found.** In the toy, keeping x fixed or using the exact density ratio failed; the plain carry was refused 100% once 16 well-measured pixels were added, and pin plus drift restored it. `pt_aim = "own"` (guide z toward the state's own x) was worse when the stand-in was right *(notes, 2026-12-08)*. At full scale (mock 000, 2 ladders of 8 levels, rho 1.5 to 0.087) the first run had exchange acceptance 0.08 to 0.33 and 1 round trip in 512 cycles; with a longer burn-in and re-spaced levels, 0.15 to 0.21 on every pair, 9.6 round trips per ladder per 1,000 cycles and flux pulls of median -0.06, rms 1.05. The stand-in pinned almost no pixels in either run. `pt_pin = 30` was found by hand on one mock and refused every exchange on a brighter host. No full-scale results are recorded for `pt_closure` or `pt_keep_every`.

### Fanned start and re-spaced levels (`pt_burn`, `pt_fan_step`, `pt_respace_rounds`, `pt_start`)
- **What it was.** Every slot started at the top level and the levels spread down to their places over the first half of the burn-in, then were re-spaced so that every pair refused equally often. `pt_start = "prior"` started every slot from its own prior draw.
- **What was found.** In the toy an annealed start left wrong-mode replicas parked at the cold level for good; the fanned start fixed it *(notes, 2026-12-08)*. The re-spaced ladders ended within about half a step of equal steps in rho for tops up to 2, so the start was set to equal steps. Twelve levels in place of eight gave 42 round trips against 39 at 56.8 minutes against 40.3 *(notes, 2026-12-10)*. No full-scale run of the prior start is recorded.

### Measured and matched tie (`pt_tie`, `pt_tie_draws`, `pt_tie_steps`, `pt_tie_update`, `pt_tie_probes`)
- **What it was.** Two replacements for the formula's tie variance, both measured from clean scenes drawn from each slot's z. "measured": a variance per level and per scene pixel, no mean shift. "matched": one variance and one shift per level, chosen so that the forward model cannot tell a scene drawn from the tie from a clean draw given z.
- **What was found (measured).** The variance at rho 1.5 was about 0.01 against the formula's 0.53. Exchange acceptance fell to 0.02 to 0.19, with 3 round trips in 2,560 cycles against 49, and the host flux in the outer scene came out 23% low against 8% *(notes, 2026-12-09, mock 000)*. The uncertainty of x given z is mostly coherent between neighbouring pixels, which a per-pixel Gaussian cannot represent. Draws with 24 reverse steps are also about 20% too narrow (about 6% with 96).
- **What was found (matched).** The variance was 2 times the formula's at the top level and 1.1 to 1.13 times at mid and cold levels; the shift agreed with the excess formula. Acceptance (mean 0.16), round trips and fluxes were about the same as the formula run's *(notes, 2026-12-09, mock 000)*.
- **Why dropped.** The formula variance with the excess shift was kept; the matched run serves as its justification *(notes, 2026-12-09)*.

### Higher top level and softened likelihood (`pt_soften`, `pt_soften_keep`, `pt_pin_adapt`)
- **What it was.** `pt_soften` added pt_soften x (rho^2 - rho_cold^2) x diag(J J^T) to the data variance above the cold level, so that exchanges to noisier levels would be accepted. Because diag(J J^T) grows as the square of the scene's brightness, the later default (`pt_soften = None`) set it at start-up so that the top level kept `pt_soften_keep` = 0.5 of the scene curvature. `pt_pin_adapt` halved, kept or doubled the stand-in's strength during the burn-in, whichever gave the best trial acceptance.
- **What was found on mock 000.** Unsoftened, a top level of rho 20 gave acceptance 0.00 to 0.03 at the top pairs: the log ratio falls in proportion to rho_hi^2 - rho_lo^2. A softening of 1 did almost nothing (80% of the scene curvature kept at rho 6); about 1000 was needed. A 16-level softened ladder to rho 6 reproduced the cold level but made 2 round trips against 49. Eight softened levels to rho 2 gave acceptance 0.18 to 0.25, the same cold fluxes, and let the common sky and scene-level direction mix (the replica's share of the mean-sky variance fell from 54% to 6%) *(notes, 2026-12-09/10)*.
- **What was found on a bright host.** On mock 016 (host 17 times brighter than mock 000's) that configuration stalled with zero acceptance at every pair; a softening of 1000 left 0.3% of the curvature at the top. With the 50% rule every pair was still refused, at a median log ratio near -300 against -1 to -7 on mock 000. With adapted pinning the strength drifted from 30 to about 1.9 with no acceptance *(notes, 2026-12-10)*.
- **Why dropped.** A scalar stand-in cannot repair it: the per-pixel carry moves combinations of pixels that the data hold jointly. A low-rank stand-in was judged not worth the machinery.

---

## 3. Alternatives inside the tether (`tether.py`)

At `a3d79c5` the tether was a subclass, `NovamacTether`, whose defaults were still those of the first tether (plain guide, alternating steps, no mean shift, 16 levels from rho 1.5 with 224 cycles each, fixed schedule with the trim, hold from x). The settled design was reached by run flags (variant `ts16js` of the mock driver) and confirmed on 2026-12-11. In the cleanup it became `Novamac.sample`, and every switch below was removed with its value fixed in the code.

### Plain guide (`tether_guide = "plain"`)
- **What it was.** x tied to z itself with width rho. With z integrated out, x follows the posterior under the prior noised at sqrt(2) rho.
- **What was found.** The first full-scale run (mock 000, 2026-12-02) matched the annealed sampler's fluxes at equal cost. Its defect was dark voids forming at rho of 0.5 to 1: in roughly half the chains when started at rho 1.5, in every chain from rho 5, and in none from 0.5 or 0.2, where pixel-scale stripes on bright edge sources appeared instead (8 of 16 chains, then all 16). While rho is large the plain tie holds the clean scene to a noisy one and carries no structure. The denoised guide gave no voids in any chain from rho 1.5 or 5 *(notes, 2026-12-03)*.
- **Why dropped.** Replaced by the denoised guide (x tied to D(z)), now the only form.

### Scalar Jacobian in the prior-side force (`tether_jacobian = "scalar"`)
- **What it was.** The denoiser's Jacobian in the force on z taken as r^2 / rho^2 in place of an exact Hessian-vector product.
- **What was found.** The step size collapsed (0.001 against the plain tie's 0.1 to 0.2; mock 000, 2026-12-03). x - D(z) is mostly pixel-scale white noise, which the real denoiser removes, so the scalar force is not the density's gradient in 16k directions. In the 80-dimensional toy the two forms were indistinguishable *(notes)*.
- **Why dropped.** Only the exact form works at full scale; it is now the only form.

### Alternating steps (`tether_move = "alternate"`)
- **What it was.** A likelihood HMC step on x, then a prior HMC step on z, each holding the other variable fixed.
- **What was found.** Two alternating steps cannot cross a barrier that needs x and z to move together. In the toy (2026-12-03) the joint move with the mean shift took the mode-weight error from 0.2 to 0.9 down to the annealed sampler's 0.05 to 0.1; both were needed. At full scale a first test on mock 013 with the fixed schedule showed no clear improvement *(notes, 2026-12-03)*; added to the self-paced 8-level design on mocks 028 and 013 they gave 0 hole chains and a mean scene offset in the footprint of -0.061 / -0.040 against -0.14 to -0.20 without *(notes, 2026-12-11)*. Joint move and shift were not separated at full scale.
- **Why dropped.** Replaced by the joint move, at the same evaluations per cycle.

### Mean shift "none" and "full" (`tether_mean_shift`)
- **What it was.** The tie is wider than the true spread of ln I given z (the measured per-pixel Tweedie residual is 3 to 20 times below the formula's r^2), so a scene drawn from it is too bright and the likelihood pushes D(z) faint. "none" left the tie on D(z); "full" centred it on D(z) - r^2 / 2; "excess" uses (r^2 - v) / 2 with v measured (`tether_shift_samples`, `tether_shift_sigmas`, both kept).
- **What was found.** Without a shift the guided tether's scenes were slightly fainter than the annealed sampler's on all four stress mocks *(notes, 2026-12-03)*. "full" is wrong at high rho, where the tie is as wide as the truth and no shift is due; "excess" vanishes there and as rho goes to 0. No full-scale run of "full" is recorded.
- **Why dropped.** "excess" is the settled form.

### Tie width factor (`tether_tie`)
- **What it was.** The tie's width in units of the formula's.
- **What was found.** In the toy, factors 0.5 / 0.707 / 1 / 1.414 / 2 gave mean TV 0.086 / 0.079 / 0.065 / 0.139 / 0.255 over eight cases: 1 is best or tied, wider is clearly worse, narrower no better. Mode hopping stops at an absolute tie width whatever the factor, so the factor moves the level where it stops, not the error *(notes, 2026-12-07)*. No full-scale run with another factor is recorded.
- **Why dropped.** Fixed at 1.

### Leapfrog counts and block length (`tether_prior_steps`, `tether_likelihood_steps`, `tether_nuisance_steps`, `tether_chunk_steps`)
- **What it was.** Separate leapfrog counts for the tether's steps and a separate block length for the tether phase.
- **What was found.** On mock 000 with the plain tether, 4 leapfrog steps with twice the cycles equalled the base run, and 16 with half the cycles (blocks of 16) was worse: 5 chains in a whole-scene dark state *(notes, 2026-12-02/03)*. In the toy at equal work 8 was the best count; both fewer and more were worse *(notes, 2026-12-02)*.
- **Why dropped.** The joint move uses `num_integration_steps`, the non-scene move `nuisance_integration_steps`, and the tether phase `chunk_steps`.

### Scene and non-scene in one likelihood step (`tether_joint`)
- **What it was.** The likelihood step moved the scene and the released non-scene coordinates together with one step size; no separate non-scene step.
- **What was found.** 10% faster, fluxes equal, no change to the scene defects (mock 000, plain tether) *(notes, 2026-12-02/03)*. It could not be combined with the joint (x, z) move.
- **Why dropped.** No separate decision is recorded; it is excluded by the settled joint move.

### Fixed schedule and earlier ladders (`tether_pace = False`)
- **What it was.** A fixed number of cycles at every level. Ladders tried: 16 levels from rho 1.5 (the toy's best start in units of the prior's scale) with 224 cycles each; starts at 0.2, 0.5 and 5; five levels on the annealed sampler's noise levels (rho 10 down to 0.225, 512 / 512 / 512 / 1024 / 1024 cycles).
- **What was found.** A start at the prior's sigma_max (500) gave a non-finite density from the first block *(notes, 2026-12-03)*. On the five-level ladder, self-paced chains used 1,536 of the 3,584 scheduled cycles on mocks 011 and 028 with equal quality (028: 16.1 minutes against about 34 in total). The top level was not settled at its cap on hard mocks; below it, chains were inside the level's band within 0 to 1 blocks *(notes, 2026-12-10)*.
- **Why dropped.** Self-paced levels are now the only form; `tether_cycles` is the cap on a visit to a level.

### Sending chains back up (`tether_pace_rises`; in `pace.py` `max_rises`, `rise_levels`, the "frozen -> up" rule)
- **What it was.** A chain that settled below its level's band, or whose acceptance stayed under `stuck_acceptance`, was sent up a level (z noised, x kept) up to this many times before being let through.
- **What was found.** In the toy every chain put into a wrong mode was detected and sent up, but a rise of one level recovered almost none (0 to 29 of 128); a rise to the top level recovered 104 to 126 *(notes, 2026-12-10)*. A chain has to go back to where the modes still exchange, which is another run. No chain was sent up in the two full-scale test runs (mocks 011 and 028), so the move was never exercised there.
- **Why dropped.** A low chain is let through and marked at the end of the run (`chain_clipped`).

### Trimming outlier chains (`tether_trim_sigma`, `trim_outliers`)
- **What it was.** At the end of every level of a fixed-schedule run, a chain whose log L lay more than 8 robust standard deviations below the median was replaced by a copy of a healthy chain.
- **What was found.** Replayed on finished runs (2026-12-04), a chain frozen by a since-fixed bug sat 14 to 49 sigma low from the second level on, while healthy chains reached -6.8 sigma twice in 480 chain-levels, so a threshold of 4 trims healthy chains now and then and 8 does not. A healthy chain later reached -7.6 sigma *(notes, 2026-12-04)*. Chains that go wrong in the hold are out of its reach. Exchange forms that weight chains by their own density (tempered resampling, copy proposals) were tried in the toy and thin and sharpen the population.
- **Why dropped.** Self-paced runs never used it; the pacer's band and the end-of-run mark take its place.

### No softening (`tether_soften = 0`)
- **What it was.** The likelihood at full strength at every level. With the denoised guide no softening was thought to be needed.
- **What was found.** On 8 levels from rho 50 (mock 028, 2026-12-11) the unsoftened run had 3 hole chains; the softened run forgot the initial scene on the top levels (log L of -8k to -41k) and healed with no voids. On mock 013 the softened 8-level run had 1 hole chain against 5 for the unsoftened 5-level one *(notes)*.
- **Why dropped.** Fixed at 1 (extra variance rho^2 diag(J J^T)); the reading at the time was that it lets the upper levels work on large-scale structure.

### Prior-draw start (`tether_start = "prior"`, `tether_start_steps`, `tether_start_mass_every`)
- **What it was.** Every chain started from its own draw of the prior, with nothing of the data in it, the non-scene blocks held during the first level, and a mass matrix per chain.
- **What was found.** With one mass matrix for all chains the likelihood step size collapsed by a factor 10 to 30 and 15 chains of 16 never healed. With per-chain masses and a longer first level (mock 028, 2026-12-10) 5 chains kept dark voids of 400 to 1,100 pixels that cost only 2 to 15 nats, so the end-of-run check cannot see them; variants with a higher start or softening each left damaged chains. With the damaged chains left out, the posterior spread equalled the initialized run's within about 5% *(notes)*.
- **Why dropped.** The initialized start was judged good enough: it is not under-dispersed on this evidence and leaves no damaged chains *(notes, 2026-12-11)*.

### Hold started from x (`tether_hold_start = "x"`)
- **What it was.** The hold started from the likelihood-side scene x.
- **What was found.** x fits the data but carries a per-pixel scatter of the last level's tie width; z taken to the smallest noise level by the prior's reverse diffusion is at the hold's own level by construction, which matters when the ladder stops above it. The hand-off to z cost nothing in log L (median -15,766 at the hold start for x and for the lowered z, mock 000), and in the toy it was neutral on the mode weights *(notes, 2026-12-03)*.
- **Why dropped.** The hold always starts from z.

### Noise of the lowering steps (`tether_lower_noise`)
- **What it was.** Noise fraction of the reverse-diffusion steps that take z down a level (1 the reverse SDE, 0 the probability-flow ODE).
- **What was found.** No run with a value other than 1 is recorded. A likelihood-aware "bridge" in place of the reverse diffusion was neutral in the toy (mean TV 0.065 against 0.063 on 16 levels) and never entered the package *(notes, 2026-12-07)*.
- **Why dropped.** Fixed at the reverse SDE.

---

## 4. Other removed pieces

- **Curvature probes (`strided_pixel_groups`, `make_block_curvature_fn`).** The first served strided Gauss-Newton probes of the scene, the second the release criterion of section 1. The scene's curvature and diag(J J^T) were once estimated by strided probes and by Hutchinson probes. The analytic `jacobian.SceneJacobian` replaced both in the sampler: strided probing was biased up 2.8 to 3.3 times on the brightest pixels by PSF-wing coupling, and the analytic estimate matches exact single-pixel probes to 1.0 to 1.13 times *(notes, 2026-11-09)*. `hutchinson_jj_diag` is kept, as the independent check of the analytic Jacobian in the tests.
- **`hmc.py`.** The options of `Target` that belonged to the annealed target (Tweedie shift, Jacobian choice, mean correction); the predictor and non-reuse branches of `make_chunk_runner` (the hold kernel is now `make_hold_runner`); `make_predictor_runner`, `make_renoise_fn`, `make_broadening_fn`, `make_log_variance_fn`, `make_jacobian_factor_fn`, `release_inverse_mass`.
- **`sampler.py`.** `build_schedule`, `plateau_lengths`, `ramp_chunks`, `lagging_chains`, `accept_copy`, `find_initial_step_size`, and the "data" measure of `calibrate_tweedie_variance`.

---

## 5. Test notes behind current settings

These settings are kept. Their comments in the code now say what they do; the dated results that led to their values are here.

- **`hold_steps = 768`, `hold_adapt_chunks = 16`, `save_every = 64`.** In the annealed sampler the hold started from a scene the last ramp had broken. With the step size frozen after 4 blocks it was the easy region's and the acceptance collapsed once the chains reached the stiff posterior (23 of 64 chains under 0.2 at the end; with 16 blocks, 2 of 64 *(notes, 2026-11-06)*); 16 blocks still left a drift across the first draws, hence 32 blocks in a hold of 1536. The settled design halved all of it: after the tether the hold is flat from its first 128 steps in log L, flux and scene error, its step size settles by step 512, and hole clusters grow during it *(notes, 2026-12-11)*.
- **`hold_settle_chunks = 8`** (16 with the long hold). The step size used for the draws is, per chain, the median of those that reached the target acceptance over the last blocks of adaptation. The adaptation alternates between a step that works and one a factor `step_up` larger that does not, and 60% of the chains end on a raise: on 32 mocks (2026-11) 4 of 512 chains were fixed at a step past their stability edge and accepted nothing through all the draws, and 28 of the 29 chains with a draw acceptance below 0.4 had been raised on the last update. With the settle, frozen chains went from 4 to 0 of 96 on six mocks *(notes, 2026-11-30)*.
- **`ps_position_range = 0.6`.** Without walls a point-source position can run away while the likelihood is broad and never return: on 32 mocks (2026-11) 3 of 512 chains ended 1 to 1.9 arcsec out, 5 to 9 widths of the Gaussian position prior, with a log L 270 to 1340 below the other chains. With the walls no position ended beyond 0.14 arcsec on six mocks *(notes, 2026-11-30)*.
- **`prior_t_min = 0`.** The ncsnpp_energy_v2 prior needed 0.1. The encoder_v4 prior was run with 0.2: at its own smallest noise (0.01) the scene froze in the hold, the step size falling from about 0.05 to about 7e-5, and with 0.2 (sigma 0.087) the hold's step sizes were 0.12 to 0.15 *(notes, 2026-11-27)*. The Euclid priors need no shift: step sizes of 0.09 to 0.37 in the hold at sigma 0.051 *(notes, 2026-12-04)*.
- **`matmul_precision = "highest"`.** On Ampere GPUs "default" runs the prior's convolutions in TF32. The prior's energy amplifies rounding in the network output (by about 850 at sigma_min), and the Metropolis test needs the log density to about 0.01 nats. Measured rounding noise: "highest" 0.002 to 0.03, "high" 0.04 to 0.07, "default" 0.08 to 1.2 nats. The gain was 222 / 303 ms to 184 / 266 ms per step (mocks 010 / 000, 4 chains), and TF32 peak memory grew (mock 000, 16 chains: 9.3 to 41.1 GB) *(notes, 2026-11-04)*.
- **`freeze_scene_scale = True`.** With the scale free, the chains of mock 000 disagreed on it (22 to 33), and in a later trial two chains drifted to a scale near 6 with the sky absorbing the scene's pedestal *(notes, 2026-10-28)*. It has been frozen by default since 2026-11-04; no explicit reason is recorded beyond these runs.
- **`release_t["psf"] = 0.17`.** With the PSF free from the start (annealed sampler, 2026-11-30) the first ramp left the scene misfitting by about 1e4 in log L and the PSF jumped to absorb it; three chains never came back. Released at the last plateau instead, there was no kick and no stuck chain on five mocks, with PSF pulls of scatter 0.91 to 1.04. The last plateau was chosen over the hold so that the scene has time to respond to a bad PSF input on real data *(notes, 2026-11-30)*. On the Euclid priors t = 0.17 is sigma 0.246, which only the last level of the ladder is below (computed from the ladder). The value was set for a trial on 2026-12-04 and no further test of it is recorded.
- **`tether_rho_start = 50`, `tether_levels = 8`.** Proposed together on 2026-12-11; no reason for 50 in particular is recorded. Recorded around it: with the plain guide the start level decided the voids (section 3); with the denoised guide starts at 1.5, 5 and 10 all gave no voids on mock 000; in the toy five levels were worse than 16 where modes are discrete. On mock 028 the settled design gave log L -6575.2 ± 1.5 and 0 hole chains, against -6573.9 ± 1.2 for five unsoftened levels from 10 *(notes, 2026-12-03 to 2026-12-11)*.
- **`tether_rho_end = 0.14745`.** The noise level of the annealed sampler's last plateau on the Euclid priors, carried over when the tether was first run on that sampler's levels (0.22492 on encoder_v4) *(notes, 2026-12-03/04)*. No test of other values is recorded.
- **`tether_cycles = (512 x 7, 1024)`.** With 512 on every level, 9 of 16 chains were cut by the last level's cap on mock 028, hence 1024 there *(notes, 2026-12-11)*. Settled runs used 1,344 to 1,920 cycles of the 4,608 allowed.
- **`tether_lower_steps = 32`.** Used since the first run on five widely spaced levels (2026-12-03), in place of 2 on the 16-level ladder; reason not recorded. As an unrolled loop the 32 steps cost about 5 minutes of compilation per run; as a scan, lowering z took 35 s against 303 s *(notes, 2026-12-10)*.
- **`tether_pace_blocks = 4`, `tether_pace_sigma = 6`.** Replayed on five finished 16-chain runs (2026-12-10), a band of 6 sigma would have flagged one chain in 400 chain-levels, one that did end 37 nats below the rest; a chain frozen by a since-fixed bug sat below 8 sigma at every level from the second. 6 was chosen over 8 to be safe. In the same replay the "no rise over the last 4 blocks" rule took the median chain 28 to 40 blocks of the 112 scheduled; a "lowest for 4 blocks" rule gave 28 false alarms in the five clean runs, because healthy chains hold log L offsets of 12 to 24 nats against a block noise of 3 to 8 *(notes, 2026-12-10)*.
- **`num_chains = 16`.** Used since 2026-11-05; no reason for the number is recorded. With 32 chains the sampling took 30.0 minutes against 17.3 (20.3 s per block against 10.8): the GPU is saturated at 16 *(notes, 2026-12-11)*.
- **`variance_model = "model"`** (added 2026-12-14). A pipeline variance plane is built from the pixel values, so it is correlated with each pixel's own noise and biases a fit that uses it as fixed weights. Its effect on the mocks had not been measured when this was written, and the runs quoted in this file all used the fixed plane.
- **`tether_rewarm_chunks`, `hold_initial_step_size`, `tether_shift_samples`, `tether_shift_sigmas`, `mass_sigma_fraction`, `linear_gibbs`, `prior_energy_offset`.** No dated test notes on their values.
