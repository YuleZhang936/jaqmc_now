# Training correlations on cached neural responses

**Learning new spatial directions lowers both peak residuals in both
systems. The full equation still fails.** At $\eta=0.003$ Ha the first
Be residual drops from 19.31 to 16.14 and from 19.58 to 17.09.
Even a retrospective minimization over all complex coefficients at
physical strength gives 15.39 and 15.60 on the pooled evaluation rows.
The first goal is below 1, followed by 0.01. The independent energy
and dipole checks below help separate three causes of poor predictions.

![Ablations, the second Be line and the complete LiH spectra](product.png)

Solid lines use seed 3842. Dashed lines use seed 8453.

## Matched experiment

The [previous neural response](joint.md) supplies a neutral function
$g$, two low modes and the real and imaginary parts of two computed
peak responses. The full parent also includes the 16 previously selected
ionic hidden-layer directions. Seeds 3842 and 8453 change the active
functions, hidden-layer starts and integration scrambles. Both use the
same trained neutral and ion checkpoints for each system. The response
contains no NES excited states or Gaussian basis. Some checkpoints use
Hartree-Fock pretraining. Sensitivity to that initialization remains open.

Let $A=H-E_0$, $D=d_0-\sum_i z_i$ and $\Phi=Dg$. The
[signed field evaluator](product_fields.py) obtains $\nabla u$ from
the first derivative already computed inside the kinetic energy loop.
For a scalar correlation $f$, the [product layer](../../../src/jaqmc_contrib_lit/product_response.py)
uses the exact rule

$$
 A(uf)= f Au - \tfrac12 u\Delta f - \nabla u\cdot\nabla f.
$$

This permits repeated nonlinear optimization without evaluating a
FermiNet Hessian again or dividing by a nodal amplitude. Features $F$
sum exponentials of $Z_A r_{iA}$ separately for each nucleus and of
$2r_{ij}$ separately for like and unlike spins. Rates are $2^{-3}$
through $2^2$ in factors of two. The layer contains these linear
features plus 32 units $\sin(FW+b)$. The three [training runs](train_product.py)
per seed use the neutral and the imaginary parts of the two earlier
responses as separate anchors. For unit $u$, set
$\tilde f_j=f_j-\langle u|uf_j\rangle$. The objective is

$$
 \min_c
 \frac{\|(A-e)(u+\sum_j c_j u\tilde f_j)\|^2+10^{-4}\|c\|^2}
      {\|(A-e)u\|^2}.
$$

The anchor Rayleigh shift $e$ uses the entire first fit group.
Each hidden update solves the linear readout and differentiates the
stationary objective including the centering term. L-BFGS-B receives
32,768 fit rows and up to 80 iterations. The full fit then uses
two groups of 131,072 rows. Five fresh groups of 65,536 rows measure
all predictions. Sobol streams 311 and 313 separate fit and evaluation,
with stream 317 for initialization.

In the [paired proposal](../../../src/jaqmc_contrib_lit/nes_sampling.py)
each spectator independently uses the valence density with probability
$0.5/\max(1,N-2)$. For four electrons this leaves at least 56.25%
weight on the original proposal. The importance density sums over
all electron assignments and the contact component. Every row keeps
its full weight. With the former Be solution frozen, the worst 64 rows
per group contribute 20.80% and 22.97% of the new total first-peak
squared defect, previously 35.25% and 27.40%. The largest single-row
share within any group changes from 36.34% to 5.54% and from 3.64% to
12.67%. Different scrambles and the increase for the second seed limit
any inference about sampling variance.

## Separating training from the spectral readout

The [fit](product_solve.py) recomputes all cross moments. The parent
overlap tolerance is $10^{-8}$ and the new candidate tolerance is
$10^{-7}$. Two [residual growth](growth.md#adaptive-correction)
rounds each select four complex corrections at fit-only shifts, with
priority for the first two predicted maxima. They add 16 real
directions. Radial uses 36 Be or 48 LiH candidates. Initial and trained
include another 64 random or optimized nonlinear units respectively.
The comparison fixes the old source and energy, the action-ordered
readout and the sample budgets. Entries are full equation residuals
$\rho=\|(A-\omega-i\eta)X-\Phi\|/\|\Phi\|$ at the grid points nearest
the first two fitted in-band poles of each model.

| System and seed | Parent | Radial | Initial | Trained | Final rank |
|---|---:|---:|---:|---:|---:|
| Be 3842 | 19.250 / 1.680 | 18.383 / 1.625 | 17.302 / 1.497 | 16.067 / 1.404 | 547 |
| Be 8453 | 19.472 / 1.755 | 18.589 / 1.675 | 17.554 / 1.556 | 17.008 / 1.493 | 556 |
| LiH 3842 | 7.651 / 4.232 | 7.515 / 3.992 | 7.175 / 3.810 | 6.932 / 3.583 | 928 |
| LiH 8453 | 8.127 / 4.270 | 7.953 / 4.113 | 7.427 / 3.837 | 7.221 / 3.732 | 945 |

For each full spectrum the [low-mode correction](../../../src/jaqmc_contrib_lit/band_fit.py)
minimizes $\|(A-E_j)(u_j+V_{\rm high}y)\|$ separately for every
mode through the upper edge. QR preserves the whole span. A symmetric
Rayleigh-Ritz solve on the corrected low block determines the low poles
and dipoles. The stored high energies only label the complement. Its
amplitudes come from constrained least squares. In the main prediction
the projected neutral correction in the learned product space also
updates the normalization, paired dipole center, source and fitted
Rayleigh zero. No reference enters the fit or the peak search.

## Be predictions and the energy zero

The first two fitted poles are compared to the
[NIST Be I levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
at 42565.35 and 60187.34 inverse centimeters. The targets for absolute
error are 0.1 and 0.3 mHa. The fixed-nucleus nonrelativistic model
omits small physical shifts. Length strengths $f_j=2E_j d_j^2$ are
compared with the rounded [Fuhr and Wiese recommendations, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
of 1.38 and 0.00898, which include theoretical input. The relative
targets are 1% and 5%.

| Seed | Full-band model | Pole errors in mHa | First strength / error | Second strength / error |
|---|---|---:|---:|---:|
| 3842 | Parent | +0.101 / −0.145 | 1.36035 / −1.42% | 0.011709 / +30.39% |
| | Trained response | +0.036 / −0.041 | 1.36015 / −1.44% | 0.011418 / +27.15% |
| | Updated neutral | −0.418 / −0.503 | 1.36349 / −1.20% | 0.010535 / +17.31% |
| 8453 | Parent | −0.197 / +0.061 | 1.37852 / −0.11% | 0.013461 / +49.89% |
| | Trained response | −0.336 / −0.104 | 1.37655 / −0.25% | 0.013601 / +51.46% |
| | Updated neutral | +0.235 / +0.472 | 1.38291 / +0.21% | 0.012911 / +43.78% |

The updated poles are 0.193524 and 0.273731 Ha, then 0.194177 and
0.274706 Ha. A separate [paired ground measurement](product_zero.py)
uses 16 independent scrambles of 131,072 points per seed, two diffuse
branches, spectator probability 0.1 and stream 347. Direct Hamiltonian
differentiation of both neutral functions yields the following changes.
Uncertainties are delete-one-scramble jackknife standard errors.

| Seed | Fitted change from previous zero, mHa | Independent new minus old neutral, mHa | Independent new energy, Ha | Old → new energy spread, Ha |
|---|---:|---:|---:|---:|
| [3842](results/be_zero.npz) | +0.461 | +0.025 ± 0.046 | −14.667121 ± 0.000045 | 0.1245 → 0.0926 |
| [8453](results/be_repeat_zero.npz) | −0.567 | −0.050 ± 0.032 | −14.667231 ± 0.000051 | 0.1252 → 0.1043 |

Replacing the fitted zero alone with the independently measured value
would give pole errors of −0.099 / −0.184 and −0.144 / +0.094 mHa.
Remeasuring the fixed pole Rayleigh energies as well on the five
evaluation groups gives −0.026 ± 0.148 / −0.280 ± 0.150 and
−0.155 ± 0.200 / +0.227 ± 0.266 mHa. The two independent variance
estimates add. These are sensitivity checks on frozen functions.
The reported spectra keep the fitted zero. Current sampling cannot
establish the first energy target.

## Testing the dipoles independently

For the real pole $u$ of energy $E$ define $d=\langle u|Dg\rangle$.
For the local Coulomb Hamiltonian $[H,D]=\sum_i\partial_{z_i}$.
The [gauge measurement](product_gauge.py) compares the direct derivative
estimate of $p=\langle u|[H,D]g\rangle$ with its integrated form
$p_w=\langle Au|Dg\rangle-\langle u|D Ag\rangle$. The difference
between those two estimators has zero expectation by self-adjointness
even for approximate functions. Subtracting that fluctuating term with
unit coefficient gives the integrated estimate. The length and velocity
strengths for normalized states are $2Ed^2$ and $2p^2/E$. Agreement
alone has [known limitations as an accuracy test](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=957129#page=10).

| Be seed and line | Length | Direct velocity | Integrated velocity |
|---|---:|---:|---:|
| [3842](results/be_gauge.npz) first | 1.355 ± 0.016 | 1.469 ± 0.194 | 1.385 ± 0.023 |
| 3842 second | 0.01050 ± 0.00119 | 0.01541 ± 0.00467 | 0.00973 ± 0.00104 |
| [8453](results/be_repeat_gauge.npz) first | 1.393 ± 0.012 | 1.601 ± 0.147 | 1.394 ± 0.020 |
| 8453 second | 0.01112 ± 0.00152 | 0.01587 ± 0.00316 | 0.00996 ± 0.00136 |

The five validation groups supply all three estimates with the same
fixed fitted gap. The errors are jackknife standard errors. Their
scale already exceeds the 5% second-strength tolerance. Using the
integrated velocity exposes two distinct errors in the **amplitude**.

$$
 \frac{p_w-Ed}{Ed}
 = \frac{\langle(A-E)u|Dg\rangle}{Ed}
 - \frac{\langle u|D Ag\rangle}{Ed}.
$$

For the second Be line the excited terms are +6.75 ± 0.20% and
+5.21 ± 0.66%. The ground terms are −10.53 ± 0.77% and
−10.57 ± 0.79%. They partially cancel. The first Be excited terms
are both +0.68%. Both second-line terms in LiH have magnitude below
1% for [3842](results/lih_polar_gauge.npz) and
[8453](results/lih_polar_repeat_gauge.npz).
These projections measure directional components of the residual.
They cannot be used as empirical adjustments to the strengths.

## Returning the dipole to the ground space

The second ground term suggests adding $D u_j$ to the neutral trial
space. The [exploratory test](product_source.py) uses the two *previous*
pole functions with cached gradients. For the original center,
$A(Du_j)=D Au_j+\sum_i\partial_{z_i}u_j$. A second trial includes
each of these two functions times all its radial and trained
correlations. The neutral coefficients are obtained from the two fit
groups by the same projected correction, with no external target.
The current two response poles, gaps and dipole center stay fixed in
all measurements. This isolates the change in the neutral function.

| Be seed | Neutral variation | First strength / error | Second strength / error | Second ground term |
|---|---|---:|---:|---:|
| [3842](results/be_source_probe.npz) | Original products | 1.35544 / −1.78% | 0.010504 / +16.97% | −10.53% |
| | Add two dipoles | 1.36596 / −1.02% | 0.008338 / −7.15% | +1.03% |
| | Add their products too | 1.36632 / −0.99% | 0.008775 / −2.28% | +0.08% |
| [8453](results/be_repeat_source_probe.npz) | Original products | 1.39262 / +0.91% | 0.011123 / +23.86% | −10.57% |
| | Add two dipoles | 1.39447 / +1.05% | 0.009182 / +2.25% | −0.29% |
| | Add their products too | 1.39492 / +1.08% | 0.009455 / +5.29% | −1.65% |

The second strength changes by −0.001729 ± 0.000094 and
−0.001668 ± 0.000105 in the larger space. Paired errors are small
because all three estimates use the same rows. Absolute standard
errors of the new second strengths are 0.001100 and 0.001411.
The second seed misses both targets even at the point estimate.
The Be neutral energy spreads increase from 0.09007 to 0.09086 Ha
and 0.10447 to 0.10464 Ha. For LiH the two fixed-pole strengths
change from 0.22592 / 0.07138 to 0.22931 / 0.07178 for
[3842](results/lih_polar_source_probe.npz) and from
0.22028 / 0.07576 to 0.22888 / 0.07495 for
[8453](results/lih_polar_repeat_source_probe.npz).
Both LiH spreads also increase slightly.

The gauge discrepancy motivated this check after inspecting the same
evaluation groups. It is exploratory and single-axis. In an atom
$D_z u_z$ can also contain angular momentum two. A subsequent test
should check rotational symmetry, rebuild the complete driven equation
with the new neutral and reserve fresh samples for all accuracy claims.

### Independent repeat of the full equations

The [next experiment](reproduce_source.sh) freezes all three sets of
neutral coefficients and the trained response features from this study.
The primary trial includes both new dipole directions and their products.
The original neutral products and the addition of just two dipoles are
controls. The single-axis geometry remains unchanged. The calculation
can be repeated from the repository root with about 92 GiB of local
storage for the four sets of weighted rows and moments.

```bash
d=contrib/lit/examples/closed_shell/all_electron
bash "$d/reproduce_source.sh" runs/source_replay
python "$d/audit_source.py" runs/source_replay/*_response.npz
```

For each system and seed [field measurement](source_fields.py)
uses 12 new groups of 131,072 configurations. The first four groups
on stream 353 set a separate Rayleigh zero and dipole center for each
neutral. The [full fit](source_response.py) repeats the two residual
updates and the low-mode correction. The band solver permits 128
snapshots and applies the same stopping test as before. Stream 359
provides eight untouched groups for the complete spectra, driven
residuals and independent dipole checks. The solver fixes all three
models before opening these groups. The [audit](audit_source.py)
compares all three methods and estimates standard errors by leaving
out entire groups. The frozen-pole estimates above do not enter these
predictions.

## Full-band validation

Grid maxima use $\|X\|^2$ with all contributions present. A background
and the 0.25 mHa grid spacing can both change the height relative to
an isolated pole. The first residual column compares parent and
updated at their respective maxima. The last column minimizes the
residual on the pooled evaluation matrices in the retained spaces,
using the [fixed intensity tests](joint.md) after fitting. Be requires
at least 369,526 at 0.193942 Ha. LiH requires 103,192 within 2% at
0.131 Ha. These sampled minima diagnose the space and are optimistic
about the error achievable on fresh data.

| System and seed | First Ha / height | First residual | Second Ha / height | Second residual | First minimum |
|---|---:|---:|---:|---:|---:|
| [Be 3842](results/be_product.npz) | 0.19350 / 386,386 | 19.309 → 16.144 | 0.27375 / 2,685 | 1.719 → 1.393 | 18.508 → 15.391 |
| [Be 8453](results/be_repeat_product.npz) | 0.19425 / 398,849 | 19.577 → 17.094 | 0.27475 / 3,208 | 1.829 → 1.514 | 18.119 → 15.596 |
| [LiH 3842](results/lih_polar_product.npz) | 0.13400 / 91,925 | 7.706 → 7.089 | 0.21800 / 18,552 | 4.092 → 3.495 | 7.956 → 7.254 |
| [LiH 8453](results/lih_polar_repeat_product.npz) | 0.13325 / 90,973 | 8.168 → 7.353 | 0.21825 / 20,318 | 4.146 → 3.681 | 8.505 → 7.589 |

The Be grid runs from 0.15 through 0.45 Ha with 1,201 points.
LiH at 3 bohr runs from 0.05 through 0.40 Ha with 1,401 points.
For a fixed source and operator the [sufficient 2% test](growth.md)
requires $\|R\|/(\eta\|X\|)\le 1-1/\sqrt{1.02}\simeq 0.00985$.
The smallest observed values are 17.04 and 17.58 for Be and 14.17 and
14.78 for LiH. No frequency passes this stringent sample test.

On the 351 matches with the [axial frozen-core CI control](../nes_molecules/lih_reference.csv),
the relative L² difference divides by the control norm in the same
interval. The original model ionization threshold at 0.296304 Ha
defines the split. Mean and maximum refer to absolute relative
differences at individual frequencies.

| LiH seed and model | L² all | L² below | L² above | Mean | Max | Within 2% |
|---|---:|---:|---:|---:|---:|---:|
| 3842 parent | 69.90% | 66.67% | 94.85% | 169.30% | 1,197.93% | 24 |
| 3842 updated | 68.41% | 64.93% | 94.88% | 174.30% | 1,267.48% | 20 |
| 8453 parent | 71.11% | 66.67% | 103.70% | 243.41% | 2,673.77% | 25 |
| 8453 updated | 62.13% | 55.55% | 105.28% | 242.25% | 3,100.74% | 36 |

The new low-mode treatment improves some Be energies but leaves larger
LiH whole-grid differences than the [earlier joint calculation](joint.md).
The matched parent comparison improves below threshold in both seeds.
Above threshold disagreement remains large and the finite CI control
has continuum discretization and core errors of its own.

## Solving the full band and computational cost

The [timing check](product_cost.py) reuses the same fitted projected
matrices for a direct solve and two limits on the number of shared
high-energy snapshots. The solver adds frequencies until its numerical
bound falls below $10^{-7}$ or the limit is reached. The published
curves use the default limit of 64, including direct solves wherever
needed. Raising it to 128 removed all fallback solves in these tests.
The last column measures the maximum relative difference in the fitted
response norm metric from a direct solve at every frequency, using
the larger limit. Each time is one measurement with a single BLAS thread.

| System and seed | Direct seconds | Limit 64 seconds / fallbacks | Limit 128 seconds / selected | Max relative difference |
|---|---:|---:|---:|---:|
| [Be 3842](results/be_cost.npz) | 13.56 | 1.74 / 0 | 1.72 / 59 | 4.25e−9 |
| [Be 8453](results/be_repeat_cost.npz) | 15.07 | 1.89 / 0 | 1.83 / 56 | 8.85e−9 |
| [LiH 3842](results/lih_polar_cost.npz) | 60.35 | 29.42 / 689 | 6.93 / 84 | 6.36e−9 |
| [LiH 8453](results/lih_polar_repeat_cost.npz) | 63.04 | 37.29 / 1,029 | 7.41 / 90 | 2.93e−9 |

This timing covers the constrained solve alone. Caching fields for all
four calculations took 865 s on one A100 40 GB. The additional paired
Be measurements took 278 s on one such GPU. Training and accumulating
the seven moment matrices took 152 / 159 s for Be and 213 / 236 s
for LiH on CPU. Training alone accounted for 51 / 57 and 65 / 91 s.
The multi-model fits and validation including three full curves took
another 27 / 28 and 150 / 175 s. The post-fit diagnostics, parent
checkpoint generation and prior growth are separate. These are two
four-electron systems. The dense storage is quadratic and direct
factorization cubic in the retained dimension. How the dimension,
training budget and sample count grow at fixed physical accuracy
with electron number is unresolved.

## Reproduction

From the repository root with the LIT package and Matplotlib installed,
the first Python command checks the archived group reductions and
regenerates the figure. The shell command rebuilds the experiment
from the archived parent functions and checkpoints into a separate
directory. It uses about 35 GiB of intermediate files.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_product.py"
bash "$d/reproduce_product.sh" runs/product_replay
```

The four `*_product.npz` archives contain seeds, digests, network weights
and loss histories, source and energy shifts, chosen pivots, complex
corrections, pole data, the first two peak solutions, five-group full
grids and solver diagnostics. The largest 64 weighted first-peak
defects per evaluation group for the frozen parent include coordinates
and weighted amplitudes and actions. The complete field caches and
candidate Gram matrices can be regenerated locally. Additional archives
hold the paired Be zero measurements, both dipole estimators, the
ground variation matrices and the direct solve comparisons. The
[audit script](audit_product.py) needs no GPU or raw row cache.
