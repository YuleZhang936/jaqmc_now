# Local dipoles and independent transition measurements

At $\eta=0.003$ Ha, [new Be measurements](#independent-checks)
place both transitions within 1 and 3 mHa respectively on both seeds.
Three of the four oscillator strength estimates differ from their
recommended values by less than 1%. One second line differs by 1.15%.
These are point estimates for two bound lines. The full first-peak
equation residual is about 15 for Be and above 6 for LiH.
Neither system passes the whole-band test.

![Be errors, first-peak defects and full LiH spectra](local.png)

The colors identify seeds 3842 and 8453. Bars show one jackknife
standard error over eight evaluation scrambles. The green regions show
the original energy or strength tolerances. Fit points have no error
bars. All LiH spectra are for the molecular axis at 3 bohr.

## What the comparison isolates

The [previous study](product.md) identified two different problems.
Returning the dipole of the old response poles to the ground space
changed a weak Be transition substantially. The response itself still
had a large component of its Hamiltonian image outside the retained
span. This experiment varies the neutral and the response independently.

* **Neutral.** The [three frozen choices](product_source.py) start
  with the neutral in the trained product space (base), add the two
  previous functions $D u_1,D u_2$ (dipole), or additionally include
  their products with the trained correlations (products). Each
  choice gets its own normalization, dipole center and Rayleigh zero.
  The [source comparison](source_response.py) recomputes the full
  driven response for each choice.
* **Response.** The [parent](product_solve.py) includes the two
  previous imaginary peak responses times pooled radial and trained
  features. The [new solve](local_solve.py) retains the parent and
  either adds local scalar candidates or permits both scalar and
  directional candidates. The two extensions have equal retained
  rank budgets. The [complete table](local.csv) includes all nine
  combinations. Rows named base, dipole and products repeat the
  parent with the original, smaller moment matrices as a check.
* **Measurement.** The controlled rows repeat the dipole neutral and
  directional response with a different estimator for the two low
  transition amplitudes. This leaves the two pole vectors and energies
  unchanged. It reruns the constrained high-energy solve and remeasures
  the full equation at every frequency. The source in the equation
  stays fixed.

The source trials were [frozen before resampling](https://github.com/YuleZhang936/jaqmc_now/commit/f0af1f5).
The local extensions and control variates are exploratory, including
the choice to combine the dipole neutral with the directional response.
These choices followed inspection of some evaluation results.
[Fresh confirmation](#independent-checks) uses a separate stream.

The [field cache](product_fields.py) uses four independently scrambled
Sobol groups of 131,072 configurations for fitting (stream 353) and
eight more for evaluation (359) per seed and system. All variants
share the very same configurations within a seed. The hash records
are cumulative within each stream. The [audit](audit_local.py) checks
the group metadata and reconstructs the spectra, ratio estimates,
paired changes and errors. Error bars condition on the fitted functions
and peak indices. They exclude training, model selection, nonlinear
ratio bias and any systematic physical error. The seeds share the
underlying FermiNet checkpoints. No NES excited states or Gaussian
orbitals enter the response. Some checkpoints have Hartree-Fock
initialization, whose influence on final accuracy remains untested.

## Growing the shared space

For nucleus $A$ and ordered electrons $i\ne j$ the
[local layer](../../../src/jaqmc_contrib_lit/local_response.py) forms

$$
 F_{ijA}=\exp(-a Z_A r_{iA}-b Z_A r_{jA}-2c r_{ij}),
 \qquad a,b,c\in\{0,1/8,1/2,2\}.
$$

Like and unlike spins have separate sums. The scalar fields multiply
each old imaginary peak response by $\sum_{ij}F_{ijA}$. The
directional fields multiply the old neutral by
$\sum_{ij}(z_i-R_{A,z})F_{ijA}$. They can contribute on a node of
the old response. Removing duplicates gives 132 scalar and 123
directional candidates per nucleus for these four-electron systems.
The signed Laplacian includes cross derivatives and the derivative
of the local dipole factor. The [test](../../../tests/test_local_response.py)
compares it with direct differentiation including a node and near
electron and nuclear contacts.

Each of the parent and local stages performs two
[residual correction rounds](growth.md#adaptive-correction). Each round
selects four complex shifts on the fit grid by pivoting the projected
defect, giving priority to the first two predicted maxima. Real and
imaginary corrections add 16 directions in total per stage. The local
overlap cutoff is $10^{-7}$. The final ranks are 563 and 572 for Be,
944 and 962 for LiH. The [low-mode correction](../../../src/jaqmc_contrib_lit/band_fit.py)
precedes the high-energy constrained least squares solve with a limit
of 128 shared snapshots. No reference enters the shifts, training,
readout or peak search.

## Measuring weak lines

The control construction follows the idea of reducing Monte Carlo
variance with zero-integral functions in
[Assaraf and Caffarel (1999)](https://arxiv.org/abs/cond-mat/9911396).
Here the [controls](../../../src/jaqmc_contrib_lit/divergence.py)
are total derivatives of signed products. Given previous neutral
and pole fields $v_0,v_1,v_2$, write $q_i=x_i-R_A$ and use

$$
 C_{jk}=\sum_i\nabla_i\cdot
 \left(v_jv_k\,b_i\,q_{iz}^{p}\,e^{-\alpha |q_i|}\right),
 \quad b_i\in\{\hat z,q_i\},\quad p=0,1 .
$$

The rates are $Z_A 2^m$ for $m=-4,\ldots,3$ with one zero-rate
family. Decay at infinity makes each integral vanish. The derivatives
act on the physical functions before quadrature weighting. This
avoids division by a wavefunction at a node. A [direct Jacobian
check](../../../tests/test_divergence.py) covers signed products and
nonuniform weights.

The [fit](dipole_controls.py) forms the linear variation of the
normalized old dipole $d=\mu/\sqrt{n_g n_u}$ from the five old
integrands $g^2,u_1^2,u_2^2,gDu_1,gDu_2$. For each line the
regression target is

$$
 \frac{gDu}{\sqrt{n_g n_u}}-
 \frac{d}{2}\left(\frac{g^2}{n_g}+\frac{u^2}{n_u}\right).
$$

The regression uses the weighted integrands, with a ridge of $10^{-5}$
after scaling each column by its root sum of squares. Signs orient
both old and current dipoles positively. For each fit group the
control coefficients come from the other three groups. The average
of these four integrated controls is subtracted from the fitted
dipole before computing $f=2E d^2$. Only this regression is
cross-fitted. The response space still uses all four groups.
For evaluation the coefficients use all four fit groups and the
integrals use the eight independent groups. The control integral
vanishes in the continuum limit. Finite-sample normalization and
squaring can introduce bias.

## Be line checks

The [NIST Be I levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
give 42565.35 and 60187.34 inverse centimeters. The rounded
[Fuhr and Wiese recommendations in Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
give strengths 1.38 and 0.00898 and include theoretical input.
The nonrelativistic fixed-nucleus model omits small experimental shifts.
The original study used 0.1 and 0.3 mHa in energy, 1% and 5% in
strength. The current comparison uses 1 and 3 mHa and about 1% for
both strengths, with priority on the full band including ionization.

| Seed | Line | Fit energy (Ha) | Fit error (mHa) | Fit strength | Fit error | Independent energy error (mHa) | Independent strength | Independent error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [3842](results/be_dipole_local.npz) | 1 | 0.193985 | +0.043 | 1.381690 | +0.12% | +0.010 ± 0.146 | 1.380626 ± 0.001262 | +0.05% |
| | 2 | 0.274127 | −0.107 | 0.009204 | +2.50% | −0.090 ± 0.146 | 0.009065 ± 0.000054 | +0.94% |
| [8453](results/be_repeat_dipole_local.npz) | 1 | 0.193947 | +0.005 | 1.373544 | −0.47% | −0.270 ± 0.172 | 1.372043 ± 0.001410 | −0.58% |
| | 2 | 0.274396 | +0.162 | 0.008885 | −1.06% | −0.329 ± 0.179 | 0.009000 ± 0.000066 | +0.22% |

The independent energies remeasure both Rayleigh quotients with the
same scramble omitted in each jackknife replicate. Replacing only the
base energy by its [independent earlier measurement](product.md#be-predictions-and-the-energy-zero)
and retaining the paired ground change gives errors of −0.004 ± 0.104
and −0.104 ± 0.132 mHa for 3842, then −0.018 ± 0.130 and
−0.077 ± 0.107 mHa for 8453. This sensitivity test combines independent
variances in quadrature and leaves the plotted spectra unchanged.

With the directional response held as the common method, the weak
line is highly sensitive to the neutral. The following are relative
strength errors on the evaluation groups. The last column gives
absolute standard errors in the same order as the two estimates.

| Seed | Neutral | Direct | Controlled | Direct → controlled SE |
|---|---|---:|---:|---:|
| 3842 | Base | +26.01% | +26.43% | 0.000273 → 0.000059 |
| | Two dipoles | +0.56% | +0.94% | 0.000245 → 0.000054 |
| | Plus products | +6.55% | +6.95% | 0.000251 → 0.000054 |
| 8453 | Base | +24.93% | +21.24% | 0.000291 → 0.000070 |
| | Two dipoles | +3.57% | +0.22% | 0.000265 → 0.000066 |
| | Plus products | +6.47% | +3.07% | 0.000270 → 0.000073 |

## Full equation and spectral errors

Grid maxima have prominence at least 10. The grids have a spacing
of 0.00025 Ha over 0.15 to 0.45 Ha for Be and 0.05 to 0.40 Ha
for LiH. Heights are $\|X\|^2$ at those grid points. They include
neighboring transitions and cannot be identified with individual
oscillator strengths. The full residual is
$\rho=\|(H-E_0-\omega-i\eta)X-\Phi\|/\|\Phi\|$.

| System and seed | First (Ha / height) | First residual, parent → controlled | Paired change | Second (Ha / height) | Second residual |
|---|---:|---:|---:|---:|---:|
| Be 3842 | 0.19400 / 398,357 | 16.205 → 15.202 | −1.002 ± 0.032 | 0.27400 / 2,433 | 1.247 |
| Be 8453 | 0.19400 / 391,002 | 16.523 → 14.766 | −1.757 ± 0.083 | 0.27425 / 2,341 | 1.195 |
| [LiH 3842](results/lih_polar_dipole_local.npz) | 0.13375 / 92,004 | 7.049 → 6.464 | −0.585 ± 0.039 | 0.21850 / 18,200 | 3.208 |
| [LiH 8453](results/lih_polar_repeat_dipole_local.npz) | 0.13350 / 96,222 | 7.454 → 6.765 | −0.690 ± 0.029 | 0.21825 / 19,267 | 3.389 |

The parent uses the same dipole neutral. Changes compare each model
at its own first grid maximum. With $P$ the orthogonal projector on
the retained space in the pooled evaluation metric, the inside and
outside components add in quadrature. Since the source belongs to
that space, the latter is $\|(1-P)HX\|/\|\Phi\|$. The retrospective
minimum lets the solver see the evaluation matrices. It uses the
[earlier fixed intensity tests](joint.md) of at least 369,526 at
0.193942 Ha for Be or 103,192 within 2% at 0.131 Ha for LiH.
The prescribed intensities and frequencies differ from the grid
maxima. This is an optimistic diagnostic of each sampled space.

| System and seed | First pole spread (Ha) | Inside | Outside | Retrospective minimum | Best band ratio |
|---|---:|---:|---:|---:|---:|
| Be 3842 | 0.04876 | 4.82 | 14.42 | 13.98 | 15.59 |
| Be 8453 | 0.04752 | 4.32 | 14.12 | 14.15 | 15.54 |
| LiH 3842 | 0.03876 | 1.85 | 6.19 | 6.71 | 12.92 |
| LiH 8453 | 0.03987 | 1.95 | 6.48 | 6.87 | 13.30 |

The best band ratio is the minimum of $\|R\|/(\eta\|X\|)$ over
all frequencies, with $R$ the unnormalized equation defect. The
[sufficient test](growth.md) for a relative norm-squared error of at
most 2% with the same operator and source requires this ratio to be
at most $1-1/\sqrt{1.02}\simeq 0.00985$. No frequency passes.
This does not lower-bound the actual spectral error.

The LiH comparison uses 351 shared frequencies with the
[finite frozen-core CI control](../nes_molecules/lih_reference.csv).
The L² difference divides by the CI norm in each interval. The model
threshold is 0.296304 Ha. Mean and maximum use pointwise absolute
relative differences. The finite control has core and continuum
discretization errors, particularly above threshold.

| Seed and model | L² all | L² below | L² above | Mean | Max | Within 2% |
|---|---:|---:|---:|---:|---:|---:|
| 3842 parent | 67.20% | 61.84% | 104.72% | 178.67% | 1,287.28% | 19 |
| 3842 controlled | 66.89% | 60.96% | 107.48% | 190.65% | 1,314.37% | 22 |
| 8453 parent | 66.34% | 60.08% | 108.58% | 230.08% | 2,270.93% | 9 |
| 8453 controlled | 65.66% | 59.24% | 108.59% | 218.27% | 1,971.91% | 5 |

## Independent checks

The [symmetry experiment](symmetry.py) uses the earlier products
neutral and directional response on a separate stream 373. It takes
eight groups of 32,768 configurations and differentiates the complete
wavefunctions at four images of each configuration. Exchanging the
equal spin blocks and rotating every electron by a half-turn about
the nuclear axis both commute with this Hamiltonian and axial dipole.
The [audit](audit_symmetry.py) checks that all four parity sectors sum
to the orbit-averaged Gram matrix. It projects the source and solution
together at the frozen energy and frequencies. Even spin reversal
still allows higher even spins. Axial half-turn invariance leaves
other angular components.

| Be seed | First residual | Even under spin exchange | Even under half-turn | Both | Squared defect removed | Squared response removed |
|---|---:|---:|---:|---:|---:|---:|
| [3842](results/be_symmetry.npz) | 15.080 | 14.790 | 13.386 | 13.217 | 23.19% | 0.00361% |
| [8453](results/be_repeat_symmetry.npz) | 14.903 | 14.644 | 13.427 | 13.271 | 20.71% | 0.00035% |

The last two fractions refer to the joint projection. The first
residual changes by −1.863 ± 0.014 and −1.632 ± 0.031. The second
residual falls to 1.072 and 1.077. The [per-peak table](symmetry.csv)
contains all four projections. These two symmetries remove substantial
error while leaving most of the defect in the even sector.
Projection alone falls short of the first goal of 1 and the final
goal of 0.01. Applying the same check to LiH lowers the first residual from
6.521 to 5.678 for [3842](results/lih_polar_symmetry.npz) and from
6.728 to 5.866 for [8453](results/lih_polar_repeat_symmetry.npz).
The paired decreases are 0.843 ± 0.014 and 0.861 ± 0.017. The joint
projection removes 24.20% and 23.99% of the first squared defect
while removing 0.00059% and 0.00066% of the squared response.
The second residual decreases from 3.183 to 2.788 and 3.303 to 2.930.
The four symmetry runs took 18 min 17 s on one A100.

The [confirmation run](confirmation.py) freezes the two-dipole
controlled Be solutions before opening stream 379. Each seed gets
16 new scrambles of 131,072 configurations with four diffuse branches,
contact sampling and spectator probability 0.1. The proposal and
sample counts differ from the initial evaluation. The [analysis](audit_confirmation.py)
uses pooled unnormalized Grams and a common norm for the previous
anchors. It recomputes both Rayleigh quotients, the direct and
controlled strengths, both fixed grid heights and both equation
residuals. The 64 largest weighted first-peak residual rows per group
are retained for diagnosis. The following table uses stream 379 only. The
independent run took 17 min 10 s on one A100.

| Seed | Line | Gap (Ha) | Error (mHa) | Direct strength | Controlled strength | Controlled error | Height | Full residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [3842](results/be_confirmation.npz) | 1 | 0.193860 | −0.082 ± 0.090 | 1.38094 ± 0.00154 | 1.38019 ± 0.00061 | +0.014% | 398,193 ± 291 | 15.256 ± 0.027 |
| | 2 | 0.274102 | −0.132 ± 0.067 | 0.009127 ± 0.000100 | 0.009083 ± 0.000020 | +1.146% | 2,437 ± 2 | 1.271 ± 0.006 |
| [8453](results/be_repeat_confirmation.npz) | 1 | 0.193719 | −0.223 ± 0.073 | 1.37197 ± 0.00155 | 1.37239 ± 0.00049 | −0.552% | 391,969 ± 299 | 14.880 ± 0.037 |
| | 2 | 0.273912 | −0.321 ± 0.075 | 0.008847 ± 0.000080 | 0.008971 ± 0.000025 | −0.105% | 2,348 ± 2 | 1.203 ± 0.003 |

Heights refer to the frozen fitted maxima. The energy column uses
new Rayleigh quotients. Both gaps of 8453 exceed the original energy
tolerances. All four gaps meet the current tolerances. The second
strength at 3842 has an estimated relative standard error of 0.22%.
The largest 64 rows per scramble account for 7.04% and 8.71% of
the first squared defect. Truncating these rows would leave most
of the error and would bias the measurement.

For normalized pole $u$ let $b=(A-\langle A\rangle_u)u$ and let
$R=(A-z)X-\Phi$ be the complete equation defect. The normalized
overlap $|\langle b,R\rangle|/(\|b\|\|R\|)$ is 0.99557 and 0.99734
for the first pole and 0.82741 and 0.86028 for the second. The first
defect is almost parallel to the pole error on independent samples.

### Continuous axial projection

The [orbit sampler](orbit_fields.py) pairs each draw with an independent
uniform axial rotation, optional reflection and optional spin reversal.
The proposal is invariant for these two on-axis systems with equal spin
populations. For $P=\mathbb E_g U_g$, Haar invariance gives
$\langle Y,PY\rangle=\|PY\|^2$. The [audit](audit_orbit.py)
estimates this quantity from the cross product of the two signed images.
Squaring their average would retain half the unwanted component.
The estimate can be indefinite at finite sample size. The calculation
takes no square root until after pooling.

Eight scrambles of 32,768 pairs per seed on stream 389 measure
the frozen controlled solutions. Two pilot scrambles on stream 383
are excluded. All ten groups per seed and system took 13 min 55 s
on one A100. These are projections of the same responses and sources,
with no refit of the pole positions.

| System and seed | First residual | Projected | Paired change | Squared defect removed | Squared response removed | Second projected |
|---|---:|---:|---:|---:|---:|---:|
| [Be 3842](results/be_orbit.npz) | 15.208 | 12.674 | −2.534 ± 0.024 | 30.56% | 0.00378% | 1.063 |
| [Be 8453](results/be_repeat_orbit.npz) | 14.868 | 12.650 | −2.218 ± 0.020 | 27.62% | 0.00044% | 0.989 |
| [LiH 3842](results/lih_polar_orbit.npz) | 6.479 | 5.351 | −1.129 ± 0.015 | 31.82% | 0.00076% | 2.743 |
| [LiH 8453](results/lih_polar_repeat_orbit.npz) | 6.817 | 5.692 | −1.125 ± 0.013 | 30.30% | 0.00083% | 2.914 |

Keeping the original source adds $\|(1-P)\Phi\|^2$ to the squared
projected defect and restores the original source norm in the denominator.
This changes each projected residual by less than 0.001. Most of the
defect persists within the selected symmetry sector.

## Cost and reproduction

Caching all four sets of 12 groups took 30 min 12 s on one A100
40 GB including setup and I/O. The times below are wall seconds
from the archived runs. Moment formation used two BLAS threads,
the other CPU steps used one. Different jobs overlapped. The solve
column includes the parent, the scalar and directional extensions,
the controlled readout and the evaluation diagnostics for the dipole
neutral. Only the last column times the controlled high-energy solver.
There were no direct fallback solves.

| System and seed | Local moments | Divergence fit and measurement | Solve and checks | Shared snapshots / seconds |
|---|---:|---:|---:|---:|
| Be 3842 | 348 | 36 | 47 | 60 / 4.84 |
| Be 8453 | 371 | 27 | 41 | 60 / 2.15 |
| LiH 3842 | 649 | 52 | 111 | 83 / 7.29 |
| LiH 8453 | 635 | 74 | 120 | 84 / 7.53 |

Earlier checkpoint training, source-only controls, additional neutral
variants and independent repeats have separate costs. The local
features sum over ordered pairs for each nucleus. At fixed feature
counts this takes quadratic work in electron number per nucleus.
Dense moment storage and factorization scale quadratically and
cubically with dimension respectively. Both systems have four
electrons. The ranks and sample counts needed at fixed physical
accuracy are unknown.

From the repository root with LIT and Matplotlib installed, the
following commands use the archived reductions without a GPU.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_local.py" --csv /tmp/lit_local.csv
python "$d/plot_local.py" --table /tmp/lit_local.csv --output /tmp/lit_local.png
python "$d/audit_symmetry.py" be be_repeat lih_polar lih_polar_repeat
python "$d/audit_confirmation.py"
python "$d/audit_orbit.py"
```

The following commands rebuild the field cache, three source fits,
local growth, estimator controls and independent checks from the
frozen neural checkpoints and archived previous solutions. The local
replay needs about 100 GiB of intermediate storage. Separate checks
can also run directly on the archived solutions by omitting the
second directory argument.

```bash
bash "$d/reproduce_local.sh" runs/local_replay
bash "$d/reproduce_symmetry.sh" runs/symmetry runs/local_replay
bash "$d/reproduce_confirmation.sh" runs/confirmation runs/local_replay
bash "$d/reproduce_orbit.sh" runs/orbit_replay
```

The [results directory](results) stores the source responses,
local solutions for each neutral, raw fitting Grams for the
divergence regression, integrated controls, per-group curves,
pole moments, complex peak coefficients and sampled residual
diagnostics. The uncompressed field cache and large candidate
matrices are regenerated during replay.
