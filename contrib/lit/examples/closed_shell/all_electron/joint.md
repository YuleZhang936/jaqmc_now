# Correcting the source and the response together

**The first Be peak still fails the full equation test by a large margin.**
Changing the neutral function reduces the second oscillator strength
discrepancy. Hidden ionic variations reduce the full equation residual
at both peaks in both systems. A separate low-band diagonalization
moves the first Be transition closer to experiment but leaves the
second transition seed-sensitive. The results below keep these effects
separate.

![Residuals over the full band and independent spectral checks](joint.png)

## Matched calculation

The starting point is the [four-round response](growth.md), with
its 32 corrections kept as fixed functions. Independent seeds 3842
and 8453 change the parent active functions, scalar variations and
integration scrambles. Both runs use the same trained neutral,
cation and dication checkpoints for each system. The response uses
real-space Hamiltonian derivatives, with no NES excited states or
Gaussian response basis. Some checkpoints use HF pretraining. The
tests leave sensitivity to initialization and accuracy at larger
electron counts open.

The two factors in this experiment are as follows.

* **Source.** The scalar projected correction from the
  [neutral experiment](growth.md#two-ground-corrections-on-fresh-samples)
  gives a new normalized $g$ and a fitted Rayleigh energy $E_0$.
  The Be calculation uses the archived 20k anchor and the earlier 5k
  anchor. LiH uses its existing neutral for both anchors. Overlap
  truncation removes the duplicate. The two LiH runs retain 471 and
  469 scalar corrections. Their independent ground energy standard
  deviations fall from 0.1253 and 0.1221 Ha to 0.0832 and 0.0833 Ha.
  These values are separate from the driven residual.
* **Response.** For each ion, automatic differentiation of the
  signed FermiNet amplitude supplies 304 hidden bias derivatives
  across the single and pair streams. Each multiplies two frozen
  active factors before antisymmetrization. The resulting 1,216
  [trial functions](../../../src/jaqmc_contrib_lit/correction_fields.py)
  vary the ionic shape to first order. Network weights remain frozen.
  Two rounds of [residual growth](growth.md#adaptive-correction) select
  four shifts each using the fit alone, adding 16 real directions.
  The two lowest computed maxima receive priority. The remaining
  pivots cover the band.

For each seed two scrambled Sobol groups of 131,072 configurations
reproduce the earlier response fit. The neutral fit uses separate
groups of the same size. Both source choices and the response
variations share a [single measurement](joint_fields.py). Define
$A=H-E_0$ and $\Phi=(d_0-\sum_i z_i)g$ for the axial center $d_0$.
The change in $d_0$ uses the paired difference of the two fit
expectations. The [solver](joint_response.py) applies this linear
combination to both the fields and their actions, normalizing by
the corresponding ground norm within each group. For
$\Delta=E_{0,\mathrm{old}}-E_{0,\mathrm{new}}$ the action moments change by

$$
 T'=T+\Delta S,\qquad K'=K+\Delta(T+T^\mathsf T)+\Delta^2 S .
$$

Here $S=B^\mathsf T B$, $T=B^\mathsf T AB$ and
$K=(AB)^\mathsf T AB$ in weighted row coordinates before shifting.
The fit uses both sampled orders of the cross term. The revised
source replaces the protected dipole column. The earlier compressed
corrections retain their original spatial shapes. The parent with
the old source reproduces the earlier fitted poles and curve.

The four combinations are parent, hidden variations only, source
only, and joint. Each uses the action-ordered Ritz estimate followed
by constrained high-energy least squares. An additional sensitivity
test labeled low projection symmetrizes the sampled Hamiltonian within
the joint low-energy span below the top of the band and diagonalizes
that block again. The high complement is unchanged. The main
prediction throughout is the joint result. No empirical frequency
shift or intensity scaling enters any curve.

## Be transition and intensity checks

At $\eta=0.003$ Ha the targets are errors below 0.1 and 0.3 mHa
in the first two transition energies and below 1% and 5% in their
respective strengths. The two lowest fitted in-band poles are
compared with [NIST Be I levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
at 42565.35 and 60187.34 inverse centimeters. Length strengths
$f_j=2E_jd_j^2$ use the [Fuhr and Wiese recommendations, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
of 1.38 and 0.00898 as the comparison values. These are rounded
recommendations with theoretical input. The levels include physical
effects beyond the fixed-nucleus nonrelativistic calculation.

| Seed | Calculation | First error mHa | Second error mHa | First strength / error | Second strength / error |
|---|---|---:|---:|---:|---:|
| 3842 | Parent | −1.060 | −1.117 | 1.34562 / −2.49% | 0.014619 / +62.79% |
| | Hidden only | −1.487 | −1.224 | 1.34263 / −2.71% | 0.014273 / +58.94% |
| | Source only | −0.778 | −0.834 | 1.35150 / −2.06% | 0.011231 / +25.06% |
| | Joint | −1.202 | −0.928 | 1.34846 / −2.29% | 0.010909 / +21.48% |
| | Low projection | −0.253 | +0.009 | 1.35381 / −1.90% | 0.011584 / +29.00% |
| 8453 | Parent | −0.752 | −2.416 | 1.34707 / −2.39% | 0.015872 / +76.75% |
| | Hidden only | −1.120 | −2.069 | 1.34457 / −2.57% | 0.015540 / +73.06% |
| | Source only | −0.688 | −2.352 | 1.35755 / −1.63% | 0.012665 / +41.04% |
| | Joint | −1.095 | −2.029 | 1.35471 / −1.83% | 0.012264 / +36.57% |
| | Low projection | −0.298 | −0.590 | 1.36058 / −1.41% | 0.011437 / +27.37% |

The joint Be poles are 0.192740 and 0.273306 Ha for seed 3842
and 0.192847 and 0.272205 Ha for seed 8453. The second low
projection pole passes the energy test for just one seed. No method
passes all four tests. Independent remeasurement of the joint
first pole gives Rayleigh energies of 0.194212 and 0.194065 Ha.
The corresponding energy standard deviations decrease from 127.4
and 117.4 mHa with source only to 84.8 and 78.4 mHa with the joint
calculation. Both spreads remain much larger than the 3 mHa width.

## Independent equation tests

Five new validation scrambles of 65,536 configurations each measure
every method within a seed on common coordinates. For $z=\omega+i\eta$
the reported residual $\rho$ divides the pooled RMS of
$R=(A-z)X-\Phi$ by the pooled RMS of $\Phi$. Each maximum below
uses its own grid position with prominence at least 10 and spacing
0.25 mHa. Heights are axial $\|X\|^2$ without an $\eta/\pi$ factor,
including neighboring lines and background.

| Run | First joint peak Ha / height | First residual parent → joint | Second joint peak Ha / height | Second residual parent → joint |
|---|---:|---:|---:|---:|
| [Be 3842](results/be_joint.npz) | 0.19275 / 391,178 | 25.676 → 18.898 | 0.27325 / 2,762 | 2.496 → 1.587 |
| [Be 8453](results/be_repeat_joint.npz) | 0.19275 / 391,969 | 26.682 → 18.811 | 0.27225 / 3,096 | 2.784 → 1.679 |
| [LiH 3842](results/lih_polar_joint.npz) | 0.13275 / 87,741 | 9.817 → 7.517 | 0.21725 / 18,561 | 5.450 → 4.371 |
| [LiH 8453](results/lih_polar_repeat_joint.npz) | 0.13250 / 89,324 | 10.347 → 7.925 | 0.21800 / 20,975 | 5.690 → 4.350 |

In Be the first residual with the revised source alone is 25.703
and 26.728. With the hidden derivatives alone it is 18.862 and
18.766. The revised source accounts for most of the weak-line
strength change. The extra directions account for most of the
residual improvement. The peak residuals with the low projection
are 19.330 and 1.940 for 3842 and 19.567 and 1.677 for 8453.

### What can change inside the available span

The [post-fit analysis](joint_limits.py) uses the complete validation
metric. For a basis $V$ of retained functions and the validation
orthogonal projector $P_V$ define

$$
 \rho_\parallel = \|P_V R\|/\|\Phi\|,\qquad
 \rho_\perp = \|(1-P_V) AX\|/\|\Phi\|.
$$

Since $X$ and $\Phi$ lie in the retained span,
$\rho^2=\rho_\parallel^2+\rho_\perp^2$. The first three numerical
columns below keep the predicted first-peak response fixed and
measure its residual in the grown space and in the space including
every retained trial function. The remaining columns allow arbitrary
new complex amplitudes in the specified space and minimize the
full residual under the [original intensity constraints](growth.md#what-the-candidates-buy).
For Be the frequency is 0.193942 Ha with strength at least 369,526.
For LiH it is 0.131 Ha with strength within 2% of 103,192.
These fixed tests use external values only after prediction. They
apply to the sampled matrices and the retained subspaces.

| Run | Inside | Outside | Outside all | Source only minimum | Joint minimum | All minimum (rank) |
|---|---:|---:|---:|---:|---:|---:|
| [Be 3842](results/be_limits.npz) | 7.798 | 17.214 | 16.172 | 24.035 | 17.651 | 15.898 (1,720) |
| [Be 8453](results/be_repeat_limits.npz) | 7.240 | 17.362 | 16.407 | 24.458 | 17.650 | 16.064 (1,729) |
| [LiH 3842](results/lih_polar_limits.npz) | 2.748 | 6.997 | 6.602 | 10.149 | 7.849 | 7.158 (2,112) |
| [LiH 8453](results/lih_polar_repeat_limits.npz) | 2.823 | 7.405 | 7.018 | 10.700 | 8.205 | 7.485 (2,130) |

The first Be peak carries 83% and 85% of its squared residual
outside the grown space. The full trial space still fails the
first milestone $\rho<1$ and the subsequent goal $\rho\le0.01$.
Changing the rule for extracting poles can move the line positions
while leaving this obstruction intact.

A further retrospective test allows 608 raw derivatives from only
one ionic network at a time. Each subset undergoes the same overlap
truncation. For the Be seeds the cation alone gives minima of
18.71 and 18.83, the dication alone 21.37 and 21.51.
For LiH the corresponding cation minima are 7.79 and 8.05 and
the dication minima 9.45 and 9.86. In all four runs the cation
gives the larger improvement. The two sets together improve further.
These are retrospective limits. New nonlinear directions still need
an independent test in both systems.

### A second direct test in real space

The [coordinate check](joint_regions.py) freezes both responses and
their peak frequencies for the revised source before and after
growth. It contracts the wavefunctions first and differentiates
them on another five scrambles of 65,536 configurations. It squares
the complex residual on each row. The archived moments of these
real and imaginary fields provide a second check on all bin totals.

The direct first-peak residuals decrease from 26.05 to 19.76
and from 26.85 to 18.66. Second-peak residuals decrease from
2.34 to 1.63 and from 2.52 to 1.69. For the first peak, the
fractions below are shares of the pooled squared norms after growth.
The radial regions can overlap.

| Seed | Region (bohr) | Response weight | Squared residual |
|---|---|---:|---:|
| [3842](results/be_regions.npz) | Closest electron to nucleus <0.025 | 0.20% | 12.67% |
| | Closest electron pair <0.25 | 8.6% | 36.2% |
| | Outermost electron ≥12 | 0.17% | 1.05% |
| [8453](results/be_repeat_regions.npz) | Closest electron to nucleus <0.025 | 0.19% | 12.39% |
| | Closest electron pair <0.25 | 8.7% | 41.2% |
| | Outermost electron ≥12 | 0.19% | 1.17% |

Before growth the innermost nuclear bin contributes 22.45% and
24.06% of the squared residual. Its share nearly halves. Considerable
errors remain away from contact. For example the first direct group
of seed 3842 has $\rho=23.08$ compared with 18.60–19.26 in the
other four groups. Configurations with all electrons at least 0.5
bohr from the nucleus contribute 243 to its $\rho^2$ compared
with 40–66 in the other groups. Separate one-dimensional bins cannot
identify a joint configuration or isolate a causal mechanism.

The two contact regions together account for at most 48.91% and
53.6% of the squared residual by the union bound. Even canceling the
residual exactly in both regions would leave $\rho\ge14.12$ and
$\rho\ge12.71$ if the source and all other residual rows stayed
unchanged. A global wavefunction update can change those other rows.

The largest contribution in the first group of seed 3842 comes
from one row with electron radii 2.338, 4.794, 2.229 and 0.688 bohr
and a minimum pair distance of 2.402 bohr. Its share of that group's
first-peak response norm squared is only 0.107%. Its share of squared
defect increases from 7.31% to 36.34% with the additional corrections.
The worst 64 rows per group together contribute 35.25% of the joint
squared defect over all five groups for this seed. These rows are
included at their original quadrature weights.
In seed 8453 the maximum single-row fraction within a group is 3.64%
and the top 64 per group contribute 27.40% overall. The difference
between seeds warrants testing broader sampling of configurations
with several displaced electrons. These observations alone cannot
distinguish inadequate sampling from a poor wavefunction on rare
configurations.

The next controlled test should compare explicit short-range
corrections with fresh nonlinear ionic variations at matched sample
budgets. The acceptance tests are a lower independent residual at
physical strength, stable line intensities and a lower whole-band
error. Concentrating only on the nuclear bin would leave most of
the measured squared defect untouched.

## LiH transfer and spectral coverage

The axial [frozen-core CI](../nes_molecules/lih_reference.csv) control
at 3.0 bohr has 351 exact grid matches. Each relative L² difference
divides the norm of the difference by the norm of the control on
the same subset. The split at 0.296304 Ha uses the original model's
ionization threshold for every method. The mean and maximum are
absolute pointwise relative differences. The finite CI calculation
has its own core and continuum discretization errors.

| Seed | Calculation | L² all | L² below | L² above | Mean | Max | Within 2% |
|---|---|---:|---:|---:|---:|---:|---:|
| 3842 | Parent | 59.79% | 52.57% | 105.54% | 192.11% | 1,670.57% | 19 |
| | Joint | 60.55% | 53.52% | 105.60% | 192.54% | 1,667.57% | 22 |
| | Low projection | 71.08% | 66.18% | 106.38% | 196.47% | 1,590.75% | 33 |
| 8453 | Parent | 54.52% | 47.10% | 100.06% | 206.99% | 1,490.34% | 14 |
| | Joint | 57.20% | 50.61% | 99.48% | 206.69% | 1,505.30% | 22 |
| | Low projection | 68.14% | 63.97% | 98.88% | 215.60% | 1,774.07% | 23 |

In both seeds the first two residuals fall but the relative L²
difference increases. Neither the direct grid heights nor their
changes establish agreement with CI across the band.

The unshifted full grids cover 1,201 points from 0.15 through 0.45 Ha
in Be and 1,401 points from 0.05 through 0.40 Ha in LiH.
For the fixed operator and source the [sufficient pointwise 2% test](growth.md)
requires $\|R\|/(\eta\|X\|)\le 1-1/\sqrt{1.02}$ using the computed
response in the denominator. No point passes in either
system. The smallest joint ratios are 19.94 and 19.99 for Be,
15.30 and 15.99 for LiH, against a sufficient threshold of 0.00985.
The response-normalized test is much more demanding than checking the
source-relative residual away from resonances.
This remains a sample diagnostic. A small numerical error in the
amplitudes of a projected problem alone cannot certify the physical
spectrum.

## Numerical accuracy and cost

The [band solver](../../../src/jaqmc_contrib_lit/band_fit.py) fixes
each low pole amplitude to $d_j/(E_j-z)$ and minimizes the complete
sampled residual over the high block. At fixed width the high normal
matrix $G=K-zT^\mathsf T-\bar zT+|z|^2 S$ is quadratic in frequency.
Write $P=L^{-\dagger}$ for the inverse adjoint Cholesky factor at the
right edge $\omega_m$, with $\delta=\omega_m-\omega\ge0$. Then

$$
 P^\dagger G P=I+\delta D+\delta^2 M,\qquad M\succeq0,\qquad
 \lambda_{\min}(P^\dagger G P)\ge\beta=1+\delta\lambda_{\min}(D).
$$

For $\beta>0$, $\|P\|\|r\|/(\beta\|c\|)$ bounds the relative
coefficient error in exact arithmetic, using the whitened normal
residual $r$ and the computed full Ritz vector $c$ as denominator.
The solver adds up to six separated worst shifts per round, reuses
their corrections across the grid and caps the shared dimension
at 64. A nonpositive bound on the minimum eigenvalue or a remaining
error bound above $10^{-7}$ triggers a direct solve. Direct solves
have zero truncation error by construction. Floating-point errors
remain possible.

Both solves first symmetrize the projected overlap and squared-action
Gram matrices, leaving $T$ unaltered. Roundoff in nearly dependent
columns can break the symmetry of the two Gram matrices. Taking
a triangular half in one solve and averaging both in the other
initially produced discrepancies as large
as $2.01\times10^{-8}$ even on direct fallback points in LiH. The
archive records the maximum entrywise asymmetry before correction.
The audit also checks that direct fallback points match within
$10^{-10}$ after the common treatment.

The low projection calculation also repeats the full constrained
solve independently at every frequency. The error column gives
the maximum difference in fit wavefunction norm relative to the
direct result. Timings cover the solve after forming the projected
matrices, with one CPU BLAS thread. Total time also includes loading,
both sources, growth, all five spectra, the direct comparison and
validation. It excludes the retrospective minimum search.

| Run | Direct fallbacks / grid | Band s | Direct s | Max relative difference | Total CPU stage s |
|---|---:|---:|---:|---:|---:|
| Be 3842 | 70 / 1,201 | 2.76 | 15.92 | 1.95e−8 | 88.8 |
| Be 8453 | 91 / 1,201 | 3.07 | 16.86 | 1.98e−8 | 92.1 |
| LiH 3842 | 676 / 1,401 | 25.31 | 56.19 | 1.58e−8 | 304.7 |
| LiH 8453 | 1,314 / 1,401 | 47.92 | 60.57 | 6.64e−9 | 351.5 |

The field builds used one A100 40 GB with eight CPU cores, running
the seeds sequentially. The Be measurement took 572 s using the
archived scalar fits. LiH took 734 s including both new scalar fits.
The extra independent Be coordinate check took 297 s. An earlier
pass before the Gram matrix change took 296 s on the same points.
The timings in the table use the final runs, which reuse the original
raw moments. The three earlier completed CPU comparisons and the
interrupted comparison on LiH seed 8453 are excluded.
The dense moment matrices have quadratic storage cost in the
number of candidates. Direct factorizations have cubic cost in the
high-block rank. These two four-electron systems cannot establish a
polynomial cost at fixed spectral accuracy with growing electron count.

## Reproduction

With the LIT package and Matplotlib installed, the first command after
the path assignment checks the archived results and rebuilds the figure.
The second regenerates the scalar fits, response measurements, solutions
and post-fit tests from the archived checkpoints and growth vectors.
The command writes about 3 GB of raw matrices under the output directory.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_joint.py"
bash "$d/reproduce_joint.sh" runs/joint_response
```

Each `*_joint.npz` stores the grid, energy zeros, center offsets,
pool digests, pivots, scores, complex corrections, poles, dipoles,
peak coefficients, group norms and squared defects, solver bounds
and timing data. The `*_limits.npz` archives hold the independent
pole moments, residual splits and fixed-strength feasibility tests.
The Be `*_regions.npz` archives contain the direct group moments,
bin edges and weighted sums for both peaks. Each group also stores
the 64 largest weighted first-peak defect contributions as electron
coordinates and weighted real fields and actions. The two LiH scalar
archives use the [same format](growth.md#reproduction-and-cost)
as Be. Full coordinate arrays and raw candidate matrices can be
regenerated from the recorded seeds and scripts.
