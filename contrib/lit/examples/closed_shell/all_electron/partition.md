# Selecting radial and ionic channels by the equation residual

The shared solution starts from the [combined calculation](modes.md).
Both the original and adapted solutions are evaluated on fresh paired
samples at $\eta=0.003$ Ha. The grid covers 0.15 to 0.45 Ha for Be
and 0.05 to 0.40 Ha for axial LiH at 3 bohr, with a 0.25 mHa step.
Both targets have four electrons. A band above the first ionization
energy is included in each case.

![Be and LiH spectra, residuals, and paired changes by round](partition.png)

The top row shows the adapted norm $L=\|X\|^2$ with a shaded region
above the calculated threshold. The next two rows compare the
previous solution (dotted) and adaptive solution (solid). The
vertical lines on the Be continuum panel mark the previous
[absorption and transmission wavelengths](shells.md#experimental-structure-and-prediction-beyond-the-original-band).
The final row follows the fractional reduction of the squared
residual averaged over the respective grids. Error bars use
delete-one jackknife estimates over the eight test scrambles. The
seeds share parent checkpoints. Their spread measures only part of
the uncertainty.

## Which quantities are fitted

The inputs are the neutral, cation and dication neural checkpoints,
the previous NQS solution and the all-electron Hamiltonians. The
calculation needs no separately trained NES excited states. Some
earlier checkpoints used Hartree-Fock initialization. Independence
of the final answer from that basis remains to be tested. All
tabulated energies, oscillator strengths and finite CI curves enter
only the audit.

1. [Ionic readouts](ion_modes.py) combine the earlier scalar
   determinant readout $s$ and Cartesian polar readout $p$ with
   spin-resolved sums of radial and three-body factors $f$ and
   their first spatial moments $g$. The scalar sector includes
   $sf$ and $p\cdot g$, and the vector sector includes $pf$ and
   $sg$. Each includes the original neural columns. Its target
   energy is the fitted Rayleigh quotient of the old readout.
   [Mode relaxation](../../../src/jaqmc_contrib_lit/mode_fit.py)
   reduces the squared defect plus $(0.5\,\mathrm{Ha})^2$ times
   the squared change, preserving normalization. The three
   Cartesian components share a single fit. Four independent
   groups of 32,768 ionic configurations fit the coefficients
   and eight others test them (streams 503 and 509).
2. [Signed fields](partition_fields.py) omit one electron at a time.
   Write $y_i$ for the remaining coordinates and $q(y_i)$ for
   one ionic readout, including its permutation sign. In each
   product $q f(r_i)$ the Hamiltonian acts exactly as

$$
 (H-E_0)qf=f(H_{\rm ion}-E_{\rm ion})q+
 (E_{\rm ion}-E_0+V_i)qf-\tfrac12 q\nabla_i^2 f.
$$

Here $V_i$ contains the removed electron's Coulomb interactions
with the nuclei and remaining electrons. The [factorization](../../../src/jaqmc_contrib_lit/radial_channels.py)
uses disjoint coordinates, so all trial radial factors share the
same signed ionic evaluations and actions. There is no division by a
wavefunction. A direct neutral Laplacian gives an independent check.
The old response is also reconstructed with this factorization
and checked against its previous measurements.

3. [Trial groups](partition_solve.py) cross four radial windows with
   four ionic choices. The choices are the previous relaxed ion
   (open), its difference from the original cation (scalar1),
   the new scalar increment (scalar2), and the previous vector plus
   its increment as separate columns (polar). For the first three,
   Be uses the p harmonic and LiH uses all six axial harmonics
   through degree five. For each vector the contractions are its
   axial component and the axial component of the traceless
   quadratic coupling to the outgoing electron. Radial waves are

$$
 \frac{\sin(n\pi d/R)}{d}
 [1-(d/R)^8]_+^3\,[1-\exp(-(d/a)^4)],\qquad
 d=\sqrt{1+r^2}.
$$

The inner gate is unity for $a=0$. The triples $(a,R,n_{\max})$
are $(0,12,18)$, $(6,52,24)$, $(22,185,44)$ and
$(86,1.5R_{\rm ion},128)$ in bohr, indexed from zero.
$R_{\rm ion}$ is the previous radial box radius. Windows overlap.
The 16 groups contain 1,498 raw columns for Be or 4,708 for LiH.

4. [Shared selection](../../../src/jaqmc_contrib_lit/adaptive_defect.py)
   uses the previous eight angular groups (streams 467 and 469,
   32,768 configurations plus partners per group) as development
   data. The first four ordinary Grams determine all amplitudes.
   With $A=H-E_0$, $z=\omega+i\eta$ and a frozen response $X_0$,
   the fitting objective is

$$
 \|(A-z)(X_0+D a_z)-\Phi\|^2+
 \lambda^2\|D a_z\|^2,\qquad \lambda=0.5\ \mathrm{Ha}.
$$

Each group is screened in the regularized action metric at the
band center using a relative eigenvalue cutoff of $10^{-7}$ after
column normalization. The [residual pivots](../../../src/jaqmc_contrib_lit/defect.py)
propose up to eight real directions per group from the real and
imaginary gradients at even frequency indices. Each proposed change
has zero overlap with the source on the fit samples. At every round
each remaining group competes by a joint refit with all previously
accepted groups. On the **other four** development scrambles the
score is the mean of $1-\|R_{\rm new}\|^2/\|R_0\|^2$ without the
penalty, again on even indices. The algorithm selects the largest
positive minimum improvement over the previous round across the
ordinary and angularly projected scores. It stops after six groups
or when no candidate improves both scores. Complex amplitudes are
solved for every frequency. Odd indices share the same configurations.

5. Eight new independent scrambles (521 and rotation stream 523)
   each contain 16,384 configurations with one angular partner per
   configuration. The [audit](audit_partition.py) pools quadratic
   forms before taking ratios. Its full-equation relative residual
   is $\rho=\|(A-z)X-\Phi\|/\|\Phi\|$. The angular columns use
   $PX,P\Phi$. For the original source the squared numerator gains
   $\|\Phi\|^2-\|P\Phi\|^2$ and the denominator uses the original
   mass. Each spectrum uses the ordinary ground norm. Spatial
   contributions use the maximum electron distance from the
   nuclear charge center with boundaries 10, 40 and 150 bohr.

## Independent checks of the continuum

For an exact response of one self-adjoint Hamiltonian, $G_i=
\langle\Phi,X_i\rangle$ satisfies

$$
 \langle X_i,X_j\rangle=\frac{G_j-G_i^*}{z_j-z_i^*}.
$$

The audit compares both sides at separation $\omega_j-\omega_i=\eta$
using the magnitude of the difference divided by $\sqrt{L_i L_j}$,
then averages the ratios above threshold. At equal shifts the
identity reduces to the optical estimate $\mathrm{Im}\,G_i/\eta$.
The separate stationary estimate is

$$
 L_{\rm stat}=\frac{1}{\eta}\mathrm{Im}\left[
 2\Phi^T X-X^T(A-z)X\right].
$$

In a real representation the bilinear form uses no conjugation.
Expanding around the exact solution cancels the first-order error.
Finite quadrature can spoil symmetry and the estimate can become
negative. These checks are sensitive to different errors. Agreement
alone cannot guarantee that omitted channels have small strength.

## Interpreting a small or large improvement

Two additional tests separate limits of this expansion from coefficient
errors. The [proposal table](partition_limit.csv) compares the accepted
solution with two solves in the union of **all proposed directions**.
One uses the same penalty and the other minimizes the sampled squared
residual directly. The latter gives the largest possible fit improvement
in that particular linear correction space with the inherited source
constraint. This statement does not extend to all raw trial columns,
new neural parameters or unseen configurations. The probes are the
nearest grid points to the original two fitted poles and 33 evenly
spaced indices above threshold. The table includes the ordinary
tuning improvement and the RMS of $\|\delta X\|/\|X_0\|$.

For a pole $u_j$ with fitted energy $e_j$ and dipole $b_j$, define

$$
 T_j=\frac{b_j}{e_j-z}(A-e_j)u_j,\qquad
 R=(A-z)X-\Phi .
$$

The explicit term from $(A-z)b_j u_j/(e_j-z)$ is $b_j u_j+T_j$.
At the actual maxima of the adapted spectrum,
[direct field measurements](pole_defect.py) give both
$|\langle R,T_j\rangle|^2/(\|R\|^2\|T_j\|^2)$ and
$\|R-T_j\|/\|\Phi\|$ on each solution. The first is the fraction
of squared defect along this direction. The second subtracts the
specific pole error, including its coefficient. It is a diagnostic
of other terms and interference. Changing the pole in a physical
calculation would also change other terms. No such subtraction is
used to report the spectrum.

The ordinary Gram gives nonnegative residuals on every scramble.
Angular projections use signed cross products that can be negative
on single groups. The [band table](partition_bands.csv) counts these
occurrences. All signed estimates are retained. The audit checks
positivity of the pooled and leave-one-out estimates before
reporting a square root. Quoted uncertainties are standard errors
from resampling whole scrambles with the fitted functions fixed.

## External comparisons

[Be I energies](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
and [Fuhr and Wiese, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
give an independent partial curve. It sums
$f_j/(2 e_j |e_j-z|^2)$ for the eight singlet lines $2s^2$ to
$2s\,np$ with $n=2,\ldots,9$. The recommendations include
theoretical inputs and the high lines have lower accuracy grades.
Additional bound lines and the continuum add strength. Disagreement
with this partial spectrum is not a measurement of the full error.
The upper bound-state comparison covers 0.30 Ha through the tabulated
9p energy. The [line table](partition_lines.csv) records the two
explicit poles held fixed in this experiment. Their strengths
do not describe the actual maxima of the full response.

LiH comparisons use the [fixed-geometry reference](https://biblio.univ-annaba.dz/wp-content/uploads/2014/06/These-Finale-derniere.pdf#page=42)
for the first axial transition and the [T5 and Q5 finite CI
curves](channels.md) for the whole grid. The latter two disagree by
120.55% above threshold under the symmetric comparison. A percentage
difference from one of them cannot establish the absolute continuum
error. Relative differences use discrete L² norms divided by the
reference norm. For the two seeds the denominator is the norm of
their average.

## Results at 0.003 Ha

Numbers separated by a slash give seeds 3842 and 8453. The previous
solution has been **remeasured** on the new groups. In particular its
Be continuum residual for the first seed differs substantially from
the previous sample. All before-and-after comparisons use identical
configurations. Independent does not mean different ground-state
checkpoints.

The [isolated ion measurements](partition_ions.csv) show that the
new polar readout reduces the energy spread from 0.298 / 0.299 to
0.120 / 0.130 Ha in Be and from 0.455 / 0.457 to 0.240 / 0.265 Ha
in LiH. The scalar spreads improve less, from 0.061 / 0.068 to
0.059 / 0.062 Ha and from 0.056 / 0.055 to 0.055 / 0.050 Ha,
respectively.

### Be

The first two accepted groups on **both** seeds couple to the polar
ion in window 1 and the scalar1 increment in window 2. The full
[sequence](partition_steps.csv) reduces the projected squared
residual by 14.11% / 22.40% on average, with paired standard errors
of 4.63 / 2.21 percentage points. The ordinary reductions are
14.16% / 20.46%. One increase in the independent projected error
occurs in round four of the first seed. The procedure enforces
improvement only on the selection sample.

| Observable | Prior | Adaptive |
| --- | ---: | ---: |
| First maximum at 0.19400 Ha | 394,148 / 391,162 | 394,098 / 391,169 |
| Second maximum at 0.27425 Ha | 2,453 / 2,360 | 2,450 / 2,359 |
| First $\rho$ | 10.837 / 10.456 | 10.829 / 10.456 |
| Second $\rho$ | 0.838 / 0.845 | 0.835 / 0.852 |
| Mean $\rho$ above threshold | 1.398 / 1.974 | 1.110 / 1.119 |
| Area above threshold | 78.46 / 81.64 | 76.83 / 80.82 |
| Difference between seeds above threshold | 10.63% | 11.09% |

Both peak positions remain on the same grid points. The frozen
pole errors are +0.054 / +0.006 and −0.018 / +0.142 mHa. The
corresponding oscillator strength differences are +0.13% / −0.46%
and +2.63% / −0.88%. The first seed misses a 1% target on the
weak line. In the upper bound-state window the adapted spectra
differ from the eight-line partial curve by 19.63% / 15.95%.

Every one of the 431 above-threshold residual estimates decreases
for each seed. The changes in the mean are −0.289 ± 0.154 and
−0.855 ± 0.206. For the first seed 212 individual scramble-frequency
residual squares are negative before adaptation and 39 afterwards.
The unprojected mean on the same seed falls from 1.919 to 1.533
with a paired standard error of 0.052 on the change. The largest
[regional](partition_regions.csv) reduction above threshold occurs
at 40 to 150 bohr, 61% / 84% in mean projected squared defect.

The strongest continuum maxima are 0.38725 / 0.39100 Ha. At the
two experimental absorption and transmission pairs the LIT drops
71.4% / 75.0% and 41.4% / 33.1%, respectively. The average
cross-frequency mismatch above threshold changes from 2.62% / 2.05%
to 3.12% / 1.52%. The stationary estimate differs in L² norm from
the adapted continuum by 28.5% / 6.9%. These spreads preclude a
precision claim about continuum heights. The [peak inventory](partition_peaks.csv)
lists local maxima with at least 1% prominence relative to their
height. The detailed structure depends on the seed.

At the first maximum, the [pole error direction](partition_poles.csv)
accounts for 80.9% / 75.5% of the projected squared defect.
Subtracting its explicit term leaves relative residuals 5.11 / 5.76.
At the nearest grid point to the first fitted energy, allowing all
128 candidate directions and dropping the penalty removes only
1.56% / 5.30% of the **ordinary fit** squared defect. In the
above-threshold probes the same operation removes 53.7% / 69.3%
but changes the response vector by 49.5% / 54.8% RMS. Such changes
would need a separate physical check.

### LiH

Both seeds start with the earlier scalar correction at large
distances, in window 2 / 3. The average projected squared residual
falls by 10.75% / 4.90% across the complete grid. Above threshold
311 / 310 out of 415 estimates improve. The changes in mean
relative residual are −0.360 ± 0.107 and −0.176 ± 0.025.

| Observable | Prior | Adaptive |
| --- | ---: | ---: |
| First maximum at 0.13375 / 0.13350 Ha | 93,521 / 96,772 | 93,432 / 96,241 |
| Second maximum at 0.21850 / 0.21825 Ha | 18,322 / 19,735 | 18,305 / 19,586 |
| First $\rho$ | 4.983 / 5.205 | 4.985 / 5.205 |
| Second $\rho$ | 2.622 / 2.558 | 2.579 / 2.553 |
| Mean $\rho$ above threshold | 3.693 / 2.970 | 3.332 / 2.794 |
| Difference between seeds across the grid | 8.48% | 8.35% |
| Difference between seeds above threshold | 9.86% | 10.07% |

A third distinct peak appears at 0.23825 / 0.23775 Ha with
heights 29,745 / 30,599. Above threshold, one seed gives its
largest sampled value at the lower edge, 0.29650 Ha. The other
gives a maximum at 0.33625 Ha. The difference is a failure of
reproducibility of the dominant feature. The above-threshold
areas are 581 / 557. The cross-frequency mismatch increases
from 0.55% / 1.32% to 0.61% / 2.16%. The T5 and Q5 differences
are 34.42% / 36.33% and 35.64% / 40.08% across the grid.
Above threshold they are 81.30% / 81.91% and 77.14% / 79.32%.

The first pole accounts for 88.4% / 88.3% of the projected squared
defect in the direction test. Removing its explicit error leaves
$\rho=1.75$ / $1.85$. Freeing all 128 proposed coefficients without
a penalty can remove only 2.66% / 3.95% of the ordinary fitting
defect squared at the nearest shift. On the second seed this
increases the ordinary tuning defect squared by 3.43%.

### What is still missing

The [two-seed comparisons](partition_seeds.csv) show that a smaller
residual in the exterior can coexist with poor agreement on the
continuum maxima. Even the smaller of the two Be continuum
residuals exceeds unity. For a self-adjoint Hamiltonian with the
same energy origin and source, the solution error divided by
the computed norm is bounded by $\|R\|/(\eta\|X\|)$. On the
above-threshold grid, applying this estimate to stacked responses
gives factors of 24 to 26 for both systems. These measurements do
not certify the requested accuracy.

The next variations should target the full many-electron pole
defects and the response left after removing their explicit
contributions. The two should be measured together to preserve
interference. Continuum changes also need stable weights and
cross-frequency consistency, with new samples for future tests.
No absolute continuum calibration, arbitrary-geometry calculation
or scaling result at fixed accuracy follows from these two systems.

## Reproduction and cost

The [spectrum table](partition_spectra.csv) contains both solutions
at all 5,204 system, seed and frequency combinations. The
[archive](results) contains compact ionic fits, channel proposals,
reduced fitting and tuning quadratics, complex amplitudes, timing,
sampling digests and independent per-group measurements. From
the repository root, the first two commands replay the audit and
plot using these files. The plot requires Matplotlib.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_partition.py" --out /tmp/lit_partition
python "$d/plot_partition.py" --output /tmp/lit_partition/partition.png
bash "$d/reproduce_partition.sh" runs/partition_replay
```

The [full replay](reproduce_partition.sh) regenerates the development
pairs by default. An optional second argument can point to the
`pairs` directory of the [mode calculation](reproduce_modes.sh)
to reuse them. The new coordinate and derivative caches take
4.6 GiB for the independent pairs and 3.2 GiB for the ionic
increments. They can be regenerated from the archived checkpoints
and seeds.

The [timings](partition_cost.csv) cover the new work with the
development pairs cached. One A100 measured the independent
neutral pairs, the ion fits and the ionic increments in about
138 to 149, 30 to 33 and 71 to 82 seconds per run, respectively.
The solve includes both CPU linear algebra and accelerator work.
The separate CPU pole check takes 21 to 42 seconds. Timings exclude
the parent models, failed attempts and the independent CPU replay.
Forming the full LiH fitting Gram initially exhausted device memory.
Accumulating 4,096 rows at a time keeps the large matrix on device
without materializing the complete design. At $N$ configurations
and $M$ columns this requires $O(NM^2)$ work and $O(M^2+4096M)$
storage for that product. A reduced solve of width $k$ costs
$O(k^3)$ per shift and candidate. Selection uses the same limit
of 48 additional real directions in all four runs.

Slurm elapsed times for the four successful single-card jobs were
2 min 19 s, 9 min 53 s, 5 min 20 s and 7 min 35 s, totaling
25 min 07 s. The initial memory failure used an additional
1 min 49 s. On the first Be seed a CPU run with the same samples
and a single unblocked fitting Gram chose identical groups and
pivots. The largest relative difference in the full-grid history
of squared norms and squared residuals against the final blocked
run was below $3.3\times 10^{-8}$.
