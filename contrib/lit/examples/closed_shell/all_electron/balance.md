# Fitting a common correction across a dipole spectrum

The fit uses the electronic Hamiltonian, the ground state, the dipole
and sampled electronic configurations. The reference lines, measured
absorption features and finite CI spectra enter only after solving.
These runs keep the [earlier neural response and ionic correction](tail.md)
fixed and fit an additive response. They need no NES excited states or
GTO response columns. The common ground checkpoints still have an
initialization history, so sensitivity to that choice remains untested.

![Be and axial LiH spectra with continuum detail and independent equation checks](balance.png)

The [5,204 grid values](balance_spectra.csv) cover 0.15 to 0.45 Ha
for Be and 0.05 to 0.40 Ha for axial LiH at 3 bohr. Both use a
0.25 mHa step and $\eta=0.003$ Ha. Shading starts at the computed
single ionization thresholds of 0.342345 and 0.296304 Ha. The Be
dashed curve uses eight transitions alone. The vertical lines mark
absorption and transmission features. Ribbons represent one standard
error from deleting one of eight validation groups at a time. They
exclude uncertainty in training. Paired entries below give response
seeds 3842 and 8453 in order, with one shared ground checkpoint per
system.

## What the coefficients fit

Write $A=H-E_0$, $z=\omega+i\eta$ and $\Phi$ for the centered
dipole acting on the ground state. The earlier response $X^0_z$
has residual $R^0_z=(A-z)X^0_z-\Phi$. At every frequency the same
real columns $B$ support a different complex correction $Ba_z$.
The [fit](balance_solve.py) minimizes

$$
 \|R^0_z+(A-z)Ba_z\|^2+\lambda^2\|Ba_z\|^2,\qquad
 \lambda=0.05\ {\rm Ha}.
$$

The exact equation with self-adjoint $A$ gives
$L(X)=\|X\|^2=O(X)=\operatorname{Im}\langle\Phi,X\rangle/\eta$.
For a trial solution, define $G(X)=L(X)-O(X)$. The primary
`balanced` solve requires $G(X^0+Ba)=G(X^0)$. This lets the response
intensity move while requiring that both estimates move by the same
amount on the fitting sample. A bias already present in the parent
can survive. The equation for the coefficients is

$$
 a^\dagger S a + 2\operatorname{Re}a^\dagger d + g=0,\quad
 S=B^T B,\quad d=B^T X^0-\frac{i}{2\eta} B^T\Phi .
$$

Here $g=0$ for the paired change and $g=G(X^0)$ for absolute equality.
The [solver](../../../src/jaqmc_contrib_lit/optical.py) factors $S$,
translates the constraint to a sphere, diagonalizes the residual
quadratic and solves a scalar equation for the multiplier on the
positive semidefinite branch. If the linear term vanishes in the
lowest eigenspace, the remaining length can lie in that space.
The [tests](../../../tests/test_optical.py) check this case, feasibility,
stationarity and global curvature against the original residual rows.
All intensities here are squared norms for a normalized ground state,
without a factor of $\eta/\pi$.

### The shared directions

The [field calculation](balance_fields.py) combines two families.

* [Signed neutral functions](../../../src/jaqmc_contrib_lit/exchange.py)
  sum over ordered opposite-spin pairs with alternating signs. A fixed
  exponential layer uses logarithms of bounded distances
  $t=r/(1+r)$ and their sums. Integer weights generate products of
  active electron distances to all nuclei, two spectator spin sums
  about a highest-charge site and six pair distances for four electrons.
  Each highest-charge site supplies a block. The common exponential
  contains nuclear and electron-pair contact terms. Additional decay
  uses $r-t$, with rates 0.55 and 1.1 for the active electrons
  distributed in proportion to nuclear charge, and $0.92 Z_{\max}$
  on the core. A second family assigns the core rate to the second
  active electron. The two degrees are 5 and 3 for a single nucleus,
  4 and 2 for multiple nuclei to limit the dense matrices. The axial
  coordinate multiplies the signed sum, with a scalar option as well
  for the molecule. These fixed weights give 3,289 and 3,822 columns.
* [Outgoing waves](tail_fields.py) multiply the improved ion by
  the two previous radial windows. The old ion plus its aligned
  increment gives the improved ion. Be uses 168 axial p waves and
  LiH uses 672 axial s through f waves. The Hamiltonian acts on the
  full product with the electron repulsion and nuclear attraction.

For candidate matrix $D$, the metric for selecting directions is
$[(A-\bar\omega)D]^T[(A-\bar\omega)D]+\lambda^2D^TD$
at the grid midpoint. An extra estimate of the first term on compact
columns only comes from two independent scrambled Sobol groups of
65,536 points each on stream 743. Each electron independently draws
from an equal mixture of core and diffuse exponential densities.
The core rate is $1.84 Z$ with site weights proportional to $Z^2$,
the diffuse rate is 1.1 with uniform sites. Importance weights use
the full mixture. This term affects selection only.

Before normalizing the metric, the solver removes diagonals no
larger than machine epsilon times the largest diagonal. In these
four-electron systems exchanging the second active electron with
its same-spin spectator reverses the sign. When both nuclear
weights and the pair weights are invariant, the alternating sum
vanishes identically. Normalizing this roundoff in a preliminary
calculation produced coefficients above $10^{17}$ and hardware
dependence in the squared residual. The [audit](audit_balance.py)
independently permutes the exponent vectors and checks that exactly
these columns have zero weights in all three spaces. There are 50
such columns in Be and 48 in LiH. The remaining metric gets a
$10^{-7}$ diagonal shift after normalization to unit diagonal.

Selection starts with the dipole direction in this metric. Each of
four rounds adds 12 directions by pivoted QR on real and imaginary
parts of the preconditioned negative Lagrangian gradient divided
by $\|R_z^0\|$, after removing previous directions. Candidate
frequencies are even grid indices sampled across the full band,
above threshold and near the two earlier poles. The nested counts
are 13, 25, 37 and 49. Odd frequencies have their own fitted
coefficients and share the sampling data.

### Separation of samples

A [development experiment](balance_pilot.py) uses two Be groups from
stream 701 with no extra metric. The first group supplies directions
and coefficients. The second compares transfer of both with a new
fit of the coefficients. The [ridge sweep](balance_pilot.csv) sets
the diagonal shift from the second group's refit gain. This comparison
measures sensitivity to reusing the same observations. The refit
score on the second group is in sample.

Each production stream has eight groups of 16,384 configurations
with angular partners per seed. The ordinary estimate averages the
two members. The angular estimate takes their weighted cross product
to project onto the target symmetry. Both evaluate the full Coulomb
equation, including residual components outside the shared span.

| Stream | Role |
| --- | --- |
| 701 | All eight groups of the previous test become direction selection data |
| 743 | Two extra compact samples for the selection metric only |
| 673 | [Refit](balance_refit.py) the 49 complex coefficients at each frequency on different draws, reused from the earlier parent fit |
| 727 | [Test](balance_validate.py) all frozen models on new coordinates with rotations from 729 |

The [audit](audit_balance.py) verifies 26 distinct group hashes per
seed, the earlier parent on both reused streams, the optical constraints
and the fit stationarity conditions. It checks curvature every 128
grid points. The first validation group also checks nine frequencies
for every model by applying the residual directly to the rows.
The validation estimates condition on the complete fitted solution.
The reuse of stream 673 means the two stages have a shared history.

## Independent equation checks

Let $\rho=\|(A-z)X-\Phi\|/\|\Phi\|$. Gains below average
$100(1-\rho^2/\rho_0^2)$ over frequencies. The baseline is the
previous ionic correction measured on the **same fresh data**.
A gain of 10% in this measure leaves most of the error in place.
The headline estimates use angular projection. The
[band table](balance_bands.csv) includes ordinary checks, separate
odd frequencies, ratios of sums and comparison curves.

| Reduction in squared residual | Be | LiH |
| --- | ---: | ---: |
| Same data for directions and coefficients | 13.09% / 12.66% | 6.81% / 4.41% |
| With refit, 13 directions | 11.78% / 10.77% | 7.68% / 7.16% |
| With refit, 25 directions | 13.62% / 12.85% | 9.13% / 8.56% |
| With refit, 37 directions | 14.06% / 13.30% | 9.73% / 9.11% |
| With refit, 49 directions | 14.14 ± 1.05% / 13.46 ± 0.91% | 9.80 ± 0.87% / 9.38 ± 0.56% |
| Compact only, 49 | 13.14% / 12.79% | 5.54% / 6.72% |
| Without extra metric, 49 | 14.58% / 14.35% | 9.70% / 9.32% |
| Unpenalized and unconstrained, 49 | 14.49% / 13.66% | 10.27% / 9.81% |
| With refit, 49, above threshold | 6.59 ± 0.45% / 2.13 ± 1.40% | 5.71 ± 0.81% / 6.32 ± 0.13% |

Coefficient refitting helps on all four full grids, especially on LiH.
The extra metric shows no uniform benefit. In the single-group Be
pilot the selected ridge yielded a gain of 34.14% on its selection
group, a **loss of 59.93%** when carried to the next group and a
5.05% gain after fitting coefficients there. Eight groups reduce the
size of this effect. The second Be seed still has 145 continuum
frequencies with higher squared residual and improves by only 0.39%
when summing the errors over the continuum before taking the ratio.

### What the optical constraint protects

The [optical table](balance_optical.csv) includes the result of
omitting each constraint or penalty separately. The first three rows
below measure $100\|G\|_2/\|L\|_2$ over the full grid. The last
measures $100\|G-G_0\|_2/\|L_0\|_2$ on new data.

| Discrepancy | Be | LiH |
| --- | ---: | ---: |
| Parent | 0.64% / 0.04% | 0.99% / 1.22% |
| Unpenalized and unconstrained | 9.40% / 5.13% | 10.71% / 8.48% |
| Paired with penalty | 0.65% / 0.04% | 0.98% / 1.20% |
| Paired change of discrepancy | 0.015% / 0.011% | 0.068% / 0.088% |

Despite satisfying the paired identity, the measured Be second
peak falls from 2,421 / 2,355 to 2,270 / 2,253. The
[eight-line reference](partition.md) gives 2,372 at the same
0.27425 Ha grid maximum. The first peak moves from
398,725 / 389,848 to 397,624 / 389,006 at 0.19400 Ha compared with
395,162. Enforcing consistency of two changing intensities still
allows both to move away from a good initial value. The
[fixed norm and dipole experiment](bound.md) examines this effect
below each ionization threshold.

The [spatial split](balance_regions.csv) puts 89.4% / 88.4% of
the remaining first Be squared residual and 91.7% / 93.0% for LiH
on configurations with every electron within 10 bohr of the nuclear
charge center. In this region the squared residual drops by
20.8% / 25.5% for Be and 11.5% / 11.9% for LiH. At the grid points
nearest the first pole, the full relative equation errors change
from 7.91 / 7.51 to 7.12 / 6.59 for Be and from 3.78 / 4.09 to
3.59 / 3.85 for LiH. These are ratios, with 1 denoting 100%.

### Repeatability and remaining uncertainty

The [seed comparison](balance_seeds.csv) uses
$200\|L_1-L_2\|_2/\|L_1+L_2\|_2$. This changes from 2.50% to
1.92% in Be and from 8.80% to 8.51% in LiH. Giving equal weight
to every frequency gives RMS pointwise differences of 3.64% and
7.92%. The [peak table](balance_peaks.csv) includes positions,
prominences, jackknife support and differences for mutual nearest
maxima within one $\eta$. Agreement across seeds cannot exclude
shared bias.

Above threshold the two [Be maxima](balance_markers.csv) lie
3.22 / 3.47 and 3.30 / 1.80 mHa below the absorption wavelengths
converted to energy in [Mehlman-Balloffet and Esteva, Table 2](https://adsabs.harvard.edu/pdf/1969ApJ...157..945M#page=7).
Absorption maxima and broadened dipole maxima have distinct definitions.
The [three intensity estimates](balance_estimates.csv) and the
two-frequency overlap check supply internal consistency tests.
The residual bound $\|X-X_{\rm exact}\|\leq\|R\|/\eta$ assumes the
same Hamiltonian, source and ground energy. In the continuum the
ratio $\sqrt{\sum\|R\|^2/\sum\|X\|^2}/\eta$ is still 18.20 / 17.24
for Be and 8.55 / 7.83 for LiH. Absolute accuracy remains unresolved.

## Reproduction

From the repository root with the LIT environment and Matplotlib,
the first two commands replay the archived solutions. The last
regenerates the fields, the selection and coefficient fits, the
validation samples and the pilot.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_balance.py" --out /tmp/lit_balance
python "$d/plot_drive.py" --study balance --output /tmp/lit_balance/balance.png
bash "$d/reproduce_balance.sh" runs/balance_replay
```

The [script](reproduce_balance.sh) accepts existing stream 701 and
673 directories as optional second and third arguments, here
`runs/lit_tail` and `runs/lit_drive`. The [12 archives](results)
store the reduced sampled matrices, directions, selection indices,
fit statistics, group measurements and hashes. Coordinates and dense
training matrices are regenerated with compatible numerical libraries.
Separate replays from the runs and the repository copies gave nine
byte-identical tables and the same figure. The pilot CSV comes from
the separate [two-group calculation](balance_pilot.py).

On one A100 the fresh samples and cached parent took 16 min 22 s
and the new selection fields 1 min 54 s for all four runs together.
The CPU selection and control solves took 33 to 41 s each. Refitting took 28 to 33 s and validation took
28 to 29 s per run.
The [stage timings](balance_cost.csv) exclude the previous parent and
ground training. With $N$ samples and $M$ candidate columns, the
dense Gram construction costs $O(NM^2)$ and the factorization
$O(M^3)$. The constrained solve uses $O(k^3)$ per shift for $k$
shared columns. The number of products grows combinatorially with
degree. Both systems have four electrons and a single open ionic
channel. Cost at fixed accuracy for more electrons remains unknown.
