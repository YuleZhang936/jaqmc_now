# Learning pair functions from the driven equation

The calculation fits the **complex equation residual** at many energies.
All peak energies, strengths, and measured heights are outputs.
Neither an observed spectrum nor CI coefficients enter the objective.
The [parent](match.md) uses the learned ion and the inverse correction
for the unresolved dipole source. Here a new neural layer learns from
the remaining error. The calculation also allows both low poles and
the compressed background to move.

On separate validation samples the primary calculation reduces the
squared relative residual by **9.71% / 14.97%** for Be, averaging
fractional reductions over the grid. The corresponding reductions for LiH
are **−4.01% / +3.26%**. Separating direction selection and coefficient
fitting improves all four full-grid comparisons, with a remaining
regression above ionization for the first LiH seed. The low Be energies
are accurate while the equation error near the first peak is still large.

![Full and continuum spectra for both seeds, relative equation residual and reduction in squared residual](drive.png)

The figure shows the primary calculation, with seed 3842 first and
8453 second throughout. Both use the same earlier ground checkpoints.
Each has its own response construction and samples. The top row shows
$L=\|X\|^2$ without the $\eta/\pi$ factor. The dashed Be curve uses
eight lines. Shading on the frequency axis starts at the nominal
ionization edges of 0.342345 Ha and 0.296304 Ha. The second row shows
the continuum with one jackknife standard error. Vertical markers
indicate Be absorption and transmission features. The lower panels
compare the equation error with the parent and the effect of training
with that of adding untrained functions at the same size.

## What is fitted

Let $A=H-E_0$, $z=\omega+i\eta$ and $\Phi$ be the centered axial
dipole applied to the neutral state. All runs have $\eta=0.003$ Ha.
The Be grid spans 0.15 to 0.45 Ha and the axial LiH grid at 3 bohr
spans 0.05 to 0.40 Ha, both in 0.25 mHa steps. There are 5,204 grid
values across systems and seeds. The [compressed initial response](drive_parent.py)
contains the source, neutral state, two earlier neural modes, a
Hermitian background and 25 correction directions. Its expansion is
checked against the earlier inverse solution. No NES excited states
or GTO response basis enter this calculation. The upstream ground
initialization is unchanged. Independence of the final precision from
that initialization remains untested.

### Shared spatial functions

The [training script](drive_train.py) forms the residual
$R_z=(A-z)X_{\rm parent}(z)-\Phi$ in real space. It uses 18 weighted
slots on even grid indices. Eight span the grid, eight span the
continuum and two are nearest the **calculated** low poles. The last
two carry weight eight each. Repeated indices retain their weight.
With normalized weights $\alpha_z$, the resampling probabilities are

$$
 p_i=\frac{1}{2N}+\frac12\sum_z\alpha_z
 \frac{|R_z(i)|^2}{\sum_j|R_z(j)|^2}.
$$

The residual already includes integration weights. Draw 6,144 rows
with replacement from 131,072 configurations in stream 631, using
stream 653. Multiply all sampled fields and residuals by
$1/\sqrt{6144p_i}$. Normalize the residual separately at each shift
after resampling. Stream 631 previously served as a test in the
[matching study](match.md). Here it is training data.

The [signed units](../../../src/jaqmc_contrib_lit/exchange.py) sum
over opposite-spin assignments with antisymmetric spectator factors.
Their exponents contain nuclear and pair distances. The coefficients
of $r/(1+r)$ can change the derivatives at contact. They start at
zero so the initial tangent fields reproduce the earlier construction.
Scrambled Sobol initialization uses seed plus 659, with 32 units
in Be and 20 in LiH.

For common real fields $V_\theta$ with $W_\theta=AV_\theta$,
let $F_z=W_\theta-zV_\theta$ and
$G_z=F_z^\dagger F_z+\lambda^2 V_\theta^T V_\theta$.
The [nonlinear objective](../../../src/jaqmc_contrib_lit/driven_layer.py) is

$$
 \sum_z\frac{\alpha_z}{\|R_z\|^2}
 \min_{a_z\in\mathbb C^m}\left(
 \|R_z+F_z a_z\|^2+
 \lambda^2\|V_\theta a_z\|^2+
 10^{-7}a_z^\dagger\operatorname{diag}(G_z)a_z\right).
$$

Here $\operatorname{diag}$ retains just the diagonal as a matrix.
JAX differentiates through the small complex solve at each shift.
L-BFGS-B runs for up to 160 iterations with bounded decays and
$\lambda=0.25$ Ha. The final sampled losses range from 0.852 to
0.893, starting at 0.989 to 0.991.

### Three rounds of expansion

The [field integration](drive_grams.py) returns to all 131,072
original rows and computes the values, parameter derivatives and
their Coulomb actions. For real columns $B$ it forms
$S=B^TB$, $T=B^TAB$ and $K=(AB)^TAB$ with the same ground mass
normalization. There are 800 new columns for Be and 1,480 for LiH.
At the grid midpoint $c$ the [solver](drive_solve.py) whitens their
regularized action metric

$$
 G_c=K-c(T+T^T)+(c^2+\lambda^2)S.
$$

It scales the diagonal to one before discarding eigenvalues below
$10^{-8}$ of the largest. It removes overlaps with the neutral and
two low modes. In that whitened space $Q$, the
[residual iteration](../../../src/jaqmc_contrib_lit/defect.py)
enforces zero source overlap, pivots on real and imaginary gradients
on even grid indices and adds eight real directions per round.
After each round the comparison restores the normalized direction
$QQ^T S e_0$, where $e_0$ selects the source column. Each nested solve
therefore uses 9, 17 or 25 columns. Every frequency gets its own
complex least-squares amplitudes with the same norm penalty. Odd
shifts did not choose the new directions.

### Coupling the corrections back to the spectrum

The original compressed background has energies $e$, dipoles $d$
and rotation rows divided here by $\sqrt{1+e^2}$ to give $R$.
Diagonalizing $R^T\operatorname{diag}(e)R$ in $R^TR$ and rotating
$R^Td$ recovers its Hermitian representation. Restoring the two low
modes reproduces the original bare amplitudes on the grid.

For these modes $U$, with energies $\epsilon$ and dipoles $b$,
[mode relaxation](../../../src/jaqmc_contrib_lit/mode_fit.py)
projects the correction block $D$ off the neutral and $U$ in the
measured overlap. Denote the projected block by $P$. For each mode
minimize

$$
 \|(A-\epsilon_j)(u_j+P y_j)\|^2+\lambda^2\|P y_j\|^2.
$$

Writing $\Delta=PY$ in basis coordinates and $C=\Delta^T T U$, the
incremental generalized eigenproblem uses

$$
 M=I+\Delta^T S\Delta,\qquad
 J=\operatorname{diag}(\epsilon)+C+C^T+
 \operatorname{sym}(\Delta^T T\Delta),\qquad
 b'=b+\Delta^TS e_0 .
$$

This keeps the earlier orthonormal spectrum as the baseline.
Both linear terms use the action on the original modes by
self-adjointness, an approximation at finite sample size. The
generalized eigenvectors rotate $U+\Delta$ and $b'$. A final
penalized complex solve on the original $D$ corrects the response
at each shift. Thus $f=2\epsilon d^2$ characterizes the Hermitian
poles **before** the last solve. Measured LIT heights include the
last solve, backgrounds and finite-width overlap.

| Method | Changes relative to the parent |
| --- | --- |
| `parent` | Earlier inverse solution with 25 directions and penalty 0.5 Ha |
| `initial` | Direct fit of 25 new directions from untrained units |
| `trained` | Direct fit of 25 new directions from trained units |
| `prior` | Relax and refit with only the earlier 25 directions at 0.25 Ha |
| `untrained_joint` | Relax and refit with the earlier 25 and 25 untrained directions |
| `coupled` | Relax and refit with the earlier 25 and 25 trained directions |

The two direct fits leave the parent intact and penalize only the
additional correction. The primary comparison uses `coupled`.
The `prior` comparison changes both the mode treatment and the
earlier penalty.

## Independent checks

The [validation](drive_validate.py) measures the complete Coulomb
action on eight new groups of 16,384 configurations per system and
seed, stream 673, and their angular partners from stream 675. All
methods share these samples. The ordinary norm averages both members. The
angular estimate contracts the first member against its rotated
partner with the projection weight. Nine shifts in the first group
are checked against direct row residuals for each of the six
alternatives. The audit checks sample digests, replays the reduced
solves, verifies the regional sums and compares the two calculation
paths for the parent. Error bars use a delete-one-group jackknife
at fixed fit. They omit training uncertainty.

Let $\rho=\|(A-z)X-\Phi\|/\|\Phi\|$. The tables report the mean of
$100(1-\rho^2/\rho_{\rm parent}^2)$ over the indicated frequencies.
A positive change means less error. The first residual is the
dimensionless ratio at the grid point nearest the first parent pole.
It uses the full driven equation in the projected angular sector.

| [Primary comparison](drive_bands.csv) | Be | LiH |
| --- | ---: | ---: |
| All frequencies | 9.71 ± 3.33% / 14.97 ± 3.93% | −4.01 ± 1.52% / 3.26 ± 1.13% |
| Above ionization | 5.47 ± 3.51% / 3.96 ± 8.86% | −6.01 ± 1.96% / −1.27 ± 0.59% |
| Above ionization, odd indices | 5.48% / 3.96% | −5.99% / −1.27% |
| First $\rho$, parent | 8.73 / 8.49 | 4.55 / 4.13 |
| First $\rho$, coupled | 8.10 / 7.41 | 4.62 / 3.95 |
| First $\rho$, coupled, ordinary | 10.14 / 9.26 | 5.13 / 4.50 |
| First mode standard deviation, parent (mHa) | 40.85 / 38.00 | 36.15 / 35.22 |
| First mode standard deviation, coupled (mHa) | 32.36 / 29.61 | 30.65 / 26.13 |

The first mode narrows for both systems. Its energy spread still
exceeds $\eta$ by roughly an order of magnitude. Accurate energies
alone give little control over the action error, which is multiplied
by the large response amplitude near a pole.

### Separating the coefficient sample

The [second fit](drive_readout.py) keeps the trained weights, parent
and selected directions fixed. It remeasures the reduced matrices
on 131,072 original configurations from stream 571 and repeats the
linear solves and rediagonalization. Stream 571 served in an earlier
[ion study](scatter.md). It is separate from direction selection and
from validation. This follow-up was motivated by the first LiH
results and shares the stream 673 test, so it is exploratory.

| [Separate fit](drive_read_bands.csv) | Be | LiH |
| --- | ---: | ---: |
| Coupled, all | 12.28 ± 2.16% / 17.16 ± 1.21% | 2.59 ± 1.07% / 7.25 ± 0.87% |
| Coupled, above threshold | 9.13 ± 2.73% / 6.09 ± 1.24% | −3.71 ± 2.07% / 1.54 ± 0.75% |
| Untrained joint, above threshold | 3.95% / 1.80% | −2.85% / 2.05% |
| Earlier directions alone, relaxed and refitted, above threshold | 0.27% / −1.15% | −4.57% / −0.59% |
| Direct trained, above threshold | 6.64 ± 2.54% / 4.76 ± 1.43% | 0.61 ± 0.35% / 1.48 ± 0.27% |
| Direct untrained, above threshold | 1.41% / 1.31% | 1.23% / 1.55% |
| First $\rho$, coupled | 8.02 / 7.29 | 4.36 / 3.87 |

The coupled model improves every Be frequency in both runs.
For LiH the direct trained correction helps slightly above threshold
in both runs. The untrained version does at least as well there.
Relaxing and refitting the earlier directions alone already worsens
the first LiH continuum. This comparison cannot distinguish the
effects of the changed penalty and the relaxed modes.

### How much does each round add?

The [primary](drive_rounds.csv) and [separate](drive_read_rounds.csv)
tables compare the fit and independent samples. The following numbers
are cumulative reductions measured on stream 673 for the direct
trained solution, **before** allowing the poles to move. Coefficients
use stream 571. Each row follows the same directions and samples.

| System and seed | All, 9 → 17 → 25 directions (%) | Above threshold, 9 → 17 → 25 (%) |
| --- | ---: | ---: |
| Be 3842 | 10.88 → 11.41 → 10.58 | 7.17 → 7.38 → 6.64 |
| Be 8453 | 16.81 → 16.94 → 16.98 | 4.26 → 4.71 → 4.76 |
| LiH 3842 | 4.95 → 4.55 → 4.74 | 0.78 → 0.88 → 0.61 |
| LiH 8453 | 7.66 → 7.74 → 7.79 | 1.29 → 1.55 → 1.48 |

Most of this improvement appears in the first nine directions.
The last two rounds lack a consistent gain on separate data. On
the primary fit sample, all 25 trained columns appear to remove
17.03% / 16.81% of LiH error. Applied to independent angular pairs,
that becomes −0.71% / 5.00%. Increasing the width of this same
candidate set is unlikely to resolve the dominant remaining error.

### Where the residual remains

The [ordinary residual budget](drive_regions.csv) partitions each
row by the farthest electron distance from the nuclear charge
centroid. For distances up to 10 bohr it separates contacts within
0.05 bohr of a nucleus or 0.1 bohr of another electron. The other
ranges are 10 to 50 and beyond 50 bohr. Ratios use sums of squared
residuals, so a large error counts more here than in the band average.

| Parent share of ordinary squared error | Be | LiH |
| --- | ---: | ---: |
| First peak, all electrons within 10 bohr | 95.53% / 94.98% | 95.80% / 96.37% |
| Above ionization, 10 to 50 bohr | 49.31% / 39.50% | 27.50% / 25.36% |
| Above ionization, beyond 50 bohr | 9.13% / 7.14% | 56.70% / 57.45% |

The [separate fit](drive_read_regions.csv) increases the absolute
LiH continuum error beyond 50 bohr by 5.74% / 0.74% in squared norm.
A useful next check is to vary the long-range ionic response while
keeping the inner fit and directions fixed. Score the outer residual
and complete spectrum together on another independent sample.

## Spectra and external checks

The [primary peaks](drive_peaks.csv) include local maxima with at
least 1% prominence and their support under deletion of each group.
Here are selected maxima from the [complete curves](drive_spectra.csv).
All positions are grid energies. Heights are independently measured
norms. The [second peak list](drive_read_peaks.csv) and
[second curves](drive_read_spectra.csv) use the separate coefficient fit.

| Feature | Position (Ha) | Height ± SE |
| --- | ---: | ---: |
| Be first | 0.19400 / 0.19400 | 386,400 ± 3,935 / 400,775 ± 4,574 |
| Be second | 0.27425 / 0.27425 | 2,417 ± 33 / 2,345 ± 37 |
| Be third | 0.31975 / 0.31975 | 394 ± 5 / 395 ± 5 |
| Be broad continuum | 0.39025 / 0.38975 | 1,123 ± 9 / 1,185 ± 14 |
| Be next broad peak | 0.43650 / 0.43750 | 788 ± 8 / 844 ± 9 |
| LiH first | 0.13375 / 0.13350 | 93,495 ± 2,095 / 98,196 ± 1,417 |
| LiH second | 0.21850 / 0.21825 | 18,443 ± 187 / 19,538 ± 311 |
| LiH third | 0.24025 / 0.23975 | 31,387 ± 429 / 29,385 ± 423 |
| LiH first interior continuum maximum | 0.30350 / 0.30250 | 7,471 ± 138 / 7,025 ± 61 |

The LiH continuum **band** maximum for the first seed is at the
boundary, 0.29650 Ha. The [alternative intensity estimates](drive_estimates.csv)
give stationary maxima at 0.31425 / 0.31500 Ha. The shape of the
continuum remains uncertain.

The [NIST Be levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
and [Fuhr and Wiese, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
supply the first two excitation energies and strengths. The LiH
comparison uses [theoretical axial values at 3 bohr](https://biblio.univ-annaba.dz/wp-content/uploads/2014/06/These-Finale-derniere.pdf#page=42)
as in the [mode study](modes.md).

| [Primary poles](drive_lines.csv) | Calculated energy (Ha) | Energy error (mHa) | $f$ | Relative $f$ error |
| --- | ---: | ---: | ---: | ---: |
| Be first | 0.193928 / 0.193920 | −0.014 / −0.022 | 1.38123 / 1.37320 | +0.09% / −0.49% |
| Be second | 0.274202 / 0.274370 | −0.032 / +0.136 | 0.009175 / 0.008868 | +2.17% / −1.25% |
| LiH first | 0.133810 / 0.133512 | +0.848 / +0.550 | 0.22569 / 0.23121 | −3.85% / −1.50% |

The [separate fit](drive_read_lines.csv) has Be first and second
energy errors of +0.001 / −0.018 and −0.031 / +0.128 mHa. Its $f$
errors are +0.10% / −0.48% and +2.27% / −0.89%. Both fits meet the
Be energy goals. The second strength still misses 1% in at least
one seed. At the first two grid maxima the eight-line Be sum gives
395,162 and 2,372. The primary heights differ by −2.22% / +1.42%
and +1.93% / −1.11%. This partial sum omits higher states and the
continuum.

The [Be continuum maxima](drive_markers.csv) lie 3.22 / 3.72 and
3.30 / 2.30 mHa below the absorption markers at 1158 and 1036 Å
from [Mehlman-Balloffet and Esteva, Table 2](https://adsabs.harvard.edu/pdf/1969ApJ...157..945M#page=7).
Those markers measure a different observable at a different
resolution and give no absolute LIT heights here.

### Whole-curve uncertainty

The symmetric seed difference is $2\|L_1-L_2\|_2/\|L_1+L_2\|_2$.
It measures repeatability conditional on the shared ground
checkpoint. Common biases can survive this comparison.

| [Primary](drive_seeds.csv) and [separate](drive_read_seeds.csv) fits | Be all / above | LiH all / above |
| --- | ---: | ---: |
| Parent | 3.86% / 6.23% | 9.29% / 4.20% |
| Coupled | 3.67% / 5.92% | 9.54% / 4.30% |
| Coupled, separate fit | 3.73% / 5.81% | 9.67% / 4.41% |
| Direct trained, separate fit | 3.86% / 6.32% | 9.28% / 4.22% |

The primary LiH curves differ from the [finite CI checks](channels.md)
by 37.29% / 38.12% for T5 and 37.55% / 40.81% for Q5 on the full grid.
Above threshold the respective differences exceed 81% and 76%.
The two CI curves themselves disagree strongly there.

For a self-adjoint $A$ the response error for the same source and
ground energy is bounded by $\|R_z\|/\eta$. The measured continuum
estimate of $\sqrt{\sum\|R_z\|^2/\sum\|X_z\|^2}/\eta$ for the primary
fit is 20.05 / 22.27 in Be and 11.25 / 10.90 in LiH. The bound is far
too loose to certify relative accuracy. Ground-state bias and sampling
uncertainty are additional limitations. Neither system has a validated
absolute error over the full continuum.

## Reproduction and cost

With the LIT environment active at the repository root, the first
three commands reproduce the tables and plot from the [archives](results).
The last one regenerates samples and trains the layer starting from
the earlier neural checkpoints and compressed parent. Matplotlib is
needed for the figure.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_drive.py" --out /tmp/lit_drive
python "$d/audit_drive.py" --readout --out /tmp/lit_drive
python "$d/plot_drive.py" --output /tmp/lit_drive/drive.png
bash "$d/reproduce_drive.sh" runs/drive_replay
```

The [script](reproduce_drive.sh) accepts a previous matching run
as an optional second argument for reusing stream 631. Regenerating
the coordinate hashes requires compatible numerical libraries and
arithmetic. The 20 archives include weights, resampling indices,
reduced systems, directions, sample hashes and group observations.
The large coordinate and field caches are regenerated. Both the
[archive audit](audit_drive.py) and [plot](plot_drive.py) were
replayed. The 20 CSV tables and plot matched the run outputs byte
for byte. A CPU replay of the first Be seed from the compressed test
fields agreed with the GPU to within $3\times10^{-13}$ in relative
Euclidean norm for each of the original five validation arrays.

The [primary timings](drive_cost.csv) per system and seed include
69 to 112 seconds for parent compression, 81 to 94 seconds for
nonlinear training, 54 to 128 seconds to integrate both tangent
spaces and 3 to 9 seconds for their reduced solves on CPU.
On one A100 the new test sampling and upstream fields took 13 min
25 s across the four runs. Rechecking all nested fits on the cached
test fields took 1 min 57 s across both coefficient choices and all
four runs. The [separate fit timings](drive_read_cost.csv) exclude
regenerating the earlier stream. Ground and parent training are
excluded throughout. For $N$ samples and $p$ columns the dense Gram
cost is $O(Np^2)$ with $O(p^2)$ matrix storage and $O(p^3)$ for
diagonalization. Both systems have four electrons and use one open
ion channel. Scaling at fixed precision with electron number and
additional open channels remains to be demonstrated.
