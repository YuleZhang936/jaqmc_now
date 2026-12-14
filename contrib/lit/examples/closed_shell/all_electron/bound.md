# How much can the bound response improve at fixed intensity?

The [joint correction](balance.md) lowered the equation residual
but also lowered a weak Be peak by several percent. This experiment
asks how much of the residual can be removed **without changing
either the fitted intensity or the complex dipole amplitude**.
It tests the spatial shape of the response. An inaccurate initial
spectrum can remain inaccurate under both constraints.

![Subthreshold Be and LiH spectra, higher peaks, relative equation residuals and gains](bound.png)

Both response seeds use $\eta=0.003$ Ha, one common neural ground
checkpoint per system and a 0.25 mHa grid. The [3,512 measurements](bound_spectra.csv)
cover all 770 Be and 986 axial LiH points below the computed ionization
thresholds for each seed. LiH has a fixed separation of 3 bohr. Each
calculation includes all contributions to the driven response at those
frequencies. Broadening carries strength from higher energies into this
window. Entries with a slash give seeds 3842 and 8453 respectively.

## Fitting the shape

The inputs are sampled wavefunctions, dipole source $\Phi$ and
Coulomb actions. The fit never receives a reference energy,
oscillator strength or peak height. Let $A=H-E_0$, $z=\omega+i\eta$,
$X^0_z$ be the earlier [ionic response](tail.md) and $B$ a matrix
of real directions shared over the grid. With $R^0_z=(A-z)X^0_z-\Phi$,
the [bound solve](bound_response.py) minimizes

$$
 \|R_z^0+(A-z)Ba_z\|^2+(0.05\ {\rm Ha})^2\|Ba_z\|^2
$$

over complex coefficients. The `dipole` control requires
$\Phi^T B a_z=0$. The `fixed49` fit also imposes

$$
 \|X_z^0+Ba_z\|^2=\|X_z^0\|^2 .
$$

An orthonormal basis $Q$ for the null space of $\Phi^T B$
eliminates the first constraint. Write $a_z=Qb_z$, $D=BQ$.
The second constraint becomes

$$
 b_z^\dagger D^T D b_z + 2\operatorname{Re} b_z^\dagger D^T X^0_z=0.
$$

This is the [sphere solve](../../../src/jaqmc_contrib_lit/optical.py)
with zero source term and zero offset. The zero correction is always
feasible. The constraints apply on the coefficient sample. On
independent configurations both the wavefunction norm and dipole
are measured from scratch. The `balanced` control in the figure
allows the norm squared and optical intensity to move together.

The 13, 25, 37 and 49 shared directions came from the preceding
full-grid residual iteration on stream 701. Only subthreshold
coefficients are solved here on stream 673. The comparison uses
the eight independent groups of 16,384 angular pairs on stream 727.
The paired-change results on that stream motivated the fixed-norm
test. The samples are separate from selection and fitting, but this
follow-up reuses the earlier evaluation set. Each fit uses the
ordinary angular average. Results below use the symmetry projection,
including the action outside the fitted space. Jackknife errors omit
one group at a time at fixed coefficients.

## What counts as a peak

The [audit](audit_bound.py) finds interior local maxima with
prominence at least 1% of their own height before comparing with
any reference. A pair must be mutual nearest neighbors separated
by at most $\eta$. The [peak table](bound_peaks.csv) includes
support under group deletion, the nearest optical and stationary
maxima, the complete relative residual
$\rho=\|(A-z)X-\Phi\|/\|\Phi\|$ at each maximum and matches across
seeds. The [reference comparisons](bound_references.csv) keep
unmatched reference maxima as well. Height means $\|X\|^2$ for
a normalized ground state without the factor $\eta/\pi$.

### Poles and broadened maxima

The [line table](bound_lines.csv) comes from the earlier
[Hermitian model](match.md) before frequency-dependent corrections.
The two lowest poles remain fixed. The higher modes are ordered
eigenvalues of a finite background Hamiltonian. They are provisional
near threshold. The comparison pairs the first eight Be poles by
energy order and uses $f_j=2e_j |d_j|^2$. For Be the three axial
polarizations are equivalent. The first two energies use the
[NIST level table](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm).
The strengths and higher energies use
[Fuhr and Wiese, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7).
Their recommendations include theoretical input and have varying
accuracy. Positive errors denote higher predicted values.

| Be transition | Energy error (mHa) | Relative strength error |
| --- | ---: | ---: |
| 2p | +0.054 / +0.006 | +0.13% / −0.46% |
| 3p | −0.018 / +0.142 | +2.63% / −0.88% |
| 4p | +0.316 / +0.166 | −43.08% / −75.82% |
| 5p | +0.183 / +0.176 | −8.89% / −11.91% |
| 6p | +0.449 / +0.152 | +5.96% / −7.48% |
| 7p | +0.454 / +0.157 | +10.68% / +7.25% |
| 8p | +0.235 / +0.201 | +19.47% / +25.32% |
| 9p | +0.167 / +0.141 | +16.77% / −4.81% |

The first two energies and first strength meet the stated targets
in both seeds. The first seed misses the 1% second-strength target.
The weak 4p reference has $f=0.00012$. Small absolute errors there
produce large relative errors. Agreement of the pole positions alone
says little about this weak transition.

The [resolution check](bound_resolution.csv) recomputes the analytical
sum $\sum_j f_j/(2 e_j |e_j-z|^2)$ with different widths and numbers
of terms. At 3 mHa half-width the eight reference lines yield five
maxima, as do the first eight computed lines in both seeds. Including
all model poles below threshold gives five and four maxima. At
1.5 mHa the reference gives seven and the two eight-line calculations
give seven and six. The narrower curves are analytical diagnostics
only. The actual driven solves use 3 mHa throughout. An omitted
maximum in a broadened response can reflect overlapping lines and
the higher-energy background.

For LiH, the [Aubert-Frécon values reproduced in Lamoudi, Tables 2.3 and 2.6](https://biblio.univ-annaba.dz/wp-content/uploads/2014/06/These-Finale-derniere.pdf#page=42)
give a theoretical $X$ to $A$ gap of 0.132962 Ha and transition
dipole magnitude 0.939528 at this geometry. The first model pole
differs by +0.861 / +0.577 mHa, with axial strength differences
of −3.86% / −1.49%. The [T5 and Q5 CI calculations](channels.md)
supply two finite orbital-space checks of higher axial features.
Neither is treated as exact.

## Results on independent configurations

The [band comparison](bound_bands.csv) uses the frequency mean of
$100(1-\rho^2/\rho_0^2)$, with the parent remeasured on exactly the
same draws. A separate column sums squared residuals before taking
the ratio. The held-out squared residual drops at **all 3,512
subthreshold points** in both ordinary and projected measurements
for the final constrained solution. Adjacent points share the same
configurations, so their errors are correlated.

| Reduction in squared residual | Be | LiH |
| --- | ---: | ---: |
| Paired change, 49 | 18.37% / 19.79% | 11.52% / 10.66% |
| Dipole only, 49 | 16.98% / 19.35% | 11.07% / 10.34% |
| Both fixed, 13 | 11.46% / 14.83% | 6.78% / 7.01% |
| Both fixed, 25 | 16.18% / 18.40% | 9.90% / 9.40% |
| Both fixed, 37 | 16.79% / 19.01% | 10.52% / 9.74% |
| Both fixed, 49 | 16.83 ± 1.52% / 19.22 ± 1.13% | 10.56 ± 1.05% / 9.93 ± 0.80% |
| Both fixed, 49, ratio of sums | 18.58% / 22.66% | 9.75% / 8.78% |
| Both fixed, 49, ordinary | 11.23% / 12.46% | 8.46% / 7.79% |

The largest pointwise intensity change from the parent is
0.034% / 0.030% in Be and 0.104% / 0.263% in LiH. Keeping only
the dipole fixed allows changes of 5.13% / 3.81% and 10.78% / 9.81%.
The two constraints remove nearly as much equation error while
keeping the initial spectrum stable. They give no mechanism for
repairing inaccurate initial strengths.

### Actual maxima with 49 directions

| Peak | Position (Ha) | Height | Relative equation residual |
| --- | ---: | ---: | ---: |
| Be 1 | 0.19400 / 0.19400 | 398,706 ± 8,743 / 389,877 ± 4,293 | 7.135 / 6.599 |
| Be 2 | 0.27425 / 0.27425 | 2,420 ± 40 / 2,355 ± 24 | 0.571 / 0.550 |
| Be 3 | 0.31975 / 0.31975 | 404 ± 9 / 392 ± 4 | 0.339 / 0.312 |
| LiH 1 | 0.13375 / 0.13350 | 94,250 ± 1,667 / 97,037 ± 1,014 | 3.592 / 3.857 |
| LiH 2 | 0.21850 / 0.21825 | 18,410 ± 285 / 19,157 ± 316 | 1.719 / 1.613 |
| LiH 3 | 0.24050 / 0.23975 | 30,921 ± 551 / 28,274 ± 542 | 2.603 / 2.366 |
| LiH 4 | 0.25725 / 0.25750 | 6,916 ± 112 / 6,600 ± 73 | 1.156 / 1.075 |
| LiH 5 | 0.26500 / 0.26575 | 12,842 ± 377 / 14,518 ± 303 | 1.592 / 1.682 |
| LiH 6 | 0.27725 / 0.27725 | 10,732 ± 189 / 10,500 ± 208 | 1.670 / 1.804 |

The first two Be heights differ by +0.90% / −1.34% and
+2.06% / −0.71% from the eight-line values of 395,162 and
2,372 at their grid maxima. The two reference maxima at 0.32725
and 0.33125 Ha have no matches in the measured curve. The third
maximum matches the feature near 0.31950 Ha, well above the weak
4p pole. The missing peaks in this comparison need a check of the
omitted background and upper strengths before assigning a physical
cause.

Six LiH maxima match across seeds and against both finite CI
controls. The largest separation across seeds is 0.75 mHa, with
a 12.25% height difference for the fifth peak. Additional maxima
at 0.29475 / 0.28750 Ha fail the matching rule. For the six matches
with T5 and Q5, the largest position difference is 2.75 mHa and
the largest absolute relative height difference is 14.21%.

### What remains unresolved

The [two-seed comparison](bound_seeds.csv) gives relative Euclidean
differences of 2.49% and 9.06% for Be and LiH, dividing by the norm
of the mean curve. The RMS pointwise differences are 2.72% and
9.35%. The relative Euclidean differences from the partial Be curve
are 1.55% / 1.35%. LiH differs by 21.97% / 23.92% from T5 and
29.15% / 33.55% from Q5. All comparisons keep the energy axis fixed.
For two equal isolated Lorentzians separated by $\delta$, integrating
on the real line gives the relative norm difference
$\sqrt{2}|\delta|/\sqrt{\delta^2+4\eta^2}$. Even a 1 mHa offset at
this width gives 23.25%. Good peak heights and poor agreement of
the full curves can coexist.

The first Be $\rho$ fell from 7.912 / 7.512 to 7.135 / 6.599.
A value of 1 already means that the residual has the norm of the
source. Similar peak positions do not certify the solution. The last
12 directions add at most 0.21 percentage points in the band mean.
The [spatial check](balance_regions.csv) for the paired-change
control locates most first-peak error inside 10 bohr. The next
bound-state calculation should improve the compact wavefunctions
and independently recompute their dipole matrix elements before
loosening the intensity constraint. The two four-electron examples
do not establish transfer to larger systems, independence of the
ground initialization or multichannel continuum accuracy.

## Reproduction and cost

The [four bound archives](results) contain both angular estimates,
the seven fitted variants, identities of the eight validation groups
and group observables. The [audit](audit_bound.py) rebuilds the
coefficient solves from the joint fit archives and checks the
overlapping measurements against the previous validation. Both audits
from the run and repository copies produced seven identical CSV
tables and the same [figure](plot_bound.py). On one A100 the four
bound solves and validation took 24 to 25 s each with saved inputs.
These timings exclude the [preceding field generation, selection
and coefficient sampling](balance.md).

As a numerical check, CPU evaluation reused the same selected
directions, amplitudes reconstructed from the reduced solve
and cached parent inputs. Across all eight groups per system and seed,
the maximum relative CPU to GPU difference across all seven
variants, frequencies and both angular estimates was below
$8\times10^{-13}$ for intensity and $4\times10^{-12}$ for squared
residual. The check followed removal of the exchange zeros before
normalization. Using identical coordinates tests numerical agreement
only.

From the repository root with the LIT environment and Matplotlib,
the first two commands reproduce the tables and plot. The final
command regenerates both the joint and bound-response comparisons
from the earlier checkpoints and response archives.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_bound.py" --out /tmp/lit_bound
python "$d/plot_bound.py" --source /tmp/lit_bound --output /tmp/lit_bound/bound.png
bash "$d/reproduce_balance.sh" runs/balance_replay
```
