# Residual-driven growth of a shared dipole response

The first milestone concerns bound Be I lines with Lorentz half-width
0.003 Ha. The same algorithm must also run on LiH at 3.0 bohr without
reference data entering feature construction, optimization or stopping.
Both systems use seeds 3842 and 8453. The parent is the coupled,
constrained [ionic response](relaxation.md).

| Quantity | First line | Second line |
|---|---:|---:|
| Be absolute transition error | <0.1 mHa | <0.3 mHa |
| Be relative oscillator strength error | <1% | <5% |
| Full equation residual divided by source norm | <1 initially, then ≤0.01 | report at both peaks and across the band |

The [NIST levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
are 42565.35 and 60187.34 inverse centimeters. The
[Fuhr and Wiese compilation, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
gives recommended absorption oscillator strengths 1.38 and 0.00898.
These are rounded external comparisons. Their accuracy and physics
beyond the fixed-nucleus Hamiltonian matter at high precision.
The LiH frozen-core CI curve is a secondary comparison with its own
basis and core approximations.

A longer-term goal is a 2% bound on the pointwise broadened spectrum.
For a self-adjoint Hamiltonian, fixed ground energy and dipole source,
$\|\widetilde X-X\|\leq \|R\|/\eta$. A sufficient condition is
$\|R\|/(\eta\|\widetilde X\|)\leq 1-1/\sqrt{1.02}$ at each frequency.
This criterion is stronger for weak lines. Independent sample estimates
are diagnostics, not rigorous bounds on unsampled configurations.
Ground and source errors need separate validation. Generality also
requires measuring how the cost at fixed accuracy grows with system size.

![Measured residual histories and best attainable residuals at physical strength](growth.png)

**The first growth step helps in all four runs. The current candidate
space cannot reach the first residual milestone on the measured rules.**
The first two columns show the constrained prediction evaluated on
held-out configurations at its own peak maxima. The last column allows
a new optimal complex solution on the validation matrices themselves,
with a constraint on physical peak intensity. It uses fixed external
frequencies and serves only as a feasibility test.

## Adaptive correction

The [trial fields](../../../src/jaqmc_contrib_lit/correction_fields.py)
include 512 FermiNet orbital variations. Two random output directions
per ion share coefficients across rows of each spin block, with the
64 incoming neurons free. Each variation multiplies one of two
previously fitted active factors before antisymmetrization. Derivatives
of determinants remain polynomial even at a node. Another 256 new
neural pair features use a correlated exponential envelope. Each also
has a polarized version weighted by the alignment of the spectator
displacement with the active electrons' softened field. The archived
neutral and ionic networks stay frozen in the main experiment.

There are no NES excited states or Gaussian response orbitals. Some
ground checkpoints use HF pretraining. The four-electron evidence
does not establish independence of the converged accuracy from
initialization or demonstrate scaling to larger molecules.

Two scrambled Sobol groups of 131,072 configurations reproduce the
contact fit. The source is protected. Stable new columns are selected
at a relative overlap eigenvalue threshold of $10^{-6}$ after removing
the parent, then projected and whitened again. The parent keeps its
original threshold of $10^{-8}$. Write $U$ for the orthonormal
retained functions, $Q=1-UU^\dagger$, $A=H-E_0$, and $D$ for the
orthonormal remainder of the trial space. For projected amplitudes
$c_j(z)=d_j/(E_j-z)$, the [expansion](../../../src/jaqmc_contrib_lit/residual_growth.py)
chooses four independent out-of-space defects $QAUc(z)$ per round.
It prioritizes the first two computed local maxima. Pivoted Cholesky
then acts on the residual Gram matrix scaled by $\eta\|c(z)\|$ per
frequency. No measured atomic line or CI energy sets a shift.

The projected complex correction solves

$$
 \min_b \|Q(A-z)Db+QAUc(z)\|^2.
$$

This projection is related to the
[Jacobi–Davidson correction equation](https://doi.org/10.1137/S0895479894270427).
The implementation minimizes the full projected defect at complex
shifts, including the action outside the trial functions. It retains
both sampled cross terms of the normal equations. Pivoted QR collects
the real and imaginary corrections into at most eight real directions.
The updated basis protects the previous span and gets a new action-ordered
Ritz solve. The final spectrum at every round comes from the constrained
high-energy solve described in [ionic relaxation](relaxation.md).

## Independent measurements

The trajectory uses four rounds fixed in advance. Five independent
validation scrambles of 65,536 points each use a different stream
from both the fit and the previous study. All stages within one seed
share these validation points. The two seeds change neural trial
features, parent active fits and integration scrambles. They share
the underlying neutral and ionic training checkpoints. For each
frequency the measured residual is

$$
 \rho=\sqrt{\frac{\sum_g \|(A-z)X-\Phi\|_g^2}
 {\sum_g \|\Phi\|_g^2}}.
$$

The heights are squared axial response norms without an $\eta/\pi$
factor. The table gives the maxima on the 0.25 mHa grid after four
rounds. All dimensions below are retained real directions.

| Run | Rank change | First peak Ha / height | First residual before → after | Second peak Ha / height | Second residual before → after |
|---|---:|---:|---:|---:|---:|
| [Be 3842](results/be_growth.npz) | 483 → 515 | 0.19300 / 388,354 | 37.61 → 26.62 | 0.27300 / 3,507 | 3.81 → 2.59 |
| [Be 8453](results/be_repeat_growth.npz) | 493 → 525 | 0.19325 / 388,261 | 35.45 → 26.96 | 0.27175 / 3,828 | 3.72 → 2.81 |
| [LiH 3842](results/lih_polar_growth.npz) | 864 → 896 | 0.13250 / 86,009 | 12.40 → 10.57 | 0.21700 / 18,456 | 6.21 → 5.46 |
| [LiH 8453](results/lih_polar_repeat_growth.npz) | 882 → 914 | 0.13200 / 90,255 | 11.77 → 10.10 | 0.21750 / 21,573 | 6.52 → 5.70 |

The separate first-peak group residuals range from 25.74 to 28.07
and 25.37 to 28.01 in Be, and 9.65 to 12.41 and 9.74 to 10.35 in
LiH. The full bands span 0.15–0.45 Ha for Be and 0.05–0.40 Ha for
LiH. The worst residuals after growth are 26.62, 26.96, 12.48 and
11.24 in table order. No grid point passes the sufficient 2% test.

### What the candidates buy

The first four columns compare one round at the nearest grid point
to each fit's first pole. Pair and orbital controls each use 512
candidates. Free pivots choose four shifts entirely by the scaled
residual. The last three columns minimize the full measured residual
on the pooled validation matrices using the
[previous strength constraints](relaxation.md#what-still-limits-the-space).
The Be test allows at least 369,526 at 0.193942 Ha, a conservative
intensity based on $f=1.29$. LiH requires 103,192 within 2% at 0.131 Ha.

| Run | Pairs | Orbitals | Free pivots | Both, prioritized | Parent minimum | +32 minimum | All retained minimum (rank) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Be 3842](results/be_controls.npz) | 37.34 | 27.63 | 27.75 | 27.02 | 32.48 | 24.39 | 22.58 (1,264) |
| [Be 8453](results/be_repeat_controls.npz) | 35.21 | 27.37 | 27.56 | 27.01 | 31.11 | 24.78 | 23.27 (1,264) |
| [LiH 3842](results/lih_polar_controls.npz) | 12.16 | 10.91 | 12.28 | 10.58 | 12.89 | 11.01 | 10.45 (1,888) |
| [LiH 8453](results/lih_polar_repeat_controls.npz) | 11.61 | 10.41 | 11.56 | 10.12 | 12.08 | 10.37 | 9.77 (1,904) |

Allowing all directions that survived truncation gives only a small
additional reduction. More iterations inside this fixed trial space
cannot close the remaining gap on these samples. The largest benefit
comes from changing the spatial dependence of the ionic orbitals.

A useful consequence is insensitive to the orientation of the dipole
source. Let $F$ be the minimum for all retained directions, $p$ the
sampled source norm and $L_0$ the lower intensity threshold. Let $m$
denote the smallest singular value of $A-z$ restricted to that same
span, retaining the full action. Take its minimizing unit vector,
scale it to $\sqrt{L_0}$ and choose its phase so the real overlap of
its action with the source is nonnegative. This gives
$F^2\le 1+m^2 L_0/p^2$. Hence

$$
 m\ge p\sqrt{(F^2-1)/L_0}.
$$

In table order the lower bounds are 74.23, 76.74, 59.23 and
55.40 mHa. For any replacement source of the same norm and unchanged
operator, a response in this span of strength at least $L_0$ has
$\rho\ge\sqrt{F^2-1}-1$. For Be this still exceeds 21 in both
runs. A different ground energy changes the action bound by at most
the absolute energy shift. These statements concern the fixed
sampled span. New wavefunction directions can change the bound.

## External spectral tests

A grid maximum includes neighboring lines and background. For the
energy and oscillator tests the quantities below use the two lowest
in-band poles before broadening and the fitted length strengths
$f_j=2E_j d_j^2$. Offsets are calculated against the NIST levels
and fractional differences against the recommended central values.
The oscillator recommendations include theoretical input. Meeting a
nominal percentage against a rounded recommendation would not by
itself demonstrate accuracy to that percentage.

| Be seed | Round | First pole error mHa | Second pole error mHa | First strength / error | Second strength / error |
|---|---:|---:|---:|---:|---:|
| 3842 | 0 | −0.679 | −0.997 | 1.34790 / −2.33% | 0.015516 / +72.78% |
| 3842 | 4 | −1.060 | −1.117 | 1.34562 / −2.49% | 0.014619 / +62.79% |
| 8453 | 0 | −0.551 | −1.677 | 1.34856 / −2.28% | 0.016271 / +81.19% |
| 8453 | 4 | −0.752 | −2.416 | 1.34707 / −2.39% | 0.015872 / +76.75% |

Both final pole errors worsen in both runs. A sensitivity test takes
the imaginary parts of the constrained responses at the first two
fitted poles and diagonalizes the symmetric sampled action in that
two-vector space. This gives offsets of −0.112 and −0.008 mHa in
the first run and +0.156 and −0.973 mHa in the second. These are
diagnostics only. The published curves retain the original pole
extraction throughout.

The [LiH axial frozen-core CI curve](../nes_molecules/lih_reference.csv)
shares 351 frequencies exactly with the computed grid. The relative
L² column divides the Euclidean norm of the difference by that of
the control. The mean and maximum columns use absolute pointwise
relative differences, which emphasize weak signals. No frequency
shift or intensity adjustment is applied.

| LiH seed | Round | Relative L² | Mean | Maximum | Within 2% |
|---|---:|---:|---:|---:|---:|
| 3842 | 0 | 63.20% | 194.13% | 1,663.94% | 20 |
| 3842 | 4 | 60.00% | 192.30% | 1,667.81% | 18 |
| 8453 | 0 | 54.82% | 207.52% | 1,505.32% | 20 |
| 8453 | 4 | 54.34% | 207.94% | 1,502.57% | 15 |

The lower relative L² difference accompanies fewer points within
2% of CI. Neither comparison resolves the continuum accuracy.

## Separating source and response sensitivity

The [direct check](transition_check.py) uses another five independent
groups of 65,536 points per Be seed. It differentiates the frozen
linear combinations in real space, evaluates the complex residual
on each row, and squares before summing. This gives 26.09 and 2.51
for [3842](results/be_transition.npz) and 26.85 and 2.68 for
[8453](results/be_repeat_transition.npz). A second computation from
the 21-column moment matrices checks the direct squared residuals.

Let $g$ denote the neutral ground state, $D$ the centered axial
dipole operator, and $u$ a normalized pole vector with excitation $E$.
Choose its phase so that $d_L=\langle u|Dg\rangle$ is positive.
Moving the Hamiltonian to the bra in the commutator gives

$$
 d_{\rm weak} = d_L +
 \frac{\langle(A-E)u|Dg\rangle}{E}
 -\frac{\langle u|D A g\rangle}{E}.
$$

For exact integration $d_{\rm weak}$ equals
$\langle u|[H,D]g\rangle/E$. The difference between the two sampled
estimators is a self-adjointness check. The two projected defects are
indicators of sensitivity. Neither gives the exact change in $d_L$
under wavefunction improvement.

| Be second line | Length dipole | Excited term | Ground term | Direct minus weak |
|---|---:|---:|---:|---:|
| 3842 | 0.16369 | +0.00042 | −0.03417 | +0.02777 |
| 8453 | 0.17454 | −0.00068 | −0.03251 | +0.00392 |

On these groups the weak commutator strengths are 0.00922 and
0.01086. The direct commutator gives 0.01359 and 0.01147. The
quadrature discrepancy precludes treating the weak value as a
validated replacement for the length prediction.

### A paired change of the neutral wavefunction

A separate [20,000-step training](be_ground.yml) of the same
16-determinant architecture provides a [second neutral](checkpoints/be_long).
The [paired evaluation](switch_source.py) holds the excitation energies,
excited vectors and dipole center fixed. It only changes the normalized
ground state in the matrix element. Matching coordinate hashes and
the remeasured old overlaps protect this comparison. The estimates
below are evaluated on the independent transition groups, so even
the original strengths differ slightly from their fit values.

| Seed | Ground RMS Ha, 5k → 20k | First strength, 5k → 20k | Second strength, 5k → 20k | Paired change in second strength ± SE |
|---|---:|---:|---:|---:|
| [3842](results/be_switch.npz) | 0.2707 → 0.1595 | 1.35476 → 1.35499 | 0.014636 → 0.012846 | −0.001790 ± 0.000028 |
| [8453](results/be_repeat_switch.npz) | 0.2674 → 0.1611 | 1.35585 → 1.35670 | 0.016561 → 0.014718 | −0.001843 ± 0.000016 |

The SE describes the scatter of five paired differences for fixed
networks. Both response seeds share each neutral checkpoint. The
longer run was trained from scratch, so this isolates the different
ground functions without isolating the training duration. This
diagnosis leaves the original driven solution and residual unchanged.

### Two ground corrections on fresh samples

The [scalar test](neutral_fields.py) augments the longer neutral
with the original neutral, 16 determinant weights, radial variations,
256 orbital tangents and 256 scalar neural pair features on the
dication. After removing the anchor and truncating the overlap,
359 and 358 directions remain. Two independent fits of 131,072
points each are pooled. They contain no transition matrix elements.
Five fresh groups of 65,536 configurations measure all four methods
on common coordinates.

For normalized anchor $g$, let $C=H-\langle g|H|g\rangle$ and let
$V$ be the retained complement. The [two updates](refine_source.py)
normalize $g+Vb$ after one correction. The projected equation uses
$V^\dagger CVb=-V^\dagger Cg$. The least-squares equation replaces
$V^\dagger$ on both sides by $(CV)^\dagger$. Both preserve an exact
eigenfunction on any sample with a nonsingular correction matrix.
The table holds the original excited vectors and energies fixed.
The spread is the independently measured ground energy standard
deviation. It differs from the full driven residual.

| Be seed | Neutral | Spread Ha | First strength | Second strength |
|---|---|---:|---:|---:|
| [3842](results/be_neutral.npz) | 5k | 0.27110 | 1.35204 | 0.014226 |
| | 20k | 0.16180 | 1.35254 | 0.012492 |
| | Projected | 0.12169 | 1.35608 | 0.010849 |
| | Least squares | 0.10234 | 1.34802 | 0.014698 |
| [8453](results/be_repeat_neutral.npz) | 5k | 0.26439 | 1.34505 | 0.016057 |
| | 20k | 0.15788 | 1.34527 | 0.014228 |
| | Projected | 0.12555 | 1.35412 | 0.012822 |
| | Least squares | 0.10257 | 1.32926 | 0.016363 |

The projected changes in second strength relative to 20k are
−0.001643 ± 0.000041 and −0.001406 ± 0.000020. The remaining
discrepancies are +20.8% and +42.8%. The first strength differs by
−1.73% and −1.88%. Least squares reduces the ground spread more,
yet both weak lines get worse. The remaining tests require a new
driven solve with the improved source and more flexible response
functions. The orbital ablation points to changes in the internal
ionic networks, with new trial directions generated after each round.
A useful comparison would hold the sample count fixed while testing
whether these directions further reduce the measured minimum.

## Reproduction and cost

With the LIT package and Matplotlib installed, the first command
after the path assignment checks the archived measurements and
recreates the plot. The second regenerates all fields and results
from the saved parents, using separate output paths. The last
command independently trains a new neutral. Its parameters can
differ from the archived checkpoint.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_growth.py"
bash "$d/reproduce_growth.sh" runs/residual_growth
jaqmc molecule train --yml "$d/be_ground.yml"
```

The archived growth files contain the seed, validation digest,
grid, source masses, selected shifts, scores, complex corrections,
Ritz poles, dipoles, first two real pole and snapshot vectors and
two complex peak coefficients. Each `step_*_by_group` contains the
squared response norm and unnormalized squared residual by group
and frequency. The parent and final stages cover every grid point.
Rounds 1–3 include only the neighborhoods of the first two predicted
peaks. The controls retain group measurements and retrospective
minima. The neutral archives store the coefficients, reduced fit
matrices and group moments of the ground and transition functions.
The full raw field matrices are regenerated locally by the script.

The four main matrix builds took 709 s in one serial job on an A100
40 GB with eight CPU cores. On the CPU with one BLAS thread the
four growth rounds including loading the fit took 8–12 s per Be
run and 14–16 s per LiH run. Including band evaluation and validation
raised those times to 58–71 and 152–171 s. These spans exclude
ablation and retrospective calculations. The additional single-card
jobs took 172 s for the Be commutator and direct recheck, 256 s for
the new neutral training, 82 s for the paired swap and 252 s for the
scalar fields, including both response seeds where applicable.
The runs reuse archived parent training. The current dense solver
stores quadratic-size matrices and repeatedly factors the
high-energy block. Cost at fixed error as electron count increases
remains unmeasured.
