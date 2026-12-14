# Reducing the full response residual with signed pair corrections

At $\eta=0.003$ Ha the new shared space lowers the measured squared
equation residual at all 5,204 combinations of system, seed and grid
point. The largest gain occurs near the bright Be resonance.
The response above ionization changes very little. The two LiH
runs still disagree on the dominant structure in that region.

![Be and axial LiH responses and independent residual tests](resonant.png)

The first row shows $L=\|X\|^2$ for the selected models. The shaded
part of the grid starts at the calculated first ionization energy.
The dashed Be curve contains eight lines alone. The second row
magnifies the continuum with the earlier [Be absorption and transmission
markers](shells.md#experimental-structure-and-prediction-beyond-the-original-band)
as dashed and dotted lines. The third compares the [parent](partition.md)
and updated relative residuals. The bottom row shows the fractional
reduction in their squares. Colored bands give one jackknife standard
error from eight independent groups. They exclude training uncertainty.

## What is fitted

Write $A=H-E_0$, $z=\omega+i\eta$ and $\Phi$ for the centered
dipole source. The training inputs are the Hamiltonian, source and signed
neural fields of the [mode](modes.md) and [ionic channel](partition.md)
calculations. The two explicit pole energies $e_j$ and dipoles $d_j$ come
from those solutions. All external references are used after selection.
No NES excited states are required. Some parent neural checkpoints
used Hartree-Fock initialization. An end-to-end test with different
initializations is needed to establish independence from the Gaussian
basis used there.

1. The [new layer](../../../src/jaqmc_contrib_lit/exchange.py) sums
   over ordered opposite-spin active electrons, including their exchanged
   spin labels. Each contribution has a removal sign and a spectator
   pairing determinant. Spin-sector sums make the remaining factors
   invariant under permutations within either spectator block.
   For $t(r)=r/(1+r)$ the inputs $h$ include nuclear distances
   $r-t$, $t^2$ and six types of pair sums of $t^2$. The exponent
   contains a shared nuclear and pair factor and $h^T w$. Each
   exponential unit contributes its value, derivatives with respect to
   $w$ and additional columns for slopes of the bounded distances.
   Scrambled Sobol weights stay fixed. The fitted parameters are linear
   combinations of the signed outputs. Spatial derivatives include all
   kinetic cross terms. The action never divides by a wavefunction.
   The implementation covers balanced spin blocks with at least four
   electrons. Four- and six-electron tests compare against a direct
   Laplacian and check exchange signs. The spectrum tests use four
   electrons, a single dipole axis and the atomic or axial geometry.
2. The [measurement](resonant_grams.py) forms $S=B^T B$,
   $T=B^T AB$ and $K=(AB)^T AB$ from weighted rows. All three
   are divided by the sampled ground norm squared for each pool.
   This scale matters for paired changes of dipoles. An early exploratory
   calculation omitted it and exaggerated changes to the second Be
   line. All models here use the corrected scale. The 56 atomic
   units give 1,400 real columns. The 20 molecular units have two
   angular prefactors and give 1,480 columns. The normalized action
   metric at the central frequency includes a penalty $\lambda^2 S$
   with $\lambda=0.5$ Ha. Its relative eigenvalue cutoff of $10^{-9}$
   retains 1,023 / 1,028 Be and 1,409 / 1,426 LiH directions.
3. The [mode update](../../../src/jaqmc_contrib_lit/mode_fit.py)
   solves for a change $v_j$ orthogonal to the old modes, ground
   and source on the fit sample. The initial objective is

$$
  \|(A-e_j)(u_j+v_j)\|^2+\lambda^2\|v_j\|^2.
$$

   To preserve source and ground overlaps during normalization, let
   $P$ project onto their joint span. Keep $PU$ unchanged and apply
   an upper triangular transform to $(1-P)(U+V)$ to recover the old
   Gram of $(1-P)U$. The transformed modes retain the previous $e_j,d_j$.
   Only the fit-sample overlaps are fixed. Independent measurements
   of changes to dipoles and Rayleigh energies are in the [line table](resonant_lines.csv).

4. The [solver](resonant_solve.py) subtracts the old explicit poles
   from the parent response and adds the new modes with amplitudes
   $d_j/(e_j-z)$. For this starting vector $X_0(z)$, the shared
   expansion $D$ and per-shift complex amplitudes $a_z$ minimize

$$
  \|(A-z)(X_0(z)+D a_z)-\Phi\|^2 + \lambda^2\|D a_z\|^2,
  \qquad \Phi^T D=0.
$$

   [Residual iteration](../../../src/jaqmc_contrib_lit/defect.py)
   adds six real directions per round for three rounds. It pivots
   whitened real and imaginary residual gradients at even grid indices,
   then recomputes amplitudes at **all** shifts. A separate ablation
   solves for the background with drive $\Phi-\sum_j u_jd_j$.
   For the full solution define $R=(A-z)X-\Phi$ and
   $M=\sum_j (A-e_j)u_j d_j/(e_j-z)$. The [validation](resonant_validate.py)
   measures $\|R\|^2$, $\|M\|^2$ and $\|R-M\|^2$ separately so
   interference is retained. The reported $\rho=\|R\|/\|\Phi\|$
   always includes the pole errors.

## Selection and independent test

The previous development and validation configurations are both
development data here. Stream 467 fits on eight groups of 32,768
original configurations. Stream 521 selects on eight groups of
16,384. On even indices the score averages
$1-(\rho/\rho_0)^2\max(1,L_0/L)$, with subscript zero denoting
the parent. Half the weight goes to the full band, one quarter
to the interval within one width of each parent pole. Neither the
spectral output nor the test measurements are rescaled to match a
line. The overlap-preserving variant was added after inspecting an
exploratory Be development run and before evaluating the fresh tests.

| Candidate | Pole treatment | Additional directions |
| --- | --- | --- |
| prior | Parent | None |
| independent | Regress each pole from the new layer alone | None |
| poles | Incremental, update energies and dipoles by paired differences | None |
| conserved | Incremental, preserve overlaps and pole parameters | None |
| driven | Parent | Full equation |
| separate | Updated | Background equation |
| joint | Updated | Full equation |
| transport | Conserved | Full equation |

All four tuning runs select **transport**. The [ablation table](resonant_bands.csv)
retains every alternative. On the first Be test, driven alone gives
24.39% mean squared residual reduction against 23.82% for transport
after angular projection. Replacing the original pole shapes entirely
increases the mean relative squared defect in all four runs. The
incremental fit is important. The separate mode step has little
advantage over the direct driven solve on this metric.

Streams 541 and 543 supply eight new groups of 32,768 configurations
and symmetry partners per run. Coordinate digests are checked across
splits. Responses are normalized by the ordinary neutral mass.
The [angular estimator](modes.md) uses signed cross products between
partners. All pooled and delete-one squared residuals are positive.
The ordinary full equation is measured separately without angular
projection. Improvements below use paired changes on the same fresh
draws with the two seeds 3842 / 8453 sharing parent checkpoints.

| Independent check | Be | LiH at 3 bohr |
| --- | ---: | ---: |
| Mean reduction in ordinary $\rho^2$ | 19.14% / 19.01% | 7.97% / 8.98% |
| Mean reduction in projected $\rho^2$ | 23.82 ± 1.25% / 21.57 ± 0.86% | 10.06 ± 0.28% / 11.12 ± 0.43% |
| Projected reduction on odd indices | 23.82% / 21.58% | 10.06% / 11.12% |
| Projected reduction above threshold | 12.66 ± 0.66% / 8.84 ± 1.11% | 1.14 ± 0.16% / 1.73 ± 0.32% |
| Ordinary first-peak $\rho$, parent | 13.95 / 13.36 | 6.12 / 6.39 |
| Ordinary first-peak $\rho$, updated | 11.73 / 11.29 | 5.60 / 5.83 |
| First mode energy spread, parent (mHa) | 47.62 / 45.85 | 37.45 / 38.93 |
| First mode energy spread, updated (mHa) | 39.52 / 38.26 | 34.57 / 35.86 |

These percentages average pointwise changes, with equal weights
across the grid. The frequency samples share electronic configurations.
The 5,204 results represent four correlated frequency grids.

## Spectra and external checks

The [full grid](resonant_spectra.csv) covers 0.15 to 0.45 Ha in Be
and 0.05 to 0.40 Ha in axial LiH, with 0.25 mHa spacing. The table
uses actual projected maxima within 9 mHa of each parent pole. Peak
heights are the **total** LIT norm squared, including the wings of
other lines and continuum response. The [peak list](resonant_peaks.csv)
gives local maxima with at least 1% relative prominence.

| System and peak | Maximum (Ha) | Height ± SE | Parent $\rho$ | Updated $\rho$ |
| --- | ---: | ---: | ---: | ---: |
| Be 1 | 0.19400 / 0.19400 | 401,661 ± 4,302 / 397,968 ± 3,903 | 10.63 / 10.63 | 8.77 / 8.76 |
| Be 2 | 0.27425 / 0.27425 | 2,431 ± 16 / 2,346 ± 21 | 0.844 / 0.817 | 0.720 / 0.710 |
| LiH 1 | 0.13375 / 0.13350 | 92,811 ± 1,371 / 94,867 ± 1,354 | 5.02 / 5.26 | 4.46 / 4.66 |
| LiH 2 | 0.21850 / 0.21825 | 18,156 ± 190 / 18,818 ± 237 | 2.57 / 2.57 | 2.40 / 2.40 |

The [NIST Be I levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
and [Fuhr and Wiese, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
give the reference energies and recommended strengths. The inherited
pole errors are +0.054 / +0.006 mHa and −0.018 / +0.142 mHa. The
respective $f=2e_j d_j^2$ errors are +0.13% / −0.46% and
+2.63% / −0.88%. The second strength exceeds the 1% goal on
the first seed. The eight-line comparison
$\sum_j f_j/(2e_j |e_j-z|^2)$ peaks at 395,162 and 2,372 on this
grid. The complete computed peaks differ by +1.64% / +0.71%
and +2.50% / −1.08%. Omitted lines and continuum contributions
limit this comparison. The reference is a partial sum.

The [LiH values in Lamoudi (2013), Tables 2.3 and 2.6](https://biblio.univ-annaba.dz/wp-content/uploads/2014/06/These-Finale-derniere.pdf#page=42)
give 0.132962 Ha and a transition dipole of 0.939528 at 3 bohr
for the first axial transition. Relative to these theoretical values
the first pole errors are +0.861 / +0.577 mHa and −3.86% / −1.49%
in axial strength. A third maximum appears at 0.23825 / 0.23775 Ha,
with heights 29,861 / 29,694.

### Above ionization

The [two-seed distance](resonant_seeds.csv) is the L² norm of
the difference divided by that of the mean. The full curves differ
by 1.45% for Be and 7.83% for LiH. Above threshold they differ by
11.00% and 8.75%, respectively. The change from the parent continuum
within a seed is only 0.12% / 0.14% for Be and 0.025% / 0.021% for
LiH. This is a substantial limitation of the current correction.

* Be has its strongest sampled continuum feature at 0.38725 / 0.39100 Ha
  with heights 1,278 / 1,252. At the first two experimental
  absorption and transmission pairs the computed LIT falls
  71.45% / 74.94% and 41.43% / 33.39%. These markers check structure
  without supplying calibrated heights.
* The largest LiH values are 7,542 / 7,213 at 0.29650 / 0.33650 Ha.
  The first is the lower edge of this interval. Its integrated areas
  of 570 / 568 mask disagreement in the locations of peaks and dips.
  Relative L² differences from [finite CI checks](channels.md) are
  34.46% / 36.41% against T5 and 35.62% / 40.02% against Q5.
  Above threshold they reach 81.35% / 81.90% and 77.13% / 79.31%.
  T5 and Q5 themselves differ by 120.55% there under the symmetric
  comparison. Absolute continuum accuracy remains unknown.

For the same source and self-adjoint Hamiltonian the bound
$\|X-X_{\rm exact}\|/\|X\|\le\|R\|/(\eta\|X\|)$ has estimated
right-hand sides of 8.88 to 9.35 at the first peaks, and 19.64 to
24.94 for responses stacked over the continuum grid. The observed
residual decrease cannot certify quantitative spectral accuracy.

## What limits further improvement

The [round replay](resonant_rounds.csv) recomputes complex coefficients
from the saved reduced equations. With the conserved pole update
as baseline, the ordinary tuning reductions in mean squared residual
ratio are as follows.

| Real directions | Be | LiH |
| --- | ---: | ---: |
| 6 | 5.52% / 5.54% | 3.12% / 2.95% |
| 12 | 8.52% / 8.14% | 3.61% / 3.61% |
| 18 | 8.61% / 8.14% | 3.69% / 3.87% |
| 18, penalty removed | 8.62% / 8.13% | 3.69% / 3.85% |

After 18 directions the mean [remaining regularized gain bound](defect.md)
relative to the initial squared fit residual is at most 0.058% across
these runs. This bound applies to the sampled, source-constrained
exchange space at the specified penalty.

A [second diagnostic](resonant_limit.py) frees all coefficients
in a much larger span. At the grid points nearest the two poles
and five points spanning the continuum, it minimizes

$$
 \min_c \frac{\|(A-z)Bc-\Phi\|}{\|\Phi\|}
 \quad\text{subject to}\quad
 c^\dagger S c=L_{\rm selected}(z).
$$

Here $B$ includes the parent fields and the new raw columns. Adding
the real and imaginary parts of the probes before the rank screen
preserves them to within $4\times10^{-7}$ in the relative center
metric norm. Relative eigenvalue cutoffs are $10^{-10}$ on the
diagonally normalized center metric and $10^{-12}$ on the remaining
overlap. The [constrained solve](../../../src/jaqmc_contrib_lit/packet_bounds.py)
diagonalizes the complex shifted action against the overlap. The
[minimum](resonant_limits.csv) applies only to this retained numerical
span and ordinary fit sample. Its coefficients are never used to
predict a spectrum.

| System | Rank | First probe, fit $\rho$ to minimum | Second probe, fit $\rho$ to minimum |
| --- | ---: | ---: | ---: |
| Be | 1,468 / 1,463 | 11.38 to 10.60 / 10.88 to 10.48 | 0.949 to 0.780 / 0.916 to 0.800 |
| LiH | 1,887 / 1,896 | 5.44 to 5.38 / 5.60 to 5.52 | 2.83 to 2.65 / 2.88 to 2.72 |

The first resonance needs more expressive many-electron functions
at the observed strength. The continuum has a different failure mode.
On the first LiH seed the optimum lowers the fit residual at all five
continuum probes but raises it on four of five tuning probes. At
0.29650 Ha, fit $\rho$ falls from 2.98 to 2.43 while tuning $\rho$
rises from 3.69 to 4.88 and the intensity changes by −9.16%.
The second seed improves all five tuning residuals, yet the transferred
height at 0.32225 Ha changes by −11.88%. Future continuum enrichment
needs to control changes of both sampled action and intensity between
independent groups.

## Reproduction and cost

From the repository root with the LIT environment active, the first
two commands replay the tables and figure from the [archives](results).
The figure requires Matplotlib. The third regenerates the fields,
fits and validation from the parent checkpoints.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_resonant.py" --out /tmp/lit_resonant
python "$d/plot_resonant.py" --output /tmp/lit_resonant/resonant.png
bash "$d/reproduce_resonant.sh" runs/resonant_replay
```

The [replay](reproduce_resonant.sh) checks development coordinate hashes
against the parent run. Matching those hashes requires identical
sampling arithmetic. Archived artifacts include weights, directions,
coefficients, reduced quadratics, digests, independent group
measurements and the diagnostic minimizers. The raw configuration
caches are regenerated locally. Fresh pairs and fields take 9.1 and
2.2 GiB and the pooled fit and tuning Grams take 583 MiB. The full
replay also needs space for the parent development caches.

With those development caches available, [CPU timings](resonant_cost.csv)
per seed are 184 to 267 s for measurement, 13 to 29 s for fitting and
24 to 52 s for the seven constrained probes. Three sequential A100
jobs across all four runs took 13 min 40 s for fresh pairs, 4 min
25 s for parent fields and 5 min 35 s for validation. Fitting again
from the pooled matrices produced identical directions, choices and
coefficients. A separate CPU check formed the residuals directly on
the first fresh group of every run at seven shifts for all eight
candidates. It reproduced the ordinary and projected norms and both
pieces of the squared defect within the validation tolerances.

For $N$ configurations and $M$ raw columns the dense fitting products
cost $O(NM^2)$ and the rank screen costs $O(M^3)$. A reduced solve of
width $k$ costs $O(k^3)$ per shift. The separate diagnostic repeats
a dense generalized eigensolve at each probe. These costs exclude
parent training and do not establish scaling at fixed accuracy with
electron count.
