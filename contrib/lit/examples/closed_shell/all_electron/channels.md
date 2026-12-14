# Resolving the ionization region in a shared neural space

At a Lorentz half-width of 0.003 Ha the discrepancy between the
two Be spectra above the nominal ionization threshold falls from
53.95% to 8.49% when the complement uses a single Hermitian
Hamiltonian. Adding 16 directions chosen by the equation residual
gives 9.02%. The change of solver accounts for most of the gain.
The full equation and the second absorption feature above
threshold still show substantial errors.

![Bound spectra, high-frequency structure and full residuals](channels.png)

All curves use the original frequencies, source and broadening.
The upper row shows the axial response across the full computed
band. The middle rows compare the solvers and channel expansions
above the original model threshold. The lower row gives independently
measured residuals for the adaptive (dotted) and complete (solid)
calculations. Colors identify seeds 3842 and 8453.
The [band tables](channels.csv) and [all grid peaks](channel_peaks.csv)
include each ablation and the integration uncertainties.

## What is fitted

The frozen inputs are neural wavefunctions of the neutral, cation and
dication, [earlier trained correlations](product.md) and the
[local dipole study](local.md). The two seeds share these underlying
ground checkpoints. They vary trial features, earlier active fits
and quadrature. Neither experimental data nor CI transitions enter
the fitting procedure. No NES excited states or Gaussian response
orbitals enter the solver. The effect of Hartree-Fock initialization
on the final neural accuracy remains open.

For signed basis functions $B$, let $W=(H-E_0)B$, with the fixed
centered dipole source $\Phi$ in the first column of $B$. The
[measurement](channel_fields.py) differentiates all products before
forming the weighted matrices

$$
 S=B^T B,\qquad T=B^T W,\qquad K=W^T W.
$$

Each group uses its own neutral normalization. The one-sided matrix
$T$ may be asymmetric. Four scrambles of 131,072 configurations replay
the earlier fitting stream 353, including the coordinates used for
the cross-fitted dipole controls. Their hashes match the earlier run.
No peaks are fitted to line shapes. All comparisons use eight new
scrambles of 65,536 configurations per seed on stream 397. The earlier
stream 359 informed the choice of solver. The new comparisons are
exploratory. Error bars use delete-one-scramble jackknives conditional
on the fixed model and maximum index.

### One operator over the band

* **Constrained** repeats the previous calculation. It fixes the
  amplitudes of the poles below the top of the band and minimizes the
  full complex residual in the high complement for every shift.
* **Locked** keeps the first two in-band poles and any directions
  below the band. They come from the neural fit. This also preserves
  their controlled dipoles. A [new projection](../../../src/jaqmc_contrib_lit/band_fit.py)
  orthonormalizes the remaining span against them in $S$. Inside
  this complement, diagonalize $K$ and estimate each off-diagonal
  Hamiltonian entry using the action on the lower-action-norm column,
  averaging both orders for ties. Diagonalize this single real
  symmetric matrix and combine it with the fixed poles. This omits
  couplings between the two blocks. Residuals always use the full
  $W$ and the original $\Phi$.
* **Adaptive** expands the locked span twice, drawing four shifts
  per round above the cation minus neutral energy. For $Q$ projecting
  off the retained space and $D$ the unused orthonormal candidates,
  the [growth rule](growth.md#adaptive-correction) pivots the Gram
  of $Q R(z)/(\eta\|X(z)\|)$, then minimizes
  $\|Q R(z)+Q(A-z)Db\|^2$ with $A=H-E_0$. Independent real and
  imaginary corrections grow the span. Each round recomputes the
  locked projection on that span.
* **Complete** admits all additional directions above a relative
  overlap cutoff of $10^{-7}$. Completeness here refers only to this
  finite candidate set. **Angular** and **polarization** retain one
  family at a time in LiH.

In the three Hermitian constructions, the frequency dependence is
$c_j(z)=d_j/(E_j-z)$ with $z=\omega+i\eta$. The total fitted norm
is the sum of $|c_j|^2$. The reported norms are measured directly
on fresh configurations. As an independent consistency test for a
self-adjoint problem with the physical source,

$$
 \eta\|X\|^2=\operatorname{Im}\langle\Phi,X\rangle.
$$

The identity discrepancy divides the L² difference of the two norm
estimates by the L² norm of the direct curve. Source corrections,
finite integration and the constrained high solve can all affect
this statistic. Even an exact identity for a finite Hermitian matrix
does not imply a small physical residual.

### The new ionic functions

For each removal $i$, $r_i$ is the electron coordinate relative to
the nuclear charge center, $d_i=\sqrt{1+|r_i|^2}$ and $a_i$ is the
signed FermiNet amplitude of the remaining ion. The
[coupled waves](../../../src/jaqmc_contrib_lit/multipoles.py) use

$$
 F_i(k,R)=a_i [1-(d_i/R)^8]_+^3 \sin(kd_i)/d_i .
$$

LiH gains the two long-range axial harmonics
$(3z_i^2-|r_i|^2)/d_i^2$ and $z_i(5z_i^2-3|r_i|^2)/d_i^3$
times $F_i$, summed over removals, at the same 72 momenta as the
earlier s and p channels. In both systems a local ionic variation
uses $p_i=\sum_{j\ne i}r_j\exp(-\alpha d_j)$ for
$\alpha=0,1/4,1/2,1,2$. Its two factors are

$$
 p_{iz},\qquad
 \frac{3 z_i(r_i\cdot p_i)-|r_i|^2 p_{iz}}{d_i^2}.
$$

These multiply $F_i$ at $R=40$ bohr with $k=n\pi/R$ for
$n=1,\ldots,24$. This gives 240 candidates per system. Only
axial polarization has been tested on these closed shells. A
general molecular calculation would also have to cover additional
angular components and open ionic thresholds.

## Independent spectral checks

The grids run from 0.15 to 0.45 Ha for Be and 0.05 to 0.40 Ha
for LiH at 3 bohr. Both have spacing 0.00025 Ha. The same nominal
thresholds as in the earlier work, 0.342345 and 0.296304 Ha, split
the grids for comparisons between seeds. The shift selection uses
the updated fitted thresholds. The symmetric relative difference
is $2\|L_1-L_2\|_2/\|L_1+L_2\|_2$. Areas use
$(\eta/\pi)\int L\,d\omega$ on the specified interval.
They include the tails of nearby bound lines. Maxima in an interval
may occur at its edge. The separate peak list requires local
prominence of at least 10.

### Be

The following pairs are in seed order
[3842](results/be_channels.npz) and [8453](results/be_repeat_channels.npz).
The table uses the part of the band above the nominal threshold.

| Method | Maximum (Ha) | Height | Area | Difference | Identity discrepancy | Residual at maximum |
|---|---|---|---|---:|---|---|
| Constrained | 0.37750 / 0.41275 | 3,607 / 1,677 | 0.10989 / 0.08530 | 53.95% | 16.21% / 7.03% | 8.98 / 3.22 |
| Locked | 0.38775 / 0.39150 | 1,318 / 1,248 | 0.07357 / 0.07431 | 8.49% | 2.28% / 2.01% | 3.25 / 3.27 |
| Adaptive | 0.38775 / 0.39175 | 1,330 / 1,241 | 0.07355 / 0.07432 | 9.02% | 2.33% / 2.02% | 3.24 / 3.23 |
| Complete | 0.38750 / 0.39100 | 1,350 / 1,246 | 0.07424 / 0.07504 | 9.65% | 2.34% / 1.98% | 3.31 / 3.25 |

[Mehlman-Balloffet and Esteva, Table 2](https://adsabs.harvard.edu/pdf/1969ApJ...157..945M#page=7)
report an absorption maximum at 1158 Å and a transmission maximum
at 1117 Å. These correspond to 0.393466 and 0.407908 Ha. The
adaptive calculation gives intensities of 1,089 and 387 at those
two energies for seed 3842 and 1,201 and 425 for 8453. Both curves
fall across the feature. Their strongest above-threshold maxima
are 5.72 and 1.72 mHa below the absorption marker. The data also
show absorption near 1036 Å and transmission near 1021.4 Å. Both
adaptive curves rise between those last two markers. The second
structure is unresolved. These comparisons use the raw experimental
markers. The finite-width LIT of the dipole spectrum differs from
an absorption cross section in energy weighting and resolution.
The observations do not calibrate absolute heights.

The mean above-threshold equation residual changes from 2.97 to 2.79
and from 2.11 to 2.48 between constrained and adaptive. The strong
first bound peak still has a residual near 15. Independent line
measurements appear in the [local study](local.md#independent-checks).
On stream 397 the first adaptive heights at 0.194 Ha are
398,929 ± 4,448 and 381,755 ± 3,113. On stream 379 the previous
controlled heights were 398,193 ± 291 and 391,969 ± 299. The
shorter, more diffuse integration gives a lower value for 8453
even when replaying the previous solver on the same configurations.
Its first height is correlated with the squared source norm across
the eight groups (Pearson 0.97). This comparison leaves a sampling
uncertainty beyond the apparent stability of the peak position.
No renormalization to a target height has been applied.

### LiH

The two extra angular channels have the largest effect in LiH.
The table lists paired results for [3842](results/lih_polar_channels.npz)
and [8453](results/lih_polar_repeat_channels.npz). Only the first
difference column covers the whole grid. The rest of the table uses
the interval above the nominal threshold.

| Method | Full band difference | Above difference | Area | Mean residual | Identity discrepancy |
|---|---:|---:|---|---|---|
| Constrained | 19.90% | 56.34% | 0.6642 / 0.6304 | 5.74 / 5.36 | 5.95% / 5.18% |
| Locked | 16.50% | 54.68% | 0.5189 / 0.5691 | 9.24 / 7.54 | 0.97% / 3.15% |
| Adaptive | 13.30% | 39.32% | 0.5330 / 0.5669 | 8.44 / 7.52 | 1.00% / 2.87% |
| Complete | 8.43% | 12.79% | 0.5563 / 0.5469 | 5.50 / 5.11 | 0.53% / 3.69% |
| Angular | 7.35% | 9.41% | 0.5555 / 0.5456 | 5.43 / 5.07 | 0.52% / 3.65% |
| Polarization | 16.17% | 52.72% | 0.5110 / 0.5666 | 9.20 / 7.43 | 1.05% / 3.14% |

The angular-only variant uses all 144 extra long-range directions.
The adaptive calculation retains just 16 real corrections from both
families. That budget misses much of the change. The extra local
polarization functions on their own leave large discrepancies.
These comparisons support including the long-range angular channels
in the parent space before growing short-range corrections.
The recommendation follows inspection of the evaluation curves.

| Complete model | Peak (Ha) | Height | Full residual |
|---|---|---|---|
| First | 0.13375 / 0.13350 | 93,263 / 96,522 | 6.38 / 6.81 |
| Second | 0.21850 / 0.21825 | 18,426 / 19,492 | 3.37 / 3.57 |
| Third | 0.23775 / 0.23700 | 29,494 / 30,335 | 9.28 / 11.07 |
| Strongest above threshold | 0.30575 / 0.33575 | 7,579 / 7,247 | 6.10 / 5.75 |

The above-threshold areas agree within 2% but the largest of several
shallow maxima moves by 30 mHa between seeds. They cannot be assigned
to the same physical resonance from these results. The complete
spectra differ from the Q5 frozen-core comparison by 37.10% and
40.97% across the band, 28.41% and 33.44% below threshold and
77.17% and 78.68% above. Each comparison divides by the CI L² norm
on that interval. The full real-space residuals remain too large
to establish accuracy independently of the comparator.

### Reference sensitivity

The [independent CI runs](../nes_molecules/lih_controls.py) freeze
the lowest doubly occupied orbital and retain 120 singlet transitions
in the axial sector. D, T and Q denote aug-cc-pVDZ, aug-cc-pVTZ and
aug-cc-pVQZ. The suffix counts midpoint s, p and d layers with
exponents $0.05/3^j$ starting at $j=0$. The
[stored lines](../nes_molecules/lih_controls.npz) reconstruct the
curves on the full NQS grid. The audit also reconstructs the older
30-transition D0 control on its original 351-point grid.

| Control | Orbitals | First peak (Ha / height) | Second peak (Ha / height) | Highest above threshold (Ha / height) | Area above |
|---|---:|---|---|---|---:|
| D0 | 32 | 0.13125 / 103,953 | 0.21525 / 16,241 | 0.36350 / 38,648 | 0.3623 |
| D5 | 77 | 0.13175 / 104,008 | 0.21450 / 18,119 | 0.33550 / 31,979 | 0.5608 |
| T3 | 96 | 0.13425 / 98,630 | 0.21700 / 18,791 | 0.31925 / 48,698 | 0.5023 |
| T5 | 114 | 0.13425 / 98,626 | 0.21700 / 18,778 | 0.32350 / 42,396 | 0.5091 |
| T7 | 132 | 0.13425 / 98,625 | 0.21700 / 18,777 | 0.32375 / 41,695 | 0.5072 |
| Q0 | 126 | 0.13500 / 97,354 | 0.21775 / 18,895 | 0.37900 / 44,504 | 0.7766 |
| Q5 | 171 | 0.13500 / 97,334 | 0.21750 / 18,808 | 0.31625 / 34,085 | 0.4765 |

T5 and T7 differ by 0.84% below and 8.85% above the threshold.
T5 and Q5 differ by 15.33% below and 120.55% above. The latter
change makes an absolute continuum accuracy claim premature.
[Blunt et al., Table I](https://kclpure.kcl.ac.uk/ws/portalfiles/portal/73695495/Density_matrices_in_full_BLUNT_Accepted7June2017_GREEN_VoR.pdf#page=11)
also observe dependence on orbital space in all-electron FCIQMC.
Their geometry is 1.5957 Å, slightly different from this calculation.

## Compression and cost

The [compression test](compress_channels.py) with [archived errors](results/compression.npz) starts from the complete
fitted Hermitian model $H_f$ and its dipole vector. The initial real
span holds the locked vectors and the source. On each iteration,
solve the reduced Galerkin equation. Add the real and imaginary
parts of $-(H_f-z)^{-1}R_f$ for the largest value of
$\|R_f\|/(\eta\|X_f\|)$ among the even grid indices. The stopping
value $1-1/\sqrt{1.02}$ bounds relative norm-squared error within
this finite model. Odd points are withheld from the selection.
The audit measures the actual error against all fitted poles at
every frequency. This check uses no CI data.

| System and seed | Full rank | Reduced rank | Shifts | Largest odd-point relative error | Fit and evaluation CPU seconds |
|---|---:|---:|---:|---:|---:|
| Be 3842 | 792 | 75 | 36 | 1.16 × 10⁻⁷ | 58.5 |
| Be 8453 | 801 | 75 | 36 | 2.44 × 10⁻⁸ | 51.3 |
| LiH 3842 | 1,325 | 140 | 68 | 2.67 × 10⁻⁷ | 119.0 |
| LiH 8453 | 1,344 | 136 | 66 | 4.54 × 10⁻⁷ | 151.8 |

The final column gives wall time with two BLAS threads for all
variants including independent evaluation. The extra compression
audit took about 0.2 to 1 second per archived spectrum with one
BLAS thread. Generating all four sets of matrices took 18 min 41 s
on one A100, including compilation and output. Training checkpoints
and the previous correlations are separate costs.

This is a compression of an already fitted operator. It still needs
the initial dense matrices and their diagonalization. Storage is
quadratic and dense factorization cubic in retained dimension.
The measured reduction preserves the finite-model response while
the physical residuals above remain large. Both systems have four
electrons, so scaling at fixed physical accuracy is undetermined.

## Reproduction

The [audit](audit_channels.py) verifies the fitting hashes, locked
moments and equality of the fitted norm to its Hermitian pole sum.
The first commands use the archived reductions. The final two
commands separately repeat the independent CI and neural calculations.
The neural replay writes about 3.3 GiB of temporary matrices.
The field evaluation uses JAX with double precision.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_channels.py" --out /tmp/lit_bands
python "$d/compress_channels.py" --output /tmp/lit_bands/compression.npz
python "$d/plot_channels.py" --output /tmp/lit_bands/channels.png
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python "$d/../nes_molecules/lih_controls.py" --output /tmp/lit_bands/lih_controls.npz
bash "$d/reproduce_channels.sh" runs/channel_replay
```
