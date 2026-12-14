# Which parts of the spectral residual can the trial space repair?

At $\eta=0.003$ Ha the Be equation residual decreases at all 600
odd frequencies on each seed after three rounds of refinement.
The first peak still has a residual near 14.5. Even the best possible
further reduction of the regularized fitting objective is below
0.13% everywhere in this particular correction space. This separates
a limitation of the current functions and constraints from the cost
of finding their coefficients.

![Band, ionization region, strong residual and remaining gain](defect.png)

The upper three rows show independent measurements. In the Be
ionization panel, solid vertical lines mark experimental absorption
maxima and dashed lines mark transmission maxima. The bottom row
shows an optimization bound at frequencies excluded from the new
direction selection. The [band statistics](pairs.csv) distinguish
differences between seeds, fitting and independent integration, and
comparison to finite CI. The [peak table](pair_peaks.csv) includes
heights, prominence and full residuals on the measured grid.

## Experiment

The [original ionization experiment](channels.md) motivates including
the long-range angular channels before selecting local corrections.
Both experiments use the [same frozen inputs](local.md), energy zero,
dipole source, width and frequency grid. No experimental strengths,
transition energies, CI vectors, NES excited states or Gaussian
response orbitals enter the fit. The two seeds 3842 and 8453 share
neural ground checkpoints, some initialized from Hartree-Fock.
Independence from that initialization remains untested.

Each fit replays stream 353 with four scrambles of 131,072 electronic
configurations. Each evaluation uses stream 401 with eight new
scrambles of 65,536 per seed and system. The [audit](audit_channels.py)
checks sample hashes against the preceding calculation.
All ablations use the same configurations within each seed.
The metric screen was introduced after inspecting a failure on
Be 3842. These comparisons are exploratory, especially on that seed.
The odd grid indices are excluded only from the three new enrichment
rounds. Earlier pole and local fits used the full grid. All frequencies
use separate evaluation configurations from those used for fitting.

### Trial functions and stability

The [field evaluation](channel_fields.py) differentiates complete
signed products with the Coulomb Hamiltonian. The axial baseline
retains the Be p channel and the LiH s through f channels. The
higher angular model adds axial g and h waves at the same 72 radial
momenta in LiH. Writing $d=\sqrt{1+r^2}$, the dimensionless angular
factors are $2(r/d)^l P_l(z/r)$ for $l\ge 2$, evaluated by a
[regular recurrence](../../../src/jaqmc_contrib_lit/multipoles.py)
even at $r=0$. A single atomic dipole on a scalar ion keeps $l=1$.

For each removal of an opposite-spin pair, the neural dication
amplitude carries the fermionic sign. Multiply it by both assignments
of the active electrons $a,b$ relative to the nuclear charge center.
Use the two dipole contractions

$$
 a_z,\qquad [3 b_z(a\cdot b)-|b|^2 a_z]/(1+|b|^2).
$$

Both multiply $\exp(-\alpha |a|)$, either $1$ or
$\exp(-|a-b|/2)$, and the windowed outgoing sine of the
[ionic calculation](channels.md) at radius 48 bohr. Five dyadic
rates from 1/8 to 2 and 24 momenta $n\pi/48$ give 480 columns.
Coupling p to s or d motion is motivated by
[Altick's Be continuum analysis](https://doi.org/10.1103/PhysRev.169.21).
These same columns also enter LiH.

After removing the parent and truncating normalized overlaps at
$10^{-7}$, define $S_i$ as the Gram matrix of the extra pair
directions on fit scramble $i$ in pooled orthonormal coordinates.
The unfiltered model admits all these directions. The screened
model diagonalizes

$$
 V=\frac{1}{m}\sum_i(S_i-I)^T(S_i-I),\qquad m=4,
$$

and keeps eigenvalues at most $0.5^2/(m-1)$. For any unit retained
combination $u$, the vectors $(S_i-I)u$ sum to zero. Cauchy-Schwarz
then gives $\|(S_i-I)u\|^2\le (m-1)u^T V u$. Thus each individual
fit estimate of the squared norm lies between 0.5 and 1.5.
This is a finite-sample test of the new pair block. It gives no
guarantee for new samples or for Hamiltonian images. The
[solver](channel_solve.py) keeps the first two in-band poles and any
earlier poles fixed, diagonalizing a single Hermitian complement.
The unfiltered comparison records spurious poles even when they
sort below a protected pole.

### Iterative correction and stopping bound

Let $B$ be the signed fields, $W=(H-E_0)B$, $A_z=W-zB$, and
$c_0(z)$ the screened model coefficients. For the original source
$\Phi=B_1$, the [new solver](../../../src/jaqmc_contrib_lit/defect.py)
enriches a shared real space of corrections $v$ by minimizing

$$
 J_z(v)=\|A_z(c_0+v)-\Phi\|^2+\lambda^2\|Bv\|^2,
 \qquad \langle\Phi,Bv\rangle=0.
$$

The constraint preserves the complex fitted source overlap.
The penalty $\lambda=1$ Ha limits changes in amplitude. This scale
was selected in a pilot on the preceding channel matrices. It is
a modeling choice. The reported physical residual always excludes
the penalty and includes the components outside the retained space.

The trial contains unselected local variations and all fitted
poles above the band. Remove the source component and whiten
these directions $D$ so the stacked matrix
$\binom{A_cD}{\lambda BD}$ has orthonormal columns, where $c$ is the
real midpoint of the selection band.
Compute the negative half gradient $g_z$ in these coordinates from
the one-sided action, overlap and squared-action matrices. At each
round, pivot the real and imaginary parts of $g_z/\|Bc_0(z)\|$
on even grid indices. Add eight independent columns, then re-solve
the small complex normal equations on every shift. Repeated pivot
frequencies can supply two different real directions.

The change in the stacked operator from $c$ to $z$ is a shear
with inverse norm $q=(\sqrt{4+t^2}+t)/2$, where $t=|z-c|/\lambda$.
Thus its normal matrix has eigenvalues at least $1/q^2$.
Completing the square gives an exact-arithmetic bound

$$
 0\le J_z(v)-\min_{w\in\mathrm{span}(D)} J_z(w)
 \le q^2\|g_z\|^2 .
$$

The minimum uses complex coefficients. The bound applies to the
sampled regularized objective in this trial, with the same source
constraint. It cannot certify physical spectral errors, missing
channels, the energy zero or sampling error.

## Be observations

The [first](results/be_pairs.npz) and
[second](results/be_repeat_pairs.npz) seed fits retain 203 of 357
and 201 of 342 extra pair directions. Without screening, a 0.01744 Ha
pole has a held-out Rayleigh quotient of 0.93139 Ha on the first seed.
On the other seed a negative pole at −1.63441 Ha remeasures at
1.97657 Ha. Screening removes all intruders below the protected second
pole in both fits. The table covers frequencies above 0.342345 Ha.
Each pair of values follows seed order. The fit discrepancy divides
the L² distance to the independent spectrum by the fitted L² norm.
The seed discrepancy uses twice the difference norm over the sum norm.

| Model | Fit discrepancy | Seed discrepancy | Mean relative residual |
|---|---|---:|---|
| Axial | 0.26% / 0.37% | 8.65% | 2.91 / 2.49 |
| Unfiltered pair | 22.09% / 33.00% | 31.32% | 4.33 / 5.92 |
| Screened pair | 0.26% / 1.02% | 10.08% | 3.05 / 2.86 |
| After three rounds | 0.27% / 0.24% | 10.08% | 2.56 / 2.61 |

The axial baseline still has the closest agreement between seeds.
The new corrections improve the screened solution's residual on
both seeds. For the two seeds the maximum remaining fractional gain
bound over the entire band falls from 11.67% / 10.76% after eight
directions to 0.1233% / 0.0956% after 24. The independent full
relative residual is $\|A_zc-\Phi\|/\|\Phi\|$. Heights are measured
squared norms on a 0.25 mHa grid. Standard errors use delete-one
scramble estimates conditional on fitted coefficients and peak index.

| Peak | Energy (Ha) | Height | Relative residual |
|---|---|---|---|
| First | 0.19400 / 0.19400 | 397,210 ± 4,445 / 391,683 ± 3,036 | 14.46 / 14.44 |
| Second | 0.27400 / 0.27425 | 2,435 ± 10 / 2,342 ± 10 | 1.18 / 1.16 |
| Largest above threshold | 0.38750 / 0.39125 | 1,312 ± 7 / 1,257 ± 4 | 3.05 / 3.23 |

The first-peak residual before the three corrections was 15.34 / 14.66.
The [independently measured protected poles](local.md#independent-checks)
have first and second gap errors within 0.23 and 0.33 mHa across the
two seeds. The largest controlled oscillator strength error is 1.15%.
Those pole estimates are inherited. The actual fitted pole errors
against the [NIST levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
are +0.043 / +0.005 mHa for the first and −0.107 / +0.162 mHa for
the second. Using $2E_j d_j^2$ and the
[Fuhr and Wiese recommendations](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
gives fitted strength errors +0.12% / −0.47% and +2.50% / −1.06%.
The weak fitted strength misses 1% on both seeds. Heights of the full complex
response include tails and changes in its norm.

[Mehlman-Balloffet and Esteva, Table 2](https://adsabs.harvard.edu/pdf/1969ApJ...157..945M#page=7)
report absorption at 1158 Å and transmission at 1117 Å. The two
largest above-threshold peaks are 5.97 and 2.22 mHa below the first
marker. At the second absorption and transmission markers, 1036 Å
and 1021.4 Å, the two independent LIT curves rise from 667 to 805
and 720 to 800 respectively. The experimental downturn is missing.
These wavelengths test structure only. An absorption cross section
has different frequency weighting and broadening from this LIT.

### Isolated ion check

The [three-electron probe](ionic_gap.py) isolates the inner p factor
of the active pair. A five-rate p orbital is antisymmetrized with the
same frozen Be²⁺ network. Each of two core electrons then contributes
five exponential distance factors, first multiplying the active
coordinate and then also the core coordinate. Four groups of 8,192
configurations fit the lowest axial p mode and eight groups remeasure
it on stream 409 per seed. Energies use the original Be⁺ checkpoint
zero. The [NIST Be II centroid](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable6.htm)
is 0.145498 Ha. The [stored matrices](results/ionic_gap.npz) support
paired differences on identical integration groups.

| Columns | Gap error (mHa) | Change from five columns (mHa) |
|---:|---|---|
| 5 | −1.08 ± 5.96 / +3.69 ± 3.39 | 0 / 0 |
| 55 | −4.54 ± 5.56 / −0.48 ± 3.12 | −3.47 ± 1.48 / −4.17 ± 0.86 |
| 105 | −5.02 ± 5.32 / −0.98 ± 3.15 | −3.94 ± 1.60 / −4.67 ± 0.62 |

The energy change is comparable to the chosen broadening. Absolute
errors remain uncertain and the last energy standard deviations are
0.57 / 0.30 Ha. The correlated ionic modes have yet to be incorporated
in the neutral spectra. There is no demonstrated assignment of the
missing absorption feature to an error in this channel alone.

## LiH and the limits of transfer

The same selection, penalty and iteration count apply to the axial
response at 3 bohr. The [first](results/lih_polar_pairs.npz) and
[second](results/lih_polar_repeat_pairs.npz) seeds retain 203 of 350
and 202 of 339 new pair directions. Each unfiltered projection has
five extra poles below the protected second line. All five disappear
under the metric screen. The pre-existing low, nearly dark direction
is retained on both seeds.

| Model | Whole band seed difference | Above 0.296304 Ha | Mean residual above threshold |
|---|---:|---:|---|
| Axial through f | 7.63% | 9.24% | 5.27 / 5.11 |
| Axial through h | 7.61% | 8.99% | 5.21 / 5.10 |
| Unfiltered pair | 7.34% | 8.74% | 5.64 / 5.33 |
| Screened pair | 7.51% | 8.97% | 5.21 / 5.10 |
| Three corrections | 7.52% | 8.97% | 5.11 / 5.01 |

The small change from f to h contrasts with the large change
[previously measured for p to f](channels.md). Extending angular
momentum alone has limited leverage on this grid. The unfiltered
model gives closer seed agreement despite the spurious poles and
larger residuals. Seed agreement alone is insufficient for validation.

| Peak | Energy (Ha) | Height | Relative residual |
|---|---|---|---|
| First | 0.13375 / 0.13350 | 92,533 ± 728 / 96,124 ± 813 | 6.30 / 6.52 |
| Second | 0.21850 / 0.21825 | 18,298 ± 104 / 19,772 ± 128 | 3.21 / 3.37 |
| Third | 0.23800 / 0.23750 | 30,066 ± 219 / 30,297 ± 166 | 9.27 / 10.78 |
| Strongest local maximum above threshold | 0.32925 / 0.33625 | 7,219 ± 35 / 7,239 ± 71 | 5.76 / 5.63 |

The first seed has a still higher value of 7,620 at 0.29650 Ha,
the first grid point in the interval. This boundary value is not
a local maximum. The integrated weights $(\eta/\pi)\int L\,d\omega$
above the threshold are 0.55328 ± 0.00241 and 0.55334 ± 0.00463,
including bound tails. The strongest local maxima remain separated
by 7 mHa. The two spectra differ from the
[Q5 frozen-core comparison](channels.md#reference-sensitivity) by
36.78% / 40.54% over the full band and 77.33% / 79.73% above
threshold, normalizing by the corresponding CI norms. T5 and Q5
themselves differ by 120.55% above threshold using the symmetric
metric. These comparisons leave the true continuum error unresolved.

## What the iterations establish

For each frequency the four runs compare the screened solution and
its third correction on identical independent configurations. The
relative residual uses the ratio of group-mean squared norms under
a square root. It falls at all 5,204 system, seed and grid combinations,
including all 2,600 odd grid cases. The smallest pointwise reductions
are 5.73% / 1.51% for Be and 1.31% / 0.86% for LiH. These are correlated
point estimates across shifts. They are neither independent trials
nor simultaneous significance tests.

In LiH the first-peak residual falls from 6.59 / 6.79 to 6.30 / 6.52.
At every frequency the upper bound on remaining regularized gain
is at most 0.377% / 0.315% in the current trial. A small bound can
coexist with a large residual. The next tests should change the
trial itself, including core relaxation of the ionic factors and
independent radial convergence of the outgoing electron. Other
polarizations, more open ionic channels and larger systems remain
untested here.

## Cost and reproduction

One A100 generated the complete four-run set of overlap, action
and squared-action matrices in 18 min 44 s, including compilation
and output. The caches occupy about 4.5 GiB. Training the earlier
neural checkpoints and the isolated-ion check are separate costs.
CPU times below are elapsed seconds with four BLAS threads on a
shared node. They include all ablations and independent checks.

| System | Raw fields | Eligible corrections | CPU seconds |
|---|---:|---|---|
| Be | 1,612 | 914 / 923 | 61 / 65 |
| LiH | 2,399 | 1,499 / 1,509 | 171 / 121 |

The fit stores 24 directions and complex amplitudes for the last
round. For independent measurement the change in a squared norm
is twice the real inner product between the increment and the
midpoint. This identity applies to both the wavefunction and its
residual, retaining the physical source in the residual midpoint.
With $M$ raw fields, $F$ shifts and $r$ directions, updating
the two norms takes $O(rM^2+rMF)$ work after the initial measurement.
A direct recomputation on both Be runs agreed to a maximum relative
difference below $2.1\times10^{-10}$ in squared norm and
$8.4\times10^{-9}$ in squared residual across all groups, shifts and
rounds. The incremental passes took 1.4 to 2.9 s per round including
a direct fit check. Direct independent passes took about 9 to 13 s.
Dense initial fitting still has quadratic storage and cubic
factorization costs. These two four-electron tests cannot establish
scaling with electron count at fixed physical accuracy.

The first three commands regenerate the comparisons from the
archived reductions. The final two repeat the field measurements.
The [replay script](reproduce_channels.sh) accepts an output directory
followed by the experiment switch. Double precision is enabled in
the field evaluators. The figure requires Matplotlib.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_channels.py" --pairs --out /tmp/lit_pairs
python "$d/plot_channels.py" --pairs --output /tmp/lit_pairs/defect.png
python "$d/ionic_gap.py"
bash "$d/reproduce_channels.sh" runs/pair_replay --pairs
python "$d/ionic_gap.py" --generate --source runs/pair_replay/ionic_gap.npz
```
