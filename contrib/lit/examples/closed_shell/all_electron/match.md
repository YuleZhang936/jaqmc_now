# Matching the outer electron to a learned ion

At $\eta=0.003$ Ha the independent Be continua from two seeds differ by
**5.17%**, down from 10.08% on the same configurations. The axial LiH
difference falls from **9.20% to 3.88%**. The complete curves still differ
by 6.05% and 9.14% respectively, slightly more than before. These
percentages measure reproducibility. The absolute error in the continuum
remains open.

![Full LIT, previous and updated continua on common scales, and independent equation residuals](match.png)

The top row shows the projected LIT $L=\|X\|^2$, with an eight-line
partial sum dashed in Be. The middle rows compare the [previous
solution](scatter.md) with the new solution above the same nominal
ionization threshold. The shades around the curves show one jackknife
standard error from eight independent groups. Vertical dashed and
dotted lines mark experimental absorption and transmission wavelengths.
The last row compares $\rho=\|(H-E_0-z)X-\Phi\|/\|\Phi\|$ over the
original grids with $z=\omega+i\eta$. Gray shading begins at 0.342345
Ha for Be and 0.296304 Ha for LiH.

## Results on independent configurations

Seeds 3842 / 8453 share the earlier neural ground checkpoints.
Each uses 8 groups of 16,384 original configurations (stream 631)
and their angular partners (633). All candidates use the same
configurations within a run. The [test](match_validate.py) evaluates
the full Coulomb Hamiltonian directly, including exchange, the source
and both resonant terms. The approximation to the outer Hamiltonian
described below enters only the fit. The test checks nine shifts against
direct row residuals for each method on the first group. The [archive
audit](audit_match.py) checks the sample hashes, including separation
from the earlier tests, replays the complex corrections and verifies
the compressed pole expansion.

| Independent comparison | Be | LiH at 3 bohr |
| --- | ---: | ---: |
| Full grid mean projected $\rho^2$ reduction | 14.73 ± 1.31% / 9.67 ± 1.89% | 29.30 ± 1.84% / 28.86 ± 1.82% |
| Above ionization | 23.28 ± 1.68% / 14.97 ± 3.69% | 56.21 ± 1.88% / 48.10 ± 1.39% |
| Above ionization on odd indices | 23.34% / 14.99% | 56.25% / 48.11% |
| Above ionization without angular projection | 38.68% / 24.04% | 55.83% / 47.87% |
| Previous mean projected $\rho$ above threshold | 0.930 / 0.788 | 1.912 / 1.713 |
| Updated mean projected $\rho$ above threshold | 0.797 / 0.729 | 1.254 / 1.225 |
| Within-seed continuum L² change | 10.67% / 7.15% | 9.15% / 11.23% |

Reductions average pointwise fractional changes in squared residual.
The projected residual improves at 307 / 327 of 431 continuum points
in Be and all 415 in each LiH run. The frequency samples are correlated.
All group, pooled and delete-one estimates of the squared defect are
positive. The [band table](match_bands.csv) includes the ordinary and
angular estimators, interior and exterior residuals and the alternatives.

### Peak positions and intensities

These are local maxima of the [complete response](match_spectra.csv)
on a 0.25 mHa grid over 0.15 to 0.45 Ha in Be and 0.05 to 0.40 Ha
in LiH. Heights include all backgrounds and omit the $\eta/\pi$ factor.

| System and feature | Position (Ha) | Height ± SE |
| --- | ---: | ---: |
| Be first | 0.19400 / 0.19400 | 411,780 ± 3,606 / 387,931 ± 5,624 |
| Be second | 0.27425 / 0.27425 | 2,507 ± 19 / 2,354 ± 20 |
| Be first broad continuum peak | 0.39025 / 0.39000 | 1,135 ± 10 / 1,187 ± 10 |
| Be next broad peak | 0.43650 / 0.43800 | 800 / 839 |
| LiH first | 0.13375 / 0.13350 | 93,101 ± 1,910 / 97,547 ± 1,469 |
| LiH second | 0.21850 / 0.21825 | 18,180 ± 383 / 19,478 ± 332 |
| LiH third | 0.24050 / 0.23975 | 30,758 / 29,252 |
| LiH first continuum local maximum | 0.30350 / 0.30250 | 7,545 ± 162 / 7,175 ± 88 |
| LiH next shared feature | 0.32250 / 0.32275 | 6,399 ± 125 / 6,651 ± 68 |

The LiH **band maximum** occurs at 0.29650 / 0.30250 Ha.
The first is at the boundary. Its distance to the other maximum falls
from 39.75 to 6.00 mHa. The first **interior** maxima differ by
1.00 mHa. Each has about 3.4% prominence, survives all eight
delete-one comparisons, and has optical and stationary maxima within
one width. The [peak list](match_peaks.csv) includes all peaks with
at least 1% prominence, the closest extrema of those two estimators
within one width and the number of delete-one curves with a nearby peak.
This is an exploratory check. Individual fine features still disagree
between seeds.

### External checks

The [two locked poles](resonant_lines.csv) retain their original parameters.
Against [NIST Be I levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
and [recommended oscillator strengths](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7),
the energy errors are +0.054 / +0.006 and −0.018 / +0.142 mHa.
The errors in $f=2e d^2$ are +0.13% / −0.46% and +2.63% / −0.88%.
One second-line strength misses 1%. The first two measured peak
heights differ by +4.21% / −1.83% and +5.69% / −0.73% from the
eight-line partial sum. A partial sum omits higher lines and the
continuum. It cannot calibrate the entire LIT.

[Mehlman-Balloffet and Esteva, Table 2](https://adsabs.harvard.edu/pdf/1969ApJ...157..945M#page=7)
report absorption at 1158 and 1036 Å. The [continuum comparison](match_markers.csv)
uses the largest LIT value before each corresponding transmission
marker, starting at threshold or the previous transmission marker.
The two peaks fall below the experimental absorption energies by
3.22 / 3.47 and 3.30 / 1.80 mHa. LIT drops from absorption to
transmission by 70.94% / 71.15% and 30.76% / 35.52%.
The first broad continuum maximum of the energy-weighted pole density
$\sum_j 2e_j d_j^2\eta/(\pi|e_j-z|^2)$ is 0.39050 Ha for both seeds.
The density uses the Hermitian model before the last residual fit.
The experimental wavelengths provide structure checks with a different
resolution and observable. They provide no absolute heights here.

For LiH the inherited first pole differs by +0.861 / +0.577 mHa
and −3.86% / −1.49% in axial strength from the [theoretical 3 bohr
values](https://biblio.univ-annaba.dz/wp-content/uploads/2014/06/These-Finale-derniere.pdf#page=42).
Full-curve relative L² differences against [finite CI](channels.md)
are 37.40% / 38.21% with T5 and 37.54% / 40.66% with Q5. These
increase from 34.48% / 36.39% and 35.66% / 40.19% respectively.
Above threshold the new differences reach 81.90% / 81.37% and
76.92% / 76.50%. Those two references themselves differ by 120.55%
above threshold under the symmetric comparison.

## How the joint fit works

The inputs are signed neural fields, their Hamiltonian images and the
dipole source $\Phi$. The earlier [mode calculation](modes.md) and
[ion training](scatter.md) optimized nonlinear wavefunction parameters.
Here the neural parameters stay fixed. The fit determines a common
projected Hamiltonian and the linear coefficients of the response
wavefunction. Peak positions and heights come from locating maxima of
the independently measured norm curve. No NES excited states or external
line data enter the solve. Earlier ground networks had Hartree-Fock initialization.
Testing dependence on the Gaussian basis used there requires an
end-to-end comparison. This experiment covers four-electron closed
shells, a single open residual ion and one dipole axis.

1. **Joint space.** The [solver](match_solve.py) restores the previous
   neutral functions and all 456 Be or 1,824 LiH ionic columns.
   The two explicit resonant wavefunctions include their components
   in the older basis as well as the new exchange terms. Subtracting
   only their newest columns would leave parts of these poles in the
   background. The fit uses the previous stream 541 Grams, two pools
   of four groups of 32,768 original configurations each, divided by
   each pool's ground mass. Stream 521 (two pools of four groups of
   16,384) is development data. We compared solver variants, rank
   cutoffs and radial matching on these data, including comparisons
   across seeds. The primary comparison is fixed at **refined** for
   both seeds and both systems. The score column in the band table
   gives the earlier development criterion for context.
2. **Action screen.** With $A=H-E_0$, write $S=B^TB$, $T=B^TAB$,
   $K=(AB)^TAB$ for the measured weighted products. At the mean
   above-threshold grid energy $c$, diagonalize the diagonally
   normalized matrix

$$
 G=K-c(T+T^T)+(c^2+0.1^2)S .
$$

   Whiten the directions above $10^{-8}$ of the largest eigenvalue,
   impose $S$-orthogonality to the ground and both old poles, then
   diagonalize $S$ in this metric. The eigenvalue $s$ corresponds to
   $\|(A-c)v\|/\|v\|=\sqrt{1/s-0.1^2}$. Normalizing modes below
   0.55 Ha in $S$ gives the background basis $Q$. All other retained
   positive-mass modes remain available for residual corrections.

3. **Direct ionic term.** [Independent integration](match_ion.py) uses
   the learned ion on eight groups of 16,384 ionic training draws.
   Its norm and Rayleigh energy come from the previous ionic tuning
   moments. Integrate the electrostatic potential of the nuclei and
   normalized ionic density with the same radial waves as the final
   open block $O$ of the previous calculation. These are 128 gated
   radial sines per angular degree with inner length 8 bohr and
   cutoff 1.55 times the original radial extent. For a site at radius
   $a$ and polar angle $\theta_a$ with signed potential weight
   $w$, its azimuthally averaged coefficient of $P_j(\cos\theta)$ is

$$
 w P_j(\cos\theta_a)\frac{\min(r,a)^j}{\max(r,a)^{j+1}}.
$$

   Here sites need not lie on the axis. Sorting the radii and computing
   cumulative sums avoids a dense radius-by-site array. Angular
   integration needs multipoles only through twice the largest degree.
   The [radial quadrature](../../../src/jaqmc_contrib_lit/channel_matching.py)
   uses 12 Gauss points per panel and the weak kinetic form. It gives
   direct matrices $S_d,T_d$ and exterior mass weighted by
   $1-\exp[-(r/23)^8]$. The [tests](../../../tests/test_channel_matching.py)
   compare against direct strong Laplacian integration in a Coulomb
   field for p waves and the axial s through f block.

4. **Matching.** Retain direct mass eigenvalues above $10^{-5}$ of
   the largest. Diagonalize exterior mass in this normalized space
   and collect the modes with exterior fraction above 0.1 into $P$.
   Let $S_{OO},T_{OO}$ be the sampled matrices of the open block and
   $S_{OQ}$ its sampled overlaps with $Q$. Define

$$
 C=P(P^TS_{OO}P)^{-1}P^TS_{OQ},\quad
 M=Q^TSQ+C^T(S_d-S_{OO})C,\quad
 J=Q^TTQ+C^T(T_d-T_{OO})C .
$$

   The replacement changes only the term with two projected factors.
   It keeps the cross terms with short-range components. Exchange
   between the outer electron and the ion is omitted in the direct
   replacement. Some retained functions have appreciable interior
   weight, so the approximation can bias both energies and strengths.
   Source overlaps are still measured on the complete configurations.

5. **Symmetric Hamiltonian.** Put $T_Q=Q^TTQ$ and compute the original
   sampled leakage Gram $Y=Q^TKQ-T_Q^TT_Q$. Let $X$ be the inverse
   lower Cholesky factor of $M$. Diagonalize $XYX^T=V\Lambda V^T$
   and write $D=V^TXJX^TV$. For a pair of asymmetric estimates take

$$
 H_{ij}=\frac{\lambda_i D_{ij}+\lambda_j D_{ji}}
                    {\lambda_i+\lambda_j}.
$$

   This minimizes the Frobenius error with column weights
   $1/\lambda_j$. A floor of $10^{-12}\max(1,\lambda_{\max})$
   protects null modes. Leakage is a proxy for noise. This construction
   does not estimate the sampling covariance. A single diagonalization
   of the resulting symmetric operator gives the background response
   at all shifts. Restore the old poles with coefficients $d_j/(e_j-z)$.

6. **Refinement.** For the matched solution $X_0$ the [residual
   iteration](../../../src/jaqmc_contrib_lit/defect.py) adds eight
   real directions per round for three rounds in the remaining
   action modes. Pivots use even grid indices and complex amplitudes
   are solved at every shift. The minimized quantity is

$$
 \|(A-z)(X_0+D a_z)-\Phi\|^2+(0.5\,\mathrm{Ha})^2\|D a_z\|^2,
 \qquad \Phi^TD=0 .
$$

   Here $D$ denotes the real correction directions. These are also
   orthogonal to $Q$ and the fixed modes on the sampled fit metric.
   The [round replay](match_rounds.csv) gives the gain against the
   matched fit and the remaining regularized gain bound in this
   screened subspace. The latter averages below 0.32% above threshold
   after 24 directions. The bound excludes new neural functions.

### Which parts matter

The [seed table](match_seeds.csv) uses $2\|L_1-L_2\|_2/\|L_1+L_2\|_2$.
The following entries use only the above-threshold interval.

| Method | Be | LiH |
| --- | ---: | ---: |
| Parent | 10.08% | 9.20% |
| Average, arithmetic symmetrization | 5.53% | 5.13% |
| Weighted, leakage weights | 5.26% | 6.78% |
| Narrow, matched with 0.35 Ha screen | 7.41% | 3.57% |
| Matched, 0.55 Ha screen | 5.17% | 3.88% |
| Refined, plus 24 directions | 5.17% | 3.88% |

Refitting the whole background accounts for most of the change in Be.
The radial replacement has a larger effect on LiH. The leakage weights
alone reduce the first LiH seed's continuum squared residual by 52.14%
against the parent, compared with 24.55% for arithmetic averaging.
They increase the seed discrepancy in that comparison. The residual
directions make only small changes to the new continuum shapes.

## What is still missing

The projected first-peak residual falls to 8.62 / 8.19 in Be and
4.01 / 4.16 in LiH. Without angular projection it is 10.44 / 10.06
and 4.63 / 4.78. For a fixed real source and self-adjoint Hamiltonian
the stacked continuum bound $\|R\|/(\eta\|X\|)$ on
$\|X-X_{\rm exact}\|/\|X\|$ is estimated at 20.78 / 18.37 and
10.14 / 9.87. It remains too large for an accuracy guarantee.

The [three intensity estimates](match_estimates.csv) use the physical
norm, optical identity and stationary functional described in
[the ion study](scatter.md). For shifts $z_i,z_j$ separated by
one width, an exact response also satisfies

$$
 X_i^\dagger X_j=
 \frac{\Phi^T X_j-(\Phi^T X_i)^*}{z_j-z_i^*}.
$$

Normalize the difference by $\sqrt{L_iL_j}$ before taking the RMS
above threshold. The discrepancies change from 3.46% / 5.94% to
8.13% / 3.95% in Be and from 1.51% / 1.05% to 1.73% / 0.58% in LiH.
Thus some cross-frequency errors increase even as the physical
residual improves. The LiH stationary maxima are at 0.31125 / 0.30100
Ha and are sensitive to omitting individual groups.

### How much strength does the finite space carry?

The [Thomas–Reiche–Kuhn sum rule](https://web.stanford.edu/~oas/SI/QM/Atkins05.pdf#page=555)
gives total oscillator strength four for the full nonrelativistic
four-electron problem. For one Cartesian dipole this follows by
taking the ground expectation of the double commutator
$[D,[H,D]]=4$. The [independent source check](match_sum.py)
measures $2\langle\Phi|A|\Phi\rangle$ with the actual approximate
ground state and energy zero. The [moment table](match_moments.csv)
compares this with $\sum_j 2e_j d_j^2$ over every pole of the matched
Hermitian model before residual refinement.

| Ordinary measurement | Be | LiH |
| --- | ---: | ---: |
| Source energy-weighted strength | 3.93 ± 0.07 / 4.06 ± 0.06 | 4.06 ± 0.13 / 4.06 ± 0.08 |
| Strength of all retained poles | 1.652 / 1.651 | 1.866 / 1.861 |
| Strength of poles in the plotted band | 1.447 / 1.441 | 1.003 / 1.013 |
| Pole mass relative to sampled source mass | 92.44% / 94.39% | 87.68% / 88.90% |

The energy weighting reveals a large deficit despite the high fraction
of source mass. Missing strength can reside outside the plotted
frequency interval. This comparison alone cannot assign it to a
specific energy or bound the plotted height errors.

### Can restoring the missing strength fix the spectrum?

The [source calculation](source_complement.py) tests the missing
component directly. In the original sampled metric let $P$ project
onto the ground, the two fixed modes and $Q$. Set $g=(1-P)\Phi$.
The previous 24 directions are orthogonal to both the source and this
low space. Compute

$$
 m=\langle g,g\rangle,\quad e=\langle g,Ag\rangle/m,\quad
 \sigma^2=\|Ag\|^2/m-e^2.
$$

The [measurement](check_complement.py) repeats all 5,204 shifts and
both angular estimators on stream 631. These configurations are
independent of the linear fits. The preceding results on this stream
motivated the comparison, so this is an exploratory follow-up.
All alternatives retain the two calculated low poles.

* **Pole** adds $g/(e-z)$ to the refined response without refitting.
  The extra pole has oscillator strength $2em$. The sum in the
  [moment comparison](complement_moments.csv) adds it to the finite
  Hermitian pole list. This diagnostic neglects coupling and the
  frequency-dependent residual corrections. No sum rule enters the fit.
* **Source** adds $g$ to the 24 real directions and refits all
  25 complex coefficients with the same penalty as before. The new
  direction can change overlap with the source.
* **Inverse** instead adds the direction in the remaining screened
  basis $W$ with maximum source overlap per unit regularized action
  at the full grid midpoint $c$. For the original sampled matrices,

$$
 G_c=K-c(T+T^T)+(c^2+0.5^2)S,\qquad
 b\propto W(W^T G_c W)^{-1}W^T S e_0 ,
$$

  where $e_0$ selects the source column. Since $D^T S e_0=0$ and
  $D$ belongs to the span of $W$, $D^T G_c b=0$. This restores the
  direction excluded by the source constraint in the midpoint metric.
  It keeps the other 24 directions fixed and refits all coefficients.

| Paired diagnostic | Be | LiH |
| --- | ---: | ---: |
| Measured $e$ (Ha) | 4.65 / 4.76 | 3.02 / 2.96 |
| Measured $\sigma$ (Ha) | 4.18 / 4.20 | 2.43 / 2.39 |
| Strength of finite poles plus one effective pole | 4.003 / 3.955 | 3.991 / 3.979 |
| Pole, continuum $\rho^2$ reduction | −16.71% / −19.12% | −6.14% / −6.36% |
| Source, continuum $\rho^2$ reduction | 1.30% / 1.98% | 2.41% / 2.55% |
| Inverse, continuum $\rho^2$ reduction | 5.98 ± 0.74% / 7.40 ± 0.34% | 4.31 ± 0.32% / 4.90 ± 0.25% |
| Inverse, full grid $\rho^2$ reduction | 8.39% / 10.09% | 14.65% / 14.81% |
| Inverse, continuum L² change | 0.0044% / 0.0055% | 0.0085% / 0.0063% |

The [audit](audit_complement.py) reconstructs each correction and
computes [paired differences](complement_bands.csv) relative to
**refined** on the same samples. Reductions use angular projection and the same
pointwise averaging as above. Inverse improves the measured squared
defect at all 1,692 above-threshold points across systems and seeds,
also confirmed without angular projection. Pole improves none,
despite nearly recovering the total strength. The large measured
energy spread of $g$ explains why a single sharp pole is a poor
description of this component. None of the three variants moves
the continuum maximum on either grid. The first-peak residual and
the two-shift discrepancy barely change. Restoring one source
direction is insufficient to establish an accurate continuum or a
resolved high-energy spectrum. A useful next test would couple the
residual near the measured peaks back into the low-action space
and check both intensities and residuals on new draws.

## Reproduction and cost

From the repository root with the LIT environment active, the first
three commands replay the [archives](results) and figure. Matplotlib
is needed for plotting. The last command regenerates the fields and
measurements using the upstream neural checkpoints and readouts.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_match.py" --out /tmp/lit_match
python "$d/audit_complement.py" --out /tmp/lit_match
python "$d/plot_match.py" --output /tmp/lit_match/match.png
bash "$d/reproduce_match.sh" runs/match_replay
```

The [script](reproduce_match.sh) accepts an optional second argument
pointing to the previous scatter replay directory to reuse its
training configurations and Grams. Regenerating these samples
requires compatible arithmetic to reproduce the coordinate digests.
Sixteen archives contain the radial moments, compressed background,
normal equations, raw source measurements and per-group validation
for all six alternatives. The compressed expansion retains 136 to 322
directions with relative error below $6\times 10^{-11}$ in the
energy-weighted pole coefficient norm. The primary validation uses
this reconstruction. The three intermediate comparison models are
regenerated from the development Grams.

The eight additional source comparison archives contain the two
directions, reduced systems and paired observables. The follow-up
uses the archived matched model as a common control. After the
default replay above, its measurements can be regenerated with

```bash
out=runs/match_replay
for tag in be be_repeat lih_polar lih_polar_repeat; do
    fit="$out/${tag}_complement.npz"
    python "$d/source_complement.py" "$tag" --input "$out/previous/grams/$tag" --output "$fit"
    python "$d/check_complement.py" "$tag" --input "$out" --fit "$fit" --output "$out/${tag}_complement_test.npz"
done
python "$d/audit_complement.py" --source "$out" --out "$out"
```

For both systems and seeds, direct evaluation of the parent on the
first group of stream 571 reproduced the previous squared norms and
residuals to relative error below $4\times10^{-13}$ at every 23rd
grid point and the endpoint. A separate CPU replay of the first Be
ion and joint fit reproduced the archived model exactly apart from
timing. On the same eight groups of stream 631 the CPU and GPU
validation arrays for mass, observables, the two-shift check and
exterior tests differed by less than $4\times10^{-12}$ in relative
Euclidean norm for each array.

The [cost table](match_cost.csv) excludes upstream training and
development caches. Per seed the ion calculation took 1.1 to 1.3 s
on CPU and the fit including alternatives took 6.7 to 78.5 s. Three
sequential single-A100 jobs took 9 min 55 s for fresh pairs, 3 min
37 s for fields and 3 min 4 s for validation across all four runs.
The four source follow-ups used another 2 min 56 s on one A100.
Their CPU fits took 6.8 to 29.9 s each. The dense screens scale
cubically with the number of columns.
After the eigensolve, the pole denominators require work linear in
the rank per shift. The residual solve is cubic in the correction
width per shift. Fixed-accuracy scaling with electron count, multiple
open ion states and general molecular orientations remain unverified.
