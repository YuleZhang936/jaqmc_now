# Neural corrections to the resonant modes and the residual ion

The [two-shell calculation](shells.md) had accurate Be line positions
and very large residuals. Two changes address different parts of
that discrepancy. The first varies the low modes of the signed neural
response. The second lets the outgoing electron carry a change in the
three-electron ion. We also project the full solution onto known angular
symmetries. Both systems have four electrons. LiH has an internuclear
distance of 3 bohr and axial polarization.

![Independent response, continuum, equation defect and radial partition](modes.png)

The figure uses the two independent integration and training seeds
3842 and 8453 with shared parent checkpoints. Blue shading indicates
energies above the calculated ionization threshold. The vertical markers
are [Be absorption and transmission wavelengths](shells.md#experimental-structure-and-prediction-beyond-the-original-band).
The vertical scale is the LIT norm at $\eta=0.003$ Ha. The measurements
cover 0.15 to 0.45 Ha for Be and 0.05 to 0.40 Ha for LiH in 0.25 mHa
increments. Absolute accuracy in the continuum is still open.

## What enters the fit

Write $A=H-E_0$, $z=\omega+i\eta$, $R=(A-z)X-\Phi$ and
$\rho=\|R\|/\|\Phi\|$. The inputs are nuclear coordinates, charges,
spins, signed NQS fields and the previous calculated solutions. All
target energies for training are poles of that solution. Reference
energies, heights, CI wavefunctions and spectra enter only the checks.
There is no NES excited-state training. Some earlier neural checkpoints
used Hartree-Fock initialization. Independence from that initialization
or its Gaussian basis still needs an end-to-end test.

1. [Compression](mode_span.py) restores the two-shell response including
   the 24 previous residual directions. It exposes the two lowest
   in-band poles separately. SVD on the real and imaginary amplitudes
   of the remaining poles gives 165 / 162 fields in Be and 349 / 348
   in LiH including the two explicit modes and previous corrections.
   The relative weighted compression error is below $10^{-8}$. The code
   checks the full fit grid and a subset of all eight old test groups.
2. [Training](train_modes.py) learns corrections
   $\delta u_j=\sum_{a=0}^2 u_a h_{aj}$ with $u_0$ the neutral and
   $u_1,u_2$ the signed modes. The [neural functions](../../../src/jaqmc_contrib_lit/mode_network.py)
   pool two layers of 48 sine units over electrons. The inputs include
   nuclear and pair distances, bounded displacement vectors, spin and
   spin-resolved neighbor sums. They preserve permutations within each
   spin block. Each product uses
   $A(uh)=hAu-u\nabla^2 h/2-\nabla u\cdot\nabla h$.
   No ratio of amplitudes is needed. With $e_j$ fixed, the loss averages

$$
 \frac{\|(A-e_j)(u_j+\delta u_j)\|^2
       +(0.5\,\mathrm{Ha})^2\|\delta u_j\|^2}{\|(A-e_j)u_j\|^2}.
$$

The six groups of the previous [orbit measurement](orbit_fields.py)
give 196,608 base draws in randomized Sobol groups
and a transformed partner for each. These earlier samples are now
training data. Minibatches of 256 resample the 393,216 rows with
probabilities proportional to a mixture of normalized squared
defect (45%), amplitudes (25%), gradients (20%) and uniform weights
(10%). Dividing fields by the square root of their sampling probability
retains the stated quadratic objective. Adam runs for 4,800 steps with
a cosine learning rate from 0.003 to 0.00015 and gradient norm clip 1.
The training uses float32. Field measurements and solves use float64.

3. [Mode refinement](../../../src/jaqmc_contrib_lit/mode_fit.py)
   compares the final network output with a new least-squares fit of
   the eight signed outputs at steps 300, 1,200, 2,400 and 4,800.
   The fit projects variations off the neutral and the two poles,
   drops normalized overlap eigenvalues below $10^{-8}$ of the largest,
   and solves the same penalized problem for each pole. A triangular
   transform restores the original overlap matrix. Updating the
   [previous dipole estimates](local.md) and energies by differences
   on the same samples reduces noise. For reference mode $u$ and
   replacement $v$ with common sampled norm $N$, the updates are
   $(\langle v,Av\rangle-\langle u,Au\rangle)/N^2$ and
   $\langle v-u,\Phi\rangle/N$. The rest of the spectrum stays fixed.
4. The [full solve](mode_solve.py) also tests all 144 final hidden
   products plus eight snapshots, giving 150 independent variations.
   The hidden variant fits the pole changes in this space. A separate
   ablation keeps the original poles and performs three
   [residual iterations](defect.md) adding eight real directions each
   on even frequency indices. Every shift gets complex coefficients.
   The penalty is 1 Ha and the fitted source overlap is fixed. All four
   runs lower the fitted objective. The remaining sampled improvement
   bound is below 0.013% of that objective on every grid. The held-out
   mean residual above threshold increases in all four runs. Selecting
   more directions from the same products offers little leverage.
5. The [isolated ion fit](spectator_fit.py) instead uses its ground
   checkpoint, determinant terms and spin-resolved nuclear, pair and
   three-body factors. The same regularized mode solver targets zero
   relative to the frozen ion energy. The [channel builder](spectator_fields.py)
   multiplies the change $\delta\chi$ in the ion by 72 radial waves
   in each of p for Be and s through f for LiH. For $d=\sqrt{1+r^2}$
   and the earlier cutoff $R_c$ the common radial factor is

$$
 (1-\exp[-(d/8)^4])\,[1-(d/R_c)^8]_+^3\,\sin(k_n d)/d.
$$

   All assignments of the outer electron have the exchange signs of
   the parent. The gate suppresses changes to the compact region.
   The [residual fit](spectator_solve.py) starts again from the original
   response, uses the same 1 Ha penalty and source constraint and selects
   24 real directions in three rounds. At the band center it keeps
   normalized action metric eigenvalues above $10^{-7}$ of the largest.
   A second variant also applies the group stability screen at 0.5 to
   that metric. All variants are retained in the archive.

6. The [combined calculation](confirm_modes.py) sums the snapshot
   pole replacement and the outgoing correction, each fitted relative
   to the original solution. It evaluates the full equation again, with
   all cross terms. It checks the snapshot response against the previous
   measurements on every frequency and group before reporting results.

## Independent measurements

The fit uses four fresh scrambles of 32,768 configurations (stream
443). Eight further scrambles of the same size (449) measure all
unprojected ablations. The isolated ion uses the same counts on
streams 487 and 491. The [angular test](project_modes.py) has eight
separate scrambles of 32,768 pairs (467 and 469). For a given model
the angular test uses no new fitted coefficients. The unprojected
curves average both orientations. The two split choices were used
for exploratory comparisons, including the decision to combine
the snapshots with the unscreened outgoing correction. The study
is not a preregistered blind test.

For a symmetry projector $P$ commuting with $A$, $PR$ is the defect of
$PX$ driven by $P\Phi$. The [angular sampler](../../../src/jaqmc_contrib_lit/dipole_symmetry.py)
uses even spin reversal and uniform axial rotations and reflections
for the molecule. The atom uses the polar z component of the vector
representation. Haar rotations and reflections $Q$ carry the kernel
$3Q_{zz}$. Sampling with relative density $2|Q_{zz}|$ gives a signed
weight $1.5\,\mathrm{sign}(Q_{zz})$. The integrated cross product
of the two orientations estimates $\langle R,PR\rangle=\|PR\|^2$.
The same construction applies to the source and the response.
The projected residual uses $\|P\Phi\|$ in the denominator and the
intensity retains the original ground normalization. Signed estimates
can fluctuate in either direction. They do not enforce the exact
norm inequalities on finite samples.

The [spatial table](mode_regions.csv) splits the squared norms by
maximum electron distance from the nuclear charge centroid. Each region
$D$ is invariant under the sampled transformations. Threshold-band
shares sum contributions over shifts before taking ratios. The table
also reports $\langle X,R\rangle_D/(\eta\|X\|_D^2)$, retaining the
one-sided Hamiltonian matrix for the imaginary part. This component
tests local flux balance. A small value leaves a defect perpendicular
to $X$ unconstrained. Ratios for very small or nonpositive masses
are omitted. Standard errors delete one entire scramble at a time
and condition on the fitted functions and grid indices.

## Which changes transfer?

The [line table](mode_lines.csv) compares the fitted poles before angular
projection with the [NIST Be levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
and [Fuhr and Wiese, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7).
For Be, $f=2e|d|^2$ accounts for the three equivalent polarizations.
The [LiH data of Aubert-Frécon in Lamoudi (2013), Tables 2.3 and 2.6](https://biblio.univ-annaba.dz/wp-content/uploads/2014/06/These-Finale-derniere.pdf#page=42)
give a calculated $X\to A$ gap of 0.132962 Ha and transition dipole
magnitude 0.939528 atomic units at 3 bohr. We compare the axial
strength $2e|d_z|^2$ only. No second axial LiH line is assigned from
the transverse $B$ state. Positive differences mean a larger prediction.

| Snapshot pole | Gap (Ha) | Gap error (mHa) | Strength | Strength error | Held energy spread (mHa) |
|---|---|---|---|---|---|
| Be 1 | 0.193996 / 0.193948 | +0.054 / +0.006 | 1.38174 / 1.37363 | +0.13% / −0.46% | 47.49 / 45.77 |
| Be 2 | 0.274216 / 0.274376 | −0.018 / +0.142 | 0.009216 / 0.008901 | +2.63% / −0.88% | 46.25 / 46.15 |
| LiH 1 | 0.133823 / 0.133539 | +0.861 / +0.577 | 0.22568 / 0.23123 | −3.86% / −1.49% | 37.85 / 38.51 |
| LiH 2 | 0.218513 / 0.218218 | | 0.06844 / 0.07141 | | 39.75 / 39.11 |

Direct use of the final network gives Be second-line strength errors
of +7.38% / +4.19%. The snapshot fit reduces both. The first seed
still misses 1%. The original first-line energy spreads were
48.76 / 47.39 mHa in Be and 38.82 / 39.41 mHa in LiH. All remain
large relative to the 3 mHa half-width. The separate Rayleigh
measurements of the new Be modes give 0.193779 / 0.194132 Ha
and 0.274694 / 0.274557 Ha. The fit uses paired increments to the
old estimates, so they can differ from these fresh measurements.

### Why change the ion?

For a product $\chi f$ far from the molecule, the exact action contains
$f(H_{\rm ion}-E_{\rm ion})\chi$. This term can remain large even
when $f$ propagates correctly. In the 40 to 150 bohr bin, before the
ion change, the unprojected ratio
$\sqrt{\sum_{\omega}\|R\|_D^2/\sum_{\omega}\|X\|_D^2}$
above threshold is 0.166 / 0.171 Ha in Be and 0.136 / 0.117 Ha in
LiH. The [ion-only ablation](mode_outgoing.csv) tests whether directly
reducing the isolated spread helps. It uses stream 449, before angular
projection and without the mode changes.

| System | Ion spread before → after (Ha) | Mean continuum $\rho$ before → after | Paired change ± SE | Curve change |
|---|---|---|---|---|
| Be 3842 | 0.1673 → 0.0779 | 2.670 → 2.153 | −0.517 ± 0.041 | 0.0014% |
| Be 8453 | 0.1512 → 0.0696 | 2.460 → 1.831 | −0.629 ± 0.013 | 0.0026% |
| LiH 3842 | 0.1073 → 0.0506 | 5.120 → 3.393 | −1.727 ± 0.148 | 0.0028% |
| LiH 8453 | 0.1309 → 0.0667 | 5.668 → 3.368 | −2.300 ± 0.164 | 0.0045% |

All 1,692 above-threshold estimates decrease for this ablation.
Neighboring frequencies share configurations. The optional group
screen leaves 2 / 1 eligible directions for Be and 2 / 2 for LiH.
After imposing the source constraint there are at most one
direction left. The gains largely disappear. The action-metric
screen in this comparison is much more restrictive than the overlap
test in the previous shell study. The unscreened variant still has
a numerical rank cutoff, the positive penalty, the constraint and
independent evaluation.

### Combined solutions

The [band table](mode_bands.csv) uses the paired test samples for both
the original response and the final combined solution. The latter
includes angular projection. The listed heights include backgrounds
and interference. Single-line oscillator strengths cannot be inferred
from those maxima alone. Each low maximum is taken within 9 mHa of
the original fitted pole. The continuum maximum is the largest sampled
value from threshold through the upper endpoint.

| System | First maximum (Ha), height | Second maximum (Ha), height | First $\rho$ | Second $\rho$ | Mean $\rho$ above threshold |
|---|---|---|---|---|---|
| Be 3842 | 0.19400, 397,262 ± 5,867 | 0.27425, 2,427 ± 16 | 14.24 → 10.54 | 1.206 → 0.862 | 2.595 → 1.767 |
| Be 8453 | 0.19400, 389,977 ± 4,915 | 0.27425, 2,331 ± 24 | 13.85 → 10.63 | 1.192 → 0.887 | 2.439 → 1.601 |
| LiH 3842 | 0.13375, 91,652 ± 1,648 | 0.21850, 17,973 ± 195 | 6.37 → 5.06 | 3.197 → 2.601 | 5.511 → 3.324 |
| LiH 8453 | 0.13350, 95,999 ± 576 | 0.21825, 19,440 ± 110 | 6.48 → 5.25 | 3.290 → 2.574 | 5.040 → 3.034 |

The two Be curves differ by 2.15% over the full band and 10.00%
above threshold. Their strongest continuum maxima are at 0.38725
and 0.39100 Ha, with heights 1,307 and 1,245. The falls between
the experimental absorption and transmission markers are 70.9% /
74.2% for $n=3$ and 39.4% / 31.4% for $n=4$. The marker comparison
uses the same [experimental assignments and limitations](shells.md#experimental-structure-and-prediction-beyond-the-original-band)
as before. The $n=3$ maxima remain low by 6.22 / 2.47 mHa.
The two seeds improve 1,192 / 1,201 and 1,201 / 1,201 full-equation
estimates. Nine above-threshold points on the first seed get worse.

In Be the projected 40 to 150 bohr defect per unit response falls
from 0.168 / 0.159 to 0.069 / 0.065 Ha. The interval from 10 to 40
bohr now accounts for 54% / 61% of the remaining squared defect above
threshold. This favors further changes to the interaction between the
ion and the outer electron at intermediate range. Near the first
maximum most of the defect remains at small radii.

Both LiH seeds improve all 1,401 residual estimates. Their curves
differ by 8.78% overall and 8.98% above threshold. The highest sampled
continuum values occur at 0.29650 Ha (the first grid point in that
interval) and 0.33650 Ha. The two seeds therefore disagree on the
strongest feature. Beyond 150 bohr the outgoing electron accounts
for 27% / 20% of the remaining continuum defect with only 7% of
the intensity. The 40 to 150 bohr bin contributes another 42% / 44%.
Extending the ion correction to additional exterior waves and
testing angular resolution there are priorities for LiH.

The full LiH curves differ from the [finite CI controls](channels.md)
by 34.61% / 36.33% against T5 and 35.68% / 40.07% against Q5.
Above ionization those differences reach 81.38% / 81.84% and
77.22% / 79.28%, respectively. The controls themselves differ by
120.55% above threshold under the symmetric metric. These are
discrepancies with specific approximations. No absolute LiH
continuum error is established here.

### Interpreting the checks

The original source gives the additional check

$$
 \|(A-z)PX-\Phi\|^2 = \|PR\|^2+\|\Phi\|^2-\|P\Phi\|^2 .
$$

The two estimated source masses differ by at most 0.54%. The measured
cross product for Be slightly exceeds the original mass. The audit
retains that statistical fluctuation. The fixed-source continuum
residuals for Be are 1.771 / 1.602. They confirm that the source
change accounts for little of the observed improvement.

The table also compares the norm with the optical estimate
$\mathrm{Im}\langle\Phi,X\rangle/\eta$. Equality for the exact
solution follows by taking the imaginary part of the equation against
$X$. Errors perpendicular to $X$ escape this check. For a self-adjoint
$A$ and fixed source, the bound on solution error divided by the
computed norm is $\|R\|/(\eta\|X\|)$. At the combined Be first
maximum the estimated factors are 11.25 / 11.39. The measured
residuals therefore do not certify even the first peak. The residual definition
also excludes errors in the neutral energy, the source and the quadrature.
Separate error checks on these inputs are needed.

Curve differences are percentages in discrete L² norm divided by
the comparison curve norm. For the two seeds the denominator is
the norm of the average. Columns headed by T5 and Q5 use each
[finite LiH control](channels.md) as denominator. The held stream
compares changes to the original on the same groups. Both paired
and projected streams compare to the unprojected original on the
angular samples. Odd indices are excluded from the selection of
new residual directions. They share observations with the fit grid.

## Replay and cost

The [archive](results) includes the compression maps and complex
amplitudes, neural parameters and loss histories, correction vectors,
per-group spectra, spatial measurements, seeds and sample digests.
The large coordinate and derivative caches are regenerated. The
first two commands run on CPU from the archived files. The replay
uses the archived compression maps. An optional second directory
argument points to the intermediate matrices of the previous
[replay](reproduce_channels.sh) with the shells option to rebuild
the maps as well.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_modes.py" --out /tmp/lit_modes
python "$d/plot_modes.py" --output /tmp/lit_modes/modes.png
bash "$d/reproduce_modes.sh" runs/mode_replay
```

The recorded runs used one A100 for 12 min 06 s to measure fresh
columns, 51 s to form the neural Grams, 13 min 39 s for the angular
pairs, 5 min 26 s for the ion fits and outgoing fields, and 8 min 26 s
for the combined measurement. These five stages total 40 min 28 s
for both systems and seeds, including compilation and file output.
CPU training took 283 to 302 s per run on four cores, concurrent
with field evaluation. Paired neural Grams took 316 to 399 s per run
on six cores. The measured intermediates occupy about 18 GiB plus
3.3 GiB for the previous orbit cache. These timings exclude the
parent wavefunction training and preceding shell study.

At fixed input sizes, building pair features takes quadratic work in
electron count, with a further coordinate dimension in the cached
derivatives. For $M$ signed columns and $N$ samples, dense Grams
cost $O(NM^2)$, decompositions cost $O(M^3)$, and each added block
gives $O(F k^3)$ work for $F$ reduced solves of dimension $k$.
The observed sizes do not show how $M$, $N$, the neural width or
the number of ionic channels must grow at fixed error. Both examples
use one open residual-ion channel at long range and one polarization.
General molecular accuracy and polynomial cost at fixed accuracy
remain unverified.
