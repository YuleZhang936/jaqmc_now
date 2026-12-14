# Training the ion for the continuum response

At $\eta=0.003$ Ha the learned ion reduces the measured squared
equation residual at every sampled frequency above ionization for
Be and axial LiH, across two seeds. The largest improvement comes
from changing the wavefunction of the electrons that stay near the
nuclei. The continuum intensity changes by less than 0.004% in
relative L² norm. Its accuracy remains unresolved.

![Be and axial LiH spectra, residuals and independent gain measurements](scatter.png)

The rows show the projected response $L=\|X\|^2$, an enlargement
above ionization, the relative full residual $\rho$ and the reduction
in $\rho^2$ from the [previous calculation](resonant.md). Gray shading
starts at the calculated ionization threshold. The Be dashed reference
in the first row contains eight discrete transitions. In the second
row the dashed and dotted markers indicate experimental absorption
and transmission wavelengths. Colored bands give one jackknife
standard error including the sampled normalization.

## What is fitted

The solver uses only the Hamiltonian, dipole source, earlier neural
fields and the sampled electronic coordinates. Reference levels,
strengths and continuum features are reserved for comparison. The
neutral energy zero, old pole parameters and previous ion energy
$E_+$ stay fixed. The [ion](../../../src/jaqmc_contrib_lit/open_ion.py)
has one unpaired majority electron and a paired core. The calculation
sums over possible unpaired electrons with permutation signs. For
more than one core pair a bordered determinant pairs the spectators.

1. In each term the hidden units are exponentials of a common
   Coulomb factor plus $h^T w$. With $t(r)=r/(1+r)$, the common
   exponent sums $-Z_A t(r_{iA})$ and $c_{ij} t(r_{ij})$, where
   $c_{ij}$ is 1/4 for like spins and 1/2 otherwise. The inputs
   aggregate nuclear $r-t$ and $t^2$ over the unpaired electron
   and the two core spin sectors, with pair $t^2$ between sectors.
   All spatial derivatives include the signed prefactor. The
   [tests](../../../tests/test_open_ion.py) compare embedded actions
   to direct four- and six-electron Laplacians and check exchange signs.
2. [Nonlinear training](scatter_train.py) starts with 64 units for
   Be and 48 for LiH. Let $V$ and $W$ be weighted columns of signed
   units and their $(H_+-E_+)$ actions. With $u$ the normalized old
   ionic wavefunction on the training configurations, set

$$
 b=V^T u,\qquad G=W^TW+
 \operatorname{diag}\left(10^{-8}\|W_j\|^2+10^{-12}\|V_j\|^2\right).
$$

   For each proposed $w$ the best linear combination satisfying
   $b^Tc=1$ is $G^{-1}b/(b^TG^{-1}b)$. The loss is
   $-\log(b^TG^{-1}b)=\log\min_{b^Tc=1}c^TGc$.
   JAX differentiates through the solve. L-BFGS-B optimizes the
   exponents with negative radial decay for up to 200 iterations
   on 2,048 configurations from each of four fit groups.
3. The [linear fit](scatter_fit.py) uses eight groups of 16,384.
   It expands the initial and learned units with weight derivatives
   and additional bounded radial slopes. Each candidate minimizes
   $\|Wc\|^2/\|Vc\|^2$ in a retained subspace. The rank screen
   uses $W^TW+0.25 V^TV$ with diagonal normalization and relative
   cutoffs $10^{-8},10^{-10},10^{-12}$. The readout sign and norm
   match the old ion. Alternatives include the [three earlier
   fields](scatter_ion.py) alone or alongside the new columns.
   Four separate groups select by action RMS. Eight further groups
   measure the frozen readouts. These [ionic results](scatter_ions.csv)
   use streams 593, 599 and 601, with 16,384 configurations per group.

| Held-out ionic action RMS (mHa) | Be | LiH at 3 bohr |
| --- | ---: | ---: |
| Original ion | 77.03 / 63.32 | 64.53 / 53.42 |
| Initial units plus old fields at the selected cutoff | 28.16 / 35.92 | 49.99 / 43.42 |
| Trained units alone at $10^{-12}$ | 23.76 / 27.26 | 22.39 / 21.87 |
| Selected trained units plus old fields | 21.75 ± 2.12 / 25.82 ± 4.95 | 22.41 ± 2.09 / 19.24 ± 0.87 |

Both seeds (3842 / 8453) share the earlier ground checkpoints.
The last LiH run selects $10^{-8}$, the others $10^{-12}$.
The selected normalized ionic overlaps with the old ion all exceed
0.99997. Despite this small shape change, the action improves
substantially. The new RMS errors still exceed the Lorentz width.

## Shared corrections at all frequencies

For each removed electron the [channel evaluator](scatter_grams.py)
multiplies signed ionic fields by smooth [radial waves](../../../src/jaqmc_contrib_lit/radial_channels.py)
and sums the contributions. The two radial windows contain 24 modes
out to 62 bohr and 128 modes out to 1.55 times the previous ion
radius with inner damping at 8 bohr. The angular basis contains the
axial p wave for Be and degrees 0 through 3 for LiH. There are 456
and 1,824 raw columns respectively across three ionic choices.

* **old** uses the previous relaxed ion minus its original readout.
* **change** uses the learned ion minus the relaxed ion.
* **combined** contains both difference fields.
* **free** adds the full learned ion to both differences.
  **damped** raises the penalty from 0.05 to 0.5 Ha for this space.
  **orthogonal** and **split** impose zero overlap of the correction
  with the parent response on the pooled fit or each half separately.
  The [constrained solve](../../../src/jaqmc_contrib_lit/adaptive_defect.py)
  removes dependent constraints in the Schur complement. This fixes
  the first variation of the norm. Quadratic changes remain possible.

For $A=H-E_0$, $z=\omega+i\eta$ and the complete parent response $X_0$,
the [solver](scatter_solve.py) minimizes

$$
 \|(A-z)(X_0+D a_z)-\Phi\|^2+\lambda^2\|D a_z\|^2,
 \qquad \Phi^TD=0 .
$$

The old test stream 541 now supplies eight fit groups of 32,768
original configurations. Stream 521 supplies eight tuning groups of
16,384. Both are development data. Each stream is split into two pools
normalized by sampled ground mass. The center action metric uses
$\lambda=0.05$ Ha with relative cutoff $10^{-8}$. Three rounds of
[residual iteration](../../../src/jaqmc_contrib_lit/defect.py) add
12 real directions each. Pivots use even indices above threshold.
Complex coefficients are refitted at every frequency including odd
indices. For each candidate the score averages
$1-(\rho/\rho_0)^2\max(1,L_0/L)$ on even indices. Selection maximizes
the worst of the two tuning pools and two bands (full and above
threshold). The unchanged parent has score zero.

All four fits select **combined**. The [round table](scatter_rounds.csv)
gives the ordinary squared residual reduction on both tuning pools.
Here each entry uses the smaller of the two above-threshold means.

| Shared directions | Be (%) | LiH (%) |
| --- | ---: | ---: |
| 12 | 16.38 / 25.89 | 32.49 / 35.81 |
| 24 | 22.53 / 34.60 | 48.47 / 57.03 |
| 36 | 25.63 / 36.92 | 55.82 / 62.15 |

After 36 directions the mean [bound](defect.md) on remaining regularized
fit improvement in the screened difference space is 1.22% / 2.02%
and 2.74% / 2.52% of the initial squared fit residual above threshold.
This bound applies to that sample, penalty and span alone.

## Independent full equation tests

[Validation](scatter_validate.py) uses streams 571 and 573 for eight
new groups of 16,384 configurations with angular partners per run.
Coordinate digests separate fit, selection and test samples. Ordinary
and angularly projected observables use the same pairs. The relative
residual $\rho=\|(A-z)X-\Phi\|/\|\Phi\|$ includes the old pole
errors. For the projected estimator the two copies enter a signed
cross product. All pooled and delete-one squared residuals are positive.
A direct check on the first group compares nine frequencies against
the Gram calculation both on the full sample and at maximum electron
radius above 50 bohr.

| Independent measurements | Be | LiH |
| --- | ---: | ---: |
| Full grid mean projected $\rho^2$ reduction | 12.11 ± 1.34% / 14.62 ± 0.98% | 18.21 ± 2.00% / 18.02 ± 0.85% |
| Above threshold, ordinary | 27.00% / 39.89% | 55.84% / 59.41% |
| Above threshold, projected | 30.88 ± 3.01% / 36.58 ± 2.80% | 52.67 ± 4.28% / 56.11 ± 2.38% |
| Above threshold, projected on odd indices | 30.89% / 36.59% | 52.67% / 56.12% |
| Mean projected $\rho$ above threshold, parent | 1.082 / 1.023 | 3.022 / 2.741 |
| Mean projected $\rho$ above threshold, updated | 0.896 / 0.808 | 2.066 / 1.817 |
| Above threshold, exterior squared residual reduction | 76.08% / 77.39% | 62.10% / 57.90% |
| Above threshold, interior squared residual reduction | 12.06% / 18.74% | 36.80% / 53.00% |

The first four rows average pointwise fractional reductions.
The spatial split uses ratios of summed projected squared residuals.
The comparisons are paired within each group. Across all runs the
projected squared residual falls at 4,099 of 5,204 grid points,
including all 1,692 points above threshold. Frequencies share
configurations. The error bars quantify sampling variation conditional
on the fitted solution.

The [alternative models](scatter_bands.csv) help separate action
improvement from changing the intensity. Above threshold **old**
alone gives 4.28% / 5.52% reduction in Be and 20.79% / 7.98% in LiH.
**change** alone gives 23.80% / 28.76% and 22.70% / 34.89%.
**free** gives 32.93% / 39.41% and 55.46% / 59.01%, but alters the
intensity curve by 19.25% to 25.29%. The discrepancy with the optical
estimate then reaches 22.87% to 39.46%. The selected difference fields
change the continuum intensity by 0.0023% / 0.0024% and 0.0037% / 0.0032%.
The score penalizes lost intensity, which favors conservative changes.

## Spectra and external references

The [full curves](scatter_spectra.csv) cover 0.15 to 0.45 Ha for Be
and 0.05 to 0.40 Ha for LiH with 0.25 mHa spacing. The [peak list](scatter_peaks.csv)
requires 1% relative prominence. These first two maxima use windows
within 9 mHa of the parent poles. Heights include all other lines
and continuum contributions with no $\eta/\pi$ factor.

| Peak | Grid maximum (Ha) | Height ± SE | Projected $\rho$ |
| --- | ---: | ---: | ---: |
| Be 1 | 0.19400 / 0.19400 | 395,571 ± 5,162 / 387,728 ± 5,523 | 8.80 / 8.72 |
| Be 2 | 0.27425 / 0.27425 | 2,436 ± 24 / 2,284 ± 29 | 0.721 / 0.734 |
| LiH 1 | 0.13375 / 0.13350 | 91,580 ± 1,563 / 96,015 ± 902 | 4.63 / 4.62 |
| LiH 2 | 0.21850 / 0.21825 | 18,109 ± 157 / 19,227 ± 282 | 2.48 / 2.38 |

The ordinary first-peak residuals are 11.70 / 11.31 in Be and
5.72 / 5.77 in LiH. Bound peak positions agree more closely with
references than these residuals would guarantee. The [inherited
poles](resonant_lines.csv) retain Be energy errors of +0.054 / +0.006
and −0.018 / +0.142 mHa against [NIST levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm).
For $f=2e d^2$ the differences from [Fuhr and Wiese, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
are +0.13% / −0.46% and +2.63% / −0.88%. The first seed misses the
1% second-strength target. The grid heights differ by +0.10% / −1.88%
and +2.71% / −3.70% from an eight-line partial sum (395,162 and 2,372).
The partial sum excludes other lines and continuum strength.

[Lamoudi, Tables 2.3 and 2.6](https://biblio.univ-annaba.dz/wp-content/uploads/2014/06/These-Finale-derniere.pdf#page=42)
gives theoretical first-transition values of 0.132962 Ha and
0.939528 for the axial dipole at 3 bohr. The inherited LiH first
pole differs by +0.861 / +0.577 mHa and −3.86% / −1.49% in strength.
A third LiH maximum occurs at 0.23825 / 0.23775 Ha with heights
30,100 / 30,228.

### Checks above the ionization threshold

[Two-seed distances](scatter_seeds.csv) use the L² norm of the
difference divided by that of the mean. The complete curves differ by
2.28% for Be and 8.89% for LiH. Above ionization the differences are
10.74% and 8.86%. These are reproducibility checks. Both seeds can
share a systematic error.

* Above 0.34234 Ha the Be maxima occur at 0.38725 / 0.39100 Ha
  with heights 1,276 / 1,236. At the first two [experimental
  absorption and transmission pairs](shells.md#experimental-structure-and-prediction-beyond-the-original-band)
  the intensity drops 71.85% / 75.03% and 41.54% / 32.43%.
  These markers provide a check of structure alone.
* Above 0.29630 Ha the LiH maxima occur at 0.29650 / 0.33625 Ha
  with heights 7,522 / 7,053. The first maximum is a band edge.
  Against [finite CI spectra](channels.md), the full-curve relative
  differences are 34.56% / 36.37% for T5 and 35.65% / 40.13% for Q5.
  Above threshold they reach 81.24% / 81.84% and 77.14% / 79.26%.
  T5 and Q5 differ by 120.55% there under the symmetric comparison.
  The absolute continuum error remains unknown.

For the same real source and a real self-adjoint Hamiltonian the
exact response gives three equivalent estimates

$$
 L=X^\dagger X
 =\operatorname{Im}(\Phi^T X)/\eta
 =\operatorname{Im}\left[2\Phi^T X-X^T(A-z)X\right]/\eta .
$$

The last expression is stationary at the solution and uses a plain
transpose. The [independent estimates](scatter_estimates.csv) disagree.
The stationary LiH maxima at 0.30750 / 0.30725 Ha move over ranges
0.30400 to 0.31225 and 0.30625 to 0.30800 Ha when omitting each
test group in turn. The norm maxima remain fixed in these checks.
The L² norm of the stationary pointwise standard errors is 6.85% /
7.08% of the continuum signal, compared with 1.08% / 1.22% for the
norm. Across seeds the stationary curves differ by 15.32% for Be
and 10.42% for LiH above threshold. None of these estimates provides
a calibrated continuum reference.

For the same source and Hamiltonian, $\|X-X_{\rm exact}\|/\|X\|$
is bounded by $\|R\|/(\eta\|X\|)$ for $R=(A-z)X-\Phi$.
The estimated right sides for the stacked projected continuum are
23.01 / 20.12 for Be and 16.93 / 15.25 for LiH. A quantitative
guarantee needs substantially smaller residuals. The next test
should vary the outgoing amplitude and short-range neutral response
jointly, measuring the change against the optical identity on separate
pools. Agreement of the norm on fresh configurations alone cannot
resolve the different LiH structures across fits.

## Reproduction and cost

From the repository root in the LIT environment, the first two
commands regenerate the tables and figure from [saved data](results).
The figure requires Matplotlib. The third runs the [full experiment](reproduce_scatter.sh)
from the existing checkpoints and earlier response archives.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_scatter.py" --out /tmp/lit_scatter
python "$d/plot_resonant.py" --scatter --output /tmp/lit_scatter/scatter.png
bash "$d/reproduce_scatter.sh" runs/scatter_replay
```

The 20 archives contain initial and trained weights, objective history,
ionic coefficients, tuning and test moments, residual directions,
reduced equations, bounds, nested residuals, per-group tests and
coordinate digests. The [audit](audit_scatter.py) replays selection
and complex solves. Fitting again from the pooled Grams reproduced
directions, scores and choices exactly in all four runs. Raw
coordinates and large field caches are regenerated locally. Matching
the hashes requires identical sampling arithmetic.

[Timings](scatter_cost.csv) exclude earlier training and queue time.
Per seed, CPU generation of the old ionic fields took 314 to 358 s,
nonlinear optimization 52 to 71 s, readout fitting 78 to 181 s,
ionic validation 19 to 80 s and response solving with round diagnostics
7 to 26 s. With development fields cached, four sequential single-A100
jobs took 9 min 55 s for new pairs, 3 min 28 s for their parent fields,
9 min 03 s for development Grams and 2 min 26 s for three neutral
validations. The first Be neutral validation ran on CPU in 114 s.
Fresh pairs, parent fields, ionic samples and development Grams used
about 4.6, 1.1, 0.16 and 0.79 GiB, respectively.

With $N$ configurations and $p$ pure units, the inner variable
projection costs $O(Np^2+p^3)$ per evaluation after computing the
spatial derivatives. Dense Grams and rank screens for $M$ columns
cost $O(NM^2+M^3)$. The reduced solves cost $O(k^3)$ per shift
at width $k$. These counts exclude field evaluation and do not
establish fixed-accuracy scaling with electron count. The two spectra
use four electrons and a single dipole axis. The method uses no NES
excited states. Some earlier networks used Hartree-Fock initialization.
Independence from its Gaussian basis still needs a separate end-to-end
comparison across initializations.
