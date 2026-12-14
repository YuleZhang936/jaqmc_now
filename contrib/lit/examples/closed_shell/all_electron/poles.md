# Refining the bound response from its signed residues

The calculation starts from the [fixed-norm solution](bound.md). It
uses the **wavefunction** at each complex shift, including its phase.
The poles come from the earlier [Hermitian response](match.md).
Reference energies, strengths, peak heights and CI curves enter
only in the [audit](audit_poles.py).

![Subthreshold spectra, upper peaks and full residuals for two seeds of Be and LiH](pole.png)

## Separating a weak line from the tail of a strong line

Write $A=H-E_0$, $z=\omega+i\eta$ and $\Phi$ for the centered dipole
acting on the neutral ground state. The [residue extraction](../../../src/jaqmc_contrib_lit/pole_response.py)
starts with real poles $e_j$, mode vectors $u_j$ and signed amplitudes
$d_j$. The imaginary part of a single snapshot at $\omega=e_i$ includes
the term $\eta d_j u_j/((e_j-e_i)^2+\eta^2)$ from every other pole.
Dividing by a small $d_i$ can amplify these terms considerably.

First subtract $\sum_j d_j u_j/(e_j-z)$ from the driven field $X_z$.
A pole is eligible for an update if its dipole is nonzero, both
neighboring gaps exceed $2\eta$ and the full window of radius $2\eta$
fits inside the computed band. These rules retain four poles for each
of the two Be and two LiH runs. The remaining modes still contribute
to $X_z$. In each window $i$, regress the difference on

$$
 \sum_{j\ {\rm eligible}}\frac{\Delta r_j}{e_j-z}
  +\sum_{k=0}^2 b_{ik}\left(\frac{z-e_i}{\eta}\right)^k .
$$

The vector residues $\Delta r_j$ are shared across all windows.
The real and imaginary rows form one real system. QR removes the
local polynomial terms before solving the stacked least squares
problem. The [tests](../../../tests/test_pole_response.py) recover
a signed weak pole under a strong tail with an unresolved pair,
a dark mode and an added quadratic. A separate polynomial is a local
approximation to the remaining frequency dependence. This procedure
does not uniquely identify poles from arbitrary broadened data.

## Fitting functions and updating observables

For $v_j=u_j+\Delta r_j/d_j$, the [training target](pole_train.py)
is $R_j=(A-e_j)v_j$. The new functions $B_\theta$ are 24
[signed exponential units](../../../src/jaqmc_contrib_lit/exchange.py)
with ordered electron pairs, spectator environments, trainable contact
slopes and decaying envelopes. At each evaluation a linear solve
eliminates the real readout $a_j$. The [optimizer](../../../src/jaqmc_contrib_lit/driven_layer.py)
minimizes the mean over resolved modes of

$$
 \frac{\min_{a_j}\big\{\|R_j+(A-e_j)B_\theta a_j\|^2
 + (0.5\,{\rm Ha})^2\|B_\theta a_j\|^2
 + 10^{-7}\sum_l G_{j,ll}a_{jl}^2\big\}}{\|R_j\|^2},
$$

where $G_j$ is the normal matrix of the first two terms.
L-BFGS-B runs for up to 240 iterations on 16,384 resampled rows.
Half the probability is uniform and half proportional to the mean
of each mode's normalized squared defect, with inverse probability
weights in the loss.

The [selection](pole_solve.py) evaluates all unit values and their
parameter derivatives, giving 600 real columns in Be and 1,776 in
LiH. The latter has two angular prefactors. [Penalized mode relaxation](../../../src/jaqmc_contrib_lit/mode_fit.py)
supplies four directions. The [residual iteration](balance.md) adds
one dipole direction and four rounds of 12 directions using the even
indices below threshold. All 53 directions apply to every frequency.
The coefficient fit repeats the mode relaxation on this smaller space
on a separate sample. A triangular transform matches the Gram matrix
of the original four modes.

For a matched replacement $w_j=u_j+\delta_j$ with
$N_j^2=\langle u_j,u_j\rangle=\langle w_j,w_j\rangle$, the updates are

$$
 e'_j=e_j+\frac{\langle\delta_j,A(u_j+w_j)\rangle}{N_j^2},
 \qquad d'_j=d_j+\frac{\langle\delta_j,\Phi\rangle}{N_j}.
$$

Self-adjointness gives the Rayleigh difference in the integral.
The one-sided action places both cross terms on the original mode.
The update inherits systematic errors of the earlier estimates.
Validation measures direct normalized dipoles and paired changes
again, with each mode normalized on the held sample. The [line
table](pole_lines.csv) distinguishes fitted axial strengths
$f=2e'd'^2$ from these independent measurements.

The complete grid uses

$$
 X'_z=X_z+\sum_{j\ {\rm eligible}}\left[
 \frac{d'_j w_j}{e'_j-z}-\frac{d_j v_j}{e_j-z}\right].
$$

Subtracting the extracted contribution keeps it from appearing twice.
The controls in the [band table](pole_bands.csv) separate the old
solution (`fixed49`), extraction with a paired readout (`extracted`),
relaxation at fixed pole parameters (`shape`) and relaxation with
both updates (`updated`). A final driven solve on the 49 new
frequency directions preserves the complex dipole and norm of
either the old (`background`) or updated (`joint`) solution on the
fit sample. Neither quantity is constrained on validation.

### A check for mixing of bright and weak modes

The triangular match of four modes adds a multiple of earlier columns
to each later column. This can transfer a small fraction of the very
bright first transition to a weak transition. The second Be seed showed
a large strength error with this match, motivating an additional
calculation on the same validation draws. It scales each extracted or
relaxed column independently to the old norm before the paired update.
For a tentative mode $y_j$ this gives $w_j=N_j y_j/\|y_j\|$.
It leaves the off-diagonal overlaps free. A deviation from mutual
orthogonality can then affect intensities. All full-response measurements
include the actual interference.

The three additional controls are `normalized` for extraction alone,
`normalized_update` for neural relaxation, and `normalized_joint` for
the latter followed by the background solve. The plotted curves show
`normalized_joint`. No validation sample enters the coefficients.
The choice to test this alternative used the first validation results,
so its performance needs fresh confirmation. The archived six earlier
solutions were remeasured in this run as a consistency check.

## Independent measurements

Each seed uses four streams of eight scrambled groups, each containing
16,384 configurations and their angular partners. Stream 727,
previously used for validation, now trains the nonlinear layer.
Stream 701 selects directions and 673 fits the coefficients. Both
also enter the earlier fixed-norm model. The audit checks all 32
group digests for disjointness within each run. Stream 761 with
angular partners from 763 supplies fresh validation. Both response
seeds share a ground checkpoint per system. Jackknife errors condition
on the fit. They omit training and model uncertainty.

All results use $\eta=0.003$ Ha. The [spectra](pole_spectra.csv)
include every frequency below the computed threshold at 0.25 mHa
spacing. The [peaks](pole_peaks.csv) use the same local prominence
and mutual matching rules as the [previous study](bound.md).
The [reference table](pole_references.csv) includes unmatched
reference maxima. Be energies use the [NIST levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
and strengths use [Fuhr and Wiese, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7).
The eight-line sum omits the higher series and continuum. Axial LiH
at 3 bohr uses the [Aubert-Frécon values in Lamoudi, Tables 2.3 and 2.6](https://biblio.univ-annaba.dz/wp-content/uploads/2014/06/These-Finale-derniere.pdf#page=42)
and two [finite CI curves](channels.md) as theoretical controls.

At the grid point nearest each fitted pole, the [residual split](pole_components.csv)
assigns $d_j u_j$ of the source to that pole. Its contribution to
$R=(A-z)X_z-\Phi$ is $P_j=d_j(A-e_j)u_j/(e_j-z)$. The audit checks
the sum of $\|P_j\|^2$, $\|R-P_j\|^2$ and
$2\operatorname{Re}\langle P_j,R-P_j\rangle$ against the complete
row measurement. All squared terms are divided by $\|\Phi\|^2$.
Interference can make the ratio $\|P_j\|^2/\|R\|^2$ exceed one.

## Results

Paired entries are response seeds 3842 / 8453. The following estimates
use independent column normalization after relaxation, followed by
the constrained background solve. The first two Be energy targets
hold for both seeds. The second strength in the first seed is just
outside the 1% target. Differences as small as the last displayed
digits of the energies describe the comparison with a particular
reference, not the precision of the physical model.

| Be line | Energy (Ha) | Error (mHa) | Axial strength | Strength error |
| --- | ---: | ---: | ---: | ---: |
| 2p | 0.193941 / 0.193916 | −0.001 / −0.026 | 1.37981 / 1.37217 | −0.014% / −0.568% |
| 3p | 0.274229 / 0.274366 | −0.004 / +0.132 | 0.009082 / 0.008924 | +1.134% / −0.625% |
| 4p | 0.305729 / 0.305562 | +0.297 / +0.129 | 0.000054 / 0.000021 | −55.2% / −82.8% |
| 5p | 0.319661 / 0.319644 | +0.168 / +0.151 | 0.000603 / 0.000571 | −12.7% / −17.3% |

For the second seed, reading out Be 3p from the nearest imaginary
snapshot gives a paired dipole estimate of −0.16538. The joint
filter gives −0.12706. Matching the four-mode Gram matrix takes it
to −0.11634. The relaxed strength error is −17.10% with this match.
Independent scaling avoids most of the change. The new paired
validation strengths are 0.009104 ± 0.000036 / 0.008917 ± 0.000021.
These error bars only describe the changes at fixed initial dipoles.
The two estimates still differ by more than their conditional errors.

The full Be response has three interior maxima. The first two are
at 0.19400 and 0.27425 Ha for both seeds. Heights are
397,923 ± 6,350 / 388,242 ± 3,350 and 2,431 ± 20 / 2,409 ± 27.
Differences from the partial eight-line maxima are +0.70% / −1.75%
and +2.52% / +1.59%. The maximum at 0.31975 Ha is 389 / 381.
The reference maxima at 0.32725 and 0.33125 Ha still lack matches.
The [window comparison](pole_windows.csv) uses the two midpoints
between the first three seed-averaged parent poles. In the upper
Be window the two predictions differ by 3.05%, while each differs
from the eight-line sum by about 33%. Missing high-energy strength
in the partial reference precludes interpreting this as an absolute
error estimate.

On the same fresh coordinates the Be first-peak residual goes from
6.958 / 6.259 to 7.012 / 6.203. The isolated pole terms alone have
relative norms 7.011 / 6.207. The remaining terms have norms
0.087 / 0.198. The projected standard deviations of the first modes
are 22.38 / 19.98 mHa, several times the 3 mHa width. The new
network has no consistent advantage over the previously extracted
shapes at this peak.

### Transfer to LiH and remaining error

| LiH peak | Position (Ha) | Height | Relative equation residual |
| --- | ---: | ---: | ---: |
| 1 | 0.13375 / 0.13350 | 92,013 / 95,300 | 3.759 / 3.631 |
| 2 | 0.21850 / 0.21825 | 17,853 / 18,849 | 1.637 / 1.576 |
| 3 | 0.24025 / 0.23950 | 31,044 / 28,502 | 2.464 / 2.191 |
| 4 | 0.25725 / 0.25750 | 6,796 / 6,652 | 1.033 / 1.013 |
| 5 | 0.26500 / 0.26575 | 12,706 / 14,272 | 1.453 / 1.666 |
| 6 | 0.27725 / 0.27725 | 10,999 / 10,489 | 1.732 / 1.918 |

The first LiH pole differs from the theoretical gap by +0.852 /
+0.535 mHa. Axial strength errors are −3.93% / −1.40%. Six maxima
match between seeds within 0.75 mHa. The fifth differs in height by
11.61%. The remaining maxima at 0.29475 / 0.28775 Ha fail the matching
rule. The full subthreshold relative differences from T5 are
21.92% / 23.96% and from Q5 are 28.94% / 33.73%. These finite CI
controls disagree and cannot establish the absolute error.

The [two-seed differences](pole_seeds.csv) relative to the norm
of the mean curve go from 2.72% to 2.50% in Be and 9.07% to 9.68%
in LiH. In the upper LiH window alone the difference is 15.43%.
On validation, the mean pointwise reduction in squared projected
residual relative to `fixed49` is −0.60 ± 1.70% / +1.26 ± 0.67%
in Be and −1.79 ± 0.93% / −1.15 ± 1.64% in LiH. The full
calculation has no consistent residual reduction.

The [direction check](pole_direction.csv) probes whether changing
the step alone could fix the mode. For the extracted and relaxed
modes normalized separately on validation, write $a=(A-e)v$ and
$b=(A-e)(w-v)$ at the original energy. The diagnostic minimizes
$\|a+t b\|^2$ over real $t$ without renormalizing at intermediate
points. It never modifies the prediction. Even choosing $t$ on the
projected validation moments reduces this first-mode squared defect
by at most 0.44% / 2.19% for Be and 0.01% / 0.98% for LiH. A
different step on the same direction has little room to help.
The priority is to learn new spatial variations that reduce
the isolated pole defect on independent samples, with the transition
strengths monitored separately. Neither of these two four-electron
cases establishes accuracy in larger systems or the continuum.

## Reproduction and cost

The [timings](pole_cost.csv) cover CPU nonlinear fits of 231 to
287 seconds per run. Direction selection took 25 to 28 seconds and
the final validation 26 to 28 seconds per run on a single A100.
Fit time includes the extra CPU solves for the normalization controls.
These timings exclude the earlier neural ground and ion calculations,
cached input generation, the initial validation and compilation outside
the timed functions. The number of systems and electron counts
is insufficient for a scaling estimate. The calculation uses no NES
excited states or Gaussian response columns. Sensitivity to the
earlier ground initialization remains untested.

The [archives](results) contain the learned weights, pole indices,
resampling indices, retained directions, fitting moments, complete
grid coefficients of the input, group digests and validation
observables. The first two commands replay the reduced solves, tables
and plot. The last two regenerate fields and train from the earlier
checkpoints and response archives. The three input roots for
[reproduction](reproduce_poles.sh) correspond to streams 727,
701 and 673 in order. The reported training used the same retained
columns from the CPU replay of the previous validation. The script
evaluates those columns directly. Different contraction orders can
perturb the nonlinear optimization.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_poles.py" --out /tmp/lit_poles
python "$d/plot_bound.py" --study pole --source /tmp/lit_poles --output /tmp/lit_poles/pole.png
bash "$d/reproduce_balance.sh" runs/balance_replay
bash "$d/reproduce_poles.sh" runs/pole_replay runs/balance_replay runs/balance_replay/selection runs/balance_replay/readout
```
