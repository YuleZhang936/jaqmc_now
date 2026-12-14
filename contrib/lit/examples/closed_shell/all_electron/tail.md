# How the residual ion affects the continuum

An electron can travel far from the molecule while the other electrons
stay close to a nucleus. Errors in the ion left behind then enter the
driven equation throughout the outgoing wave. Improving that ion
reduces the squared residual by **20 to 26% in Be and 31 to 38% in
LiH**, averaging fractional reductions over continuum frequencies.
Refitting the outgoing radial motion alone gives 1 to 3%.

The primary correction changes the continuum intensity curve by less
than 0.003% in relative Euclidean norm. A separate unrestricted solve
can lower the residual a little further while violating the optical
identity by 39 to 58%. These results distinguish better local action
from accuracy of the spectrum. The first peak equation error and
absolute continuum intensities remain unresolved.

![Be and LiH intensities, expanded continuum, full equation residual and fractional reduction of its square](tail.png)

Seeds 3842 and 8453 share the earlier ground checkpoints. Their
response construction and samples differ. The shaded intervals start at
the nominal ionization thresholds, 0.342345 Ha for Be and 0.296304 Ha
for axial LiH at 3 bohr. Both use $\eta=0.003$ Ha and a step of
0.25 mHa. The [5,204 measurements](tail_spectra.csv) cover 0.15 to
0.45 Ha and 0.05 to 0.40 Ha respectively. The ordinate is
$L=\|X\|^2$ with ground mass normalized to one, without $\eta/\pi$.
The dashed Be curve contains eight lines. The continuum markers show
experimental absorption and transmission features. Bands around the
curves show one jackknife standard error at fixed fit.

## What is fitted

For $A=H-E_0$, $z=\omega+i\eta$ and the centered axial dipole source
$\Phi$, the starting response $X_z^0$ is the direct trained solution
with a [separate coefficient fit](drive.md) on stream 571. It retains
the earlier low poles and background. This choice follows the earlier
LiH comparison. External energies, oscillator strengths, peak heights
and CI vectors never enter the two fitting stages. Neither needs NES
excited states or GTO response columns. The earlier ground initialization
is unchanged. Its effect on final accuracy still needs a control.

### A lower action error in the ion

The [ion fit](tail_ion.py) reuses the nonlinear weights of the
[learned open ion](scatter.md). The 64 Be or 48 LiH signed exponential
units provide 1,024 or 1,200 readout and tangent columns. An
[explicitly correlated layer](../../../src/jaqmc_contrib_lit/ion_contacts.py)
adds products of bounded distances $t(r)=r/(1+0.7r)$ to the same
signed architecture. It sums over assignments of the unpaired electron
with alternating signs. For larger paired sectors the common factor
includes a bordered determinant.

For each highest-charge center $C$ and each possible valence center
$B$ the product envelope is

$$
 \exp\left[-\kappa r_{vB}-0.92 Z_C\sum_{i\ne v}r_{iC}\right].
$$

The product inputs are the valence distances to each nucleus, two
core spin sums at $C$ and three pair sums between the valence and
two core roles, all in the bounded coordinate. Integer weights on
log inputs generate monomials through degree $p$ for $\kappa=1$
and $p-1$ for $\kappa=Z_C$. Dense matrix size motivated $p=6$
for the atom and $p=5$ for the molecule. These analytic features
augment the neural ion. The common coordinate derivatives
give the full kinetic energy of every column.

Write $V$ for importance-weighted ionic columns, $W=(H_+-E_+)V$
at the earlier fixed ion shift, $S=V^TV$ and $K=W^TW$. One inverse
step with an earlier purely neural coefficient vector $c_0$ gives

$$
 c_\alpha\ \propto\
 [K+\alpha\,\operatorname{diag}(K+0.25 S)]^{-1}S c_0.
$$

Each solution has the same fitted norm as $c_0$. A separate tuning
sample selects the smallest $\|Wc\|/\|Vc\|$ among $c_0$, neural-only
refits and augmented refits at $\alpha=10^{-7},10^{-9},10^{-11},10^{-13}$.
The two Be fits select $10^{-11}$ and both LiH fits select $10^{-13}$
with the products. The diagonal scaling precedes the eigensolve.
Negative eigenvalues within roundoff are set to zero.

### Sampling and controls

One randomly chosen majority electron has density proportional to
$e^{-1.5r}$ about a uniformly chosen nucleus. The others have density
proportional to $e^{-2Zr}$ about sites drawn with weights $Z^2$.
In one quarter of the draws a random electron moves to an isotropic
displacement about a random nucleus or another electron, with equal
probability for these two choices. Its radial density is $8e^{-8r}$.
The Cartesian proposal sums over all assignments and integrates out
the replaced coordinate. This gives extra samples near Coulomb contacts.

Prototype features were explored on earlier streams 593 and 599.
Independent scrambled Sobol groups use stream 707 for fitting
($8\times32,768$), 709 for selection ($4\times16,384$) and 713
for testing ($8\times16,384$). The [diffuse check](tail_stress.py)
uses eight further groups of 16,384 on stream 719. Each core electron
independently has probability 0.25 of using the valence distribution.
The [alignment](tail_align.py) uses the original stream 593 to set
$\beta=\langle v_{\rm old},v_{\rm new}\rangle/\|v_{\rm new}\|^2$
and remeasures both ions on the earlier stream 601. The previous
production ion includes the earlier core columns. It differs from
the purely neural reference $c_0$.

| [Shifted ionic RMS in mHa](tail_ions.csv) | Be | LiH |
| --- | ---: | ---: |
| Earlier production ion, original proposal | 21.75 / 25.82 | 22.41 / 19.24 |
| New ion, original proposal | 8.50 / 7.21 | 4.11 / 4.21 |
| Best neural-only by tuning score, contact test | 18.53 / 15.60 | 18.68 / 17.99 |
| New ion, contact test | 4.26 / 3.20 | 4.61 / 4.66 |
| New ion, diffuse test | 5.10 / 5.12 | 4.51 / 4.99 |

On stream 601 every normalized overlap exceeds 0.999995. The more
diffuse test assigns 17 to 19% of the new Be squared action and about
7% for LiH to configurations with at least two electrons beyond 2 bohr
from the highest-charge nucleus. The ten largest contributions per
group account for 21 to 33% of the total across the four runs. The
proposal dependence for Be cautions against interpreting a single
small sampled RMS as a converged error.

## Iterating the full response

The [neutral fields](tail_fields.py) sum over signed removals. The
outgoing electron multiplies either $v_{\rm old}$ (radial control),
$\Delta v=\beta v_{\rm new}-v_{\rm old}$ (primary correction) or
both (joint control). The two windows use 24 sines out to 62 bohr
and 144 sines damped inside 8 bohr out to 1.55 times the earlier
ionic radius in the softened radial coordinate. Be uses the axial
p wave. LiH includes axial s through f waves. This gives 168 or 672
columns per ionic factor. The [product action](../../../src/jaqmc_contrib_lit/radial_channels.py)
retains the active kinetic energy, spectator action and full
electron-nucleus and electron-electron potentials. There is no
substitution of the ionic eigenvalue for its action at large radius.

The [solver](tail_solve.py) fits on the previous validation stream
673, now training data. It averages the ordinary Gram matrices of
eight groups of 16,384 pairs. The fit retains eigenvalues above
$10^{-8}$ of the largest in the diagonally normalized midpoint
action metric with $\lambda=0.25$ Ha. Each round adds 16 real
directions shared across the grid. The [iteration](../../../src/jaqmc_contrib_lit/defect.py)
pivots on real and imaginary residual gradients divided by the parent
response norm at even indices above threshold. For every frequency,
the current columns $B$ then give a separate complex solution

$$
 \min_a \left\| (A-z)(X_z^0+B a)-\Phi \right\|^2
       + \lambda^2\|B a\|^2,\qquad \langle\Phi,Ba\rangle=0.
$$

The [validation](tail_validate.py) freezes the coefficients before
evaluating all shifts on stream 701 with rotations from 703. Each
seed has eight new groups of 16,384 angular pairs. The ordinary
estimate averages the two members. The angular projection uses a
weighted cross product of the two members. The projected results
below include the entire equation residual in that symmetry sector,
including contributions outside the fitted space. Nine shifts per
method are checked directly on the first group.

Let $\rho=\|(A-z)X_z-\Phi\|/\|\Phi\|$. The gain is the frequency
mean of $100(1-\rho^2/\rho_0^2)$. Only even indices selected the
directions. Odd frequencies share configurations and have their own
fitted amplitudes. The jackknife deletes one sampling group at a
time and omits training uncertainty. All paired entries use seed
3842 first.

| [Independent equation checks](tail_bands.csv) | Be | LiH |
| --- | ---: | ---: |
| Radial control, continuum | 1.17% / 1.09% | 2.55% / 2.12% |
| Ion, 16 directions | 17.90% / 22.62% | 21.71% / 24.91% |
| Ion, 32 directions | 19.95% / 25.65% | 30.09% / 36.80% |
| Ion, 48 directions | 20.33% / 26.04% | 30.90% / 37.50% |
| Ion, 64 directions | 20.37 ± 1.69% / 26.08 ± 0.86% | 30.99 ± 6.11% / 37.60 ± 2.34% |
| Ion, 64, odd continuum indices | 20.37% / 26.08% | 31.05% / 37.62% |
| Ion, 64, ordinary continuum estimate | 18.83% / 22.10% | 31.49% / 37.41% |
| Joint control, 64, continuum | 21.05% / 26.59% | 32.86% / 39.13% |
| Ion, 64, **whole grid** | 10.09 ± 0.74% / 13.41 ± 0.58% | 12.83 ± 2.05% / 14.10 ± 0.96% |
| Mean continuum $\rho$, parent | 0.662 / 0.712 | 1.307 / 1.365 |
| Mean continuum $\rho$, ion | 0.600 / 0.627 | 1.084 / 1.082 |
| First pole $\rho$, parent | 7.86 / 7.18 | 3.72 / 4.01 |
| First pole $\rho$, ion | 7.80 / 7.07 | 3.76 / 4.01 |

The primary correction improves all 431 continuum frequencies for
each Be seed. In LiH the two counts are 399 and 415 out of 415.
Comparing sums of squared
residuals instead of averaging fractional gains gives reductions of
14.28% / 17.13% for Be and 30.47% / 36.28% for LiH. The fitted gains
in LiH are 50.98% / 49.20%, substantially larger than the independent
ones. The first LiH seed loses accuracy near the upper end of the grid.

### Where the remaining error lives

The [regional sums](tail_regions.csv) partition configurations by the
largest electron distance from the nuclear charge center. Above 50 bohr
the primary update removes 72% / 82% of the Be continuum squared
residual in that region. Just 3.4% / 2.2% of its remaining continuum
error is there. The largest remaining share, 53% / 61%, lies between
10 and 50 bohr. In LiH the middle region improves by 56% / 62%.
Beyond 50 bohr the reduction is only 17 ± 10% / 31 ± 3%, leaving
63% / 68% of the remaining error there. The first pole is different.
For both systems over 91% of its remaining error comes from within
10 bohr. Extra radial resolution far outside the molecule has little
leverage on this error.

## How the fitted amplitudes can distort the continuum

For a self-adjoint $A$ and $R=(A-z)X-\Phi$, the exact identity

$$
  \eta \|X\|^2-\operatorname{Im}\langle\Phi,X\rangle
  = \operatorname{Im}\langle R,X\rangle
$$

relates the norm and optical intensities. The gap probes a
particular component of the residual amplified by $1/\eta$. A small
decrease in the total residual can accompany a large increase in
this component. Preserving the fitted dipole overlap alone leaves
the norm free to change.

The [relaxation diagnostic](tail_relax.py) uses 13 evenly spaced
index probes including both ends of the continuum and the two
shifts nearest the earlier low poles. These exploratory checks reuse
the same fitting and independent validation streams after the primary
comparison. They leave the parent frozen. Starting from the joint
64-column control, they remove the penalty, then use every retained
joint direction (322 in Be and 1,286 / 1,285 in LiH), then drop the
source constraint. A Hermitian solve with two right-hand sides gives
both full-space minima on the fitting sample. The constraints concern
only the added response. The numerator of the gain always excludes
regularization.

| [13 projected continuum probes](tail_relax.csv) | Be | LiH |
| --- | ---: | ---: |
| Gain, joint 64 | 20.84% / 26.44% | 31.32% / 38.41% |
| Gain, unpenalized 64 | 20.83% / 26.43% | 31.17% / 38.34% |
| Gain, all with fixed source overlap | 21.47% / 26.66% | 32.42% / 39.20% |
| Gain, all free | 21.55% / 26.73% | 32.90% / 39.70% |
| Mean intensity change, unpenalized 64 | −0.14% / −0.08% | −0.23% / −0.17% |
| Mean intensity change, all with fixed overlap | −36.03% / −32.13% | −27.71% / −30.84% |
| Mean intensity change, all free | −37.51% / −33.52% | −32.07% / −35.31% |
| Optical gap, joint 64 | 4.13% / 9.79% | 1.98% / 4.08% |
| Optical gap, all free | 53.38% / 58.33% | 39.45% / 46.83% |

Here the intensity change averages $100(L/L_0-1)$ and the optical
gap is $100\|L-L_{\rm optical}\|_2/\|L\|_2$. This discrepancy survives
independent sampling. The unpenalized compressed directions were
originally selected with the penalty. Removing it in their coefficient
solve has little effect. Opening the entire retained span at zero
penalty has a large effect. The unrestricted solution is a diagnostic
and does not supply the reported spectrum.

## Positions, heights and external comparisons

The first two [Be grid maxima](tail_peaks.csv) are common to both
seeds. An eight-line partial sum gives 395,162 and 2,372 at those
shifts. The measured differences are −1.02% / −0.52% and
+1.53% / −2.62%. Higher lines and the continuum also contribute
to the physical heights. The table reports grid locations in Ha
and one standard error on each height at that grid point.

| Peak | Location | Height |
| --- | ---: | ---: |
| Be first | 0.19400 / 0.19400 | 391,126 ± 3,311 / 393,106 ± 5,285 |
| Be second | 0.27425 / 0.27425 | 2,408 ± 43 / 2,310 ± 29 |
| Be first continuum maximum | 0.39025 / 0.38975 | 1,113 ± 10 / 1,207 ± 10 |
| Be second continuum maximum | 0.43650 / 0.43800 | 779 ± 6 / 853 ± 8 |
| LiH first | 0.13375 / 0.13350 | 92,476 ± 1,761 / 97,790 ± 2,036 |
| LiH second | 0.21850 / 0.21825 | 18,362 ± 313 / 18,904 ± 277 |
| LiH first interior continuum maximum | 0.30350 / 0.30250 | 7,502 ± 93 / 7,024 ± 123 |

The [parent poles](drive_lines.csv) stay fixed in this direct response
fit. The [NIST Be levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
give energy errors of +0.054 / +0.006 mHa for the first pole and
−0.018 / +0.142 mHa for the second. Against
[Fuhr and Wiese, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=7)
the corresponding oscillator strength errors are +0.13% / −0.46%
and +2.63% / −0.88%. The first seed still misses the 1% second
strength target. These pole comparisons describe the retained
Hermitian model. The table uses the actual squared response norm.

The [Be continuum maxima](tail_markers.csv) fall 3.22 / 3.72 and
3.30 / 1.80 mHa below the 1158 and 1036 Å absorption markers in
[Mehlman-Balloffet and Esteva, Table 2](https://adsabs.harvard.edu/pdf/1969ApJ...157..945M#page=7).
Experimental absorption and a broadened dipole transform have different
peak definitions and resolution. These markers supply no absolute
LIT heights. In LiH the first seed's largest continuum value occurs
at the lower boundary, 0.29650 Ha. The [stationary estimates](tail_estimates.csv)
place the largest value at 0.30775 / 0.31200 Ha. The small individual
ripples therefore need further resolution checks.

The [peak audit](tail_peaks.csv) keeps local maxima with prominence
of at least 1% of their own height. Two peaks match if each is the
nearest to the other across seeds and their separation is at most
$\eta$. All five Be peaks match. The two continuum pairs differ by
0.50 and 1.50 mHa in position and 8.06% and 9.04% in height.
For LiH only nine pairs match among 12 and 13 maxima. Six pairs lie
below threshold and three above. The 0.34150 and 0.33850 Ha peaks
match exactly at the tolerance. Even a match can reflect a shared
approximation. A single weak maximum in one calculation gives little
evidence for a physical resonance.

### What accuracy is established

The [seed difference](tail_seeds.csv) uses
$2\|L_1-L_2\|_2/\|L_1+L_2\|_2$. It measures repeatability conditional
on a common ground checkpoint. The primary change compares with
the parent on identical validation data.

| Relative Euclidean differences | Be | LiH |
| --- | ---: | ---: |
| Two seeds, whole grid | 1.28% | 9.52% |
| Two seeds, above threshold | 8.15% | 4.21% |
| Primary intensity change, above threshold | 0.00190% / 0.00266% | 0.00113% / 0.00092% |
| Primary wavefunction change, above threshold | 0.139% / 0.119% | 0.312% / 0.200% |

To give equal weight to weak features, the audit also computes
$2|L_1-L_2|/(L_1+L_2)$ at each frequency. The whole-grid RMS is
4.67% for Be and 7.89% for LiH. The corresponding 90th percentiles
are 8.58% and 12.28%. Above threshold the RMS values are 7.47% and
3.83%. Peak height differences use the same symmetric normalization.

The wavefunction change uses the square root of the summed displacement
norm squared divided by the summed parent norm squared. A small
change to the wavefunction can have a large effect on its second
derivatives. The [LiH finite CI checks](channels.md) differ from
the updated intensity by 37.50% / 38.08% for T5 and 37.59% / 40.57%
for Q5 relative to each reference. Above threshold the discrepancies
exceed 81% and 76% respectively. The two CI curves themselves differ
by 120.55% above threshold on the symmetric scale.

For the same self-adjoint Hamiltonian, ground energy and source, the
resolvent gives $\|X-X_{\rm exact}\|\le\|R\|/\eta$. The sampled
continuum ratio $\sqrt{\sum\|R\|^2/\sum\|X\|^2}/\eta$ still reaches
15.92 / 16.46 for Be and 8.83 / 9.00 for LiH. This bound cannot
certify the intensity. The next space needs to resolve the compact
neutral correlations and the outgoing amplitude simultaneously.
Residual reduction, norm and optical agreement, and stability across
independent fits each test a different part of that calculation.

## Reproduction and cost

With the LIT environment and Matplotlib available at the repository
root, the first two commands replay the [archives](results).
The last command reruns the fits and validation from the previous
neural checkpoints and response archives.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_tail.py" --out /tmp/lit_tail
python "$d/plot_drive.py" --study tail --output /tmp/lit_tail/tail.png
bash "$d/reproduce_tail.sh" runs/tail_replay
```

The [script](reproduce_tail.sh) accepts the earlier drive run and
the scatter ion cache as optional second and third arguments, for
example `runs/lit_drive` and `runs/lit_scatter/ions`. Regenerating the
coordinate hashes requires compatible numerical libraries. The 24
archives contain the ion fits, paired comparisons, diffuse checks,
neutral directions and reduced systems, validation group measurements,
relaxation probes and coordinate hashes. Large input fields and raw
training matrices are regenerated. The [audit](audit_tail.py) checks
sample separation, selection, training residuals, the parent,
nested controls and spatial sums. Replays from the run directory
and repository copies produced ten byte-identical CSV tables and
the same [figure](plot_drive.py). The first Be CPU and GPU field
integrals agree to $4.5\times10^{-14}$ in relative Frobenius norm.
The maximum relative difference across the resulting fitted norms
and squared residuals is below $10^{-11}$.

The [timings](tail_cost.csv) exclude ground and parent training and
reuse the earlier ion samples and stream 673. The CPU ion fit used
205 to 317 s per system and seed, alignment 66 to 98 s and the
diffuse check 50 to 67 s. Generating stream 701 and its fields
took 13 min 51 s in total on one A100. Parent compression took
2 min 58 s for all four runs. The neutral fits and independent checks
took another 2 min 58 s including the CPU solves. The relaxation
diagnostic took 72 s. With $N$ samples and $M$ columns the dense
integration costs $O(NM^2)$, with $O(M^2)$ storage and $O(M^3)$
diagonalization. A reduced solve with $k$ directions costs $O(k^3)$
per frequency. The product count grows combinatorially with degree.
Both systems contain four electrons and use a single open ionic
channel. Scaling with electron number at fixed accuracy and the
accuracy of a multichannel continuum remain open.
