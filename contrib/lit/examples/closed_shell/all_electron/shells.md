# Resolving the ion and the outgoing electron

Allowing the residual ion to polarize restores a fall in the Be spectrum
near 0.446 Ha on both seeds. The same change has little effect in axial
LiH. The [peak table](shell_peaks.csv) and [band comparisons](shells.csv)
also show large physical residuals. The spectrum is still uncertain,
especially above ionization.

![Coulomb benchmark, Be and LiH spectra, ionization regions and full residuals](shells.png)

The first row uses the exact H ground state. Blue shading marks its
continuum. The other rows use independent electronic configurations
for the two indicated seeds. Gold shading marks the extra 0.03 Ha
beyond the frequency range used to select the response. The oscillator
strength and wavelength tests below use separate observables.

## What is fitted

The [previous study](defect.md) found that the residual could barely
decrease further in the available space with its penalty and source
constraint. Here we change the ion inside the trial functions, then
vary the distance the escaping electron can travel. The neutral,
cation and dication neural checkpoints are frozen. No experimental
spectra, CI coefficients, Gaussian response orbitals or NES excited
states enter the fit. Some checkpoints used Hartree-Fock initialization.
Independence of the final accuracy from this choice remains untested.

1. The [core fit](core_fit.py) builds a vector wavefunction for the
   three-electron ion from the signed neural dication. For each removal
   of one majority-spin electron with position $a$, multiply the core
   by $a\exp(-\alpha |a|)$ at five rates $\alpha=2^{-3},\ldots,2^1$.
   In the relaxed variant add the same exponent times
   $\sum_j a\exp(-\beta |a-r_j|)$ and
   $\sum_j r_j\exp(-\beta |a-r_j|)$, with separate sums for equal and
   opposite spins and five rates $\beta=2^{-1},\ldots,2^3$.
   Positions are relative to the nuclear charge centroid. Pooling
   Cartesian components gives one set of radial coefficients for all
   three axes. The lowest eigenvector of the action-ordered projection
   supplies the coefficients in each of the 5 and 105 column spaces.
2. The [pair fields](../../../src/jaqmc_contrib_lit/ionic_motion.py)
   combine that vector with a second electron in the scalar and
   traceless tensor channels of the [pair experiment](defect.md).
   Both assignments of each opposite-spin pair enter, with the core
   spin blocks ordered relative to the vector electron. Two pair factors
   and 24 radial sines give 96 columns per variant. The compact and
   relaxed models separately add their screened directions to the
   same parent. Each uses the previous four-group overlap test at 0.5.
3. For the ground ion, two new shells span $[R/2,3R/2]$ and $[R,2R]$
   in $d=\sqrt{1+r^2}$. With $u$ measured from each left endpoint,
   each shell uses $[1-(2u/R-1)^8]_+^3\sin(n\pi u/R)/d$.
   The window has two continuous derivatives. The original 72 radial
   momenta give $R=401.04$ and $407.26$ bohr for Be and LiH.
   The atom retains p motion and the molecule uses axial s through h.
   The [solver](shell_models.py) adds one shell at a time to the
   relaxed model. The normalized overlap cutoff is $10^{-7}$.
   Record the full extension, then apply the same four-group overlap
   test jointly to the union of the two shell blocks. Testing the
   union includes cancellations between functions in the overlap
   region. Only fitting groups enter the test.
4. The [shared solve](channel_solve.py) preserves the first two
   previously fitted in-band poles, including their dipole estimates,
   and any earlier poles. It rediagonalizes the complement, then
   minimizes the [regularized full equation residual](defect.md)
   with a 1 Ha penalty, preserving the fitted complex source overlap.
   Three rounds each add eight real directions chosen on even indices.
   All shifts get their own complex coefficients in this shared space.
   The keys parent, compact, relaxed, outer and unscreened denote
   the original angular span, the two competing core models, then
   one and two added shells. Paired is the two-shell result after
   screening. The final three rows in each sequence measure cumulative
   corrections to paired.

The seeds 3842 and 8453 share the underlying neural checkpoints.
For each seed and system, the ion uses four groups of 32,768 Sobol
configurations for fitting (stream 419) and four more for checks (421).
The neutral uses four groups of 131,072 for fitting (353, replayed
for comparison) and eight independent groups of 65,536 (431).
All ablations within a seed use paired samples. The [audit](audit_channels.py)
checks the hashes, ranks, frozen poles, selected frequencies and numerical
agreement with direct evaluation. For the large models a weighted SVD
of the real and imaginary pole amplitudes compresses the independent
measurements. The full field evaluation checks every 97th grid point,
the largest norm and the last shift in each group.

The physical residual is $\rho=\|(H-E_0-\omega-i\eta)X-\Phi\|/\|\Phi\|$.
It includes components outside the space and excludes the penalty.
Squared norms are averaged before forming ratios. Heights are $\|X\|^2$
on a 0.25 mHa grid. Delete-one standard errors condition on the fitted
functions and grid indices. The symmetric distance between seeds
is $2\|y_1-y_2\|_2/\|y_1+y_2\|_2$. Changes between models divide by
the previous curve's norm. These are exploratory checks on two seeds.

## Bound and unbound Be

The two independent ionic measurements give gap changes of
$-5.39\pm0.73$ and $-5.27\pm0.24$ mHa. The relaxed gaps are 0.14434
and 0.14750 Ha relative to the neural cation zero, bracketing the
[Be II centroid](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable6.htm)
of 0.14550 Ha. Ionic energy standard deviations fall from 0.564 to
0.503 and 0.442 to 0.358 Ha, still very large compared with the width.

Above 0.342345 Ha the independent curves change by 10.13% / 8.00%
on replacing the compact by the relaxed core. Adding the first and
second shells changes them by 0.248% / 0.203% and 0.070% / 0.041%.
All 87 / 88 added radial directions pass
the screen. The final seed difference is 2.93% across 0.15 to 0.45 Ha and 10.34%
above ionization. Low peaks dominate the full norm.

| Independent maximum | Energy (Ha) | Height | Relative residual |
|---|---|---|---|
| First | 0.19400 / 0.19400 | 402,134 ± 4,319 / 390,954 ± 4,016 | 14.40 / 13.84 |
| Second | 0.27400 / 0.27425 | 2,444 ± 14 / 2,345 ± 14 | 1.21 / 1.14 |
| Strongest above threshold | 0.38725 / 0.39100 | 1,320 / 1,253 | 3.02 / 2.92 |
| Next broad maximum | 0.43425 / 0.43800 | 835 / 843 | 3.04 / 2.91 |
| Strongest in the added interval | 0.46100 / 0.45850 | 637 / 593 | 3.02 / 2.62 |

The [separate low-line checks](local.md#independent-checks) retain
their earlier gap errors within 0.23 and 0.33 mHa and controlled
strength errors up to 1.15%. The actual [fitted poles](defect.md)
have oscillator strength errors +0.12% / −0.47% and +2.50% / −1.06%.
These inherited quantities are distinct from the newly measured heights
including backgrounds. The weak fitted line still misses 1%.

### Why the first residual remains high

Write $A=H-E_0$. At $\omega=E_j$, the fitted contribution
$X_j=d_j u_j/(E_j-z)$ gives
$(A-z)X_j=d_j u_j+d_j(A-E_j)u_j/(E_j-z)$.
The [pole table](shell_poles.csv) measures the norm of the second
term relative to the source using the independent groups,

$$
 p_j=\frac{|d_j|}{\eta\|\Phi\|}\|(A-E_j)u_j\|.
$$

The Be first-mode energy standard deviations are 0.04891 / 0.04788 Ha.
The corresponding $p_1$ is $15.34\pm0.06$ / $14.91\pm0.08$, close
to the observed first-peak residual. Be's second mode has similar
energy spread but $p_2$ is only 1.07 / 1.03 owing to its smaller
dipole. The LiH first-mode values are 6.45 / 6.80. Other modes and the
correction can interfere with this term, so these numbers are
diagnostics with no lower-bound guarantee. They motivate relaxing the
locked response shapes directly, even when the line energies agree.

### Experimental structure and prediction beyond the original band

[Mehlman-Balloffet and Esteva, Table 2](https://adsabs.harvard.edu/pdf/1969ApJ...157..945M#page=7)
give absorption and transmission wavelengths for the Be $2p\,ns$ series.
These broad resonances have uncertain peak positions and neighboring
$2p\,nd$ lines. We compare the sign and size of the calculated fall
$100(1-y_{\rm transmission}/y_{\rm absorption})$ at these markers.
The [measurement](absorption.py) also computes an energy-weighted,
Lorentz-broadened oscillator density from the fitted poles before
residual corrections,

$$
 g_\eta(\omega)=\frac{\eta}{\pi}
 \sum_j\frac{2E_j |d_j|^2}{(E_j-\omega)^2+\eta^2}.
$$

The [marker table](be_features.csv) includes the strongest nearby
extrema of this density within 7 mHa and a prominence of 0.01, assigning
each to its nearest marker of the same type. The comparison is qualitative.
There is no absolute experimental height calibration or matching of
the instrumental width here.

| $n$ | Absorption / transmission (Å) | Independent LIT fall | Fitted oscillator density fall |
|---|---|---|---|
| 3 | 1158 / 1117 | 70.9% / 74.3% | 72.8% / 76.0% |
| 4 | 1036 / 1021.4 | 39.6% / 31.8% | 39.4% / 31.2% |
| 5 | 989.2 / 982.4 | 15.7% / 17.9% | 15.3% / 18.1% |
| 6 | 970 / 967.8 | −6.7% / −11.8% | −7.0% / −12.5% |
| 7 | 959.5 / 958.1 | 0.03% / 2.68% | −0.13% / 2.68% |
| 8 | 953 / 951.7 | 5.90% / 5.26% | 5.90% / 5.40% |

At $n=4$ the compact-core LIT falls by −6.6% / 5.4%. The relaxed
core restores a clear decline on both seeds. The [previous pair
study](defect.md) gave the wrong sign on both. The $n=3$ maxima are
still 6.22 and 2.47 mHa below the experimental marker.

The [additional frequencies](prediction.csv) run from 0.45025 to
0.48000 Ha. They reuse the same poles, 24 directions and independent
configuration groups. Only the small constrained linear systems are
solved again. An extra calculation at the old endpoint verifies
continuity of the coefficients and the measured curves. The maximum
in this interval lies +0.39 / −2.11 mHa from the $n=5$ marker.
The seed distance is 9.07%, with mean residuals 2.91 / 2.53.
Both seeds reverse the $n=6$ contrast. At $n\ge6$ the separation
between absorption and transmission markers is at most 1.07 mHa,
below the 3 mHa half-width. Neither the signs at these markers nor
extra narrow maxima establish that these lines are resolved.

## Resolution and a one-electron control

The [hydrogen calculation](radial_limit.py) isolates radial errors
with the exact 1s ground state. The trial contains its dipole source,
26 compact $r\exp(-\alpha r)$ modes at geometric rates from 0.035 to
6 and the interior and exterior p waves. The radial action on each
amplitude is

$$
 -f''/2-f'/r+(1/r^2-1/r+1/2)f .
$$

The solver protects the source and performs one SVD on normalized
quadrature rows for all other directions together. Repeated projections
and scaling of nearly dependent columns gave unstable results in pilot
tests. Here the effective metric is measured again before diagonalizing.
Each interval uses 10 Gauss-Legendre nodes to fit and 15 to measure
the full residual and strength. The checks include source moments
$1,1/2,1/3$. The [reference](../../../src/jaqmc_contrib_lit/hydrogen_reference.py)
sums the exact bound strengths up to principal quantum number 20,000
and integrates the continuum oscillator density to infinity, checking
both total oscillator strength and source mass. See also
[Nahar's hydrogenic photoionization study](https://www.mdpi.com/2218-2004/9/4/73).

For $R=397.50$ bohr, a maximum momentum of 0.56904 and $\eta=0.003$
Ha, the relative L² error over 0.50 to 0.61 Ha drops from 0.359%
to 0.0232% to 0.00162% with zero, one and two additional shells.
The worst pointwise relative error over 0.32 to 0.61 Ha falls from
1.58% to 0.00994%. These use an absolute singular value cutoff of
$10^{-7}$. At $\sqrt{10^{-7}}$ the two-shell continuum error is
0.196%. Both cutoffs were investigated during development.

The table compares using the original two-shell poles at smaller
widths with independently increasing the radius and mode count
in proportion to $1/\eta$. The last two columns measure the scaled
solve. Timings include both cutoffs and all three radii per run
on four CPU threads, excluding reference integration.

| Half-width (Ha) | Modes per block | Final rank | Fixed continuum error | Scaled continuum error | Maximum residual | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| [0.003](results/radial_limit.npz) | 72 | 187 | 0.00162% | 0.00162% | 0.0137 | 7.0 |
| [0.0015](results/radial_limit_2.npz) | 144 | 332 | 0.309% | 0.00139% | 0.0207 | 11.3 |
| [0.00075](results/radial_limit_4.npz) | 288 | 623 | 4.95% | 0.00131% | 0.0247 | 29.5 |

The [width check](resolution.csv) for many electrons keeps the
fitted poles fixed. It measures the oscillator density on a 0.1 mHa
grid. Over the extra Be interval, adding the last shell changes this
density by 0.14% / 0.12% at 0.003 Ha, 2.68% / 2.93% at 0.0015 Ha
and 19.58% / 20.32% at 0.00075 Ha. Rapid oscillations in the latter
calculation are sensitive to radial discretization. The one-electron
test motivates increasing the radius with resolution. It cannot
certify convergence for an interacting ion.

## Transfer to LiH and remaining limitations

LiH uses a 3 bohr bond and axial polarization. The trace over all
Cartesian components in the ionic fit gives a shared variational
readout, with no assignment to a particular molecular excitation.
Its mean energy falls by 24.3 / 32.8 mHa, while its standard deviation
increases from 0.408 to 0.524 and from 0.423 to 0.468 Ha. The relaxed
pair changes the above-threshold spectrum by only 0.19% / 0.25%
relative to the compact pair. The next two shells change it by
0.42% / 0.54% and 0.10% / 0.11%.

| Independent LiH maximum | Energy (Ha) | Height | Relative residual |
|---|---|---|---|
| First | 0.13375 / 0.13350 | 93,101 ± 722 / 96,507 ± 747 | 6.25 / 6.55 |
| Second | 0.21850 / 0.21825 | 18,461 ± 146 / 19,380 ± 164 | 3.18 / 3.33 |
| Third | 0.23825 / 0.23775 | 30,720 ± 275 / 30,198 ± 368 | 8.81 / 11.54 |
| Strongest local peak above threshold | 0.32950 / 0.33650 | 7,276 / 7,332 | 5.95 / 6.24 |
| Maximum in the added interval | 0.40125 / 0.40625 | 4,655 / 4,792 | 4.79 / 4.95 |

The first seed also has a larger boundary value at 0.29650 Ha.
The seed difference is 7.43% across 0.05 to 0.40 Ha, 9.11% above
0.296304 Ha and 11.20% in the extra 0.03 Ha. Relative to the Q5
frozen-core CI control, the full curves differ by 36.69% / 40.38%
and the above-threshold curves by 77.12% / 79.43%. These percentages
use the CI norm in the denominator. [T5 and Q5](channels.md#reference-sensitivity)
themselves differ by 120.55% above threshold on the symmetric scale.

The [low-pole audit](shell_poles.csv) checks the energy and spread
of each mode through the second locked transition. On seed 8453,
adding one shell creates an extra 0.18196 Ha pole. With both shells
it moves to 0.17877 Ha while its held-out Rayleigh quotient is
0.33443 Ha. Its oscillator strength is only $3.2\times10^{-9}$,
so visual agreement alone would miss the spurious state. This
observation led to testing the overlap screen on the radial blocks.
Both seeds keep 182 of 522 radial directions, using the same rule
as Be. The extra low pole disappears. Screening alone changes the
above-threshold curves by 0.121% / 0.129% before residual correction.
The test is exploratory because this choice followed the initial
LiH validation.

Before screening, the last LiH shell has pooled unit norms but individual fitting
group norm squares from 0.032 to 3.38 and 0.068 to 2.99 for some
combinations. This sampling instability is larger than for Be
(0.61 to 1.34 and 0.71 to 1.40). The small changes in the original
spectrum can conceal sensitivity in the higher interval. At the
smallest width the final shell changes the LiH oscillator density
there by 8.13% / 8.27% before screening. Screening changes the
two-shell density by a further 13.48% / 22.75% at the smallest
width, compared with 0.39% / 0.60% at the target width. Removing
unstable modes can limit radial resolution.

Across both systems all 5,204 original and 480 additional independent
residual estimates decrease after the three rounds relative to the
two-shell model. Frequencies share configurations and correlated
uncertainty. The upper bound on remaining fractional improvement of
the regularized fitting objective on the original grids is below
0.11% for Be and 2.00% for LiH. Large residuals remain. More iterations
in the same constrained span have limited scope for further gains.

The next physical tests are independent ionic channels of different
symmetries, residual-driven variations of the neutral and spectator
networks, and angularly stratified sampling of far electrons. The
calculation still treats only one open residual-ion state explicitly
at long range. Multiple thresholds, nonaxial molecular polarization
and general accuracy at fixed polynomial cost remain open.

## Cost and reproduction

One A100 took 68 s for the ion readouts and 19 min 23 s for the four
neutral sets including compilation and output. The 48 intermediate
moment files occupy about 5.9 GiB. CPU solves ran concurrently with four BLAS
threads each and included the ablations, new interval and eight validation groups.
Timing excludes training the parent neural checkpoints.

| System | Raw fields | Two-shell rank | Eligible corrections | CPU seconds |
|---|---:|---|---|---|
| Be | 1,468 | 723 / 732 | 812 / 823 | 69 / 68 |
| LiH | 2,975 | 1,478 / 1,494 | 1,421 / 1,430 | 209 / 243 |

The [archive](results) includes the four sets of ionic training
moments and coefficients, the poles, the 24 directions, amplitudes,
sample fingerprints and independent group data for
[Be 3842](results/be_shells.npz), [Be 8453](results/be_repeat_shells.npz),
[LiH 3842](results/lih_polar_shells.npz) and
[LiH 8453](results/lih_polar_repeat_shells.npz).
The replay regenerates the large per-group matrices on disk.
The first four commands below need only the committed results.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_channels.py" --shells --out /tmp/lit_shells
python "$d/absorption.py" --output /tmp/lit_shells/be_features.csv
python "$d/resolution.py" --output /tmp/lit_shells/resolution.csv
python "$d/plot_shells.py" --output /tmp/lit_shells/shells.png
bash "$d/reproduce_channels.sh" runs/shell_replay --shells
```
