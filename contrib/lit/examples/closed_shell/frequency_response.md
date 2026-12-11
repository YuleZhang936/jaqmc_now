# Joint frequency-domain Galerkin response

These experiments use 24 independently trainable full FermiNets, 16
determinants per network and 128 shared trainable real pole parameters.
One physical $z$ source is fixed. The training expansion in Eq. (6) and
the two projected refits in Eq. (11) were evaluated on the same five
independent blind groups. All reported spectra are the norm $L_z=\|X\|^2$
at half-width 0.003 Ha. The output spacing is 0.00025 Ha throughout.
External data were used after freezing the responses.

## He after 10,000 updates

Each update used all 201 training frequencies from 0.75 to 1.05 Ha, spaced
by 0.0015 Ha. Validation used 1,201 frequencies every 500 updates. The
final checkpoint had the lowest maximum validation residual (0.797, down
from 1.050 at step 500). Training and spectrum evaluation took 2 h 28 min
on one A100.

| He frequency (Ha) | Second projected $L_z$ at 500 steps | Second projected $L_z$ at 10,000 steps ± SE | Folded reference |
|---|---:|---:|---:|
| 0.77975, first line | 2.57 | 1,247 ± 16 | 19,713 |
| 0.84850, second line | 3.45 | 109.7 ± 1.3 | 4,895 |
| 0.95000, continuum | 9.13 | 20.40 ± 0.25 | 932 |

The second projected spectrum peaked at 0.79225 Ha with a height of
22,588. Its displacement from the first reference peak was 0.01250 Ha,
over four times the half-width. The second peak was closer to its
reference position at 0.84750 Ha, with a height of only 113. Neither
independent projection had a pole between 0.906 and 1.050 Ha. Only two
of the 1,201 second-projection values agreed with the reference within
2%, and the median absolute relative error was 97.0%.
[Full spectrum](frequency_he_10000.csv) · [Training history](frequency_he_10000_training.csv)

![He spectra and validation residual through 10,000 updates](frequency_he_10000.png)

## He at the first standard training checkpoint

The 500-update run used the standard 201-point loss with 4,096 configurations
per update and an A100 walker chunk of 128. Step 500 was selected over
step zero. Their full-grid development maxima were 1.050 and 2.313,
respectively. The last stochastic training loss was 0.856. Two fresh
fits of 131,072 configurations each and five blind groups of 65,536 each
then evaluated the selected response. Total elapsed time was 513.2 s,
including 473.3 s for training and monitoring.

| He frequency (Ha) | Rational $L_z$ | First projected $L_z$ | Second projected $L_z$ ± SE | Folded reference | Rational $\rho$ | Second projected $\rho$ |
|---|---:|---:|---:|---:|---:|---:|
| 0.77975, first line | 0.295 | 2.97 | 2.57 ± 0.05 | 19,713.4 | 93.3% | 174.4% |
| 0.84850, second line | 0.092 | 4.09 | 3.45 ± 0.07 | 4,894.7 | 91.6% | 202.1% |
| 0.95000, continuum | 0.091 | 28.17 | 9.13 ± 0.28 | 932.1 | 94.7% | 312.1% |

The rational response had $\rho=0.883$–$1.100$ on the blind grid. A vanishing
response has $\rho=1$. The learned expansion reduced the loss while keeping
little response strength at the two lines. The second projection's first
two Ritz energies were 0.66381 and 0.95540 Ha, with both reference lines
between them. The largest squared dipole weight lay at 1.31371 Ha. The
two independent projected fits had maximum blind residuals of 14.07 and
30.40. All three coefficient choices missed the 2% external tolerance at
all 1,201 frequencies. The second projection's median absolute relative
spectral error was 99.24%.

The continuum capacity test uses the positive pole spectrum of Eq. (12)
with each fit's own overlap. From the archived folded reference,
the smallest source mass compatible with leaving any of the twelve
0.012-Ha intervals empty while meeting the stipulated comparisons is
1.26295. The measured blind mass was $0.744\pm0.015$ and the two fitted
masses were 0.732 and 0.715. The first fit occupied **1/12** intervals
between 0.906 and 1.050 Ha, the second **2/12**. Even before assigning
intensities, both measured projected spectra fail this necessary condition
for 2% accuracy on the continuum comparison points. This bound applies to
the fitted pole spectrum. The table uses a separate blind integral for
each frozen response.

An independent radial integration remeasured the second frozen projected
response, using analytic guide draws with maximum proposal lengths of
128, 512 and 2,048 bohr. Each scale used five fresh groups of 65,536.
At 0.95000 Ha the three norms were 9.095 ± 0.056, 9.063 ± 0.061 and
9.215 ± 0.047. Their contributions from beyond 40 bohr were
0.0524, 0.0499 and 0.0515. These checks reproduce the small integral
of the learned response at this continuum point, while the reference
is 932.1. The region where the underlying physical response is missing
cannot be localized by integrating the same frozen function.
[Independent radial integration](frequency_tail.py)

![He norm spectra and strong residuals after 500 updates](frequency_he.png)

## Four-system short runs

Each short run used the standard 4,096 training configurations per update,
64 chains, and a 10,000-update cosine schedule, stopped after 12 updates.
Fresh 4,096-configuration pools assessed steps 0, 4, 8 and 12. Each of the
two matrix refits used 16,384 new configurations. Five groups of 8,192
new configurations measured both refits and the rational expansion.
All four runs selected step zero. The later development residuals were
larger. The projected poles and spectra in this table therefore measure
the initialized network bank.

| System | Simpson / output points | Ground step | Probe (Ha) | Rational $L_z$ | First projected $L_z$ | Second projected $L_z$ ± SE | Reference | Second projected $\rho$ | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| He | 201 / 1,201 | 49,999 | 0.77975 | 1.373 | 4.50 | 4.85 ± 0.18 | 19,713 | 212% | 70.6 |
| H₂ | 201 / 1,201 | 4,999 | 0.46875 | 8.921 | 1,021 | 210 ± 6 | ≈107,000 | 335% | 73.1 |
| Li⁺ | 469 / 2,801 | 4,999 | 2.28650 | 0.0627 | 0.298 | 0.252 ± 0.007 | ≈11,099 | 214% | 70.9 |
| Be | 191 / 1,141 | 4,999 | 0.19400 | 102.4 | 70.1 | 51.5 ± 1.3 | ≈393,000 | 512% | 144.3 |

The error bars describe blind-group variation at fixed coefficients.
Variation between the two independent fits is visible separately. None
of the 6,344 output frequencies passed both internal criteria in either
projected fit. These times include loading the existing checkpoint,
compilation, training, both fits and blind evaluation on one 40 GB A100.
H₂ has a 1.4 bohr bond along $z$. Ground offsets were −2.90370140,
−1.17446684, −7.27983993 and −14.66697962 Ha, respectively.
The He reference is the folded discrete and continuum dipole spectrum.
Other entries are isolated first-line contributions. External continuum
intensities were available for He alone.
[Ground configurations and external comparison data](README.md)

## Exactly enumerable control

The 16-site periodic ring used $A=0.90I-0.055(T+T^T)$, a site-local source,
$B_j(s)=\tanh W_{sj}$ and 32 frequency terms. Training used exact
configuration sums and 201 Simpson nodes for 10,000 Adam updates.
The comparison used a direct 16-dimensional solve at each of 1,201
output frequencies after training. The table gives medians across five
seeds of the full-grid worst error in each run. Residuals and errors are
ratios, with 1 denoting 100%.

| Learned functions | Rational max $\rho$ | Projected max $\rho$ | Projected max relative spectrum error |
|---:|---:|---:|---:|
| 4 | 0.630 | 2.480 | 12.67 |
| 8 | $2.14\times10^{-5}$ | $8.52\times10^{-11}$ | $1.95\times10^{-13}$ |

The manuscript leaves some ring initialization choices open. The five seeds were 38–42, the initial site weights had
standard deviation 0.2, and the initial Adam rates for site weights,
mixing and poles were 0.01, 0.01 and 0.001. All five eight-function
projected spectra met the 2% criterion, with a largest single-run
relative error of $2.76\times10^{-5}$. Molecular tests use the manuscript's
separate FermiNet learning rates and sampled Coulomb Hamiltonian.
[Ring calculation](frequency_ring.py) · [Individual ring results](frequency_ring_results.csv)

## Reproduction

The molecular commands use the existing ground checkpoint layout and seed
3842. Saved archives include every training and output frequency, both
refitted pole sets, spectra and residuals for all three coefficient choices,
their blind-group measurements and the monitored history.

~~~bash
ex=contrib/lit/examples/closed_shell
for system in he h2 li be; do
  jaqmc lit run --yml "$ex/response.yml" --yml "$ex/$system.yml" \
    lit.method=frequency_galerkin lit.frequency.steps=12 \
    lit.frequency.monitor_every=4 lit.frequency.monitor_samples=4096 \
    lit.frequency.fit_samples=16384 lit.frequency.blind_samples=8192 \
    workflow.save_path="runs/frequency_lit/${system}_12"
done

for steps in 500 10000; do
  jaqmc lit run --yml "$ex/response.yml" --yml "$ex/he.yml" \
    lit.ground.checkpoint_path=runs/he_standard_seed/ground \
    lit.method=frequency_galerkin lit.frequency.steps="$steps" lit.frequency.batch_size=128 \
    workflow.save_path="runs/frequency_lit/he_${steps}"
done

JAX_PLATFORMS=cpu python "$ex/frequency_ring.py" runs/frequency_lit/ring.csv
python "$ex/frequency_tail.py" runs/frequency_lit/he_500 runs/frequency_lit/he_tail.npz
~~~

[Full-grid molecular spectra, blind errors, residuals and radial tail fractions](frequency_results.csv)

[Independent sampling, coefficient and response-space controls on the selected He checkpoint](frequency_controls.md)
