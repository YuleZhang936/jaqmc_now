# Broadband molecular dipole spectra

The [method guide](../../docs/index.md#molecular-spectra-from-singles-and-doubles)
describes the fixed-rank orbital calculation and its cost. Each YAML has a
matching archive in [results](results). Every comparison here uses all sampled
frequencies, including the region above the estimated ionization threshold
when the window reaches it. The grids are finite. They do not cover all energies.

![Finite orbital spectra, final estimates, references, and relative errors](atomic.png)

## Reproduction

From the repository root, the following commands check the saved results,
regenerate the plot and compute a fresh He spectrum.

```bash
uv sync --package jaqmc-contrib-lit --extra reproduction
source .venv/bin/activate
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python contrib/lit/examples/cisd/audit.py
MPLBACKEND=Agg python contrib/lit/examples/cisd/plot.py
jaqmc lit run --yml contrib/lit/examples/cisd/he.yml workflow.save_path=runs/cisd/he
```

The following loop rebuilds the complete comparison in a separate directory.

```bash
mkdir -p runs/cisd/recomputed
for input in contrib/lit/examples/cisd/*.yml; do
    name=$(basename "$input" .yml)
    jaqmc lit run --yml "$input" workflow.save_path="runs/cisd/$name" || exit 1
    cp "runs/cisd/$name/lit_spectrum.npz" "runs/cisd/recomputed/$name.npz"
done
python contrib/lit/examples/cisd/audit.py runs/cisd/recomputed
```

`total_seconds` measures a single CPU run with four threads per math library.
It includes integral evaluation, all basis calculations, and the frequency grid.
Startup, archive writing, reference calculations and plotting are excluded.
Times vary with system load. All grids use steps of 0.00025 Ha and a Lorentz
half-width of 0.003 Ha unless specified. Errors are pointwise
$|L/L_{\mathrm{ref}}-1|$. Spectrum units follow the unnormalized dipole LIT.

## Atomic development benchmarks

The H and He examples informed the choices of diffuse shells, extrapolation
and continuation. Reference data enter the evaluation scripts only.
The tests quantify performance on these two development grids.

| Case | Window (Ha) | Frequencies within 2% | Mean error | Maximum error | Seconds |
|---|---|---:|---:|---:|---:|
| H | 0.35 to 0.65 | 1,201 / 1,201 | 0.435% | 1.454% | 0.43 |
| He | 0.75 to 1.05 | 1,201 / 1,201 | 0.474% | 1.938% | 17.72 |

The H comparison sums the 1s dipole oscillator strengths through principal
quantum number 20,000 and integrates the continuum by adaptive quadrature.
The two independent normalization integrals check both the oscillator sum
and the dipole variance. With the same saved poles, the maximum errors are
2.142%, 1.107%, and 1.031% at half-widths 0.002, 0.004, and 0.006 Ha.
Ten points exceed 2% at the narrowest width.

For He, the fourth column of the [repository grid](../closed_shell/frequency_he_10000.csv)
supplies the reference. Direct summation of the primary orbital measure
has mean relative error 60.56% and only 277 points within 2%. Two-basis
extrapolation alone brings 599 points within 2%. Continuation is essential for
the remaining pseudocontinuum error. At 0.95 Ha the final value is 933.11
against 932.11. The first six maxima have identical grid locations.

| Energy (Ha) | Computed height | Reference height |
|---:|---:|---:|
| 0.77975 | 19,680.13 | 19,713.43 |
| 0.84850 | 4,902.56 | 4,894.70 |
| 0.87250 | 2,121.54 | 2,117.44 |
| 0.88375 | 1,343.02 | 1,339.61 |
| 0.89000 | 1,130.67 | 1,128.38 |
| 0.89375 | 1,084.73 | 1,084.52 |

Two extra local maxima near 0.89675 and 0.90050 Ha have prominences of
1.07 and 5.63 in LIT units. Small pointwise error leaves the number of
very weak features uncertain.

## Independent molecular grid in prolate coordinates

[prolate.py](prolate.py) solves the one-electron H₂⁺ problem for polarization
along the bond. Fixed nuclei at $z=\pm R/2$ give coordinates
$\xi=(r_A+r_B)/R$ and $\nu=(r_A-r_B)/R$. The code uses Laguerre functions
on $\xi=1+t\exp(i\theta)/a$ and Legendre polynomials in $\nu$.
The metric is proportional to $\xi^2-\nu^2$. The even angular sector gives
the ground state. The odd sector gives the complex response directly.
This independent calculation uses no Gaussian orbitals or rational continuation.
For related work on molecular ionization in these coordinates see
[Grid-based methods for diatomic quantum scattering problems](https://escholarship.org/uc/item/4pg686xw).

The audit compares two resolutions with 90 and 110 radial functions,
12 and 14 angular orders, rotation angles 0.42 and 0.48 radians and radial
rates 1.25 and 1.5. The largest relative change across the grids is
$1.31\times10^{-6}$ or less. Both evaluations check the oscillator sum.

| Case | R (Bohr) | Augmentation | Within 2% | Mean error | Maximum error | Seconds |
|---|---:|---|---:|---:|---:|---:|
| h2plus_sp | 2.0 | 18 layers through p | 2,229 / 3,401 | 16.698% | 536.98% | 0.47 |
| h2plus | 2.0 | 25 layers through g | 3,401 / 3,401 | 0.124% | 1.129% | 1.22 |
| h2plus_long | 2.4 | 25 layers through g | 4,201 / 4,201 | 0.160% | 0.827% | 1.15 |
| h2plus_short | 1.6 | 25 layers through g | 4,183 / 4,201 | 0.179% | 6.249% | 1.25 |
| h2plus_dense | 1.6 | 30 layers through g | 4,201 / 4,201 | 0.243% | 1.697% | 2.23 |

At 2.0 Bohr the window is 0.4 to 1.25 Ha. The original atomic augmentation
produces a spurious peak near 1.07 Ha despite an accurate first peak.
This failure motivated extending the angular and radial basis.
The resulting 25-layer basis was then applied unchanged at 1.6 and 2.4 Bohr
over 0.30 to 1.35 Ha. The short bond has its largest error at 1.20975 Ha.
The last row is a subsequent refinement after seeing this error. It preserves
the radial range by changing the ratio from 1.4 to $1.4^{25/30}$.
The maximum decreases while the mean increases. The sensitivity to near-linear
dependencies and radial discretization precludes a general accuracy claim.

## Systems with more electrons

| Case | Active electrons | Determinants | Frequencies per axis | Axes | Seconds |
|---|---:|---:|---:|---|---:|
| H₂, 1.4 Bohr | 2 | 28,224 | 1,201 | z | 21.30 |
| LiH, 3 Bohr | 2 | 24,025 | 1,401 | z | 32.34 |
| LiH, aug-cc-pVDZ frozen core | 2 | 961 | 1,401 | z | 0.21 |
| LiH, aug-cc-pVDZ all electrons | 4 | 4,591 | 1,401 | z | 0.67 |
| H₂O, cc-pVDZ frozen core | 8 | 7,981 | 2,001 | xyz | 7.30 |

The first two use basis pairs and continuation. Their first three grid
maxima are 0.46850, 0.54575, 0.57175 Ha for H₂ and 0.13500, 0.21775,
0.24300 Ha for LiH. The last three use direct orbital poles. Independent
PySCF CISD ground energies agree to within $5\times10^{-13}$ Ha on those
three inputs. The frozen LiH curve agrees with the [30-state comparison](../closed_shell/nes_molecules/lih_reference.csv)
at 351 common frequencies within 0.0242%. Activating the core shifts the
first LiH maximum from 0.13125 to 0.13375 Ha in the same orbital basis.
This shift is comparable to the half-width. None of these checks establish
complete-basis, many-electron continuum accuracy.

The continuation experiment draws on [Tenorio et al. on molecular
photoionization in square-integrable bases](https://doi.org/10.1007/978-3-030-68314-6_8).
The contour ensemble, blending rule, extrapolation parameters, and CISD
solver here are experimental. A new calculation needs basis and correlation
checks, especially for multiple thresholds, narrow resonances, and weak lines.
