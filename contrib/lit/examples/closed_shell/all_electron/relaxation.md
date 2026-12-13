# Relaxing both ionic wavefunctions in Be and LiH

Varying the ionic readouts and minimizing the high-energy part of the
driven residual reduces the first-peak defect by roughly half on fresh
contact-enriched draws. Peak heights remain substantial. The smallest
first-peak residual is still above **12** for a target of **0.01**.
Be also illustrates why a reduction of the residual alone is insufficient.
The first line moves farther from the observed energy for both seeds.

![Unshifted spectra and relative equation errors for Be and LiH](relaxation.png)

The figure uses seed 3842 and shows the first two resonances. All
measurements use the axial dipole and an unnormalized Lorentz kernel
with half-width 0.003 Ha. Be covers 1,201 points from 0.15 to 0.45 Ha
and LiH covers 1,401 points from 0.05 to 0.40 Ha at 3.0 bohr.

## What changed

The [parent calculation](conditioned.md) freezes the ion networks after
training. Here the two lowest in-band modes from its pooled fit provide
active factors. Each ion gains independent determinant weights for
each factor and symmetric short-range functions of its electrons. The
full model also correlates each active electron with spectator electrons
at each nucleus. These products of exponentials use the three distances
of an electron-electron-nucleus triangle, related to
[three-body Jastrow factors](https://arxiv.org/abs/1207.3371).
They enter as linear variations. The inner FermiNet weights, ground
source, energy zero and active feature initialization stay fixed.
The calculation uses neither excited-state labels nor experimental
line shifts. No Gaussian orbitals enter these variations.

The [field construction](../../../src/jaqmc_contrib_lit/ion_relaxation.py)
antisymmetrizes every term before computing the action. Each larger space
keeps the preceding directions and the source, with relative overlap
cutoff $10^{-8}$. The three widths before truncation are 457, 569, 729
in Be and 529, 665, 961 in LiH. Every space gets a fresh action-ordered
Ritz solve. In the [constrained fit](../../../src/jaqmc_contrib_lit/residual_fit.py)
all amplitudes with Ritz energy above the top of the band minimize
the full complex residual at each frequency. The lower amplitudes
retain that space's projected values. This prevents loss of low-energy
strength through a vanishing response. It does not certify the poles.

## Tests on the original coordinates

The first experiment reuses the two fit scrambles and matches the
original SHA-256 digest of all five validation groups in every run.
The frozen projected spectra and residuals reproduce the archived
curves. Successive columns below are first-peak relative residuals.
The last two columns use the same enlarged span.

| System and seed | Frozen projected | Frozen constrained | Ionic projected | Ionic constrained |
|---|---:|---:|---:|---:|
| [Be 3842](results/be_relaxed.npz) | 79.18 | 81.13 | 52.51 | 47.48 |
| [Be 8453](results/be_repeat_relaxed.npz) | 57.73 | 56.43 | 59.51 | 40.89 |
| [LiH 3842](results/lih_polar_relaxed.npz) | 20.24 | 20.07 | 16.10 | 14.47 |
| [LiH 8453](results/lih_polar_repeat_relaxed.npz) | 29.57 | 25.57 | 23.84 | 16.18 |

The fit objective cannot increase under the constrained solve.
The Be 3842 frozen result demonstrates that held-out errors can increase.

## Tests on fresh coordinates

A second stream uses the [contact mixture](conditioned.md#does-imposing-an-electron-contact-slope-help)
for both fitting and evaluation with unmodified Coulomb coordinates.
All prefixes share two fits of 131,072 points and five independent
validation groups of 65,536. This experiment reuses the archived
active factors. It incurs extra quadrature for the new readouts.
The following results compare frozen projection with the full coupled
and constrained fit. Each peak uses its own grid maximum. The final
column gives the first-peak residual with ionic relaxation alone,
including the constrained solve.

| System | Model | Peak 1 Ha / height | Residual 1 | Peak 2 Ha / height | Residual 2 | Ionic only |
|---|---|---:|---:|---:|---:|---:|
| [Be 3842](results/be_relaxed_contact.npz) | Frozen | 0.19425 / 391,727 | 63.55 | 0.27450 / 3,833 | 5.99 | |
| | Full | 0.19325 / 392,651 | 34.64 | 0.27325 / 3,740 | 3.40 | 41.98 |
| [Be 8453](results/be_repeat_relaxed_contact.npz) | Frozen | 0.19400 / 388,996 | 68.90 | 0.27225 / 4,442 | 6.67 | |
| | Full | 0.19350 / 389,302 | 35.87 | 0.27250 / 3,905 | 3.51 | 43.12 |
| [LiH 3842](results/lih_polar_relaxed_contact.npz) | Frozen | 0.13425 / 87,371 | 23.41 | 0.21775 / 19,591 | 10.47 | |
| | Full | 0.13300 / 87,265 | 12.42 | 0.21725 / 19,492 | 6.70 | 14.90 |
| [LiH 8453](results/lih_polar_repeat_relaxed_contact.npz) | Frozen | 0.13350 / 91,019 | 24.39 | 0.21850 / 19,260 | 10.12 | |
| | Full | 0.13200 / 91,010 | 12.70 | 0.21775 / 20,682 | 6.28 | 15.54 |

The [LiH frozen-core CI comparison](../nes_molecules/lih_reference.csv)
has maxima at 0.13100 and 0.21500 Ha with heights 103,192 and 16,037.
The second calculated maximum still carries excess strength. This
finite-basis comparison is separate from the full equation test.

## Independent atomic lines

The [NIST Be I levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
give 0.19394200 and 0.27423370 Ha for the first two singlet P lines.
The table uses Ritz poles before broadening. The first oscillator
strength is $2 E_1 d_1^2$. [Irving et al., Table 1](https://astro1.panet.utoledo.edu/~ljc/bebak3.pdf#page=5)
give $1.40\pm0.04$ and list an earlier $1.34\pm0.05$.

| Seed | Model | Pole 1 Ha | Offset cm⁻¹ | First strength | Pole 2 Ha | Offset cm⁻¹ |
|---|---|---:|---:|---:|---:|---:|
| 3842 | Frozen | 0.19433466 | +86.2 | 1.3556 | 0.27454192 | +67.7 |
| 3842 | Full | 0.19326340 | −148.9 | 1.3479 | 0.27323661 | −218.8 |
| 8453 | Frozen | 0.19398138 | +8.6 | 1.3523 | 0.27237165 | −408.7 |
| 8453 | Full | 0.19339139 | −120.8 | 1.3486 | 0.27255673 | −368.1 |

## What still limits the space?

At the observed Be energy, the [strength test](atoms.md#beryllium-and-lih)
requires a response of at least 369,526. For LiH the separate test
requires a response within 2% of 103,192 at 0.131 Ha. Optimizing even
the low amplitudes retrospectively on the mean validation matrices gives
the following minimum relative residuals. This test never supplies
coefficients for the spectra. Its conclusions apply to the measured
spaces and approximate sources.

| Run | Frozen | Ionic | Full |
|---|---:|---:|---:|
| Be 3842 | 49.65 | 33.41 | 30.30 |
| Be 8453 | 51.80 | 34.67 | 31.92 |
| LiH 3842 | 23.67 | 15.60 | 12.85 |
| LiH 8453 | 23.68 | 15.81 | 12.92 |

The [direct recheck](check_ions.py) freezes seed 3842 and its three
first-peak vectors. Five more groups of 65,536 configurations share
a new contact-enriched stream. Here the complex defect is evaluated
row by row before squaring. The spin column is
$\|S^2X\|/\|X\|$ for the full fit. The distance columns show fractions
of its squared residual for closest distances below 0.05 bohr.
The two events can overlap.

| System | Frozen | Ionic | Full | Spin | Electron-nucleus | Electron-electron |
|---|---:|---:|---:|---:|---:|---:|
| [Be](results/be_relaxed_check.npz) | 65.59 | 42.22 | 35.28 | 0.00769 | 47.3% | 14.7% |
| [LiH](results/lih_polar_relaxed_check.npz) | 23.20 | 14.89 | 12.26 | 0.01348 | 43.2% | 2.9% |

The near-nuclear bins contain just 1.43% and 0.64% of the squared
response norms in Be and LiH. The contributions from rows with every
electron at least 0.05 bohr from every nucleus already give relative
residuals of 25.60 and 9.24 using the total source mass. An intervention
confined to the innermost nuclear region would leave those contributions
unchanged. Both spin defects increase slightly from the frozen values
of 0.00475 and 0.00900. A more flexible ionic orbital update should
check spin purity alongside the action across all distances.

## Reproduction

With the LIT package and Matplotlib installed, the first command after
the path assignment audits the archived group measurements and draws
the figure. The second reruns the calculations from the archived parent
fits and checkpoints into a separate directory.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/plot_ions.py"
bash "$d/reproduce_relaxation.sh" runs/ionic_relaxation
```

The archives store the grid, pole energies and dipoles, retained
dimensions through the pole counts, source masses, validation digests,
fit curves, and first two peak coefficient vectors. For each space and
readout, `*_by_group` stores squared norms and squared unnormalized
defects with dimensions group, quantity and frequency. The reported
residual is the square root of the pooled defect divided by pooled
source mass, with both quantities squared before pooling. Fresh runs
also write all seven sets of overlap, action and squared-action
matrices to the output directory. The four-electron tests leave open
the accuracy and cost of increasing the number of electrons.
