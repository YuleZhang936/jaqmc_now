# Dipole spectra with a residual ion

The [bound pole study](poles.md) extracts signed modes from a complex
response, learns shared functions from their residuals and updates
energies and transition strengths. Separate Be and LiH samples test
the complete subthreshold grid and the contribution of each resolved
mode to its local equation residual.

The [bound spectrum study](bound.md) compares the subthreshold peaks
and full residuals for Be and axial LiH. It protects the fitted norm
and dipole overlap as the wavefunction changes, checks which weak
lines remain visible after broadening and records missing peaks.

The [joint response study](balance.md) selects 49 real directions
from compact neutral products and outgoing waves. It fits complex
coefficients on a second sample and checks the full equation and
two intensity estimates on fresh Be and LiH configurations.

The [ionic correlation study](tail.md) fits the action of the ion left
after electron removal and adds 64 shared directions in four rounds.
It separates radial and ionic errors across the Be and LiH spectra.
A further comparison tests how unrestricted fits change the agreement
between the norm and optical estimates of intensity.

The [driven neural correction study](drive.md) learns signed pair
functions from the complete complex equation residual. It measures
each of three shared expansions on separate samples, tests whether
updating the pole energies helps, and locates the remaining error
in the bound and continuum regions of Be and LiH.

The [outer electron matching study](match.md) refits short-range and
ionic channels together. It compares independent continuum peaks,
checks the response between frequencies, and measures the fraction
of the dipole strength carried by the retained states.

The [continuum study](scatter.md) trains the ion left behind after
electron removal. For Be and LiH it measures the reduction in the
full equation residual across three expansions, checks the result
on independent angular pairs, and compares three intensity estimates.

The [resonant correction study](resonant.md) refines signed many-electron
wavefunctions while preserving fitted source overlaps. It compares eight
models on fresh Be and LiH samples, replays the nested shared solves
and tests how much error remains when the spectral intensity is fixed.

The [adaptive channel study](partition.md) allocates new directions
to radial and ionic channels by their reduction of the driven
equation residual on separate samples. It checks the complete Be
and axial LiH curves, including their consistency across frequencies.

The [mode and outgoing channel study](modes.md) trains corrections to
signed neural wavefunctions and separately reduces the residual ion's
energy spread. It tests both changes together across the full Be and
axial LiH spectra with angular projection and spatially resolved errors.

The [core and radial study](shells.md) tests ion polarization and
the range of the outgoing electron on the same configurations.
It compares additional Be resonances to absorption and transmission
markers, predicts frequencies beyond the selection grid and checks
the width dependence against an analytic hydrogen spectrum.

The [residual study](defect.md) measures how much of the full
equation residual the available trial functions can remove.
It screens unstable pair directions, tests higher angular momenta
and remeasures the spectrum at each step of the shared correction.

The [ionization study](channels.md) freezes the first two fitted poles,
solves the remaining spectrum with one Hermitian matrix and tests
additional angular motion and ionic dipoles. It compares Be against
experimental absorption features and examines the stability of LiH
under changes to both the neural response and independent CI checks.

The [local dipole study](local.md) crosses three neutral functions
with three shared response spaces. Divergence controls reduce noise
in the weak Be line. Independent measurements test both Be energies,
the complete LiH spectrum and the effect of symmetry on the residual.

The [trained correlation study](product.md) reuses coordinate derivatives
of frozen neural functions to fit nonlinear corrections. It compares
length and velocity dipoles, independently remeasures the Be energy
zero and tests the complete driven equation on Be and LiH.

The [joint source and response study](joint.md) rebuilds the driven
equation with a corrected neutral, grows the response with FermiNet
hidden-layer derivatives and tests a shared solver across the band.
It reports where the full equation fails on fresh configurations.

The [residual expansion study](growth.md) follows four adaptive growth
rounds on Be and LiH. It measures the best achievable residual at a
fixed physical strength and isolates the effect of the neutral source.

The [ionic relaxation study](relaxation.md) varies both neural ion
readouts in Be and LiH. It compares projected spectra with constrained
solutions of the driven equation on common held-out configurations.

The [atomic benchmarks](atoms.md) compare independent equation residuals
with measured He and Be line positions and oscillator strengths. The new
two-electron solver resolves a bound window with and without nuclear recoil.

The [conditioned ion study](conditioned.md) measures how electron correlations
and polarization change both LiH peaks. A separate validation samples
electron contacts and near-nuclear configurations more frequently.

The [active-pair study](pairs.md) extends the LiH calculation with a
correlated dication, compares sampling strategies and measures the minimum
residual compatible with a prescribed spectral intensity.

The [single-ground solver](../../../docs/index.md#electron-removal-and-the-residual-ion)
couples short-range neural features to an antisymmetrized product of
one diffuse electron and a residual ion. No excited-state ensemble,
reference transition energy, fitted line correction or spectral
continuation enters the calculation. All results below are direct axial
LIT norms at a half-width of 0.003 Ha. Each residual is a dimensionless
ratio to the norm of the fitted source.

![Three spectra and their independent equation residuals](spectra.png)

## What improved

The high-frequency oscillations in the [earlier He calculation](../neural_packets/README.md)
largely disappear with the ion channel and the extended sampling distribution.
Both dense seeds put the first He maximum at the reference grid point.
The largest relative error still exceeds 2%. H₂ resolves three low peaks.
The finite CI control and the computed H₂ curve disagree above the
ionization threshold, where a finite CI discretization also has limitations.
The LiH four-electron calculation fails even at the first peak.

| System and grid maximum | Calculated Ha | Height | Control Ha | Control height | Equation residual |
|---|---:|---:|---:|---:|---:|
| He 1 | 0.77975 | 19,715 | 0.77975 | 19,713 | 0.263 |
| He 2 | 0.84850 | 4,900 | 0.84850 | 4,895 | 0.168 |
| He 3 | 0.87275 | 2,120 | 0.87250 | 2,117 | 0.071 |
| H₂ 1 | 0.46850 | 107,169 | 0.46825 | 107,073 | 1.495 |
| H₂ 2 | 0.54575 | 17,835 | 0.54525 | 17,815 | 0.512 |
| H₂ 3 | 0.57175 | 6,635 | 0.57175 | 6,753 | 0.264 |
| LiH 1 | 0.14725 | 90,620 | 0.13100 | 103,192 | 47.885 |

The table uses `he_dense`, `h2_dense` and `lih_ext`. The [He reference](../frequency_he_10000.csv)
and the [H₂ CI](../nes_molecules/h2_reference.csv) and
[LiH frozen-core CI](../nes_molecules/lih_reference.csv) controls stay
on their own grids. Peaks are ordered local maxima with prominence at
least 10. Molecular comparisons are finite basis checks. They cannot
establish basis-independent accuracy. H₂ and LiH have bond lengths of
1.4 and 3.0 bohr respectively.

### He across the band

The errors below are pointwise absolute relative differences on all
1,201 points from 0.75 through 1.05 Ha. The last interval starts at
0.905 Ha. Times measure the response workflow on one A100 including
the scalar ground fit and ion calculation, excluding file output.

| Run | Mean | Maximum | Points within 2% | Mean above 0.905 Ha, inclusive | Seconds |
|---|---:|---:|---:|---:|---:|
| [Earlier scalar packets](../neural_packets/results/he.npz) | 24.82% | 140.3% | 345 | 45.09% | 29.1 |
| [With ion](results/he_ext.npz) | 2.023% | 18.37% | 935 | 0.589% | 44.3 |
| [Dense, seed 3842](results/he_dense.npz) | 0.523% | 4.02% | 1,094 | 0.109% | 71.0 |
| [Dense, seed 8453](results/he_repeat.npz) | 0.544% | 3.58% | 1,109 | 0.086% | 72.5 |

The second seed changes the neural initialization and the integration
scrambles. It gives a first peak height of 19,702 and a residual of
0.240. The original seed and its dense run share random streams.
The denser quadrature also changes the fitted neutral and ion. Enabling
the ion changes the tail proposal as well as the basis. The experiments
do not isolate those effects.

### Distinguishing the sources of error

* **Neural representation.** The `he`, `h2` and `lih` controls train 96
  functions on a frozen 16-determinant FermiNet. The He and H₂ first
  maxima are at 0.78550 and 0.47000 Ha. Explicit pair features work
  better here. The two-electron runs with suffixes `lower`, `ratio`,
  `ext`, `dense` and `repeat` use the pair network from geometry.
  All LiH runs use FermiNet. HF pretraining can affect the checkpoints.
  The response Hamiltonian and its derivatives are evaluated in real space.
* **Training objective.** The matched two-electron `lower` and `ratio`
  experiments each train 288 functions on 16,384 points, 24 shifts and
  160 updates without ion features. H₂'s third maximum moves from
  0.57275 / 7,658 to 0.57200 / 7,071 and its residual falls from 3.20 to
  1.82. He mean error falls from 22.79% to 21.06%, while the first
  residual grows from 2.03 to 2.34. The larger LiH `ratio` run changes
  both objective and budget, giving 0.20125 / 177,248.
* **Sampling.** At the smaller budget `h2_ext` gives 0.46825 / 106,806,
  0.54550 / 17,937 and 0.57150 / 6,678. The 82.4 s dense run does
  not consistently improve these peaks or their residuals.
* **Four-electron response.** The neutral LiH ground RMS defect falls
  from about 1.80 Ha for the earlier spectator model to 0.119 Ha with
  FermiNet. The first maximum moves from 0.22525 / 222,225 without
  the ion to 0.14725 / 90,620 with it. The two separate fits put it
  at 0.14475 and 0.14975 Ha. The pooled in-space and out-of-space
  residuals are 1.74 and 47.85. The latter dominates even after
  allowing a common ion to relax. Only one cation state and one active
  electron are represented explicitly in the long-range channels.
* **Precision test.** None of the 14 runs passes the protocol. The dense
  He first peak has an in-space residual of 0.206 and an out-of-space
  residual of 0.164. A separate variational pair gives 0.096, with
  measured lower and upper values of 18,887 and 19,651. Even the upper
  estimate falls below the reference on this sample. These estimates
  cannot certify the physical spectrum. Ground error is additional.
  No fixed-accuracy polynomial scaling is established.

## Reproduction and audit

From the repository root, the following commands audit the archive, then
run the two dense two-electron calculations and the remaining controls
as part of the full suite.

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
d=contrib/lit/examples/closed_shell/all_electron
export OPENBLAS_NUM_THREADS=6
python "$d/audit.py"
bash "$d/reproduce.sh" runs/ionic_packets
python "$d/audit.py" --collect runs/ionic_packets
```

`--collect` replaces the example archives. An optional list of run names
limits the audit or collection. `python "$d/plot.py"` rebuilds the figure
with matplotlib. A single LiH run uses

```bash
jaqmc lit run --yml "$d/lih.yml" lit.packet.ion_modes=72 \
  lit.packet.ion_checkpoint="$d/checkpoints/lih_ion" workflow.save_path=runs/lih_ext
```

Two response fits each use 131,072 points followed by five groups
of 65,536 points. Dense runs increase those counts to 524,288 and
131,072. The ion runs train only the short-range features on 8,192
pilot points for 100 Adam updates at 16 shifts. He and H₂ have 192
neural features and 192 radial modes. LiH has 96 neural features and
72 radial modes for each of two angular channels. The dipole source is
always included. Model choices were explored on these systems.
Validation groups are independent of each fit within a run.

The [checkpoints](checkpoints) contain exact model parameters, step,
geometry, architecture and the last 1,000 energies used by the loader.
They omit optimizer state and walkers. To train new LiH parents, run

```bash
jaqmc molecule train --yml "$d/lih_ground.yml"
jaqmc molecule train --yml "$d/lih_ion.yml"
```

These use 14,000 and 7,000 training steps respectively, about 188 and
114 s on one A100 including initialization. Their output directories
can replace the archived `lit.ground.checkpoint_path` and
`lit.packet.ion_checkpoint`. The 91.5 s LiH response timing excludes
both training jobs.

The [archives](results) retain the learned parameters, pooled Ritz
vectors, energies and dipoles, three mean validation matrices and
per-group curves. The audit reconstructs the direct spectrum and
equation residual from those matrices, checks the reductions over
groups and verifies the paired gap with the self-adjointness correction.
For the original FermiNet and ratio controls the complementary estimates
were evaluated afterwards from the saved matrices. The full per-group
matrices and fit matrices are in each fresh `lit_spectrum.npz`.
