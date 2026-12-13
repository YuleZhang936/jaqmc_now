# Molecular response with a fixed ten-state ensemble

Both calculations use the all-electron Hamiltonian, one frequency-independent
response space and the unnormalized axial dipole transform with a 0.003 Ha
half-width. The independent finite-basis calculations serve as checks.
Their energies and transition strengths never enter the LIT workflow.

![H2 peaks and LiH comparison](spectra.png)

## H₂ at 1.4 bohr

The [ten-state checkpoint](h2_network.npz) has 5,000 pretraining and
12,000 NES updates. The [main calculation](h2.csv) projects the singlet
and inversion sectors. Its response spans one source, ten projected
network columns, 30 envelope replacements and 253 correlated pair
columns. The pooled rank is 181. Each fit uses 524,288 configurations.
Five independent groups of 131,072 points evaluate the pooled coefficients.

| Local maximum | Raw NES (Ha) | Extended (Ha) | CI (Ha) | Raw height | Extended height | CI height | Extended residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| First | 0.47200 | 0.46800 | 0.46825 | 105,712.51 | 107,567.63 | 107,072.54 | 411.59% |
| Second | 0.57400 | 0.54500 | 0.54525 | 43,043.62 | 17,807.37 | 17,814.96 | 201.13% |
| Third | | 0.57125 | 0.57175 | | 6,617.28 | 6,752.68 | 125.47% |

Maxima are ordered within each curve. The raw spectrum has no local
maximum near the second CI line. Its peak near 0.574 Ha may combine
several contributions. Assigning the same physical state by index
would be unreliable. The independent equation residuals preclude
a claim of convergence even where the peak heights agree.

The [unprojected calculation](h2_unprojected.csv) uses the same ten
network states without spin or inversion projection. Its second maximum
is at 0.54475 Ha with height 18,174.41. In the projected run removing
the 30 stretched columns gives 0.54500 Ha and 17,792.91. Removing the
253 pair columns gives 0.55600 Ha and 20,142.11. For two electrons
the spectator cofactors equal one, so the main gain comes from
the explicit pair products. This test does not demonstrate that the
low excited states alone encode the higher peaks.

## LiH at 3.0 bohr

This [four-electron pilot](lih.csv) uses a [separate checkpoint](lih_network.npz)
with 3,000 pretraining and 3,000 NES updates. It uses no inversion or
singlet projection. The response retains 109 of 154 columns. Each fit
uses 131,072 points and each of five validation groups uses 65,536.

The first maximum is at 0.146 Ha with height 88,811.97. The frozen-core
CI check gives 0.131 Ha and 103,192.04. The separate fits place the
first maximum at 0.143 and 0.150 Ha. The smallest validation effective
sample size for a single column is 6.5. The pooled relative equation
residual at the first maximum is about 164 as a ratio. This pilot
checks the multielectron implementation and fails the accuracy test.
Higher peaks are unreliable.

## Reproduction

The commands run from the repository root with the LIT environment active.
Omitting the checkpoint override trains the ensemble. The [H₂](../nes_h2.yml)
and [LiH](../nes_lih.yml) presets specify all training and quadrature settings.

```bash
base=contrib/lit/examples/closed_shell
data="$base/nes_molecules"
for name in h2 lih; do
  jaqmc lit run --yml "$base/nes_$name.yml" \
    lit.nes.checkpoint="$data/${name}_network.npz" \
    workflow.save_path="runs/nes_$name"
done
jaqmc lit run --yml "$base/nes_h2.yml" lit.nes.projection=none \
  lit.nes.checkpoint="$data/h2_network.npz" workflow.save_path=runs/nes_h2_free
python "$data/compare.py" runs/nes_h2/lit_spectrum.npz runs/h2.csv --raw "$data/h2_raw.npz"
python "$data/compare.py" runs/nes_h2_free/lit_spectrum.npz runs/h2_unprojected.csv
python "$data/compare.py" runs/nes_lih/lit_spectrum.npz runs/lih.csv
python "$data/reference.py"
```

The [ablation script](compare.py) recomputes coefficients after deleting
response columns. All ablations in one file keep the same corrected
ground and source. The `_rho` values are dimensionless ratios.
The [raw H₂ matrices](h2_raw.npz) are the unprojected overlap,
Hamiltonian and axial dipole on the two pooled fitting draws.
Diagonalizing that original ten-state system gives nine transitions.

The [reference script](reference.py) diagonalizes the symmetric two-active-electron
configuration interaction (CI) Hamiltonian in the ground and dipole
symmetry sectors. It includes 30 final states. [H₂](h2_reference.csv)
uses aug-cc-pVQZ and five additional diffuse s, p and d shells at the
bond midpoint. [LiH](lih_reference.csv) uses aug-cc-pVDZ with the
lowest doubly occupied orbital frozen. These checks have finite-basis
and state-truncation errors, particularly near and above ionization.
