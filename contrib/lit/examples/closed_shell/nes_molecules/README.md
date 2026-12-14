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

## What limits the accuracy?

The [real-space audit](defect.py) reuses the original pooled coefficients
and the mean validation Gram matrices for [He](defect_he.npz),
[H₂](defect_h2.npz) and [LiH](defect_lih.npz). All residuals in this
section are dimensionless ratios. The target is 0.01. The in-space and
out-of-space components add in quadrature. The last two columns allow
arbitrary complex coefficients in the retained space **on the same
validation samples**. This gives a retrospective lower bound on the
sampled residual. The resulting norm can collapse.

| System, peak | Frequency (Ha) | Inside | Outside | Minimum residual | Norm squared at minimum |
|---|---:|---:|---:|---:|---:|
| He 1 | 0.77975 | 0.01802 | 0.35954 | 0.19837 | 13,584.68 |
| He 2 | 0.84850 | 0.00746 | 0.17067 | 0.06414 | 4,279.55 |
| H₂ 1 | 0.46800 | 0.16929 | 4.11238 | 0.72815 | 340.02 |
| H₂ 2 | 0.54500 | 0.11937 | 2.00773 | 0.34288 | 276.12 |
| LiH 1 | 0.14600 | 12.84931 | 163.93549 | 0.93831 | 0.27 |
| LiH 2 | 0.24100 | 3.42094 | 51.44630 | 0.95507 | 0.16 |

The smallest sampled action leakage is 1.15e-6 Ha for He, 1.53e-4 Ha
for H₂ and 0.686 Ha for LiH. The corresponding lower bounds at the
original H₂ peak heights are 0.03789 and 0.01542. A small minimum over
all directions, as in He, can coexist with large actual leakage from a
bright line. The audit uses the retained Ritz space of each solver.
Floating-point cancellation in differences of Gram matrices limits the
accuracy of very small leakage estimates.

```bash
data=contrib/lit/examples/closed_shell/nes_molecules
for name in he h2 lih; do
  python "$data/defect.py" "$data/defect_$name.npz"
done
```

Passing `--source runs/nes_h2/lit_spectrum.npz` regenerates the archive
for that run. The archived quantities contain the validation sample
digest, spectra, validation moments and retained model.

## Testing an orbital Krylov expansion

This separate control refines one orbital ground state from the projected
ten-state NES ensemble. It generates the response from the centered
dipole sources and 260 block Krylov steps. Each fit projects the same
network on 131,072 configurations. Five further groups of 65,536
configurations evaluate the all-electron equation with the pooled
coefficients. All calculations use the original grids and half-width.
The table gives the first two local maxima with prominence above 100.
The estimates after ± only measure variation between validation groups.

| System, peak | Frequency (Ha) | Orbital norm squared | Blind norm squared | Full residual |
|---|---:|---:|---:|---:|
| [He](krylov_result_he.csv) 1 | 0.77900 | 19,673.01 | 19,672.14 ± 0.91 | 81.20 |
| He 2 | 0.84775 | 4,885.45 | 4,896.74 ± 9.46 | 33.57 |
| [H₂](krylov_result_h2.csv) 1 | 0.46775 | 107,244.77 | 107,172.28 ± 135.85 | 84.78 |
| H₂ 2 | 0.54450 | 18,258.53 | 18,290.14 ± 42.91 | 29.92 |
| [LiH, frozen core](krylov_result_lih.csv) 1 | 0.13100 | 102,588.87 | 101,764.06 ± 998.81 | 294.91 |
| LiH, frozen core 2 | 0.21500 | 17,819.74 | 17,912.24 ± 69.90 | 138.36 |
| [LiH, four active electrons](krylov_result_all.csv) 1 | 0.15300 | 66,943.18 | 65,690.49 ± 668.35 | 219.01 |
| LiH, four active electrons 2 | 0.23000 | 5,038.85 | 5,069.84 ± 13.45 | 78.45 |

The largest residual within the chosen determinant spaces is below
1e-8 for the pooled calculations. The full residual rejects every run.
Tight convergence of the linear solve still leaves the orbital basis,
active space, ground and dipole projection errors. The large change
between the two LiH spaces makes prediction of higher lines unreliable.
The two LiH calculations differ in both active orbitals and core
treatment, so they do not isolate the effect of freezing the core.

[Removing the NES input](krylov.py) starts the orbital ground solve from
a Hartree–Fock determinant and drops the projected NES response columns.
The maximum relative change in the orbital spectrum is 7.65e-8 for He,
4.17e-6 for H₂, 4.90e-8 for frozen-core LiH and 8.80e-8 for LiH with
four active electrons, rounded up. The orbital
solver accounts for the peak recovery. These results provide no
evidence that the ten low states alone predict the higher peaks.

### Reproducing the Krylov control

```bash
base=contrib/lit/examples/closed_shell
data="$base/nes_molecules"
run_orbital_control() {
  label=$1
  preset=$2
  checkpoint=$3
  shift 3
  jaqmc lit run --yml "$preset" lit.nes.checkpoint="$checkpoint" \
    lit.nes.radial_order=0 'lit.nes.envelope_scales=[]' \
    lit.nes.krylov_steps=260 lit.response.fit_samples=131072 \
    lit.response.blind_samples=65536 lit.response.blind_groups=5 \
    workflow.save_path="runs/result_$label" "$@"
  python "$data/krylov.py" "runs/result_$label" "runs/krylov_result_$label.csv"
}
run_orbital_control he contrib/lit/examples/he/config/nes_radial.yml \
  "$base/nes_he/nes_network.npz" lit.nes.response_basis=aug-cc-pvqz lit.nes.diffuse_layers=4
run_orbital_control h2 "$base/nes_h2.yml" "$data/h2_network.npz" \
  lit.nes.response_basis=aug-cc-pvtz lit.nes.diffuse_layers=2
run_orbital_control lih "$base/nes_lih.yml" "$data/lih_network.npz" \
  lit.nes.response_basis=aug-cc-pvdz lit.nes.diffuse_layers=2 lit.nes.frozen_core=1
run_orbital_control all "$base/nes_lih.yml" "$data/lih_network.npz" \
  lit.nes.response_basis=aug-cc-pvdz lit.nes.active_orbitals=8
```

The basis and diffuse layer counts are exploratory settings. Neither
peak positions nor reference intensities are inputs to the expansion.

## Reproduction of the real-space runs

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

The [orbital-space comparison](../all_electron/channels.md#reference-sensitivity)
extends the LiH control to 120 transitions and eight different orbital
spaces. It reports the sensitivity of bound peaks and above-threshold
intensities to the finite representation.

The [reference script](reference.py) diagonalizes the symmetric two-active-electron
configuration interaction (CI) Hamiltonian in the ground and dipole
symmetry sectors. It includes 30 final states. [H₂](h2_reference.csv)
uses aug-cc-pVQZ and five additional diffuse s, p and d shells at the
bond midpoint. [LiH](lih_reference.csv) uses aug-cc-pVDZ with the
lowest doubly occupied orbital frozen. These checks have finite-basis
and state-truncation errors, particularly near and above ionization.
