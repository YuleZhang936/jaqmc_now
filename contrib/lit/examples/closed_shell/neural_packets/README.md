# Single-ground neural LIT on six systems

[The solver](../../../docs/index.md#one-ground-state-and-a-shared-neural-response)
fits a scalar neural readout and then trains a shared dipole response
directly from geometry. Every run here starts without a checkpoint.
No GTO integrals or excited-state training enter these spectra.

![Six axial spectra and independent controls](spectra.png)

## Main result

Removing the ten-state ensemble preserved the first few He peak positions.
At a half-width of 0.003 Ha and seed 3842, the first three grid maxima
of the direct axial LIT are as follows. Pairs give energy in Ha and
unnormalized height. The residuals are dimensionless ratios.

| He | Single ground | [Ten-state seed with packets](../nes_packets/README.md) | [Reference](../frequency_he_10000.csv) | Single-ground residual |
|---|---:|---:|---:|---:|
| 1 | 0.77950 / 19,725 | 0.77950 / 19,726 | 0.77975 / 19,713 | 0.528 |
| 2 | 0.84850 / 4,901 | 0.84850 / 4,911 | 0.84850 / 4,895 | 0.203 |
| 3 | 0.87275 / 2,124 | 0.87275 / 2,125 | 0.87250 / 2,117 | 0.117 |

The single-ground He calculation took 29.1 s on one A100 including
ground fitting. The previous ten-state TZ run took 53.0 s with a
pre-existing checkpoint. Over 0.75 to 1.05 Ha the respective mean
absolute relative errors are 24.82% and 26.35%. Just 345 of 1,201
single-ground values agree within 2%. All curves here use the directly
measured norm, without continuum continuation or peak adjustments.

## Molecular comparison

Each pair below uses the same geometry, seed, sample counts and optimizer
schedule. Adding signed nuclear distance moments changes both the scalar
features and the dipole layer. The feature count is fixed, while the
number of parameters per unit increases from 8 to 13. This comparison was
designed after inspecting the initial runs. The two variants share the
same integration scrambles. The held-out samples are independent of
the fitted coefficients within each calculation.

| System | First maximum, base | First maximum, moments | Independent comparison | Residual, base → moments |
|---|---:|---:|---:|---:|
| H₂⁺ | 0.43500 / 122,347 | 0.43500 / 122,357 | 0.43500 / 122,351 | 1.013 → 0.00763 |
| H₂ | 0.46750 / 109,324 | 0.46850 / 107,069 | 0.46825 / 107,073 | 2.857 → 1.531 |
| HeH⁺ | 1.02975 / 88,448 | 0.96625 / 72,146 | 0.96625 / 72,305 | 193.94 → 8.32 |
| H₃⁺ | 0.71925 / 132,771 | 0.71075 / 131,969 | 0.71000 / 131,854 | 49.58 → 23.82 |
| LiH | 0.08175 / 414,967 | 0.33275 / 247,468 | 0.131 / 103,192 | 480.05 → 466.93 |

Maxima are ordered independently with a prominence threshold of 10.
For LiH in particular, this ordering cannot establish line identity.
None of the eleven calculations passed the full validation protocol.

* **H₂⁺** at 2 bohr has a weak second maximum at 0.84725 Ha with
  height 168.63 against 168.78 and pooled residual 0.000281 with
  distance moments. At the first peak one independent fit has residual
  0.01367. Over 0.4 to 1.25 Ha the mean and maximum absolute relative
  errors are 4.71% and 88.01%. Of 3,401 points, 2,681 agree within 2%.
  The two [prolate calculations](../../cisd/prolate.py) agree to
  within 2.4e-7 relative across the grid.
* **H₂** at 1.4 bohr shows a counterexample to uniform improvement.
  With distance moments, the second maximum moves from 0.54525 to
  0.54650 Ha and reaches 19,844 against 17,815. The third is at
  0.58975 against 0.57175 Ha. The ground RMS defect falls from
  0.0728 to 0.0140 Ha. Improving the ground alone does not resolve
  higher lines.
* **HeH⁺** at 1.46 bohr and **equilateral H₃⁺** at side 1.65 bohr show
  better leading peaks. The latter still misses structure near 1.02 Ha.
  The two-electron checks use finite full CI with aug-cc-pVTZ and two
  extra diffuse layers. The smaller aug-cc-pVDZ checks put the leading
  peaks at 0.96350 and 0.70950 Ha. These comparisons carry basis errors.
* **LiH** at 3 bohr has four electrons. One occupied spectator orbital
  per spin is frozen in the neural calculation. The ground RMS defect
  with distance moments is 1.80 Ha. The active pair and frozen core
  are inadequate here. The peak comparisons for H₂ and LiH use the
  existing [finite CI controls](../nes_molecules/README.md), with
  a frozen core and 0.001 Ha grid for the LiH control. The smaller
  auxiliary CI calculations in `results` illustrate basis sensitivity.

## Validation cost

A [repeat of the H₂⁺ calculation](results/h2plus_qr.npz) with the
same validation configurations and molecular moments took 61.9 s
including training, down from 158.3 s. Near cancellation, the updated
validator reuses a QR factor of the physical fields across shifts.
Over the full end-to-end rerun the largest relative change in the LIT
was 4.59e-5 or less and the largest absolute change in residual was
6.20e-5 or less. Both maxima stayed at the same grid points. This
comparison includes numerical variation during retraining. The main
archives and figure retain the initial results.

## Reproduction and verification

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
data=contrib/lit/examples/closed_shell/neural_packets
python "$data/audit.py"
jaqmc lit run --yml "$data/h2plus.yml" lit.packet.environment=true \
    workflow.save_path=runs/one_h2plus
```

Each YAML file fixes the geometry, axial polarization, energy range and
grid. All runs use 192 response features, 100 Adam steps at initial
rate 0.002, 16 training shifts and 8,192 pilot configurations. The
ground fit and each of two response fits use 131,072 points. Five new
groups of 65,536 points evaluate each solution. Grid spacing is
0.00025 Ha. Only the z component was tested. Accuracy at fixed sample
count and network size does not establish a scaling law for the cost of
reaching a prescribed accuracy.

`bash "$data/reproduce.sh"` runs all eleven cases sequentially and
replaces their compact archives. `python "$data/references.py"`
regenerates the separate molecular controls. `python "$data/plot.py"`
regenerates the figure with Matplotlib. The full solver output under
`workflow.save_path` also contains separate raw fit and validation
matrices. The compact files retain neural parameters, pooled Ritz
vectors and dipoles, mean validation matrices, individual validation
curves, sample hashes, ground diagnostics and timings. The audit
reconstructs the pooled norms and residuals from the five groups.
The residual split can lose precision through cancellation at very
small residuals. The measured full residual is the primary diagnostic.
