# Frozen ten-state helium benchmark

The [network](nes_network.npz) has 10 states including the ground state,
one determinant, 64 final features and 50,000 NES updates. All comparisons
use the same frozen parameters and the unnormalized z dipole LIT
with a half-width of 0.003 Ha. The [reference](../frequency_he_10000.csv)
includes broadened discrete lines and continuum absorption.

## One radial model for the full band

![Helium response and the continuum limitation](radial.png)

The [radial preset](../../he/config/nes_radial.yml) reads the same ten-state
checkpoint. It refines the selected ground state with eight even radial
products. The response has one dipole source, ten projected odd NES
amplitudes and 130 analytic radial functions. The pooled fit retains 118
of these 141 columns. No additional states are trained. The analytic
functions replace the uncontracted derivative basis. The [method](../../../docs/index.md#shared-radial-response-for-two-electron-atoms)
uses the same matrices for all 1,201 frequencies. Reference values enter
only the comparison, after model evaluation. Exploratory runs informed
the choice of this basis and the estimator.

| Peak | Radial maximum (Ha) | Reference maximum (Ha) | Radial height | Reference height | Height error | Full residual |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.77975 | 0.77975 | 19,563.03 | 19,713.43 | −0.76% | 36.00% |
| 2 | 0.84850 | 0.84850 | 4,902.53 | 4,894.70 | +0.16% | 17.08% |
| 3 | 0.87250 | 0.87250 | 2,108.15 | 2,117.44 | −0.44% | 7.51% |
| 4 | 0.88375 | 0.88375 | 1,355.43 | 1,339.61 | +1.18% | 5.74% |
| 5 | 0.89000 | 0.89000 | 1,142.92 | 1,128.38 | +1.29% | 6.14% |
| 6 | 0.89375 | 0.89375 | 1,097.93 | 1,084.52 | +1.24% | 8.32% |

These are local maxima of the broadened spectrum on the 0.00025 Ha
grid. The sixth maximum is shallow. The two fits each use 1,048,576
points. The table uses the pooled model evaluated on five independent
groups of 262,144 points. All 581 grid points through 0.895 Ha agree
within 2% for this seed. None of the 1,201 full equation residuals
passes 1%. The computed spectrum develops spurious peaks near threshold
and in the continuum. At 0.950 Ha it gives 224.19 against 932.11.

### Reproduction and sensitivity

From the repository root with the LIT environment active, the first
command reruns the quadrature. The second rebuilds [radial.csv](radial.csv)
on CPU using the [archived matrices](radial_matrices.npz). The archive
includes the raw NES overlap, Hamiltonian and dipole, the two radial
fits, the five held-out matrix triples, the basis powers, ground
coefficients, spectra and residuals.

```bash
jaqmc lit run --yml contrib/lit/examples/he/config/nes_radial.yml \
  workflow.save_path=runs/he_radial
OPENBLAS_NUM_THREADS=1 python contrib/lit/examples/closed_shell/nes_he/recheck.py
```

The [controls](stability.csv) share the checkpoint. The alternate seed
also changes the ground estimate. Five-group errors conditional on the
fitted model omit that variation. Each row reports the height at its own
grid maximum.

| Configuration | Second maximum (Ha) | Height | Points within 2% through 0.895 Ha |
|---|---:|---:|---:|
| Preset, seed 3842 | 0.84850 | 4,902.53 | 581 / 581 |
| `workflow.seed=8129` | 0.84825 | 4,897.45 | 457 / 581 |
| Seed 8129, `lit.nes.radial_order=6 lit.response.fit_samples=524288` | 0.84825 | 4,947.92 | 367 / 581 |

### Which columns recover the peaks?

All rows below use the same corrected NES ground, dipole source and
validation groups. Removing the odd network columns has little effect
on peak heights. Removing the analytic radial channels loses peaks
three through six. These controls attribute the higher peaks primarily
to the radial functions. They do not establish that the NES excited
states alone predict high excitations.

| Columns and estimator in radial.csv | Second maximum (Ha) | Height |
|---|---:|---:|
| `radial`, full hybrid model | 0.84850 | 4,902.53 |
| `omit_odd_NES`, remove the ten odd network columns | 0.84850 | 4,901.70 |
| `omit_radial`, remove all 130 radial response columns | 0.85025 | 6,518.48 |
| `symmetric`, full basis with ordinary symmetric Galerkin | 0.84850 | 4,900.73 |

At 0.84850 Ha the action-ordered estimator reduces the residual from
141% for ordinary symmetrization to 17%. Both estimates fall short of
the residual criterion. The `_rho` columns store ratios as fractions.

## Earlier derivative calculations

| Model | First maximum (Ha) | Height | Second maximum (Ha) | Height |
|---|---:|---:|---:|---:|
| Ten raw states | 0.78025 | 20,499.53 | 0.85300 | 6,457.30 |
| Separate folded windows | 0.77950 | 19,737.01 | 0.85175 | 4,590.06 |
| Reference | 0.77975 | 19,713.43 | 0.84850 | 4,894.70 |

The raw baseline diagonalizes the pooled physical overlap and Hamiltonian
of two equal MCMC pools and sums the nine transitions. Folded runs use
singlet and odd response projection, two scrambled Sobol fits, and five
independent validation groups. From the repository root, the following
commands reproduce the two window calculations.

```bash
for peak in first second; do
  if [ "$peak" = first ]; then
    start=0.750
    end=0.810
    points=241
  else
    start=0.835
    end=0.865
    points=121
  fi
  jaqmc lit run --yml contrib/lit/examples/he/config/nes_second.yml \
    lit.nes.checkpoint=contrib/lit/examples/closed_shell/nes_he/nes_network.npz \
    lit.nes.projection=singlet_odd lit.nes.integration=atomic_sobol \
    lit.nes.folded_spectrum=true 'lit.nes.diagnostic_omega=[]' \
    lit.omega.minimum="$start" lit.omega.maximum="$end" lit.omega.points="$points" \
    workflow.save_path="runs/he_folded_$peak"
done
```

[First peak](first.csv) records the old unfiltered MCMC output in
`previous` and the pooled folded result in `new`. [Second peak](second.csv)
was recomputed by shifting the archived Gram matrices on the same samples.
The suffix in `second_2048` counts selected mixed derivatives added to
1,300 first derivatives and one source. Changing the folding interval
alters the retained rank and the peak height. Neither folded calculation
passes the 1% full equation residual test.

| Second peak column | Selection interval (Ha) |
|---|---|
| second_0, second_512, second_1024, second_2048 | 0.835 to 0.865 |
| low, high | 0.830 to 0.860, 0.840 to 0.870 |
| wide, valley | 0.820 to 0.880, 0.810 to 0.865 |
| joint, first_frozen | 0.750 to 0.865, 0.750 to 0.810 |
