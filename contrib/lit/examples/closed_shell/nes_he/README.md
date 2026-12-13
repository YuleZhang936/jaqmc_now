# Frozen ten-state helium benchmark

The [network](nes_network.npz) has 10 states including the ground state,
one determinant, 64 final features and 50,000 NES updates. The two tables
below use the same frozen parameters and the unnormalized z dipole LIT
with a half-width of 0.003 Ha. The [reference](../frequency_he_10000.csv)
includes broadened discrete lines and continuum absorption.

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
