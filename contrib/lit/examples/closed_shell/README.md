# Archived random-head molecular response at the requested Lorentz width

The [fixed-state molecular benchmark](nes_molecules/README.md) covers H₂ and LiH. The joint frequency-training results and the earlier frozen-orbital results have separate reports. [Frequency-domain experiments](frequency_response.md) · [Frozen-orbital experiments](orbital_response.md)

He, H₂, Li⁺ and Be were run through the same full-space neural response code on one NVIDIA A100 per run. The excitation grid spacing was 0.00025 Ha and the target half-width was 0.003 Ha throughout. Here $L_z$ is the unnormalized Lorentz transform for the $z$ dipole, without the $\eta/\pi$ factor. All external data were used after the calculations.

## Helium with the manuscript's initial capacity

One complete 500-update training segment used 32 heads of 16 determinants and 1,201 frequencies from 0.75 to 1.05 Ha. Every Adam update used two independent pools of 4,096 configurations. A fresh 65,536-configuration pool monitored the first training width of 0.024 Ha. The frozen network was then evaluated at 0.003 Ha with 262,144 new coefficient configurations and five independent groups of 131,072. Times start at loading the existing ground checkpoint and include response compilation, training and validation. Ground training and queue time are excluded.

The independent worst-polarization residual at the first training width was 346.1% after 500 updates. Advancing to the next width requires at most 10%. At the target width, 0/5 groups passed the simultaneous test and 0/1201 points passed the pointwise upper-score test in all five groups. Total response wall time was 835.1 s. The fit retained 35 directions.

| He grid point (Ha) | Stationary $L_z$ | Blind SE | Norm $L_z$ | Reference $L_z$ | $z$ equation residual |
|---:|---:|---:|---:|---:|---:|
| 0.77975 | 2.66 | 0.0136 | 2.7 | 19,713.4 | 166.7% |
| 0.84850 | 3.52 | 0.0202 | 3.57 | 4,894.7 | 191.2% |
| 0.95000 | 5.81 | 0.0422 | 5.91 | 932.1 | 244.8% |

The three points test the first dipole line, the second dipole line and the single-ionization continuum. On the full grid, 0/1201 stationary estimates agree within 2% of the folded absorption reference. The median absolute relative error was 99.35%. The reference combines discrete transitions and continuum absorption broadened with the same Lorentz kernel. [Rohrmann, helium dipole spectrum and oscillator strengths](https://doi.org/10.1093/mnras/stx2440)

The projected Hamiltonian has two successive excitation energies of 0.21959 and 0.99509 Ha. Both reference line centers lie between them. The frozen space therefore supplies no Ritz pole near either observed line. Five-group standard errors in the table condition on this particular space and coefficient fit.

![Full-grid helium spectrum and independent residuals](he_accuracy.png)

The previous general channel solver gave 19,887, 4,852 and 944 at these three frequencies. Its held-out $z$ residuals there were 8.6%, 12.2% and 3.9%. Those earlier tests covered selected frequency windows and used a different validation protocol. [Archived previous-solver results](previous_solver.csv)

## Independent coefficient refits

The frozen 500-update network and source center were reused with three independent coefficient pools. A separate group of 65,536 configurations evaluated each refit. The columns give stationary $L_z$ on the same three grid points.

| New coefficient configurations | First line | Second line | Continuum |
|---:|---:|---:|---:|
| 65,536 | 2.694 | 3.57 | 5.912 |
| 65,536 | 2.551 | 3.355 | 5.469 |
| 262,144 | 2.663 | 3.519 | 5.791 |

Changing the integration samples after training leaves the height of both bound lines far below their references. This check measures inference-time sampling sensitivity. Sampling noise during network optimization can still affect which space is learned.

## Four-system controls with 100 updates

| System | Grid points | First-line grid point (Ha) | Stationary $L_z$ | First-line reference | $z$ residual | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| He | 1,201 | 0.77975 | 2.659 | 19,713 | 171.1% | 75.2 |
| H₂ | 1,201 | 0.46875 | 141.3 | ≈107,000 | 238.1% | 81.4 |
| Li⁺ | 2,801 | 2.28650 | -23.68 | ≈11,099 | 1063.8% | 90.8 |
| Be | 1,141 | 0.19400 | 34.33 | ≈393,000 | 537.0% | 102.7 |

Each control used the same reduced budget described below. None advanced beyond the broadest training stage or passed the blind test. The molecular and four-electron runs establish that the entry point executes on these systems. They leave the accuracy of a longer standard-capacity training run open.

The H₂ reference uses the clamped-nuclei $B$-state energy of 0.468732 Ha and an axial transition moment of approximately 0.98 a.u. The comparison is a single-line contribution at the grid frequency. The optional two-line plot also uses the $B^\prime$ line. [H₂ electronic energies](https://arxiv.org/pdf/2010.07780), [axial moments, Tables 6.4–6.5](https://discovery.ucl.ac.uk/id/eprint/10120814/1/out.pdf#page=110), [oscillator strengths, Tables III–IV](https://link.aps.org/accepted/10.1103/PhysRevA.95.022707#page=6)

The atomic single-line comparisons use $I_z=f/(2E)$ and $I_z/[(E-\omega)^2+\eta^2]$. These positive contributions give lower bounds on the full transform for Li⁺ and Be. The He comparison uses the full folded spectrum. No external continuum intensity was used to validate H₂, Li⁺ or Be. [NIST Li II line data](https://physics.nist.gov/PhysRefData/Handbook/Tables/lithiumtable4.htm), [NIST Be I line data](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable3.htm)

[Measured stationary spectra, norm spectra, residuals, statistical errors and pointwise acceptance across all five runs](results.csv)

## Reproduction

The parent ground checkpoints have 50,000 VMC updates for He and 5,000 for
each other system. H₂ is aligned with the z axis at 1.4 bohr. The response
trains three physical sources simultaneously. The ground inputs and response
commands below use paths relative to the repository root.

~~~bash
ex=contrib/lit/examples/closed_shell
out=runs/closed_shell
jaqmc molecule train --yml contrib/lit/examples/he/config/ground.yml \
  workflow.save_path="$out/he/ground"
jaqmc molecule train --yml "$ex/ground.yml" --yml "$ex/li_ion.yml" \
  workflow.save_path="$out/li/ground"
jaqmc molecule train --yml "$ex/ground.yml" \
  system.module=diatomic system.formula=H2 system.bond_length=1.4 system.unit=bohr \
  workflow.save_path="$out/h2/ground"
jaqmc molecule train --yml "$ex/ground.yml" \
  system.module=atom system.symbol=Be workflow.save_path="$out/be/ground"
~~~

The full-size He trial ends after one 500-update segment and runs the
final-width coefficient calculation and five blind evaluations.

~~~bash
jaqmc lit run lit.method=neural_galerkin --yml "$ex/response.yml" --yml "$ex/he.yml" \
  lit.response.batch_size=64 lit.response.max_steps=500 \
  workflow.save_path="$out/he/segment"
~~~

Each smaller control uses eight heads of four determinants, independent
256-configuration coefficient and loss pools, a monitor every 25 updates,
8,192 final coefficient samples and five blind groups of 4,096. The
configuration permits adaptive increases for unresolved rank. All runs
use response seed 3842. With the archived ground checkpoint available,
an additional `lit.ground.checkpoint_path=/path/to/ground` selects it.

~~~bash
for system in he h2 li be; do
  jaqmc lit run lit.method=neural_galerkin --yml "$ex/response.yml" --yml "$ex/$system.yml" \
    --yml "$ex/pilot.yml" workflow.save_path="$out/$system/pilot"
done
~~~

The standard multi-stage run uses the response and system YAML files with
`lit.method=neural_galerkin`, the default 500-step monitoring interval and 10,000-update budget.
The archive contains all Cartesian tensors, response parameters, Ritz
energies and per-group validation statistics. The compact results table
includes every measured grid frequency. Negative stationary estimates and
statistical failures retain their original values. The group standard
errors quantify variation at fixed response parameters and coefficients.

The H₂ plot can be regenerated using the contribution's reproduction extra.

~~~bash
python "$ex/plot_h2.py" "$out/h2/pilot/lit_spectrum.npz" "$out/h2/analysis"
~~~

The coefficient sensitivity check uses the selected He checkpoint and the response parameters saved by the 500-update calculation.

~~~bash
python "$ex/refit.py" "$out/he/segment" "$out/he/refits.npz"
~~~
