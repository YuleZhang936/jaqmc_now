# Closed-shell molecular LIT benchmark

The same `jaqmc lit run` entry point was exercised on He, Li⁺, H₂ and Be.
Li⁺ changes the nuclear charge at fixed electron number, H₂ has two nuclear
centers, and Be has four electrons and a three-electron residual ion. All
calculations used one A100, one process, a fixed-nuclei all-electron Hamiltonian
and the $z$ dipole component. The He ground checkpoint had 50,000 training
steps. The other checkpoints had 5,000 each, including a fresh Li⁺ run.

## Measured results

The 178-point calculation uses s and p outgoing waves. Each local window has
a spacing of 0.00025 Ha and a Lorentz half-width of 0.003 Ha. The table gives
the local grid maximum and the held-out relative equation residual at the
grid point closest to the reference first line. The last column gives an
independent high-frequency check above the computed single-ionization
threshold. Energies are in Hartree.

| Parent | First-line reference | Local grid maximum | Residual at first line | Computed threshold | Continuum point and residual |
|---|---:|---:|---:|---:|---:|
| He | 0.77975 | 0.77975 | 8.6% | 0.90370 | 0.95, 3.9% |
| Li⁺ | 2.28640 | 2.28650 | 18.4% | 2.77984 | 2.90, 4.1% |
| H₂ | 0.46873 | 0.46875 | 70.4% | 0.60449 | 0.70, 21.8% |
| Be | 0.19394 | maximum at window edge | 98.5% | 0.34930 | 0.45, 74.8% |

For He, the shared-space stationary transform is 19,887 at 0.77975, 4,852 at
0.84850 and 944 at 0.95 Ha. The earlier specialized He calculation had
sub-percent residuals at these points. The general calculation gives 8.6%,
12.2% and 3.9% respectively. The measured first and second lines are included
only in the comparison. [NIST He I levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/heliumtable5.htm)

For Li⁺, the stationary transform at 2.28650 Ha is 11,108. The first
experimental line alone contributes approximately 11,099 at this grid point
when broadened to the same width. The independently integrated response norm
is 9,378. The agreement of the stationary estimate coexists with substantial
wavefunction error at resonance. At 2.20 and 2.50 Ha, every validation group
has less than 3% relative residual. [NIST Li II wavelengths and transition probabilities](https://physics.nist.gov/PhysRefData/Handbook/Tables/lithiumtable4.htm)

For H₂ at a bond length of 1.4 bohr, the local one-pole fit gives 0.468669 Ha.
The clamped-nuclei reference excitation is 0.468732 Ha. At 0.46875 Ha the
stationary transform is 27,674. A reference axial transition dipole of about
0.98 a.u. gives an isolated-line contribution of about 107,000. The compact
response captures the line position much better than the intensity. [H₂ energies, Table I](https://arxiv.org/pdf/2010.07780), [H₂ transition dipoles, Tables 6.4–6.5](https://discovery.ucl.ac.uk/id/eprint/10120814/1/out.pdf#page=110)

For Be, both reported scans retain two Be⁺ ionic states, which truncates
the excited 2p multiplet. The four-root response calculation was cancelled.
The calculated window rises to its upper edge. The stationary
transform at 0.194 Ha is 123. The NIST first line alone contributes about
393,000 at the same point and width. More than 99.99% of the squared
equation residual there is inside 14 bohr. The computed ionization threshold
also exceeds the measured 0.34260 Ha. The four-electron calculation fails
this spectroscopic benchmark. [NIST Be I lines](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable3.htm), [NIST Be I limit](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)

The isolated-line comparisons use $I_z/[(E-\omega)^2+\eta^2]$. For the
atomic $J=0$ parents, $I_z=f/(2E)$ with absorption oscillator strength $f$
from the tabulated spontaneous emission rate. For the axial molecular
transition $I_z$ is the squared axial transition dipole. These are checks
against individual lines. No external continuum intensity was used for the
Li⁺, H₂ or Be checks.

## Angular convergence

Each system was repeated at three frequencies with outgoing d waves added.
The training and validation configurations were paired with the main runs
through identical seeds and the same highest frequency.

| Parent | Frequency near first line (Ha) | Residual with s,p | Residual with s,p,d | Continuum residual with s,p,d |
|---|---:|---:|---:|---:|
| He | 0.77975 | 8.6% | 8.1% | 3.6% |
| Li⁺ | 2.28650 | 18.4% | 18.3% | 4.2% |
| H₂ | 0.46875 | 70.4% | 70.3% | 21.8% |
| Be | 0.19400 | 98.5% | 100.6% | 76.6% |

Increasing angular resolution alone leaves the large molecular and
four-electron errors at resonance. [All 190 measured system-frequency points](results.csv)

## Cost and sampling

| Parent | Frequencies | Shared preparation (s) | All frequency solves and held-out checks (s) |
|---|---:|---:|---:|
| He | 67 | 39.6 | 44.5 |
| Li⁺ | 37 | 40.8 | 23.8 |
| H₂ | 37 | 30.2 | 8.3 |
| Be | 37 | 63.7 | 7.9 |

Times start with an existing ground checkpoint and include response setup
and validation. They exclude ground training, scheduling and CLI startup.
The separate Li⁺ ground job took 90 seconds including pretraining, compilation
and 5,000 VMC steps. The response fit uses 65,536 configurations.
Four independent scrambles of 16,384
configurations each evaluate the frozen response. Ground-density importance
weights give effective counts of approximately 2,548–2,598 for He, 2,289–2,342
for Li⁺, 1,801–1,828 for H₂ and 478–538 for Be in each validation scramble.
These counts describe ground normalization. They do not measure the
effective sample count of the equation defect. The results cover selected
windows and continuum points in the single-ionization regime.

## Reproducing the calculation

Install the contribution and activate its environment. The following commands
run from the repository root. The parent systems are fixed-nuclei singlets.
The H₂ bond lies along $z$ and has length 1.4 bohr.

```bash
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

for system in he li h2 be; do
  jaqmc lit run --yml "$ex/response.yml" --yml "$ex/$system.yml"
done
```

An existing checkpoint can be supplied as the final override
`lit.ground.checkpoint_path=/path/to/ground`. The response takes no reference
line positions, fitted response weights or training samples from a previous
system. The example observation grids include small windows around literature
lines for comparison and isolated higher frequencies. A complete requested
uniform grid uses `lit.omega.values=[]` together with `lit.omega.minimum`,
`maximum` and `points`.

For the angular convergence check, repeat with the same checkpoint, seed,
basis and sampling settings. Select `lit.channels.lmax=2` and the three
frequencies for the system marked `lmax=2` in the CSV. The H₂ invocation is

```bash
jaqmc lit run --yml "$ex/response.yml" --yml "$ex/h2.yml" \
  lit.channels.lmax=2 'lit.omega.values=[0.40,0.46875,0.70]' \
  workflow.save_path="$out/h2/angular"
```

The following command configures a contiguous H₂ scan. The benchmark run
was cancelled before a spectrum was saved.
The plotting command uses the package's `reproduction` extra.

```bash
jaqmc lit run --yml "$ex/response.yml" --yml "$ex/h2.yml" \
  'lit.omega.values=[]' lit.omega.minimum=0.40 lit.omega.maximum=0.70 \
  lit.omega.points=1201 workflow.save_path="$out/h2/uniform"
python "$ex/plot_h2.py" "$out/h2/uniform/lit_spectrum.npz" "$out/h2/analysis"
```
