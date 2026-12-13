# Does the HF initialization still affect the spectrum?

The [neural response method](../../../docs/index.md#training-a-neural-dipole-response-across-a-band)
keeps ten NES states, trains additional real-space neural features against
a dipole functional and independently measures the full driven-equation
residual. GTO orbitals enter the initial regression only. This experiment
finds substantial sensitivity to initialization in the continuum even
though no GTO expansion appears in the response operator.

![Paired initializations, measured spectra and error on the helium grid](paired.png)

## Paired experiment

Both He networks used seed 3842, 10,000 regression steps, 10,000 NES
updates, 1,024 joint walkers and 30 Metropolis proposals per update.
The [DZ](checkpoints/dz.npz) and [TZ](checkpoints/tz.npz) checkpoints
used aug-cc-pVDZ and aug-cc-pVTZ, respectively. Separate optimization
trajectories can diverge even with matched random numbers. This pair
does not estimate variation across seeds.

The grid covers 0.75 to 1.05 Ha inclusive in 0.00025 Ha increments with
$\eta=0.003$ Ha. The pointwise DZ/TZ discrepancy is
$2|L_D-L_T|/(L_D+L_T)$. Reference errors use $|L/L_{ref}-1|$ and column
four of the [He comparison](../frequency_he_10000.csv). The reference is
absent from training and both independent matrix fits.

| Method | Mean DZ/TZ difference | Max through 0.875 Ha | Max on full grid | DZ mean reference error | TZ mean reference error |
|---|---:|---:|---:|---:|---:|
| Raw ten states | 45.31% | 128.21% | 176.68% | 116.84% | 158.90% |
| 192 neurons | 2.54% | 0.61% | 33.32% | 26.69% | 26.35% |
| 384 neurons, increased budget | 4.83% | 2.44% | 62.59% | 13.42% | 13.21% |

The raw control diagonalizes one pooled ten-state Hamiltonian and sums
the nine transitions. Two matched scrambles of 65,536 configurations
supply the moments. The third scramble is reserved. No spin or parity
projection enters that control. The two learned models include singlet
and inversion projection, scalar ground refinement, and a trained
response. Comparing raw to trained changes several components together.

The 192-neuron model uses 16 uniform training shifts, 8,192 pilot points,
100 updates, two fits of 131,072 configurations and five validation groups
of 65,536. The larger run also changes the number of shifts to 32,
pilot size to 16,384, updates to 150, fit size to 262,144 and rank tolerance
from $10^{-11}$ to $10^{-12}$. It tests the combined budget increase.
The matched pairs use identical quadrature points within each budget.
Each 192-neuron response took 52 to 53 seconds on one A100 after loading
the checkpoint. The larger responses took 89 to 93 seconds.
The initial NES training took about 200 seconds per checkpoint.

## Peak and residual checks

Each height and relative residual is measured at that curve's local
maximum. The raw He first maxima were 0.78800 Ha for DZ and 0.79400 Ha
for TZ. Results below use the 192-neuron response.

| Peak | Reference energy | DZ / TZ energy | Reference height | DZ height | TZ height | DZ / TZ residual |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.77975 | 0.77950 / 0.77950 | 19,713.43 | 19,727.85 | 19,726.19 | 78.1% / 62.9% |
| 2 | 0.84850 | 0.84850 / 0.84850 | 4,894.70 | 4,909.93 | 4,911.08 | 25.9% / 27.6% |
| 3 | 0.87250 | 0.87275 / 0.87275 | 2,117.44 | 2,125.61 | 2,125.06 | 17.9% / 18.9% |
| 4 | 0.88375 | 0.88400 / 0.88425 | 1,339.61 | 1,372.18 | 1,382.84 | 32.6% / 36.0% |

No run passed the real-space protocol. The larger model's TZ first
peak moves to 0.77925 Ha with 247% residual. Finite-space pseudopoles
dominate the high-energy errors. Two controls help identify what was learned.

* Freezing the new hidden parameters on the TZ checkpoint gives a third
  maximum at 0.87400 Ha with height 2,419.04 and residual 162.1%.
  Hidden-layer training improves that peak but increases full-grid mean
  error from 24.33% to 26.35%.
* Dropping the ten frozen response columns and repeating the pooled
  projection with the trained features, ground and source held fixed
  changes the projected curve by 0.10% on average for DZ and 0.11% for TZ.
  The original states also enter training and ground inference. This
  ablation isolates their direct role in the final response span.
  For these two-electron cases the spectator minors are unity.

The [H₂ checkpoint](../nes_molecules/h2_network.npz) at 1.4 Bohr uses a
separate training budget. The same response architecture gives peaks at
0.46800, 0.54575 and 0.58350 Ha with heights 107,699, 18,845 and 13,551.
The [finite CI comparison](../nes_molecules/README.md) places the first
three maxima at 0.46825, 0.54525 and 0.57175 Ha. The expected third
peak is unresolved. The second peak's residual is 346%. A matched
initialization study for larger molecules remains open.

## Continuum diagnostic

The audit additionally evaluates the pooled neural resolvent by rational
continuation. For this He comparison the one-electron ion has exact
energy $-Z^2/2=-2$ Ha. The threshold estimate subtracts the model ground
energy from that value. In a general molecule this step would require a
separate ion calculation. The fitting scale of 0.009 Ha was chosen after
examining the He reference across five candidate scales. The physical
half-width remains 0.003 Ha.

| 192-neuron estimate | Mean relative error | Maximum | Points within 2% |
|---|---:|---:|---:|
| DZ, continued | 1.46% | 7.19% | 925 / 1,201 |
| TZ, continued | 1.36% | 6.70% | 960 / 1,201 |

The continued pair differs by 0.43% on average and 2.48% at worst.
This exploratory scalar approximation has no corresponding verified
response vector. It does not replace the blind norm or residual. The
larger budget increases the continued TZ maximum error to 21.17%.

## Reproduction

From the repository root in the LIT environment, the first two commands
evaluate the archived results. Plotting requires the reproduction extra.

```bash
data=contrib/lit/examples/closed_shell/nes_packets
python "$data/audit.py"
MPLBACKEND=Agg python "$data/plot.py"
```

The following commands repeat the electronic calculations. The last two
regenerate the compact files under `results`. The full workflow archives
remain under `runs/nes_packets`.

```bash
bash "$data/reproduce.sh"
python "$data/measure.py"
python "$data/compact.py" runs/nes_packets dz_trained tz_trained dz_wide tz_wide \
    tz_frozen long_trained h2_trained
```

The optional long-training control reuses the earlier 50,000-step He
checkpoint. To recreate the matched initializations from geometry, run

```bash
for basis in aug-cc-pvdz aug-cc-pvtz; do
    jaqmc lit run --yml contrib/lit/examples/he/config/nes_packets.yml \
      lit.nes.hf_basis="$basis" workflow.save_path="runs/from_geometry/$basis"
done
```

The compact results include ground coefficients, initial and trained
features, Ritz poles and vectors, transition dipoles, measured norms,
residuals and the ablation. The `*_raw.npz` files contain the three
sets of overlap, Hamiltonian, squared-action and dipole matrices.
