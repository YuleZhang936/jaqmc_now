# Frozen response-space controls

The helium calculation uses the selected step 10,000 from the [frequency-domain run](frequency_response.md). It keeps the same ground state, 24 trainable functions plus the fixed dipole source, width of 0.003 Ha and 1,201 output frequencies. The external spectrum was scored after fitting. The full set of paired blind comparisons can be regenerated on a CPU from the [archived weighted fields](frozen_he/fields.npz).

~~~bash
jaqmc lit diagnose solve contrib/lit/examples/closed_shell/frozen_he
~~~

![He coefficient and basis controls at the same width](frozen_he/controls.png)

[Pointwise data for both panels](frozen_he/spectra.csv)

## Paired variational extensions on He

The [bounds preset](he_bounds.yml) freezes the step-10,000 parent and adds
four networks per arm. The 1,000 paired Adam updates used seed 41963,
41 Simpson nodes over 0.750 to 0.810 Ha and $\eta=0.003$ Ha. Two independent
fits of 131,072 configurations were evaluated on the same five groups of
65,536 fresh configurations. Each entry below averages all groups and all
241 development frequencies for one fit.

| Space | Mean $\log(U/D)$, fits 1 / 2 | Mean $\rho^2$, fits 1 / 2 | Window minimum of group-median action (Ha) |
|---|---:|---:|---:|
| Parent (25 columns) | 8.832 / 9.503 | 0.538 / 0.543 | 0.1936 |
| Difference (29 columns) | 8.284 / 8.469 | 0.464 / 0.470 | 0.1652 |
| Log ratio (29 columns) | 7.491 / 7.804 | 0.459 / 0.475 | 0.1059 |

Both extensions improved all three development criteria. The log-ratio
arm narrowed the interval further, while the two fits ranked the arms
differently by mean squared residual. The paired decision selected the
difference arm. At the held-out first line (0.77975 Ha), the mean response
norm squared across both fits and all groups was 0.90 for the parent,
3.09 for the difference arm and 6.05 for the log-ratio arm. The corresponding
harmonic estimates were 10.12, 18.99 and 39.32. The reference is 19,713.43.

The selected difference space was frozen and refitted twice with seed 41964.
Five fresh groups evaluated all 1,201 frequencies from 0.750 to 1.050 Ha.
Direct relative residuals ranged from 0.578 to 0.807 across the 12,010
measurements. Both fits passed the joint 1% residual and 2% response-norm
test at 0 of 1,201 frequencies. At the first line, the independent mean
lower and upper functionals were 12.39 and 35,200.04, the mean harmonic
estimate was 24.76, and the mean response norm squared was 3.15. The
[He bounds archive](../../benchmarks/he_bounds/README.md) includes the source
report, training history, matrices, checkpoints and pointwise measurements.

## What limits the He spectrum?

The standard run trains 24 FermiNets. Each returns the sum of 16 signed
determinants, so the single-axis projection has at most 25 directions including
the dipole source. Each output frequency gets its own projected coefficients.
The 128 poles used to parameterize training coefficients do not increase
the rank of the projected Hamiltonian.

At $\eta=0.003$ Ha a Hermitian projection evaluated with its fitted overlap
has a spectrum of positive-weight Lorentzians, one per active Ritz pole.
On the archived 1,201-point He reference, requiring every point to have at
most 2% relative error forces **at least 38 distinct poles**. Each of 38
disjoint open intervals has a linear functional that is positive throughout
the 2% tolerance box and nonpositive on any single Lorentzian centered
outside that interval. The verifier checks both half-lines including the
endpoints with exact integer arithmetic and accounts for the printed grid
rounding. Conversely, a fit given the reference directly reaches **1.388801%**
maximum error with 50 positive poles, or **1.391488%** with 51 positive poles
at fixed total strength 0.744. These are bounds on ideal spectral capacity
for this reference, width and grid. The independently sampled blind norm and
the unconstrained strong-residual response use different estimators.
[Certificate and upper-bound fits](frozen_he/capacity/)

To test what the trained determinants contribute, the frozen-network experiment
keeps each network's original sum, splits it into four disjoint groups of four,
or exposes all 16 determinants individually. It uses the same ground, source,
orbitals and paired configurations in all three spaces. Both coefficients and
Hamiltonian matrices are fitted without the external spectrum. Fits and blind
groups use separate chains. Their common sampling density includes the ground,
dipole source, individual determinants and a 5% diffuse guide.

Each pair below follows the same two independent fits of 262,144 configurations.
Three shared blind groups of 65,536 measure the spectra. The continuum count
covers 0.906–1.050 Ha. Both overlap cutoffs ($10^{-8}$ and $10^{-6}$)
retained every direction.

| Frozen rank | Continuum poles | Projected median absolute relative error, all 1,201 points | Minimum-residual $L_z$ at 0.77975 Ha | Projected $L_z$ at 0.77975 Ha |
|---:|---:|---:|---:|---:|
| 25 | 0 / 0 | 96.87% / 96.79% | 0.925 / 0.962 | 773 / 867 |
| 97 | 4 / 3 | 91.30% / 94.34% | 0.948 / 0.989 | 2,513 / 2,083 |
| 385 | 18 / 17 | 70.89% / 67.61% | 1.114 / 1.175 | 7,993 / 2,003 |

At the first line the reference is 19,713. With all determinants exposed,
the projected grid maxima occurred at 0.78275 and 0.78925 Ha, 0.00650 Ha
apart. The Ritz directions closest to the reference line had independently
measured energy defects of 0.373 and 0.355 Ha. Only 8 and 9 grid points met
the 2% target. The extra directions recovered some continuum strength,
but the minimum-residual solution still missed the bound line and the
projected peak varied across fits. The four-output result uses fixed groups.
Joint optimization of four outputs per network remains untested.
The full frozen comparison took 125 seconds on one A100 after the original
2 h 28 min training and spectrum run.

![He reference and frozen spectra for two independent fits in each space](frozen_he/split_spectra.png)

[Per-frequency spectra](frozen_he/split_spectra.csv) · [Scores including residuals and cutoffs](frozen_he/split_scores.csv) · [Pilot scores with 65,536 configurations per fit](frozen_he/split_pilot_scores.csv)

The capacity check needs only Python and the archived reference. Repeating
the sampling experiment requires the completed He response and its ground
checkpoint. Scoring loads the reference after the frozen solves.

~~~bash
ex=contrib/lit/examples/closed_shell/frozen_he
python "$ex/verify_capacity.py"
python "$ex/determinants.py" runs/frequency_lit/he_10000 runs/frequency_lit/he_split
python "$ex/score_determinants.py" runs/frequency_lit/he_split
~~~

Seven targeted CPU tests passed in `contrib/lit/tests/test_cli.py` and
`contrib/lit/tests/test_frequency.py`. They exercise CLI configuration,
joint frequency gradients, the projected solve and rank cutoff, Be
antisymmetry, direct least-squares agreement and residual target selection.
A CPU replay from the large run's saved weighted fields reproduced all
three ranks and both fits over the full grid. All entries in the two
exported score and spectrum tables agreed with the A100 run within
$10^{-7}$ relative and $2\times10^{-8}$ absolute numerical tolerance.

## Sampling and coefficient fits

Four independent replicates used 131,072 configurations each and another four used 524,288 each. Every fit was evaluated on the same five new blind groups of 65,536. At the smaller budget, the first two Ritz energies averaged 0.79462 and 0.85641 Ha with sample standard deviations 0.00208 and 0.01551 Ha across fits. At the larger budget the means were 0.79443 and 0.86105 Ha and the standard deviations fell to 0.00132 and 0.00602 Ha. The first energy remained above the reference grid peak at 0.77975 Ha in all eight fits. All eight lacked a Ritz pole in the continuum comparison interval 0.906–1.050 Ha.

The table gives median estimates across the four larger fits, after averaging the five blind norm estimates for each fit. The residual column gives the full-grid mean of the squared relative residual, aggregated over blind groups by their source mass.

| Coefficients | First line at 0.77975 Ha | Second line at 0.84850 Ha | Continuum at 0.95000 Ha | Mean squared residual |
|---|---:|---:|---:|---:|
| Trained | 0.987 | 0.995 | 1.589 | 0.59225 |
| Refit real residues at fixed poles | 0.943 | 1.087 | 1.870 | 0.58983 |
| Independent complex least squares at each frequency | 0.962 | 1.092 | 1.884 | 0.58981 |
| Galerkin projection | 931.9 | 80.8 | 21.4 | 43.46 |
| Folded reference | 19,713.4 | 4,894.7 | 932.1 | |

The fixed-pole fit resolved 81 real frequency directions from the 128 centers. Dropping the cross-frequency constraint changed the mean blind squared residual by about 0.00003. The mean blind energy widths of the first two Ritz modes were 0.205 and 0.902 Ha. The normalized overlap condition number ranged from 19.1 to 20.3 across all fits. Sampling variability affects the peak positions, especially the second pole. These checks also identify a limitation of the frozen space at the target width. The strong-residual optimum has very little strength at either reference line. The Galerkin optimum has a strong displaced first pole with a large component of its Hamiltonian action outside the learned response space.

## Gradient sampling

Four independent gradients at the frozen checkpoint gave the following median cosine across the six distinct pairs. The three columns refer to the network, residue and pole gradient blocks. A value of one indicates identical gradient directions. These draws assess the initial distribution of independently warmed chains at the checkpoint. Training uses persistent chains.

| Chains × draws | Networks | Residues | Poles |
|---|---:|---:|---:|
| 64 × 64 | 0.174 | 0.134 | 0.085 |
| 256 × 16 | −0.111 | 0.304 | 0.309 |
| 256 × 64 | 0.268 | −0.096 | 0.044 |

Redistributing the same 4,096 configurations over more chains gave mixed results for the three blocks. Quadrupling the total samples increased the median network cosine, with individual pairs ranging from −0.161 to 0.566. Four gradient batches provide a noise diagnostic. The effect on a complete optimization trajectory needs a matched training comparison. [Gradient measurements](frozen_he/gradients.npz)

## Paired extension of the He space

Four new FermiNets per arm started with identical parameters. Each arm saw the same 500 updates of 4,096 configurations. The guided arm selected 0.7920, 0.8625, 1.0500 and 0.9435 Ha from the training grid using the projected-response residual. Both independent fits used 131,072 configurations. Five common blind groups of 65,536 then evaluated all three spaces.

Each pair of numbers below corresponds to the same two fit replicates across arms. The table reports the strong peak near the first line, the transform at the second reference line and a fixed continuum point, and the median error across the entire grid.

| Response space | Strong peak position (Ha) | Second-line $L_z$ | Continuum $L_z$ | Whole-grid median absolute relative error | Worst blind residual |
|---|---|---|---|---|---|
| Parent | 0.79175 / 0.79625 | 225 / 73 | 19 / 20 | 96.86% / 96.94% | 35.9 / 33.1 |
| Ordinary extension | 0.78950 / 0.79625 | 75 / 73 | 19 / 20 | 97.41% / 96.93% | 46.4 / 33.0 |
| Residual-guided extension | 0.78825 / 0.79375 | 58 / 68 | 33 / 73 | 94.01% / 95.07% | 54.6 / 50.0 |

The guided extension introduced a Ritz pole in the continuum in both fits (0.9944 and 0.9715 Ha) and also a low-energy pole at 0.5241 and 0.5361 Ha. At the first reference frequency the two guided estimates rose from 1,252 / 664 to 2,311 / 904. Across the continuum interval the median errors fell from 97.51% / 97.34% to 94.06% / 95.07%. Second-line strength and worst residual moved in the opposite direction. Four residual-guided heads changed the learned space but did not resolve the full spectrum. [Per-fit and per-group extension results](frozen_he/extension.npz)

## Matched training controls

The two 10,000-update controls each start from seed 3842 and the same He ground checkpoint. The learning-rate arm changes only the network floor to $10^{-5}$. The sampling arm changes 64 chains × 64 draws to 256 chains × 16 draws and keeps all three original learning-rate schedules. Both runs finish with the baseline fits and blind measurements. The paired score export checks that the two archives used the same grid, width, ground, seed and update budget.

At the time of this comparison the final spectra for these two training
controls and the 500-update Be extension were pending. The He determinant
and H₂ extension results reported here use completed independent fits.

~~~bash
root=runs/frequency_lit
ex=contrib/lit/examples/closed_shell
for variant in lr_floor more_chains; do
  if [ "$variant" = lr_floor ]; then
    settings=(lit.frequency.network_lr_floor=0.00001)
  else
    settings=(lit.frequency.chains=256 lit.frequency.draws=16)
  fi
  jaqmc lit run --yml "$ex/response.yml" --yml "$ex/he.yml" \
    lit.ground.checkpoint_path=runs/he_standard_seed/ground \
    lit.frequency.steps=10000 lit.frequency.batch_size=128 "${settings[@]}" \
    workflow.save_path="$root/he_10000_$variant"
  python "$ex/compare_frequency_runs.py" "$root/he_10000" "$root/he_10000_$variant"
done
~~~

## Transfer to other closed shells

The same collection, QR compression and four solvers ran on the saved H₂ and Be checkpoints with their own physical Hamiltonians and grids. Both archived 12-step runs had selected step zero. The following medians use four fits of 65,536 and five blind groups of 8,192 each. They characterize initialized spaces and use approximate single-line references.

| System and first-line probe | Trained $L_z$ | Fixed-pole $L_z$ | Free minimum-residual $L_z$ | Projected $L_z$ | Reference contribution |
|---|---:|---:|---:|---:|---:|
| H₂ at 0.46875 Ha | 8.284 | 0.496 | 3.578 | 183.7 | ≈107,000 |
| Be at 0.19400 Ha | 110.7 | 25.43 | 0.0655 | 103.8 | ≈393,000 |

The unrestricted fit reduced the mean blind squared residual of the frozen Be space from 33.46 to 0.991. The first-line transform in that fit was close to zero. Thus a smaller residual can accompany a large spectral error on a four-electron system as well. Replication on the molecular archives uses the same commands as He with the corresponding run paths.

For H₂, the 500-update four-network extension also completed. Two fits of
16,384 configurations and five blind groups of 8,192 gave first-line $L_z$
values of 218 / 293 for the parent, 1,653 / 1,805 for the ordinary
extension and 854 / 1,622 for the residual-guided extension. Both extensions
remained far below the approximate single-line reference of 107,000.

~~~bash
root=runs/frequency_lit
for system in h2 be; do
  jaqmc lit diagnose collect "$root/${system}_12" "$root/${system}_diagnosis" --gradients 0
  jaqmc lit diagnose solve "$root/${system}_diagnosis"
  jaqmc lit diagnose enrich "$root/${system}_12" "$root/${system}_enrich"
done
~~~
