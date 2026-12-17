# nqmd: neural quantum molecular dynamics

Train a neural network to reproduce the potential energy surface of an accurate
quantum chemistry method, then (eventually) run molecular dynamics on the network.

## How it works

1. **Teacher.** Full configuration interaction (FCI) computes the ground-state
   energy of a geometry. FCI includes all electron correlation, so it is exact
   *within the chosen basis set*. See `src/chem.rs`.
2. **Descriptors.** Each atom's surroundings are summarised by radial and angular
   symmetry functions, which don't change if you rotate or move the molecule or
   reorder identical atoms.
3. **Student.** A small MLP (two hidden layers of 32) predicts an energy per atom
   from its descriptors, and the molecule's energy is the sum. This is the
   Behler-Parrinello architecture. See `src/net.rs`.

## Run it

Requires an x86-64 CPU with AVX-512 and FMA (Zen 4/5, Ice Lake server or similar).
The build fails on anything else, by design. Training runs in f32, 16 samples per
zmm register; integrals, full CI and finite-difference labels are f64.

```sh
cargo test --release
cargo run --release          # label data, train and evaluate: about 7 s on a Ryzen 9 9955HX
```

## First result

H₃⁺, STO-3G, 20,000 training geometries (all H–H distances between 1 and 5 bohr),
evaluated on 2,000 other geometries:

| Error against FCI (mEh) | mean | median | 95th percentile | worst |
| --- | ---: | ---: | ---: | ---: |
| Neural net | 0.162 | 0.114 | 0.463 | 10.9 |
| Restricted Hartree-Fock | 50.9 | | | |

An energy takes about 7 µs from the net and 330 µs from FCI. "Chemical accuracy"
is conventionally 1.6 mEh.

![Neural net predictions against full CI](docs/h3plus-fit.png)

## Experiment: does training on forces help?

(Numbers below are from the original f64 training kernel. The f32 kernel reproduces them within the spread between seeds.)

Yes, a lot. Error on 4,000 test geometries, mean of 3 seeds. Checkpoints are
selected on a separate validation set.

![Energy and force error against training set size](docs/forces.png)

The plot is at 30k optimiser steps, where the curves flatten because training is
cut short. The same comparison with 8x the steps (240k):

| Training geometries | Energy MAE, energies only (mEh) | Energy MAE, with forces (mEh) | Force MAE, energies only (mEh/bohr) | Force MAE, with forces (mEh/bohr) |
| ---: | ---: | ---: | ---: | ---: |
| 300 | 0.168 | 0.032 | 0.765 | 0.131 |
| 1,000 | 0.076 | 0.021 | 0.372 | 0.078 |
| 20,000 | 0.073 | 0.021 | 0.353 | 0.064 |

300 geometries with forces beat 20,000 without, on both measures. Forces come from
central finite differences of FCI, so each geometry with forces costs 19 FCI calls;
300 of them is still only 5,700 calls.

```sh
cargo run --release --bin forces_experiment            # results/forces.csv
cargo run --release --bin forces_experiment -- --long  # results/forces_long.csv
```

## Molecular dynamics

Two nets trained on the same 1,000 geometries, with and without forces, then used
to run H3+ for 5 ps (16 trajectories at 2,000 K, velocity Verlet, 0.1 fs steps).
Full CI ran the same 16 starting conditions.

![MD on the neural potential against full CI](docs/md.png)

| | Full CI | Net, with forces | Net, energies only |
| --- | ---: | ---: | ---: |
| Bending modes, harmonic (cm^-1) | 2116, 2116 | 2090, 2090 (-1.2%) | 1981, 1981 (-6.4%) |
| Stretch, harmonic (cm^-1) | 3445 | 3412 (-1.0%) | 3414 (-0.9%) |
| Mean energy error along trajectories (mEh) | | 0.032 | 0.227 |
| Worst energy conservation error (mEh) | 0.025 | 0.026 | 0.024 |
| Trajectories leaving the training region | 0/16 | 0/16 | 0/16 |
| Time for 16 trajectories | 167 s | 2 s | 2 s |

Nothing was trained on frequencies or trajectories.

```sh
cargo run --release --bin forces_experiment -- --md
```

## Water, from DFT

The first system with more than one element. Labels (energies and analytic forces)
come from PySCF, wB97X/def2-SVP. PySCF is an offline tool that writes a text file:
descriptors, training, inference and evaluation are all Rust.

![PySCF training data and slices through the DFT surface](docs/h2o-pyscf.png)

One network per element, element-aware descriptors, 3,000 training geometries.
Pass mark, set in advance: all harmonic frequencies within 2% of DFT.

| | Bend (cm^-1) | Symmetric stretch | Antisymmetric stretch | Energy MAE (mEh) | Force MAE (mEh/bohr) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFT (teacher) | 1639 | 3893 | 3992 | | |
| Net, seed 1 | 1644 | 3893 | 3992 | 0.008 | 0.095 |
| Net, seed 2 | 1645 | 3894 | 3993 | 0.013 | 0.112 |
| Net, seed 3 | 1646 | 3895 | 3993 | 0.009 | 0.069 |

All three seeds pass, worst error 0.4%. Training and evaluating all three takes 51 s.

```sh
cargo run --release --bin molecule -- datasets/h2o
# only needed to regenerate the dataset (needs PySCF):
OMP_NUM_THREADS=1 .venv/bin/python tools/label.py h2o datasets/h2o
```

### Running water on the net alone

A trained model is a small text file. MD needs that file and nothing else: no DFT, no dataset, no Python.

```sh
cargo run --release --bin molecule -- save datasets/h2o models/h2o.txt
cargo run --release --bin molecule -- md models/h2o.txt results/h2o-md.csv
```

The same molecule with the same initial velocities, on the net and on DFT:

![Water MD on the neural net compared with DFT](docs/h2o-md.png)

| Difference from DFT over 150 fs | mean | max |
| --- | ---: | ---: |
| O-H bond lengths (A) | 0.0008 | 0.0031 |
| H-O-H angle (degrees) | 0.021 | 0.052 |

A force evaluation and step takes about 47 us on the net and 0.22 s with PySCF (4 threads).
10 ps runs in 4.7 s, with energy conserved to 0.0012 mEh.

## Caveats

- STO-3G is a minimal basis. The net matches FCI/STO-3G, which is itself far from experiment.
- H3+ and H2O only, neutral or +1 singlets.
- MD has only been tested on H3+, for 5 ps, near equilibrium.
- The tail matters: the worst error is well outside chemical accuracy.
- In the first result, the 2,000 geometries were also used to monitor training. The forces experiment uses a separate validation set.

## Roadmap

- [x] Forces from the net, and force matching in the loss
- [ ] Separate validation set, and an ensemble to flag uncertain geometries
- [x] MD with an energy conservation test
- [ ] H₄ to H₁₀, and transfer to sizes not seen in training
- [ ] p orbitals and larger basis sets, or an external teacher (PySCF, ORCA)
- [ ] Equivariant message passing
- [ ] Iron porphine, then heme
