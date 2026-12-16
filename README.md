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

```sh
cargo test --release
cargo run --release          # label data, train and evaluate: about 2 minutes on a laptop CPU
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

## Caveats

- STO-3G is a minimal basis. The net matches FCI/STO-3G, which is itself far from experiment.
- One system, one charge, H and He integrals only.
- Trained on energies only. Forces haven't been trained or evaluated, so it isn't ready for MD.
- The tail matters: the worst error is well outside chemical accuracy.
- The 2,000 geometries were also used to monitor training. There is no separate validation set yet.

## Roadmap

- [ ] Analytic forces from the net, and force matching in the loss
- [ ] Separate validation set, and an ensemble to flag uncertain geometries
- [ ] MD with an energy conservation test
- [ ] H₄ to H₁₀, and transfer to sizes not seen in training
- [ ] p orbitals and larger basis sets, or an external teacher (PySCF, ORCA)
- [ ] Equivariant message passing
- [ ] Iron porphine, then heme
