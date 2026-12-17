//! Does training on forces reduce the data needed? H3+ against full CI/STO-3G.
//!
//! cargo run --release --bin forces_experiment            # full run
//! cargo run --release --bin forces_experiment -- --long  # control with 8x the training steps
//! cargo run --release --bin forces_experiment -- --md    # molecular dynamics on the trained nets
//! cargo run --release --bin forces_experiment -- --quick # smoke test

#![allow(dead_code)]
#[path = "../batch.rs"]
mod batch;
#[path = "../chem.rs"]
mod chem;
#[path = "../net.rs"]
mod net;
#[path = "../md.rs"]
mod md;

use chem::Atom;
use nalgebra::Vector3;
use net::{describe, Mlp, Rng, D, PARAMS};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const CHARGE: i32 = 1;
const NA: usize = 3;
const NC: usize = 3 * NA;

struct Sample {
    desc: [[f64; D]; NA],
    /// d(descriptor of atom i)/d(coordinate c)
    jac: [[[f64; D]; NA]; NC],
    energy: f64,
    force: [f64; NC],
}

fn geometry(rng: &mut Rng) -> Vec<Atom> {
    loop {
        let atoms: Vec<Atom> = (0..NA)
            .map(|_| Atom { z: 1, pos: Vector3::from_fn(|_, _| 5.0 * rng.uniform()) })
            .collect();
        if [(0, 1), (0, 2), (1, 2)].iter().all(|&(i, j)| (1.0..5.0).contains(&(atoms[i].pos - atoms[j].pos).norm())) {
            return atoms;
        }
    }
}

fn label(atoms: &[Atom]) -> Sample {
    let h = 1e-4;
    let mut s = Sample {
        desc: describe(atoms).try_into().unwrap(),
        jac: [[[0.0; D]; NA]; NC],
        energy: chem::fci(atoms, CHARGE).unwrap(),
        force: [0.0; NC],
    };
    for c in 0..NC {
        let (mut up, mut down) = (atoms.to_vec(), atoms.to_vec());
        up[c / 3].pos[c % 3] += h;
        down[c / 3].pos[c % 3] -= h;
        s.force[c] = -(chem::fci(&up, CHARGE).unwrap() - chem::fci(&down, CHARGE).unwrap()) / (2.0 * h);
        let (du, dd) = (describe(&up), describe(&down));
        for i in 0..NA {
            for k in 0..D {
                s.jac[c][i][k] = (du[i][k] - dd[i][k]) / (2.0 * h);
            }
        }
    }
    s
}

fn dataset(n: usize, seed: u64, threads: usize) -> Vec<Sample> {
    let mut rng = Rng(seed);
    let geoms: Vec<_> = (0..n).map(|_| geometry(&mut rng)).collect();
    std::thread::scope(|sc| {
        let jobs: Vec<_> = geoms
            .chunks(n.div_ceil(threads))
            .map(|c| sc.spawn(move || c.iter().map(|g| label(g)).collect::<Vec<_>>()))
            .collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    })
}

fn predict_forces(net: &Mlp, s: &Sample) -> [f64; NC] {
    std::array::from_fn(|c| -(0..NA).map(|i| net.atom_dir(&s.desc[i], &s.jac[c][i], None).1).sum::<f64>())
}

fn energy_mae(net: &Mlp, set: &[Sample], e0: f64) -> f64 {
    1e3 * set.iter().map(|s| (net.energy(&s.desc) + e0 - s.energy).abs()).sum::<f64>() / set.len() as f64
}

/// Trains a net, returning it with the reference energy to add to its output.
fn train(train: &[Sample], val: &[Sample], forces: bool, seed: u64, steps: i32) -> (Mlp, f64) {
    let mut rng = Rng(seed * 7919 + 1);
    let mut net = Mlp::new(&mut rng);
    // Per-atom reference energy, from the training set only.
    let e0 = train.iter().map(|s| s.energy).sum::<f64>() / train.len() as f64;
    let atom_ref = e0 / NA as f64;
    let e0 = atom_ref * NA as f64;
    let (mut m, mut v) = (vec![0.0; PARAMS], vec![0.0; PARAMS]);
    let batch = 64;
    let per_step = batch / batch::L;
    let mut blocks: Vec<batch::Block<D>> = vec![];
    let mut cursor = 0;
    let mut best = (f64::INFINITY, net.p.clone());
    for step in 1..=steps {
        let mut g = vec![0.0; PARAMS];
        if cursor == blocks.len() {
            // New epoch: shuffle and pack. Topped up with reshuffled samples to a whole number of batches.
            let mut order = vec![];
            while order.len() < train.len().next_multiple_of(batch) {
                let mut idx: Vec<usize> = (0..train.len()).collect();
                for i in (1..idx.len()).rev() {
                    idx.swap(i, (rng.uniform() * (i + 1) as f64) as usize);
                }
                order.extend(idx);
            }
            order.truncate(train.len().next_multiple_of(batch));
            let items: Vec<_> = order
                .iter()
                .map(|&i| {
                    let s = &train[i];
                    batch::Item {
                        desc: &s.desc,
                        energy: s.energy - e0,
                        forces: forces.then(|| (s.jac.as_flattened().as_flattened(), &s.force[..])),
                    }
                })
                .collect();
            blocks = batch::pack(&items);
            cursor = 0;
        }
        batch::gradient(std::slice::from_ref(&net), &[0; NA], &blocks[cursor..cursor + per_step], batch, &mut g);
        cursor += per_step;
        let lr = 3e-3 * (0.01f64).powf(step as f64 / steps as f64);
        let (c1, c2) = (1.0 - 0.9f64.powi(step), 1.0 - 0.999f64.powi(step));
        for k in 0..PARAMS {
            m[k] = 0.9 * m[k] + 0.1 * g[k];
            v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k];
            net.p[k] -= lr * (m[k] / c1) / ((v[k] / c2).sqrt() + 1e-10);
        }
        if step % 500 == 0 || step == steps {
            let e = energy_mae(&net, val, e0);
            if e < best.0 {
                best = (e, net.p.clone());
            }
        }
    }
    net.p = best.1;
    (net, e0)
}

/// Returns (test energy MAE in mEh, test force MAE in mEh/bohr).
fn run(data: &[Sample], val: &[Sample], test: &[Sample], forces: bool, seed: u64, steps: i32) -> (f64, f64) {
    let (net, e0) = train(data, val, forces, seed, steps);
    let mut fe = 0.0;
    for s in test {
        let f = predict_forces(&net, s);
        fe += (0..NC).map(|c| (f[c] - s.force[c]).abs()).sum::<f64>() / NC as f64;
    }
    (energy_mae(&net, test, e0), 1e3 * fe / test.len() as f64)
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    // Control for training length: the key comparisons again, with 8x the optimiser steps.
    let long = std::env::args().any(|a| a == "--long");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    if std::env::args().any(|a| a == "--md") {
        return md::main(threads);
    }
    if std::env::args().any(|a| a == "--bench") {
        let (pool, val, test) = (dataset(3000, 11, threads), dataset(300, 22, threads), dataset(1000, 33, threads));
        for forces in [false, true] {
            let t = Instant::now();
            let (e, f) = run(&pool, &val, &test, forces, 1, 5000);
            println!("forces={forces:5}  5000 steps in {:6.2?}   E {e:.3} mEh   F {f:.3} mEh/bohr", t.elapsed());
        }
        return;
    }
    let (sizes, nval, ntest, steps, seeds): (Vec<usize>, _, _, i32, u64) = if quick {
        (vec![100, 300], 100, 200, 1000, 1)
    } else if long {
        (vec![300, 1000, 20000], 1000, 4000, 240_000, 3)
    } else {
        (vec![100, 300, 1000, 3000, 10000, 20000], 1000, 4000, 30000, 3)
    };
    let t = Instant::now();
    let pool = dataset(*sizes.last().unwrap(), 11, threads);
    let val = dataset(nval, 22, threads);
    let test = dataset(ntest, 33, threads);
    eprintln!("labelled {} geometries in {:.0?}", pool.len() + nval + ntest, t.elapsed());

    let mut jobs = vec![];
    for &n in sizes.iter().rev() {
        for forces in [true, false] {
            for seed in 1..=seeds {
                jobs.push((n, forces, seed));
            }
        }
    }
    let next = AtomicUsize::new(0);
    let out = Mutex::new(vec![]);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let Some(&(n, forces, seed)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                let (e, f) = run(&pool[..n], &val, &test, forces, seed, steps);
                let mut o = out.lock().unwrap();
                o.push((n, forces, seed, e, f));
                eprintln!("[{:2}/{}] n={n:5} forces={forces:5} seed={seed}  E {e:8.3}  F {f:8.3}  ({:.0?})", o.len(), jobs.len(), t.elapsed());
            });
        }
    });
    let mut o = out.into_inner().unwrap();
    o.sort_by_key(|r| (r.0, r.1, r.2));
    let mut csv = String::from("geometries,forces,seed,fci_calls,energy_mae_mEh,force_mae_mEh_per_bohr\n");
    for (n, forces, seed, e, f) in o {
        let calls = n * if forces { 1 + 2 * NC } else { 1 };
        csv += &format!("{n},{forces},{seed},{calls},{e:.4},{f:.4}\n");
    }
    if quick {
        print!("{csv}");
    } else {
        std::fs::write(if long { "results/forces_long.csv" } else { "results/forces.csv" }, &csv).unwrap();
    }
}
