//! nqmd: train a neural potential for H3+ against full CI, then test it on unseen geometries.

mod batch;
mod chem;
mod net;

use chem::Atom;
use nalgebra::Vector3;
use net::{describe, Mlp, Rng, D, PARAMS};
use std::time::Instant;

const CHARGE: i32 = 1;

fn sample(rng: &mut Rng) -> Vec<Atom> {
    loop {
        let atoms: Vec<Atom> = (0..3)
            .map(|_| Atom { z: 1, pos: Vector3::from_fn(|_, _| 5.0 * rng.uniform()) })
            .collect();
        let ok = [(0, 1), (0, 2), (1, 2)].iter().all(|&(i, j)| {
            (1.0..5.0).contains(&(atoms[i].pos - atoms[j].pos).norm())
        });
        if ok { return atoms; }
    }
}

fn dataset(n: usize, rng: &mut Rng) -> Vec<(Vec<Atom>, Vec<[f64; D]>, f64)> {
    let mut out = vec![];
    while out.len() < n {
        let atoms = sample(rng);
        if let Some(e) = chem::fci(&atoms, CHARGE) {
            let d = describe(&atoms);
            out.push((atoms, d, e));
        }
    }
    out
}

fn main() {
    let epochs: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(400);
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let t = Instant::now();
    let mut train = dataset(20_000, &mut rng);
    let test = dataset(2_000, &mut rng);
    println!("labelled {} geometries with full CI in {:.1?}", train.len() + test.len(), t.elapsed());

    let mean = train.iter().map(|s| s.2).sum::<f64>() / train.len() as f64;
    let mut net = Mlp::new(&mut rng);
    let (mut m, mut v) = (vec![0.0; PARAMS], vec![0.0; PARAMS]);
    let mut step = 0;
    let t = Instant::now();
    for epoch in 1..=epochs {
        for i in (1..train.len()).rev() {
            train.swap(i, (rng.uniform() * (i + 1) as f64) as usize);
        }
        let lr = 3e-3 * (0.01f64).powf(epoch as f64 / epochs as f64);
        let items: Vec<_> = train
            .iter()
            .map(|(_, d, e)| batch::Item { desc: d, energy: e - mean, forces: None })
            .collect();
        let blocks = batch::pack(&items);
        for batch in blocks.chunks(128 / batch::L) {
            let mut g = vec![0.0; PARAMS];
            batch::gradient_parallel(std::slice::from_ref(&net), &[0; 3], batch, batch.len() * batch::L, &mut g);
            step += 1;
            let (c1, c2) = (1.0 - 0.9f64.powi(step), 1.0 - 0.999f64.powi(step));
            for k in 0..PARAMS {
                m[k] = 0.9 * m[k] + 0.1 * g[k];
                v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k];
                net.p[k] -= lr * (m[k] / c1) / ((v[k] / c2).sqrt() + 1e-10);
            }
        }
        if epoch % 25 == 0 || epoch == epochs {
            let mae = test.iter().map(|(_, d, e)| (net.energy(d) + mean - e).abs()).sum::<f64>() / test.len() as f64;
            println!("epoch {epoch:4}  test MAE {:8.3} mEh   ({:.0?})", 1e3 * mae, t.elapsed());
        }
    }

    let t = Instant::now();
    let pred: Vec<f64> = test.iter().map(|(a, _, _)| net.energy(&describe(a)) + mean).collect();
    let t_net = t.elapsed();
    let t = Instant::now();
    let truth: Vec<f64> = test.iter().map(|(a, _, _)| chem::fci(a, CHARGE).unwrap()).collect();
    let t_fci = t.elapsed();
    let mut errs: Vec<f64> = pred.iter().zip(&truth).map(|(p, t)| 1e3 * (p - t).abs()).collect();
    errs.sort_by(f64::total_cmp);
    let n = errs.len();
    let hf: Vec<f64> = test.iter()
        .filter_map(|(a, _, e)| chem::rhf(a, CHARGE).filter(|r| r.converged).map(|r| 1e3 * (r.energy - e).abs()))
        .collect();
    println!("\nH3+, {n} unseen geometries, error against full CI/STO-3G (mEh)");
    println!("  neural net   mean {:7.3}   median {:7.3}   95% {:7.3}   worst {:7.3}",
        errs.iter().sum::<f64>() / n as f64, errs[n / 2], errs[n * 95 / 100], errs[n - 1]);
    println!("  Hartree-Fock mean {:7.3}   ({} converged)", hf.iter().sum::<f64>() / hf.len() as f64, hf.len());
    println!("  time per energy: net {:.1?}, full CI {:.1?}", t_net / n as u32, t_fci / n as u32);
}
