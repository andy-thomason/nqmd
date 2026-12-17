//! Train a neural potential on a labelled dataset and compare it with its teacher.
//!
//! cargo run --release --bin molecule -- datasets/h2o                  # train 3 seeds and compare with DFT
//! cargo run --release --bin molecule -- save datasets/h2o models/h2o.txt  # train one model and save it
//! cargo run --release --bin molecule -- md models/h2o.txt results/h2o-md.csv  # MD using only the model file

#![allow(dead_code)]
#[path = "../batch.rs"]
mod batch;
#[path = "../chem.rs"]
mod chem;
#[path = "../net.rs"]
mod net;

use nalgebra::{DMatrix, Vector3};
use net::{params, Mlp, Rng};
use std::time::Instant;

/// Elements this build knows about, in descriptor-channel order.
const ELEMENTS: [u32; 2] = [1, 8];
const NE: usize = ELEMENTS.len();
const RADIAL: usize = 12;
const ANGULAR: usize = 6;
const D: usize = NE * RADIAL + NE * (NE + 1) / 2 * ANGULAR;
const RC: f64 = 9.0;

fn mass(z: u32) -> f64 {
    1822.888486 * match z { 1 => 1.00782503, 6 => 12.0, 7 => 14.0030740, 8 => 15.9949146, _ => panic!("no mass for Z={z}") }
}
fn species(z: u32) -> usize {
    ELEMENTS.iter().position(|&e| e == z).unwrap_or_else(|| panic!("element Z={z} not supported yet"))
}

fn describe(sp: &[usize], x: &[f64]) -> Vec<[f64; D]> {
    let cutoff = |r: f64| if r < RC { 0.5 * ((std::f64::consts::PI * r / RC).cos() + 1.0) } else { 0.0 };
    let pos = |i: usize| Vector3::new(x[3 * i], x[3 * i + 1], x[3 * i + 2]);
    let mut out = vec![[0.0; D]; sp.len()];
    for i in 0..sp.len() {
        for j in 0..sp.len() {
            if i == j { continue; }
            let u = pos(j) - pos(i);
            let rij = u.norm();
            for m in 0..RADIAL {
                out[i][sp[j] * RADIAL + m] += (-3.0 * (rij - 0.8 - 0.4 * m as f64).powi(2)).exp() * cutoff(rij);
            }
            for k in j + 1..sp.len() {
                if k == i { continue; }
                let v = pos(k) - pos(i);
                let rik = v.norm();
                let cos = u.dot(&v) / (rij * rik);
                let (a, b) = (sp[j].min(sp[k]), sp[j].max(sp[k]));
                let pair = a * NE - a * (a + 1) / 2 + b;
                for m in 0..ANGULAR {
                    let eta = [0.03, 0.12, 0.4][m / 2];
                    let lambda = if m % 2 == 0 { 1.0 } else { -1.0 };
                    out[i][NE * RADIAL + pair * ANGULAR + m] +=
                        (1.0 + lambda * cos) * (-eta * (rij * rij + rik * rik)).exp() * cutoff(rij) * cutoff(rik);
                }
            }
        }
    }
    out
}

/// d(descriptors)/d(coordinate), laid out [coord][atom][D].
fn jacobian(sp: &[usize], x: &[f64]) -> Vec<f64> {
    let h = 1e-5;
    let mut out = vec![];
    for c in 0..x.len() {
        let (mut u, mut d) = (x.to_vec(), x.to_vec());
        u[c] += h;
        d[c] -= h;
        for (a, b) in describe(sp, &u).iter().zip(describe(sp, &d)) {
            out.extend((0..D).map(|k| (a[k] - b[k]) / (2.0 * h)));
        }
    }
    out
}

struct Frame {
    z: Vec<u32>,
    x: Vec<f64>,
    energy: f64,
    force: Vec<f64>,
    desc: Vec<[f64; D]>,
    jac: Vec<f64>,
}

fn read(path: &str) -> Vec<Frame> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text.lines();
    let mut out = vec![];
    while let Some(n) = lines.next() {
        let n: usize = n.trim().parse().unwrap();
        let head = lines.next().unwrap();
        assert!(head.contains("charge=0 ") && head.contains("mult=1 "), "only neutral singlets so far: {head}");
        let energy = head.split("energy=").nth(1).unwrap().parse().unwrap();
        let (mut z, mut x, mut force) = (vec![], vec![], vec![]);
        for _ in 0..n {
            let f: Vec<f64> = lines.next().unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
            z.push(f[0] as u32);
            x.extend(&f[1..4]);
            force.extend(&f[4..7]);
        }
        let sp: Vec<usize> = z.iter().map(|&z| species(z)).collect();
        out.push(Frame { desc: describe(&sp, &x), jac: jacobian(&sp, &x), z, x, energy, force });
    }
    out
}

struct Model {
    nets: Vec<Mlp>,
    sp: Vec<usize>,
    mean: f64,
    scale: f64,
}

impl Model {
    fn predict(&self, desc: &[[f64; D]], jac: &[f64]) -> (f64, Vec<f64>) {
        let na = self.sp.len();
        let e: f64 = desc.iter().zip(&self.sp).map(|(d, &s)| self.nets[s].atom(d, None)).sum();
        let f = jac.chunks(na * D).map(|c| {
            -c.chunks(D).enumerate()
                .map(|(a, j)| self.nets[self.sp[a]].atom_dir(&desc[a], j.try_into().unwrap(), None).1)
                .sum::<f64>() / self.scale
        }).collect();
        (e / self.scale + self.mean, f)
    }
    fn at(&self, x: &[f64]) -> (f64, Vec<f64>) {
        self.predict(&describe(&self.sp, x), &jacobian(&self.sp, x))
    }
    /// (energy MAE in mEh, force MAE in mEh/bohr)
    fn errors(&self, set: &[Frame]) -> (f64, f64) {
        let (mut e, mut f, mut n) = (0.0, 0.0, 0);
        for s in set {
            let (pe, pf) = self.predict(&s.desc, &s.jac);
            e += (pe - s.energy).abs();
            f += pf.iter().zip(&s.force).map(|(a, b)| (a - b).abs()).sum::<f64>();
            n += s.force.len();
        }
        (1e3 * e / set.len() as f64, 1e3 * f / n as f64)
    }
}

fn train(data: &[Frame], val: &[Frame], seed: u64, steps: i32) -> Model {
    let mut rng = Rng(seed * 7919 + 1);
    let sp: Vec<usize> = data[0].z.iter().map(|&z| species(z)).collect();
    let n = data.len() as f64;
    let mean = data.iter().map(|s| s.energy).sum::<f64>() / n;
    let scale = 1.0 / (data.iter().map(|s| (s.energy - mean).powi(2)).sum::<f64>() / n).sqrt();
    let np = params(D);
    let mut model = Model { nets: (0..NE).map(|_| Mlp::with_inputs(D, &mut rng)).collect(), sp, mean, scale };
    let (mut m, mut v) = (vec![0.0; NE * np], vec![0.0; NE * np]);
    let batch = 64;
    let per_step = batch / batch::L;
    let mut blocks: Vec<batch::Block<D>> = vec![];
    let mut cursor = 0;
    let mut best = (f64::INFINITY, vec![]);
    for step in 1..=steps {
        if cursor == blocks.len() {
            let want = data.len().next_multiple_of(batch);
            let mut order: Vec<usize> = vec![];
            while order.len() < want {
                let mut idx: Vec<usize> = (0..data.len()).collect();
                for i in (1..idx.len()).rev() {
                    idx.swap(i, (rng.uniform() * (i + 1) as f64) as usize);
                }
                order.extend(idx);
            }
            order.truncate(want);
            let forces: Vec<Vec<f64>> = order.iter().map(|&i| data[i].force.iter().map(|f| f * scale).collect()).collect();
            let items: Vec<_> = order.iter().zip(&forces).map(|(&i, f)| batch::Item {
                desc: &data[i].desc,
                energy: (data[i].energy - mean) * scale,
                forces: Some((&data[i].jac[..], &f[..])),
            }).collect();
            blocks = batch::pack(&items);
            cursor = 0;
        }
        let mut g = vec![0.0; NE * np];
        batch::gradient(&model.nets, &model.sp, &blocks[cursor..cursor + per_step], batch, &mut g);
        cursor += per_step;
        let lr = 3e-3 * (0.01f64).powf(step as f64 / steps as f64);
        let (c1, c2) = (1.0 - 0.9f64.powi(step), 1.0 - 0.999f64.powi(step));
        for k in 0..NE * np {
            m[k] = 0.9 * m[k] + 0.1 * g[k];
            v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k];
            model.nets[k / np].p[k % np] -= lr * (m[k] / c1) / ((v[k] / c2).sqrt() + 1e-10);
        }
        if step % 2000 == 0 || step == steps {
            let (e, f) = model.errors(val);
            if e + f < best.0 {
                best = (e + f, model.nets.iter().map(|n| n.p.clone()).collect::<Vec<_>>());
            }
        }
    }
    for (net, p) in model.nets.iter_mut().zip(best.1) {
        net.p = p;
    }
    model
}

/// Relax from `x`, then return the harmonic wavenumbers (cm^-1) at the net's own minimum.
fn vibrations(model: &Model, z: &[u32], mut x: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    for _ in 0..200_000 {
        let f = model.at(&x).1;
        if f.iter().all(|f| f.abs() < 2e-6) { break; }
        for (x, f) in x.iter_mut().zip(&f) { *x += 0.6 * f; }
    }
    let n = x.len();
    let h = 2e-3;
    let mut m = DMatrix::<f64>::zeros(n, n);
    for c in 0..n {
        let (mut u, mut d) = (x.clone(), x.clone());
        u[c] += h;
        d[c] -= h;
        let (fu, fd) = (model.at(&u).1, model.at(&d).1);
        for r in 0..n {
            m[(r, c)] = -(fu[r] - fd[r]) / (2.0 * h) / (mass(z[r / 3]) * mass(z[c / 3])).sqrt();
        }
    }
    let m = (&m + m.transpose()) * 0.5;
    let mut ev: Vec<f64> = m.symmetric_eigen().eigenvalues.iter().copied().collect();
    ev.sort_by(f64::total_cmp);
    (x, ev[6..].iter().map(|l| l.signum() * l.abs().sqrt() * 219474.63).collect())
}

impl Model {
    /// Plain text: atomic numbers, equilibrium geometry (bohr), normalisation, then one line of weights per element.
    fn save(&self, path: &str, z: &[u32], eq: &[f64]) {
        let join = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ");
        let mut out = format!("{}\n{}\n{}\n", z.iter().map(u32::to_string).collect::<Vec<_>>().join(" "), join(eq), join(&[self.mean, self.scale]));
        for n in &self.nets {
            out += &join(&n.p);
            out += "\n";
        }
        if let Some(dir) = std::path::Path::new(path).parent() { std::fs::create_dir_all(dir).unwrap(); }
        std::fs::write(path, out).unwrap();
    }
    fn load(path: &str) -> (Model, Vec<u32>, Vec<f64>) {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let rows: Vec<Vec<f64>> = text.lines().map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect()).collect();
        let z: Vec<u32> = rows[0].iter().map(|&v| v as u32).collect();
        let nets: Vec<Mlp> = rows[3..].iter().map(|p| Mlp { p: p.clone() }).collect();
        assert!(nets.len() == NE && nets.iter().all(|n| n.p.len() == params(D)), "model doesn't match this build");
        let sp = z.iter().map(|&z| species(z)).collect();
        (Model { nets, sp, mean: rows[2][0], scale: rows[2][1] }, z, rows[1].clone())
    }
}

fn md(model_path: &str, out_path: &str) {
    const AU_FS: f64 = 0.024188843;
    let (dt_fs, total_fs, kelvin) = (0.1, 10_000.0, 600.0);
    let (model, z, mut x) = Model::load(model_path);
    let n = x.len();
    let m: Vec<f64> = (0..n).map(|c| mass(z[c / 3])).collect();
    let mut rng = Rng(2026);
    let mut v: Vec<f64> = m.iter().map(|m| {
        let (a, b) = (rng.uniform().max(1e-12), rng.uniform());
        (kelvin * 3.166811563e-6 / m).sqrt() * (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }).collect();
    for k in 0..3 {
        let p: f64 = (0..n / 3).map(|i| m[3 * i + k] * v[3 * i + k]).sum();
        let total: f64 = (0..n / 3).map(|i| m[3 * i + k]).sum();
        for i in 0..n / 3 { v[3 * i + k] -= p / total; }
    }
    let join = |v: &[f64]| v.iter().map(|x| format!("{x:.12e}")).collect::<Vec<_>>().join(" ");
    let mut out = format!("# x0 {}\n# v0 {}\nfs,oh1,oh2,angle,drift_mEh\n", join(&x), join(&v));
    let dt = dt_fs / AU_FS;
    let (mut e, mut f) = model.at(&x);
    let kinetic = |v: &[f64]| 0.5 * v.iter().zip(&m).map(|(v, m)| m * v * v).sum::<f64>();
    let start = e + kinetic(&v);
    let mut worst: f64 = 0.0;
    let t = Instant::now();
    let steps = (total_fs / dt_fs) as usize;
    for step in 0..=steps {
        let drift = 1e3 * (e + kinetic(&v) - start);
        worst = worst.max(drift.abs());
        if step % 5 == 0 {
            let p = |i: usize| Vector3::new(x[3 * i], x[3 * i + 1], x[3 * i + 2]);
            let (a, b) = (p(1) - p(0), p(2) - p(0));
            out += &format!("{:.1},{:.6},{:.6},{:.4},{:.6}\n", step as f64 * dt_fs, a.norm() * 0.529177, b.norm() * 0.529177, a.angle(&b).to_degrees(), drift);
        }
        for c in 0..n {
            v[c] += 0.5 * dt * f[c] / m[c];
            x[c] += dt * v[c];
        }
        (e, f) = model.at(&x);
        for c in 0..n { v[c] += 0.5 * dt * f[c] / m[c]; }
    }
    println!("{steps} steps ({} ps) in {:.1?}. worst energy conservation error {worst:.4} mEh", total_fs / 1000.0, t.elapsed());
    std::fs::write(out_path, out).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("md") => return md(&args[1], &args[2]),
        Some("save") => {
            let [data, val] = ["train", "val"].map(|s| read(&format!("{}/{s}.txt", args[1])));
            let model = train(&data, &val, 1, 240_000);
            let z = data[0].z.clone();
            let reference = std::fs::read_to_string(format!("{}/reference.txt", args[1])).unwrap();
            let guess: Vec<f64> = reference.lines().filter(|l| l.starts_with("atom"))
                .flat_map(|l| l.split_whitespace().skip(2).map(|v| v.parse::<f64>().unwrap()).collect::<Vec<_>>()).collect();
            let (eq, nu) = vibrations(&model, &z, guess);
            model.save(&args[2], &z, &eq);
            println!("saved {}. frequencies at its own minimum: {nu:.0?} cm^-1", args[2]);
            return;
        }
        _ => {}
    }
    let dir = args.first().expect("usage: molecule <dataset dir> | save <dataset dir> <model> | md <model> <out.csv>").clone();
    let t = Instant::now();
    let [data, val, test] = ["train", "val", "test"].map(|s| read(&format!("{dir}/{s}.txt")));
    println!("{} / {} / {} frames, {D} descriptors per atom, loaded in {:.1?}", data.len(), val.len(), test.len(), t.elapsed());
    let reference = std::fs::read_to_string(format!("{dir}/reference.txt")).unwrap();
    let mut eq = vec![];
    let mut teacher: Vec<f64> = vec![];
    for line in reference.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.first() {
            Some(&"atom") => eq.extend(w[2..5].iter().map(|v| v.parse::<f64>().unwrap())),
            Some(&"frequencies") => teacher = w[1..].iter().map(|v| v.parse().unwrap()).collect(),
            _ => {}
        }
    }
    println!("DFT harmonic frequencies: {teacher:.0?} cm^-1");
    let t = Instant::now();
    let results: Vec<_> = std::thread::scope(|s| {
        let jobs: Vec<_> = (1..=3).map(|seed| {
            let (data, val, test, eq) = (&data, &val, &test, &eq);
            s.spawn(move || {
                let model = train(data, val, seed, 240_000);
                (seed, model.errors(test), vibrations(&model, &data[0].z, eq.clone()).1)
            })
        }).collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    println!("trained and examined 3 nets in {:.0?}", t.elapsed());
    let mut all_pass = true;
    for (seed, (e, f), nu) in results {
        let worst = nu.iter().zip(&teacher).map(|(a, b)| 100.0 * (a / b - 1.0)).fold(0.0f64, |w, p| if p.abs() > w.abs() { p } else { w });
        let pass = worst.abs() < 2.0;
        all_pass &= pass;
        println!("seed {seed}:  E {e:.4} mEh   F {f:.4} mEh/bohr   frequencies {nu:.0?}   worst {worst:+.2}%   {}", if pass { "PASS" } else { "FAIL" });
    }
    println!("{}", if all_pass { "all seeds pass" } else { "NOT all seeds pass" });
}
