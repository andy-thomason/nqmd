//! Molecular dynamics of H3+ on a neural potential, compared with the same trajectories on full CI.

use crate::chem::{self, Atom};
use crate::net::{describe, Mlp, D};
use crate::{dataset, train, CHARGE, NA, NC};
use nalgebra::Vector3;
use std::fmt::Write;

type State = [f64; NC];
/// (potential energy in Eh, forces in Eh/bohr)
type Pes<'a> = &'a (dyn Fn(&State) -> (f64, State) + Sync);

const MASS: f64 = 1836.153; // proton, in electron masses
const AU_FS: f64 = 0.024188843; // one atomic time unit in fs
const DT_FS: f64 = 0.1;
const STEPS: usize = 50_000;
const EVERY: usize = 5;
const TRAJ: usize = 16;

fn atoms(x: &State) -> Vec<Atom> {
    (0..NA).map(|i| Atom { z: 1, pos: Vector3::new(x[3 * i], x[3 * i + 1], x[3 * i + 2]) }).collect()
}

fn fci_pes(x: &State) -> (f64, State) {
    let h = 1e-4;
    let e = |x: &State| chem::fci(&atoms(x), CHARGE).unwrap_or(f64::NAN);
    let f = std::array::from_fn(|c| {
        let (mut u, mut d) = (*x, *x);
        u[c] += h;
        d[c] -= h;
        -(e(&u) - e(&d)) / (2.0 * h)
    });
    (e(x), f)
}

fn net_pes(net: &Mlp, e0: f64, x: &State) -> (f64, State) {
    let desc = describe(&atoms(x));
    let h = 1e-5;
    let f = std::array::from_fn(|c| {
        let (mut u, mut d) = (*x, *x);
        u[c] += h;
        d[c] -= h;
        let (du, dd) = (describe(&atoms(&u)), describe(&atoms(&d)));
        -(0..NA)
            .map(|i| {
                let j: [f64; D] = std::array::from_fn(|k| (du[i][k] - dd[i][k]) / (2.0 * h));
                net.atom_dir(&desc[i], &j, None).1
            })
            .sum::<f64>()
    });
    (net.energy(&desc) + e0, f)
}

fn distances(x: &State) -> [f64; 3] {
    [(0, 1), (0, 2), (1, 2)].map(|(i, j)| (0..3).map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2)).sum::<f64>().sqrt())
}

struct Run {
    x: Vec<State>,
    v: Vec<State>,
    total: Vec<f64>,
    escaped: bool,
}

fn simulate(pes: Pes, mut x: State, mut v: State) -> Run {
    let dt = DT_FS / AU_FS;
    let (mut e, mut f) = pes(&x);
    let mut r = Run { x: vec![], v: vec![], total: vec![], escaped: false };
    for step in 0..STEPS {
        if step % EVERY == 0 {
            r.x.push(x);
            r.v.push(v);
            r.total.push(e + 0.5 * MASS * v.iter().map(|v| v * v).sum::<f64>());
        }
        for c in 0..NC {
            v[c] += 0.5 * dt * f[c] / MASS;
            x[c] += dt * v[c];
        }
        (e, f) = pes(&x);
        for c in 0..NC {
            v[c] += 0.5 * dt * f[c] / MASS;
        }
        if !e.is_finite() || distances(&x).iter().any(|d| !(1.0..5.0).contains(d)) {
            r.escaped = true;
            break;
        }
    }
    r
}

fn run_all(pes: Pes, init: &[(State, State)]) -> Vec<Run> {
    std::thread::scope(|s| {
        let jobs: Vec<_> = init.iter().map(|&(x, v)| s.spawn(move || simulate(pes, x, v))).collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    })
}

/// Power spectrum of the velocities, averaged over completed trajectories. (wavenumber cm^-1, power)
fn spectrum(runs: &[Run]) -> Vec<(f64, f64)> {
    let done: Vec<&Run> = runs.iter().filter(|r| !r.escaped).collect();
    let bins: Vec<f64> = (0..=900).map(|i| 1500.0 + 5.0 * i as f64).collect();
    let dt_s = DT_FS * EVERY as f64 * 1e-15;
    let threads = 32;
    let mut out: Vec<(f64, f64)> = std::thread::scope(|s| {
        let jobs: Vec<_> = bins.chunks(bins.len().div_ceil(threads)).map(|chunk| {
            let done = &done;
            s.spawn(move || chunk.iter().map(|&nu| {
                let w = 2.0 * std::f64::consts::PI * nu * 2.99792458e10 * dt_s;
                let mut p = 0.0;
                for r in done {
                    let n = r.v.len();
                    let (mut re, mut im) = ([0.0; NC], [0.0; NC]);
                    for (t, v) in r.v.iter().enumerate() {
                        let hann = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * t as f64 / n as f64).cos();
                        let (sn, cs) = (w * t as f64).sin_cos();
                        for c in 0..NC {
                            re[c] += hann * v[c] * cs;
                            im[c] += hann * v[c] * sn;
                        }
                    }
                    p += (0..NC).map(|c| re[c] * re[c] + im[c] * im[c]).sum::<f64>();
                }
                (nu, p)
            }).collect::<Vec<_>>())
        }).collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });
    let max = out.iter().map(|p| p.1).fold(0.0, f64::max);
    for p in &mut out { p.1 /= max; }
    out
}

fn peaks(s: &[(f64, f64)]) -> Vec<f64> {
    let mut p: Vec<(f64, f64)> = s.windows(3).filter(|w| w[1].1 > w[0].1 && w[1].1 >= w[2].1 && w[1].1 > 0.05).map(|w| w[1]).collect();
    p.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut keep: Vec<f64> = vec![];
    for (nu, _) in p {
        if keep.len() < 3 && keep.iter().all(|k| (k - nu).abs() > 150.0) { keep.push(nu); }
    }
    keep.sort_by(f64::total_cmp);
    keep
}

fn initial_conditions() -> Vec<(State, State)> {
    // Equilibrium: the lowest-energy equilateral triangle on full CI.
    let tri = |r: f64| -> State { [0., 0., 0., r, 0., 0., r / 2., r * 0.75f64.sqrt(), 0.] };
    let re = (0..400).map(|i| 1.6 + 0.001 * i as f64)
        .min_by(|a, b| chem::fci(&atoms(&tri(*a)), CHARGE).unwrap().total_cmp(&chem::fci(&atoms(&tri(*b)), CHARGE).unwrap()))
        .unwrap();
    println!("equilibrium side length (full CI): {re:.3} bohr");
    let kt = 2000.0 * 3.166811563e-6;
    let mut rng = crate::net::Rng(2026);
    (0..TRAJ).map(|_| {
        let mut v: State = std::array::from_fn(|_| {
            let (a, b) = (rng.uniform().max(1e-12), rng.uniform());
            (kt / MASS).sqrt() * (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        });
        for k in 0..3 {
            let com = (v[k] + v[3 + k] + v[6 + k]) / 3.0;
            for i in 0..NA { v[3 * i + k] -= com; }
        }
        (tri(re), v)
    }).collect()
}

/// Harmonic vibrational wavenumbers (cm^-1) at `x`, from a finite-difference Hessian of the forces.
fn harmonic(pes: Pes, x: &State) -> Vec<f64> {
    let h = 2e-3;
    let mut m = nalgebra::DMatrix::<f64>::zeros(NC, NC);
    for c in 0..NC {
        let (mut u, mut d) = (*x, *x);
        u[c] += h;
        d[c] -= h;
        let (fu, fd) = (pes(&u).1, pes(&d).1);
        for r in 0..NC { m[(r, c)] = -(fu[r] - fd[r]) / (2.0 * h) / MASS; }
    }
    let m = (&m + m.transpose()) * 0.5;
    let mut ev: Vec<f64> = m.symmetric_eigen().eigenvalues.iter().copied().collect();
    ev.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
    // The three largest are the vibrations; the rest are translations and rotations.
    let mut nu: Vec<f64> = ev[..3].iter().map(|&l| l.signum() * l.abs().sqrt() * 219474.63).collect();
    nu.sort_by(f64::total_cmp);
    nu
}

fn report(name: &str, runs: &[Run], csv: &mut String) -> Vec<(f64, f64)> {
    let escaped = runs.iter().filter(|r| r.escaped).count();
    let drift = runs.iter().filter(|r| !r.escaped)
        .map(|r| r.total.iter().map(|e| (e - r.total[0]).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
    let (mut err, mut n) = (0.0, 0);
    if name != "fci" {
        let e0 = |r: &Run, t: usize| r.total[t] - 0.5 * MASS * r.v[t].iter().map(|v| v * v).sum::<f64>();
        for r in runs {
            for t in (0..r.x.len()).step_by(20) {
                err += (e0(r, t) - chem::fci(&atoms(&r.x[t]), CHARGE).unwrap()).abs();
                n += 1;
            }
        }
    }
    let spec = spectrum(runs);
    println!("{name:14} left training region: {escaped:2}/{TRAJ}   worst energy drift {:8.4} mEh   mean |E - FCI| on path {:8.4} mEh   peaks {:?} cm^-1",
        1e3 * drift, if n > 0 { 1e3 * err / n as f64 } else { 0.0 }, peaks(&spec));
    let r = &runs[0];
    for (t, x) in r.x.iter().enumerate() {
        let fs = t as f64 * DT_FS * EVERY as f64;
        if fs <= 150.0 {
            let _ = writeln!(csv, "bond,{name},{fs},{}", distances(x)[0]);
        }
        if t % 10 == 0 {
            let _ = writeln!(csv, "energy,{name},{fs},{}", 1e3 * (r.total[t] - r.total[0]));
        }
    }
    for (nu, p) in &spec {
        let _ = writeln!(csv, "spectrum,{name},{nu},{p}");
    }
    spec
}

pub fn main(threads: usize) {
    let pool = dataset(1000, 11, threads);
    let val = dataset(1000, 22, threads);
    let t = std::time::Instant::now();
    let (with, without) = std::thread::scope(|s| {
        let a = s.spawn(|| train(&pool, &val, true, 1, 240_000));
        let b = s.spawn(|| train(&pool, &val, false, 1, 240_000));
        (a.join().unwrap(), b.join().unwrap())
    });
    println!("trained both nets on 1,000 geometries in {:.0?}", t.elapsed());
    let init = initial_conditions();
    let mut csv = String::new();
    let t = std::time::Instant::now();
    println!("harmonic, fci:           {:.0?} cm^-1", harmonic(&fci_pes, &init[0].0));
    let runs = run_all(&fci_pes, &init);
    println!("full CI: {TRAJ} trajectories in {:.0?}", t.elapsed());
    report("fci", &runs, &mut csv);
    for (name, (net, e0)) in [("forces", &with), ("energies-only", &without)] {
        let pes = |x: &State| net_pes(net, *e0, x);
        println!("harmonic, {name:14} {:.0?} cm^-1", harmonic(&pes, &init[0].0));
        let t = std::time::Instant::now();
        let runs = run_all(&pes, &init);
        println!("{name}: {TRAJ} trajectories in {:.0?}", t.elapsed());
        report(name, &runs, &mut csv);
    }
    std::fs::write("results/md.csv", csv).unwrap();
}
