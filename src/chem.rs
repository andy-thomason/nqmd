//! Minimal restricted Hartree-Fock for s-type Gaussian basis sets (H, He).
//! Units are atomic units (bohr, hartree).

use nalgebra::{DMatrix, Vector3};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Atom {
    pub z: u32,
    pub pos: Vector3<f64>,
}

/// STO-3G contraction: (exponents, coefficients) for an element.
fn sto3g(z: u32) -> Option<([f64; 3], [f64; 3])> {
    let c = [0.154_328_97, 0.535_328_14, 0.444_634_54];
    match z {
        1 => Some(([3.425_250_91, 0.623_913_73, 0.168_855_40], c)),
        2 => Some(([6.362_421_39, 1.158_923_00, 0.313_649_79], c)),
        _ => None,
    }
}

#[derive(Clone, Debug)]
struct Basis {
    center: Vector3<f64>,
    /// (exponent, coefficient including primitive normalisation)
    prims: Vec<(f64, f64)>,
}

fn build_basis(atoms: &[Atom]) -> Vec<Basis> {
    atoms
        .iter()
        .map(|a| {
            let (e, c) = sto3g(a.z).expect("only H and He are supported");
            let prims = e
                .iter()
                .zip(c)
                .map(|(&e, c)| (e, c * (2.0 * e / PI).powf(0.75)))
                .collect();
            Basis { center: a.pos, prims }
        })
        .collect()
}

/// Boys function F0.
fn f0(t: f64) -> f64 {
    if t < 1e-8 {
        1.0 - t / 3.0
    } else {
        0.5 * (PI / t).sqrt() * libm::erf(t.sqrt())
    }
}

fn gp(a: f64, ra: &Vector3<f64>, b: f64, rb: &Vector3<f64>) -> (f64, Vector3<f64>, f64) {
    let p = a + b;
    let rp = (a * ra + b * rb) / p;
    let k = (-a * b / p * (ra - rb).norm_squared()).exp();
    (p, rp, k)
}

fn overlap(a: &Basis, b: &Basis) -> f64 {
    let mut s = 0.0;
    for &(ea, ca) in &a.prims {
        for &(eb, cb) in &b.prims {
            let (p, _, k) = gp(ea, &a.center, eb, &b.center);
            s += ca * cb * k * (PI / p).powf(1.5);
        }
    }
    s
}

fn kinetic(a: &Basis, b: &Basis) -> f64 {
    let r2 = (a.center - b.center).norm_squared();
    let mut t = 0.0;
    for &(ea, ca) in &a.prims {
        for &(eb, cb) in &b.prims {
            let (p, _, k) = gp(ea, &a.center, eb, &b.center);
            let mu = ea * eb / p;
            t += ca * cb * k * (PI / p).powf(1.5) * mu * (3.0 - 2.0 * mu * r2);
        }
    }
    t
}

fn nuclear(a: &Basis, b: &Basis, atoms: &[Atom]) -> f64 {
    let mut v = 0.0;
    for &(ea, ca) in &a.prims {
        for &(eb, cb) in &b.prims {
            let (p, rp, k) = gp(ea, &a.center, eb, &b.center);
            for at in atoms {
                v -= at.z as f64
                    * ca
                    * cb
                    * k
                    * 2.0
                    * PI
                    / p
                    * f0(p * (rp - at.pos).norm_squared());
            }
        }
    }
    v
}

fn eri(a: &Basis, b: &Basis, c: &Basis, d: &Basis) -> f64 {
    let mut s = 0.0;
    for &(ea, ca) in &a.prims {
        for &(eb, cb) in &b.prims {
            let (p, rp, kab) = gp(ea, &a.center, eb, &b.center);
            for &(ec, cc) in &c.prims {
                for &(ed, cd) in &d.prims {
                    let (q, rq, kcd) = gp(ec, &c.center, ed, &d.center);
                    let alpha = p * q / (p + q);
                    s += ca
                        * cb
                        * cc
                        * cd
                        * kab
                        * kcd
                        * 2.0
                        * PI.powf(2.5)
                        / (p * q * (p + q).sqrt())
                        * f0(alpha * (rp - rq).norm_squared());
                }
            }
        }
    }
    s
}

pub fn nuclear_repulsion(atoms: &[Atom]) -> f64 {
    let mut e = 0.0;
    for i in 0..atoms.len() {
        for j in 0..i {
            e += (atoms[i].z * atoms[j].z) as f64 / (atoms[i].pos - atoms[j].pos).norm();
        }
    }
    e
}

#[derive(Clone, Debug)]
pub struct ScfResult {
    pub energy: f64,
    pub converged: bool,
    pub iterations: usize,
    pub orbital_energies: Vec<f64>,
    /// Mulliken-style gross electron population per atom.
    pub populations: Vec<f64>,
}

/// Restricted Hartree-Fock. `charge` is the net molecular charge.
pub fn rhf(atoms: &[Atom], charge: i32) -> Option<ScfResult> {
    let n_elec = atoms.iter().map(|a| a.z as i32).sum::<i32>() - charge;
    if n_elec <= 0 || n_elec % 2 != 0 {
        return None;
    }
    let n_occ = (n_elec / 2) as usize;
    let basis = build_basis(atoms);
    let n = basis.len();
    if n_occ > n {
        return None;
    }

    let mut s = DMatrix::zeros(n, n);
    let mut h = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            s[(i, j)] = overlap(&basis[i], &basis[j]);
            h[(i, j)] = kinetic(&basis[i], &basis[j]) + nuclear(&basis[i], &basis[j], atoms);
        }
    }
    let mut g = vec![0.0; n * n * n * n];
    let idx = |i, j, k, l| ((i * n + j) * n + k) * n + l;
    for i in 0..n {
        for j in 0..=i {
            for k in 0..n {
                for l in 0..=k {
                    if i * (i + 1) / 2 + j < k * (k + 1) / 2 + l {
                        continue;
                    }
                    let v = eri(&basis[i], &basis[j], &basis[k], &basis[l]);
                    for (a, b) in [(i, j), (j, i)] {
                        for (c, d) in [(k, l), (l, k)] {
                            g[idx(a, b, c, d)] = v;
                            g[idx(c, d, a, b)] = v;
                        }
                    }
                }
            }
        }
    }

    // Symmetric orthogonalisation X = S^-1/2.
    let se = s.clone().symmetric_eigen();
    let mut d = DMatrix::zeros(n, n);
    for i in 0..n {
        d[(i, i)] = 1.0 / se.eigenvalues[i].sqrt();
    }
    let x = &se.eigenvectors * d * se.eigenvectors.transpose();

    let enuc = nuclear_repulsion(atoms);
    let mut p = DMatrix::zeros(n, n);
    let mut e_old = 0.0;
    let mut result = ScfResult {
        energy: 0.0,
        converged: false,
        iterations: 0,
        orbital_energies: vec![],
        populations: vec![],
    };

    // DIIS history.
    let mut focks: Vec<DMatrix<f64>> = vec![];
    let mut errs: Vec<DMatrix<f64>> = vec![];

    for iter in 1..=100 {
        let mut f = h.clone();
        for i in 0..n {
            for j in 0..n {
                let mut v = 0.0;
                for k in 0..n {
                    for l in 0..n {
                        v += p[(k, l)] * (g[idx(i, j, k, l)] - 0.5 * g[idx(i, k, j, l)]);
                    }
                }
                f[(i, j)] += v;
            }
        }
        let e_elec = 0.5 * (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| p[(i, j)] * (h[(i, j)] + f[(i, j)])).sum::<f64>();
        let energy = e_elec + enuc;

        let err = &f * &p * &s - &s * &p * &f;
        let err_norm = err.norm();
        focks.push(f.clone());
        errs.push(err);
        if focks.len() > 6 {
            focks.remove(0);
            errs.remove(0);
        }
        if focks.len() >= 2 {
            let m = focks.len();
            let mut b = DMatrix::zeros(m + 1, m + 1);
            for i in 0..m {
                for j in 0..m {
                    b[(i, j)] = errs[i].component_mul(&errs[j]).sum();
                }
                b[(i, m)] = -1.0;
                b[(m, i)] = -1.0;
            }
            let mut rhs = nalgebra::DVector::zeros(m + 1);
            rhs[m] = -1.0;
            if let Some(c) = b.lu().solve(&rhs) {
                f = DMatrix::zeros(n, n);
                for i in 0..m {
                    f += &focks[i] * c[i];
                }
            }
        }

        let fp = x.transpose() * &f * &x;
        let eig = fp.symmetric_eigen();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let c = &x * DMatrix::from_fn(n, n, |i, j| eig.eigenvectors[(i, order[j])]);
        let mut p_new = DMatrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                p_new[(i, j)] = 2.0 * (0..n_occ).map(|k| c[(i, k)] * c[(j, k)]).sum::<f64>();
            }
        }
        p = p_new;

        result.energy = energy;
        result.iterations = iter;
        result.orbital_energies = order.iter().map(|&i| eig.eigenvalues[i]).collect();
        if (energy - e_old).abs() < 1e-9 && err_norm < 1e-6 {
            result.converged = true;
            break;
        }
        e_old = energy;
    }

    let ps = &p * &s;
    result.populations = (0..n).map(|i| ps[(i, i)]).collect();
    Some(result)
}

/// Central finite-difference forces (-dE/dR) on every atom.
#[cfg(test)]
pub fn forces(atoms: &[Atom], charge: i32) -> Option<Vec<Vector3<f64>>> {
    let h = 1e-3;
    let mut out = vec![Vector3::zeros(); atoms.len()];
    let mut work = atoms.to_vec();
    for i in 0..atoms.len() {
        for k in 0..3 {
            work[i].pos[k] += h;
            let ep = rhf(&work, charge)?.energy;
            work[i].pos[k] -= 2.0 * h;
            let em = rhf(&work, charge)?.energy;
            work[i].pos[k] += h;
            out[i][k] = -(ep - em) / (2.0 * h);
        }
    }
    Some(out)
}


/// Full configuration interaction: the exact ground-state energy within the basis.
/// Works in the Löwdin-orthogonalised basis (FCI is invariant to orbital choice)
/// and takes the lowest state with `ceil(n/2)` up and `floor(n/2)` down electrons.
/// Dense diagonalisation, so only for a handful of atoms.
pub fn fci(atoms: &[Atom], charge: i32) -> Option<f64> {
    let ne = atoms.iter().map(|a| a.z as i32).sum::<i32>() - charge;
    let basis = build_basis(atoms);
    let n = basis.len();
    if ne <= 0 || ne as usize > 2 * n || n > 8 {
        return None;
    }
    let (na, nb) = ((ne as u32 + 1) / 2, ne as u32 / 2);
    let s = DMatrix::from_fn(n, n, |i, j| overlap(&basis[i], &basis[j]));
    let h = DMatrix::from_fn(n, n, |i, j| kinetic(&basis[i], &basis[j]) + nuclear(&basis[i], &basis[j], atoms));
    let se = s.symmetric_eigen();
    if se.eigenvalues.min() < 1e-9 {
        return None;
    }
    let x = &se.eigenvectors
        * DMatrix::from_diagonal(&se.eigenvalues.map(|v| 1.0 / v.sqrt()))
        * se.eigenvectors.transpose();
    let h = x.transpose() * h * &x;
    let idx = |i: usize, j: usize, k: usize, l: usize| ((i * n + j) * n + k) * n + l;
    let mut g = vec![0.0; n.pow(4)];
    for i in 0..n { for j in 0..n { for k in 0..n { for l in 0..n {
        g[idx(i, j, k, l)] = eri(&basis[i], &basis[j], &basis[k], &basis[l]);
    }}}}
    // Four one-index transformations.
    for _ in 0..4 {
        let mut t = vec![0.0; n.pow(4)];
        for i in 0..n { for j in 0..n { for k in 0..n { for l in 0..n {
            let v = g[idx(i, j, k, l)];
            for m in 0..n {
                t[idx(j, k, l, m)] += v * x[(i, m)];
            }
        }}}}
        g = t;
    }

    let mask = (1u32 << n) - 1;
    let dets: Vec<u32> = (0u32..1 << (2 * n))
        .filter(|d| (d & mask).count_ones() == na && (d >> n).count_ones() == nb)
        .collect();
    let index: std::collections::HashMap<u32, usize> =
        dets.iter().enumerate().map(|(i, &d)| (d, i)).collect();
    fn op(state: Option<(u32, f64)>, p: usize, create: bool) -> Option<(u32, f64)> {
        let (d, sign) = state?;
        if ((d >> p) & 1 == 1) == create {
            return None;
        }
        let parity = (d & ((1u32 << p) - 1)).count_ones() & 1;
        Some((d ^ (1 << p), if parity == 1 { -sign } else { sign }))
    }
    let mut ham = DMatrix::<f64>::zeros(dets.len(), dets.len());
    for (col, &d) in dets.iter().enumerate() {
        let start = Some((d, 1.0));
        for sp in [0, n] {
            for p in 0..n { for q in 0..n {
                if let Some((e, sg)) = op(op(start, q + sp, false), p + sp, true) {
                    ham[(index[&e], col)] += sg * h[(p, q)];
                }
                for tp in [0, n] {
                    for r in 0..n { for u in 0..n {
                        let st = op(op(start, q + sp, false), u + tp, false);
                        if let Some((e, sg)) = op(op(st, r + tp, true), p + sp, true) {
                            ham[(index[&e], col)] += 0.5 * sg * g[idx(p, q, r, u)];
                        }
                    }}
                }
            }}
        }
    }
    Some(ham.symmetric_eigen().eigenvalues.min() + nuclear_repulsion(atoms))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h2(r: f64) -> Vec<Atom> {
        vec![
            Atom { z: 1, pos: Vector3::zeros() },
            Atom { z: 1, pos: Vector3::new(0.0, 0.0, r) },
        ]
    }

    #[test]
    fn h2_sto3g_matches_szabo_ostlund() {
        let r = rhf(&h2(1.4), 0).unwrap();
        assert!(r.converged);
        assert!((r.energy - -1.1167).abs() < 1e-3, "{}", r.energy);
    }

    #[test]
    fn heh_plus_sto3g() {
        let atoms = vec![
            Atom { z: 2, pos: Vector3::zeros() },
            Atom { z: 1, pos: Vector3::new(0.0, 0.0, 1.4632) },
        ];
        let r = rhf(&atoms, 1).unwrap();
        assert!(r.converged);
        assert!((r.energy - -2.8418).abs() < 1e-3, "{}", r.energy);
    }

    #[test]
    fn force_vanishes_near_equilibrium() {
        let f = forces(&h2(1.346), 0).unwrap();
        assert!(f[0].norm() < 5e-3, "{:?}", f);
    }

    #[test]
    fn h2_fci_matches_szabo_ostlund() {
        let e = fci(&h2(1.4), 0).unwrap();
        assert!((e - -1.1373).abs() < 5e-4, "{e}");
    }

    #[test]
    fn h2_fci_dissociates_to_two_atoms() {
        let atom = fci(&h2(1.4)[..1], 0).unwrap();
        let far = fci(&h2(30.0), 0).unwrap();
        assert!((atom - -0.466582).abs() < 1e-4, "{atom}");
        assert!((far - 2.0 * atom).abs() < 1e-5, "{far}");
    }

    #[test]
    fn fci_is_below_hartree_fock() {
        let hf = rhf(&h2(3.0), 0).unwrap().energy;
        assert!(fci(&h2(3.0), 0).unwrap() < hf - 0.01);
    }
}
