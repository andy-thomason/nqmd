//! Behler-Parrinello potential: symmetry functions -> shared per-atom MLP -> sum.

use crate::chem::Atom;

const RADIAL: usize = 12;
const ANGULAR: usize = 6;
pub const D: usize = RADIAL + ANGULAR;
const H: usize = 32;
const RC: f64 = 9.0;

fn cutoff(r: f64) -> f64 {
    if r < RC { 0.5 * ((std::f64::consts::PI * r / RC).cos() + 1.0) } else { 0.0 }
}

/// Per-atom descriptors, invariant to rotation, translation and atom ordering.
pub fn describe(atoms: &[Atom]) -> Vec<[f64; D]> {
    let mut out = vec![[0.0; D]; atoms.len()];
    for (i, a) in atoms.iter().enumerate() {
        for (j, b) in atoms.iter().enumerate() {
            if i == j { continue; }
            let rij = (b.pos - a.pos).norm();
            for m in 0..RADIAL {
                let centre = 0.8 + 0.4 * m as f64;
                out[i][m] += (-3.0 * (rij - centre).powi(2)).exp() * cutoff(rij);
            }
            for (k, c) in atoms.iter().enumerate() {
                if k == i || k <= j { continue; }
                let (u, v) = (b.pos - a.pos, c.pos - a.pos);
                let rik = v.norm();
                let cos = u.dot(&v) / (rij * rik);
                let damp = cutoff(rij) * cutoff(rik);
                for m in 0..ANGULAR {
                    let eta = [0.03, 0.12, 0.4][m / 2];
                    let lambda = if m % 2 == 0 { 1.0 } else { -1.0 };
                    out[i][RADIAL + m] += (1.0 + lambda * cos) * (-eta * (rij * rij + rik * rik)).exp() * damp;
                }
            }
        }
    }
    out
}

/// xorshift64*, enough for initialisation and sampling.
pub struct Rng(pub u64);
impl Rng {
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

const W1: usize = 0;
const B1: usize = W1 + H * D;
const W2: usize = B1 + H;
const B2: usize = W2 + H * H;
const W3: usize = B2 + H;
const B3: usize = W3 + H;
pub const PARAMS: usize = B3 + 1;

pub struct Mlp { pub p: Vec<f64> }

impl Mlp {
    pub fn new(rng: &mut Rng) -> Self {
        let mut p = vec![0.0; PARAMS];
        for (range, fan_in) in [(W1..B1, D), (W2..B2, H), (W3..B3, H)] {
            let s = (3.0 / fan_in as f64).sqrt();
            for x in &mut p[range] { *x = (2.0 * rng.uniform() - 1.0) * s; }
        }
        Self { p }
    }

    /// Energy contribution of one atom. If `grad` is given, accumulates scale * dE/dparams.
    pub fn atom(&self, x: &[f64; D], grad: Option<(&mut [f64], f64)>) -> f64 {
        let p = &self.p;
        let (mut a1, mut a2) = ([0.0; H], [0.0; H]);
        for o in 0..H {
            a1[o] = (p[B1 + o] + (0..D).map(|i| p[W1 + o * D + i] * x[i]).sum::<f64>()).tanh();
        }
        for o in 0..H {
            a2[o] = (p[B2 + o] + (0..H).map(|i| p[W2 + o * H + i] * a1[i]).sum::<f64>()).tanh();
        }
        let e = p[B3] + (0..H).map(|i| p[W3 + i] * a2[i]).sum::<f64>();
        if let Some((g, s)) = grad {
            g[B3] += s;
            let mut d1 = [0.0; H];
            for o in 0..H {
                g[W3 + o] += s * a2[o];
                let d2 = s * p[W3 + o] * (1.0 - a2[o] * a2[o]);
                g[B2 + o] += d2;
                for i in 0..H {
                    g[W2 + o * H + i] += d2 * a1[i];
                    d1[i] += d2 * p[W2 + o * H + i];
                }
            }
            for o in 0..H {
                let d = d1[o] * (1.0 - a1[o] * a1[o]);
                g[B1 + o] += d;
                for i in 0..D { g[W1 + o * D + i] += d * x[i]; }
            }
        }
        e
    }

    pub fn energy(&self, desc: &[[f64; D]]) -> f64 {
        desc.iter().map(|x| self.atom(x, None)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Rotation3, Vector3};

    fn mol() -> Vec<Atom> {
        [[0.0, 0.0, 0.0], [1.7, 0.1, 0.0], [0.6, 2.1, 0.3]]
            .map(|p| Atom { z: 1, pos: Vector3::from(p) }).to_vec()
    }

    #[test]
    fn energy_is_invariant() {
        let net = Mlp::new(&mut Rng(7));
        let e = net.energy(&describe(&mol()));
        let rot = Rotation3::from_euler_angles(0.4, 1.1, -0.7);
        let mut m = mol();
        for a in &mut m { a.pos = rot * a.pos + Vector3::new(3.0, -2.0, 1.0); }
        m.swap(0, 2);
        assert!((net.energy(&describe(&m)) - e).abs() < 1e-10);
    }

    #[test]
    fn backprop_matches_finite_difference() {
        let mut net = Mlp::new(&mut Rng(3));
        let x = describe(&mol())[0];
        let mut g = vec![0.0; PARAMS];
        net.atom(&x, Some((&mut g, 1.0)));
        for k in [W1 + 5, B1 + 2, W2 + 40, B2 + 3, W3 + 1, B3] {
            let h = 1e-6;
            net.p[k] += h; let up = net.atom(&x, None);
            net.p[k] -= 2.0 * h; let down = net.atom(&x, None);
            net.p[k] += h;
            assert!(((up - down) / (2.0 * h) - g[k]).abs() < 1e-6);
        }
    }
}
