//! Batched loss gradient: L samples at a time, one per SIMD lane.
//! `Mlp::atom` and `Mlp::atom_dir` remain as the scalar reference implementation.

use crate::net::{Mlp, B1, B2, B3, D, H, PARAMS, W1, W2, W3};

// Activations and matmuls run in F. Weights, gradient sums and energy sums stay in f64.
type F = f32;
/// One 512-bit register's worth of samples.
pub const L: usize = 64 / std::mem::size_of::<F>();
type V = [F; L];
const Z: V = [0.0; L];

/// a * b + c. Rust never fuses this by itself. Without hardware FMA, `mul_add` is a slow libm call.
#[inline(always)]
fn madd(a: F, b: F, c: F) -> F {
    if cfg!(target_feature = "fma") { a.mul_add(b, c) } else { a * b + c }
}
#[inline(always)]
fn fma(acc: &mut V, s: F, x: &V) {
    for l in 0..L { acc[l] = madd(s, x[l], acc[l]); }
}
/// acc += a * b, lane by lane. No horizontal sum: that happens once, at the end of `gradient`.
#[inline(always)]
fn outer(acc: &mut V, a: &V, b: &V) {
    for l in 0..L { acc[l] = madd(a[l], b[l], acc[l]); }
}
#[inline(always)]
fn add(acc: &mut V, s: F, x: &V) {
    for l in 0..L { acc[l] = madd(s, x[l], acc[l]); }
}
#[inline(always)]
fn tanh(z: &mut V) {
    for x in z.iter_mut() { *x = fast_tanh(*x); }
}

/// Branchless tanh, so that the lane loop vectorises.
#[inline(always)]
fn fast_tanh(x: f32) -> f32 {
    let y = 2.0 * x.clamp(-10.0, 10.0);
    const MAGIC: f32 = 12582912.0; // 1.5 * 2^23
    let shifted = y * std::f32::consts::LOG2_E + MAGIC;
    let k = shifted - MAGIC;
    let r = (y - k * 0.693_359_375) - k * -2.121_944_4e-4;
    let mut q = 1.0 / 5040.0;
    for c in [720.0, 120.0, 24.0, 6.0, 2.0, 1.0, 1.0] {
        q = madd(q, r, 1.0 / c);
    }
    let ik = shifted.to_bits().wrapping_sub(MAGIC.to_bits());
    let scale = f32::from_bits(ik.wrapping_add(127) << 23);
    1.0 - 2.0 / (q * scale + 1.0)
}

pub struct Item<'a> {
    /// One descriptor per atom.
    pub desc: &'a [[f64; D]],
    /// Target energy, with any reference energy already subtracted.
    pub energy: f64,
    /// (jacobian laid out [coord][atom][D], target force per coord), if training on forces.
    pub forces: Option<(&'a [f64], &'a [f64])>,
}

/// As `gradient`, with the batch split across the rayon thread pool.
pub fn gradient_parallel(net: &Mlp, items: &[Item], batch: usize, g: &mut [f64]) {
    use rayon::prelude::*;
    let parts: Vec<Vec<f64>> = items
        .par_chunks(32)
        .map(|chunk| {
            let mut part = vec![0.0; PARAMS];
            gradient(net, chunk, batch, &mut part);
            part
        })
        .collect();
    for part in parts {
        for (a, b) in g.iter_mut().zip(part) { *a += b; }
    }
}

struct Cache {
    x: [V; D],
    a1: [V; H],
    a2: [V; H],
}

/// Accumulates into `g` the gradient of mean(E error^2) + mean(F error^2), averaged over `batch` samples.
pub fn gradient(net: &Mlp, items: &[Item], batch: usize, g: &mut [f64]) {
    assert_eq!(g.len(), PARAMS);
    let p: Vec<F> = net.p.iter().map(|&w| w as F).collect();
    // One vector accumulator per parameter, reduced to a scalar after the last chunk.
    let mut acc = vec![Z; PARAMS];
    for chunk in items.chunks(L) {
        let na = chunk[0].desc.len();
        let with_forces = chunk[0].forces.is_some();
        let mut caches = Vec::with_capacity(na);
        let mut dedx = vec![[Z; D]; na];
        let mut e = [0.0f64; L];
        for atom in 0..na {
            let mut c = Cache { x: [Z; D], a1: [Z; H], a2: [Z; H] };
            for (l, it) in chunk.iter().enumerate() {
                for k in 0..D { c.x[k][l] = it.desc[atom][k] as F; }
            }
            for o in 0..H {
                let mut z = [p[B1 + o]; L];
                for i in 0..D { fma(&mut z, p[W1 + o * D + i], &c.x[i]); }
                tanh(&mut z);
                c.a1[o] = z;
            }
            for o in 0..H {
                let mut z = [p[B2 + o]; L];
                for i in 0..H { fma(&mut z, p[W2 + o * H + i], &c.a1[i]); }
                tanh(&mut z);
                c.a2[o] = z;
            }
            let mut out = [p[B3]; L];
            for i in 0..H { fma(&mut out, p[W3 + i], &c.a2[i]); }
            for l in 0..L { e[l] += out[l] as f64; }
            if with_forces {
                // Reverse pass to the inputs gives de/dx, from which every force component follows.
                let mut d1 = [Z; H];
                for o in 0..H {
                    let d2: V = std::array::from_fn(|l| p[W3 + o] * (1.0 - c.a2[o][l] * c.a2[o][l]));
                    for i in 0..H { fma(&mut d1[i], p[W2 + o * H + i], &d2); }
                }
                for o in 0..H {
                    for l in 0..L { d1[o][l] *= 1.0 - c.a1[o][l] * c.a1[o][l]; }
                    for i in 0..D { fma(&mut dedx[atom][i], p[W1 + o * D + i], &d1[o]); }
                }
            }
            caches.push(c);
        }
        let mut se = Z;
        let mut dir64 = vec![[[0.0f64; L]; D]; na];
        for (l, it) in chunk.iter().enumerate() {
            se[l] = (2.0 * (e[l] - it.energy) / batch as f64) as F;
            if let Some((jac, target)) = it.forces {
                let nc = target.len();
                for c in 0..nc {
                    let j = &jac[c * na * D..(c + 1) * na * D];
                    let mut f = 0.0;
                    for a in 0..na {
                        for k in 0..D { f -= dedx[a][k][l] as f64 * j[a * D + k]; }
                    }
                    let w = -2.0 * (f - target[c]) / (nc * batch) as f64;
                    for a in 0..na {
                        for k in 0..D { dir64[a][k][l] += w * j[a * D + k]; }
                    }
                }
            }
        }
        let dir: Vec<[V; D]> = dir64.iter().map(|a| a.map(|v| v.map(|x| x as F))).collect();
        // Lanes past the end of a short chunk have se = 0 and dir = 0, so they contribute nothing.
        let sd: F = if with_forces { 1.0 } else { 0.0 };
        for (atom, c) in caches.iter().enumerate() {
            let (mut u1, mut t1, mut u2, mut t2) = ([Z; H], [Z; H], [Z; H], [Z; H]);
            if with_forces {
                for o in 0..H {
                    for i in 0..D { fma(&mut u1[o], p[W1 + o * D + i], &dir[atom][i]); }
                    for l in 0..L { t1[o][l] = (1.0 - c.a1[o][l] * c.a1[o][l]) * u1[o][l]; }
                }
                for o in 0..H {
                    for i in 0..H { fma(&mut u2[o], p[W2 + o * H + i], &t1[i]); }
                    for l in 0..L { t2[o][l] = (1.0 - c.a2[o][l] * c.a2[o][l]) * u2[o][l]; }
                }
            }
            add(&mut acc[B3], 1.0, &se);
            let (mut ba1, mut bt1) = ([Z; H], [Z; H]);
            for o in 0..H {
                outer(&mut acc[W3 + o], &se, &c.a2[o]);
                add(&mut acc[W3 + o], sd, &t2[o]);
                let (mut bz, mut bu) = (Z, Z);
                for l in 0..L {
                    let a = c.a2[o][l];
                    let s1 = 1.0 - a * a;
                    let bt2 = sd * p[W3 + o];
                    bz[l] = se[l] * p[W3 + o] * s1 + bt2 * u2[o][l] * (-2.0 * a * s1);
                    bu[l] = bt2 * s1;
                }
                add(&mut acc[B2 + o], 1.0, &bz);
                for i in 0..H {
                    let w = p[W2 + o * H + i];
                    fma(&mut ba1[i], w, &bz);
                    if with_forces {
                        outer(&mut acc[W2 + o * H + i], &bz, &c.a1[i]);
                        outer(&mut acc[W2 + o * H + i], &bu, &t1[i]);
                        fma(&mut bt1[i], w, &bu);
                    } else {
                        outer(&mut acc[W2 + o * H + i], &bz, &c.a1[i]);
                    }
                }
            }
            for o in 0..H {
                let (mut bz, mut bu) = (Z, Z);
                for l in 0..L {
                    let a = c.a1[o][l];
                    let s1 = 1.0 - a * a;
                    bz[l] = ba1[o][l] * s1 + bt1[o][l] * u1[o][l] * (-2.0 * a * s1);
                    bu[l] = bt1[o][l] * s1;
                }
                add(&mut acc[B1 + o], 1.0, &bz);
                for i in 0..D {
                    outer(&mut acc[W1 + o * D + i], &bz, &c.x[i]);
                    if with_forces { outer(&mut acc[W1 + o * D + i], &bu, &dir[atom][i]); }
                }
            }
        }
    }
    for (g, a) in g.iter_mut().zip(&acc) {
        *g += a.iter().map(|&x| x as f64).sum::<f64>();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::Rng;

    fn check(with_forces: bool) {
        let mut rng = Rng(42);
        let net = Mlp::new(&mut rng);
        let (n, na, nc) = (13, 3, 9); // 13: deliberately not a multiple of L
        let mut r = |len: usize| -> Vec<f64> { (0..len).map(|_| rng.uniform() - 0.5).collect() };
        let desc: Vec<Vec<[f64; D]>> = (0..n).map(|_| (0..na).map(|_| r(D).try_into().unwrap()).collect()).collect();
        let jac: Vec<Vec<f64>> = (0..n).map(|_| r(nc * na * D)).collect();
        let force: Vec<Vec<f64>> = (0..n).map(|_| r(nc)).collect();
        let energy = r(n);
        let items: Vec<Item> = (0..n).map(|s| Item {
            desc: &desc[s], energy: energy[s],
            forces: with_forces.then_some((&jac[s][..], &force[s][..])),
        }).collect();
        let mut fast = vec![0.0; PARAMS];
        gradient(&net, &items, n, &mut fast);
        let mut slow = vec![0.0; PARAMS];
        for s in 0..n {
            let se = 2.0 * (net.energy(&desc[s]) - energy[s]) / n as f64;
            let mut dir = vec![[0.0; D]; na];
            if with_forces {
                for c in 0..nc {
                    let j = |a: usize| -> [f64; D] { jac[s][(c * na + a) * D..][..D].try_into().unwrap() };
                    let f: f64 = -(0..na).map(|a| net.atom_dir(&desc[s][a], &j(a), None).1).sum::<f64>();
                    let w = -2.0 * (f - force[s][c]) / (nc * n) as f64;
                    for a in 0..na {
                        for k in 0..D { dir[a][k] += w * j(a)[k]; }
                    }
                }
            }
            for a in 0..na {
                net.atom_dir(&desc[s][a], &dir[a], Some((&mut slow, se, 1.0)));
            }
        }
        for k in 0..PARAMS {
            assert!((fast[k] - slow[k]).abs() < 2e-5 * (1.0 + slow[k].abs()), "param {k}: {} vs {}", fast[k], slow[k]);
        }
    }

    #[test]
    fn fast_tanh_is_accurate() {
        let worst = (-300_000..=300_000).map(|i| i as f64 * 1e-4).map(|x| (fast_tanh(x as F) as f64 - x.tanh()).abs()).fold(0.0, f64::max);
        assert!(worst < 5e-7, "{worst:e}");
    }

    #[test]
    fn batched_energy_gradient_matches_scalar() { check(false); }
    #[test]
    fn batched_force_gradient_matches_scalar() { check(true); }
}
