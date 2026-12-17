//! Batched loss gradient in f32 on AVX-512: 16 samples at a time, one per lane.
//!
//! Rules for this file:
//! - Data is laid out with the sample index innermost (see `Block`), so loads are contiguous. No gathers.
//! - Vectors are explicit `__m512`, so nothing depends on what the autovectoriser decides to do.
//! - Accumulate in columns (lane by lane). The only horizontal sum is at the end of `gradient`.
//!
//! `Mlp::atom` and `Mlp::atom_dir` are the scalar f64 reference implementation, used by the tests.

#[cfg(not(all(target_feature = "avx512f", target_feature = "fma")))]
compile_error!("nqmd requires AVX-512 with FMA. Build on a CPU that has it with -C target-cpu=native, or pass -C target-cpu=x86-64-v4 (check that RUSTFLAGS isn't overriding .cargo/config.toml).");

use crate::net::{params, Mlp, B1, B2, B3, H, W1, W2, W3};
use std::arch::x86_64::*;

pub const L: usize = 16;

/// 16 f32 lanes in one zmm register. The intrinsics are safe to call because avx512f is required above.
#[derive(Clone, Copy)]
struct V(__m512);

impl V {
    #[inline(always)]
    fn splat(x: f32) -> V { unsafe { V(_mm512_set1_ps(x)) } }
    #[inline(always)]
    fn load(a: &[f32; L]) -> V { unsafe { V(_mm512_loadu_ps(a.as_ptr())) } }
    #[inline(always)]
    fn lanes(self) -> [f32; L] {
        let mut a = [0.0; L];
        unsafe { _mm512_storeu_ps(a.as_mut_ptr(), self.0) };
        a
    }
    /// Horizontal sum, widened to f64 first.
    #[inline(always)]
    fn hsum(self) -> f64 {
        unsafe {
            let lo = _mm512_cvtps_pd(_mm512_castps512_ps256(self.0));
            let hi = _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(self.0))));
            _mm512_reduce_add_pd(_mm512_add_pd(lo, hi))
        }
    }
    /// self * b + c, one instruction.
    #[inline(always)]
    fn madd(self, b: V, c: V) -> V { unsafe { V(_mm512_fmadd_ps(self.0, b.0, c.0)) } }
    /// c - self * b, one instruction.
    #[inline(always)]
    fn nmadd(self, b: V, c: V) -> V { unsafe { V(_mm512_fnmadd_ps(self.0, b.0, c.0)) } }
}

impl std::ops::Mul for V {
    type Output = V;
    #[inline(always)]
    fn mul(self, b: V) -> V { unsafe { V(_mm512_mul_ps(self.0, b.0)) } }
}
impl std::ops::Add for V {
    type Output = V;
    #[inline(always)]
    fn add(self, b: V) -> V { unsafe { V(_mm512_add_ps(self.0, b.0)) } }
}

#[inline(always)]
fn tanh(x: V) -> V {
    // tanh(x) = 1 - 2 / (exp(2x) + 1), with exp(y) = 2^k * exp(r), |r| <= ln2 / 2.
    unsafe {
        let y = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(x.0, x.0), _mm512_set1_ps(-20.0)), _mm512_set1_ps(20.0));
        let k = _mm512_roundscale_ps::<0>(_mm512_mul_ps(y, _mm512_set1_ps(std::f32::consts::LOG2_E)));
        let r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693_359_375), y);
        let r = V(_mm512_fnmadd_ps(k, _mm512_set1_ps(-2.121_944_4e-4), r));
        let mut q = V::splat(1.0 / 5040.0);
        for c in [720.0, 120.0, 24.0, 6.0, 2.0, 1.0, 1.0] {
            q = q.madd(r, V::splat(1.0 / c));
        }
        let e = _mm512_scalef_ps(q.0, k);
        let one = _mm512_set1_ps(1.0);
        V(_mm512_sub_ps(one, _mm512_div_ps(_mm512_set1_ps(2.0), _mm512_add_ps(e, one))))
    }
}

/// One sample, as the caller holds it. Only used as input to `pack`.
pub struct Item<'a, const D: usize> {
    /// One descriptor per atom.
    pub desc: &'a [[f64; D]],
    /// Target energy, with any reference energy already subtracted.
    pub energy: f64,
    /// (jacobian laid out [coord][atom][D], target force per coord), if training on forces.
    pub forces: Option<(&'a [f64], &'a [f64])>,
}

/// L samples in the layout the kernel wants: the sample (lane) index is innermost.
pub struct Block<const D: usize> {
    /// [atom][feature], each a vector of L samples.
    desc: Vec<[V; D]>,
    /// [coord * atoms + atom][feature]; empty when not training on forces.
    jac: Vec<[V; D]>,
    /// [coord][lane]
    force: Vec<[f64; L]>,
    energy: [f64; L],
}

/// Lay samples out in blocks of L. Done once per epoch, outside the training step.
pub fn pack<const D: usize>(items: &[Item<D>]) -> Vec<Block<D>> {
    assert!(items.len() % L == 0, "pack whole blocks of {L} samples");
    items
        .chunks(L)
        .map(|chunk| {
            let na = chunk[0].desc.len();
            let nc = chunk[0].forces.map_or(0, |f| f.1.len());
            let mut desc = vec![[[0.0f32; L]; D]; na];
            let mut jac = vec![[[0.0f32; L]; D]; nc * na];
            let mut force = vec![[0.0; L]; nc];
            let mut energy = [0.0; L];
            for (l, it) in chunk.iter().enumerate() {
                energy[l] = it.energy;
                for a in 0..na {
                    for k in 0..D { desc[a][k][l] = it.desc[a][k] as f32; }
                }
                if let Some((j, target)) = it.forces {
                    for c in 0..nc { force[c][l] = target[c]; }
                    for (ca, row) in j.chunks(D).enumerate() {
                        for k in 0..D { jac[ca][k][l] = row[k] as f32; }
                    }
                }
            }
            let vectors = |x: Vec<[[f32; L]; D]>| x.iter().map(|a| std::array::from_fn(|k| V::load(&a[k]))).collect();
            Block { desc: vectors(desc), jac: vectors(jac), force, energy }
        })
        .collect()
}

/// As `gradient`, with the batch split across the rayon thread pool.
pub fn gradient_parallel<const D: usize>(nets: &[Mlp], species: &[usize], blocks: &[Block<D>], batch: usize, g: &mut [f64]) {
    use rayon::prelude::*;
    let g_len = g.len();
    let parts: Vec<Vec<f64>> = blocks
        .par_chunks(2)
        .map(|chunk| {
            let mut part = vec![0.0; g_len];
            gradient(nets, species, chunk, batch, &mut part);
            part
        })
        .collect();
    for part in parts {
        for (a, b) in g.iter_mut().zip(part) { *a += b; }
    }
}

struct Cache {
    a1: [V; H],
    a2: [V; H],
}

/// `nets` holds one network per element and `species[atom]` says which one each atom uses.
/// Accumulates into `g` (one block of parameters per network) the gradient of mean(E error^2) + mean(F error^2), averaged over `batch` samples.
pub fn gradient<const D: usize>(nets: &[Mlp], species: &[usize], blocks: &[Block<D>], batch: usize, g: &mut [f64]) {
    let np = params(D);
    assert_eq!(g.len(), nets.len() * np);
    let weights: Vec<V> = nets.iter().flat_map(|n| &n.p).map(|&w| V::splat(w as f32)).collect();
    let (zero, one) = (V::splat(0.0), V::splat(1.0));
    // One column accumulator per parameter.
    let mut all_acc = vec![zero; nets.len() * np];
    for b in blocks {
        let (na, nc) = (b.desc.len(), b.force.len());
        let with_forces = nc > 0;
        let mut caches = Vec::with_capacity(na);
        let mut dedx = vec![[zero; D]; na];
        let mut e = [0.0f64; L];
        for atom in 0..na {
            let p = &weights[species[atom] * np..][..np];
            let x = &b.desc[atom];
            let mut c = Cache { a1: [zero; H], a2: [zero; H] };
            for o in 0..H {
                let mut z = p[B1 + o];
                for i in 0..D { z = p[W1 + o * D + i].madd(x[i], z); }
                c.a1[o] = tanh(z);
            }
            for o in 0..H {
                let mut z = p[B2 + o];
                for i in 0..H { z = p[W2 + o * H + i].madd(c.a1[i], z); }
                c.a2[o] = tanh(z);
            }
            let mut out = p[B3];
            for i in 0..H { out = p[W3 + i].madd(c.a2[i], out); }
            for (e, o) in e.iter_mut().zip(out.lanes()) { *e += o as f64; }
            if with_forces {
                // Reverse pass to the inputs gives de/dx, from which every force component follows.
                let mut d1 = [zero; H];
                for o in 0..H {
                    let d2 = p[W3 + o] * c.a2[o].nmadd(c.a2[o], one);
                    for i in 0..H { d1[i] = p[W2 + o * H + i].madd(d2, d1[i]); }
                }
                for o in 0..H {
                    let d = d1[o] * c.a1[o].nmadd(c.a1[o], one);
                    for i in 0..D { dedx[atom][i] = p[W1 + o * D + i].madd(d, dedx[atom][i]); }
                }
            }
            caches.push(c);
        }
        let se = V::load(&std::array::from_fn(|l| (2.0 * (e[l] - b.energy[l]) / batch as f64) as f32));
        let mut dir = vec![[zero; D]; na];
        for c in 0..nc {
            let jac = &b.jac[c * na..(c + 1) * na];
            // Minus the predicted force component, for all L samples at once.
            let mut nf = zero;
            for a in 0..na {
                for k in 0..D { nf = dedx[a][k].madd(jac[a][k], nf); }
            }
            let nf = nf.lanes();
            let w = V::load(&std::array::from_fn(|l| (2.0 * (nf[l] as f64 + b.force[c][l]) / (nc * batch) as f64) as f32));
            for a in 0..na {
                for k in 0..D { dir[a][k] = w.madd(jac[a][k], dir[a][k]); }
            }
        }
        let sd = V::splat(if with_forces { 1.0 } else { 0.0 });
        let minus_two = V::splat(-2.0);
        for (atom, c) in caches.iter().enumerate() {
            let p = &weights[species[atom] * np..][..np];
            let acc = &mut all_acc[species[atom] * np..][..np];
            let x = &b.desc[atom];
            let (mut u1, mut t1, mut u2, mut t2) = ([zero; H], [zero; H], [zero; H], [zero; H]);
            if with_forces {
                for o in 0..H {
                    for i in 0..D { u1[o] = p[W1 + o * D + i].madd(dir[atom][i], u1[o]); }
                    t1[o] = c.a1[o].nmadd(c.a1[o], one) * u1[o];
                }
                for o in 0..H {
                    for i in 0..H { u2[o] = p[W2 + o * H + i].madd(t1[i], u2[o]); }
                    t2[o] = c.a2[o].nmadd(c.a2[o], one) * u2[o];
                }
            }
            acc[B3] = acc[B3] + se;
            let (mut ba1, mut bt1) = ([zero; H], [zero; H]);
            for o in 0..H {
                acc[W3 + o] = se.madd(c.a2[o], acc[W3 + o]) + sd * t2[o];
                let a = c.a2[o];
                let s1 = a.nmadd(a, one);
                let bt2 = sd * p[W3 + o];
                let bz = se * p[W3 + o] * s1 + bt2 * u2[o] * (minus_two * a * s1);
                let bu = bt2 * s1;
                acc[B2 + o] = acc[B2 + o] + bz;
                for i in 0..H {
                    let w = p[W2 + o * H + i];
                    let k = W2 + o * H + i;
                    ba1[i] = w.madd(bz, ba1[i]);
                    acc[k] = bz.madd(c.a1[i], acc[k]);
                    if with_forces {
                        acc[k] = bu.madd(t1[i], acc[k]);
                        bt1[i] = w.madd(bu, bt1[i]);
                    }
                }
            }
            for o in 0..H {
                let a = c.a1[o];
                let s1 = a.nmadd(a, one);
                let bz = ba1[o] * s1 + bt1[o] * u1[o] * (minus_two * a * s1);
                let bu = bt1[o] * s1;
                acc[B1 + o] = acc[B1 + o] + bz;
                for i in 0..D {
                    let k = W1 + o * D + i;
                    acc[k] = bz.madd(x[i], acc[k]);
                    if with_forces { acc[k] = bu.madd(dir[atom][i], acc[k]); }
                }
            }
        }
    }
    // The one horizontal sum, after all the column sums.
    for (g, a) in g.iter_mut().zip(&all_acc) {
        *g += a.hsum();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::{Rng, D, PARAMS};

    fn check(with_forces: bool) {
        let mut rng = Rng(42);
        let net = Mlp::new(&mut rng);
        let (n, na, nc) = (3 * L, 3, 9);
        let mut r = |len: usize| -> Vec<f64> { (0..len).map(|_| rng.uniform() - 0.5).collect() };
        let desc: Vec<Vec<[f64; D]>> = (0..n).map(|_| (0..na).map(|_| r(D).try_into().unwrap()).collect()).collect();
        let jac: Vec<Vec<f64>> = (0..n).map(|_| r(nc * na * D)).collect();
        let force: Vec<Vec<f64>> = (0..n).map(|_| r(nc)).collect();
        let energy = r(n);
        let items: Vec<Item<D>> = (0..n).map(|s| Item {
            desc: &desc[s], energy: energy[s],
            forces: with_forces.then_some((&jac[s][..], &force[s][..])),
        }).collect();
        let mut fast = vec![0.0; PARAMS];
        gradient(std::slice::from_ref(&net), &[0; 3], &pack(&items), n, &mut fast);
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
    fn tanh_is_accurate() {
        let worst = (-300_000..=300_000)
            .map(|i| i as f32 * 1e-4)
            .map(|x| (tanh(V::splat(x)).lanes()[0] as f64 - (x as f64).tanh()).abs())
            .fold(0.0, f64::max);
        assert!(worst < 5e-7, "{worst:e}");
    }

    #[test]
    fn batched_energy_gradient_matches_scalar() { check(false); }
    #[test]
    fn batched_force_gradient_matches_scalar() { check(true); }
}
