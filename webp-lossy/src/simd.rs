//! Optional SIMD kernels (the `simd` feature), written with the `wide`
//! crate's portable vector types: SSE2 on x86-64, NEON on aarch64, scalar
//! fallbacks elsewhere. This crate itself stays free of `unsafe`. Every
//! kernel computes exactly what its scalar version computes, and tests
//! compare the two on random inputs.

use wide::{i16x8, i32x4, u32x4, u8x16, CmpGt};

use crate::loop_filter::EdgeParams;

/// Signed clamp to -128..=127, lane by lane.
#[inline(always)]
fn c8(v: i16x8) -> i16x8 {
    v.max(i16x8::splat(-128)).min(i16x8::splat(127))
}

/// The normal loop filter on 8 segments at once. `t` holds the taps p3, p2,
/// p1, p0, q0, q1, q2, q3 (0 to 255), one segment per lane; the result holds
/// them filtered (only p2 to q2 can change). The same arithmetic as the
/// scalar filter, with selects for its branches.
#[inline(always)]
fn normal_lanes(t: [i16x8; 8], edge_limit: i16, interior: i16, hev_threshold: i16, mb_edge: bool) -> [i16x8; 8] {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = t;
    let le = |a: i16x8, b: i16x8| !a.cmp_gt(b);
    let ad = |a: i16x8, b: i16x8| (a - b).abs();
    let lim = i16x8::splat(interior);
    let pass = le(
        ad(p0, q0) * i16x8::splat(2) + (ad(p1, q1) >> 1),
        i16x8::splat(edge_limit),
    ) & le(ad(p3, p2), lim)
        & le(ad(p2, p1), lim)
        & le(ad(p1, p0), lim)
        & le(ad(q3, q2), lim)
        & le(ad(q2, q1), lim)
        & le(ad(q1, q0), lim);
    if pass.none() {
        return t;
    }
    let ht = i16x8::splat(hev_threshold);
    let hev = ad(p1, p0).cmp_gt(ht) | ad(q1, q0).cmp_gt(ht);
    let k = i16x8::splat(128);
    let (sp2, sp1, sp0, sq0, sq1, sq2) = (p2 - k, p1 - k, p0 - k, q0 - k, q1 - k, q2 - k);
    let three = i16x8::splat(3);
    let four = i16x8::splat(4);
    let (np2, np1, np0, nq0, nq1, nq2);
    if mb_edge {
        let w = c8(c8(sp1 - sq1) + three * (sq0 - sp0));
        // High edge variance: only p0 and q0 move.
        let hq0 = c8(sq0 - (c8(w + four) >> 3));
        let hp0 = c8(sp0 + (c8(w + three) >> 3));
        // Otherwise three pixels each side, by 27, 18 and 9 / 128 of w.
        let tap = |m: i16| c8((i16x8::splat(m) * w + i16x8::splat(63)) >> 7);
        let (a0, a1, a2) = (tap(27), tap(18), tap(9));
        np0 = hev.blend(hp0, sp0 + a0);
        nq0 = hev.blend(hq0, sq0 - a0);
        np1 = hev.blend(sp1, sp1 + a1);
        nq1 = hev.blend(sq1, sq1 - a1);
        np2 = hev.blend(sp2, sp2 + a2);
        nq2 = hev.blend(sq2, sq2 - a2);
    } else {
        let outer = hev.blend(c8(sp1 - sq1), i16x8::splat(0));
        let w = c8(outer + three * (sq0 - sp0));
        let a = c8(w + four) >> 3;
        let b = c8(w + three) >> 3;
        nq0 = c8(sq0 - a);
        np0 = c8(sp0 + b);
        let a = (a + i16x8::splat(1)) >> 1;
        np1 = hev.blend(sp1, sp1 + a);
        nq1 = hev.blend(sq1, sq1 - a);
        np2 = sp2;
        nq2 = sq2;
    }
    let out = |n: i16x8, old: i16x8| pass.blend(c8(n) + k, old);
    [
        p3,
        out(np2, p2),
        out(np1, p1),
        out(np0, p0),
        out(nq0, q0),
        out(nq1, q1),
        out(nq2, q2),
        q3,
    ]
}

/// Eight bytes from `buf` at `o`, widened to 16 bits (one vector load and
/// unpack rather than a lane at a time).
#[inline(always)]
fn load8(buf: &[u8], o: usize) -> i16x8 {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&buf[o..o + 8]);
    i16x8::from_u8x16_low(u8x16::new(b))
}

/// The eight lanes of `v` (each 0 to 255) as bytes: a saturating pack,
/// exact on that range.
#[inline(always)]
fn bytes8(v: i16x8) -> [u8; 16] {
    u8x16::narrow_i16x8(v, v).to_array()
}

/// The normal loop filter across one edge of `len` (8 or 16) segments: the
/// same contract as the scalar `normal_edge` (`pos` is q0 of the first
/// segment, `across` the step from p0 to q0, `along` the step to the next
/// segment). Horizontal edges (`along` = 1) read tap rows directly; vertical
/// edges (`across` = 1) read each segment's taps and transpose 8x8.
pub(crate) fn normal_edge(
    buf: &mut [u8],
    pos: usize,
    across: usize,
    along: usize,
    len: usize,
    p: &EdgeParams,
    mb_edge: bool,
) {
    let edge_limit = (if mb_edge { p.mb_limit } else { p.sub_limit }) as i16;
    let (interior, hev) = (p.interior as i16, p.hev as i16);
    assert!(along == 1 || across == 1, "an edge is horizontal or vertical");
    for g in (0..len).step_by(8) {
        let first = pos + g * along - 4 * across;
        if along == 1 {
            let t: [i16x8; 8] = std::array::from_fn(|k| load8(buf, first + k * across));
            let f = normal_lanes(t, edge_limit, interior, hev, mb_edge);
            for (k, row) in f.iter().enumerate().take(7).skip(1) {
                let o = first + k * across;
                buf[o..o + 8].copy_from_slice(&bytes8(*row)[..8]);
            }
        } else {
            let rows: [i16x8; 8] = std::array::from_fn(|i| load8(buf, first + i * along));
            let f = normal_lanes(i16x8::transpose(rows), edge_limit, interior, hev, mb_edge);
            for (i, row) in i16x8::transpose(f).iter().enumerate() {
                let o = first + i * along;
                buf[o + 1..o + 7].copy_from_slice(&bytes8(*row)[1..7]);
            }
        }
    }
}

/// `v / 2^shift` rounded half away from zero, lane by lane (the forward
/// transforms' branch-free `round_shift`).
#[inline(always)]
fn round_shift4(v: i32x4, shift: i32) -> i32x4 {
    let half = i32x4::splat(1 << (shift - 1));
    let s = v >> 31;
    ((((v ^ s) - s) + half) >> shift ^ s) - s
}

/// The forward DCT (`transform::fdct4x4`) with the four rows, then the four
/// columns, as lanes: the same integer arithmetic.
#[inline(always)]
pub(crate) fn fdct4x4(src: &[i32; 16], out: &mut [i32; 16]) {
    const C: i32 = 5352;
    const S: i32 = 2217;
    let row = |r: usize| i32x4::new([src[r * 4], src[r * 4 + 1], src[r * 4 + 2], src[r * 4 + 3]]);
    // x[k], lane r: the k-th sample of row r.
    let [x0, x1, x2, x3] = i32x4::transpose([row(0), row(1), row(2), row(3)]);
    let (c, s) = (i32x4::splat(C), i32x4::splat(S));
    let (a0, a1, d0, d1) = (x0 + x3, x1 + x2, x0 - x3, x1 - x2);
    let t0 = (a0 + a1) << 3;
    let t2 = (a0 - a1) << 3;
    let t1 = round_shift4(c * d0 + s * d1, 9);
    let t3 = round_shift4(s * d0 - c * d1, 9);
    // u[r], lane c: the row pass's output at row r, column c.
    let [u0, u1, u2, u3] = i32x4::transpose([t0, t1, t2, t3]);
    let (a0, a1, d0, d1) = (u0 + u3, u1 + u2, u0 - u3, u1 - u2);
    let rows = [
        round_shift4((a0 + a1) << 12, 16),
        round_shift4(c * d0 + s * d1, 16),
        round_shift4((a0 - a1) << 12, 16),
        round_shift4(s * d0 - c * d1, 16),
    ];
    for (r, v) in rows.iter().enumerate() {
        out[r * 4..r * 4 + 4].copy_from_slice(&v.to_array());
    }
}

/// Wraps each lane to a signed 16-bit value (the inverse DCT's 16-bit
/// intermediates).
#[inline(always)]
fn wrap16(v: i32x4) -> i32x4 {
    (v << 16) >> 16
}

/// One 1-D inverse DCT (`idct::idct1`) on four lanes.
#[inline(always)]
fn idct1x4(x0: i32x4, x1: i32x4, x2: i32x4, x3: i32x4) -> [i32x4; 4] {
    let mul_cos = |x: i32x4| x + ((x * i32x4::splat(20091)) >> 16);
    let mul_sin = |x: i32x4| (x * i32x4::splat(35468)) >> 16;
    let a = x0 + x2;
    let b = x0 - x2;
    let c = mul_sin(x1) - mul_cos(x3);
    let d = mul_cos(x1) + mul_sin(x3);
    [a + d, b + c, b - c, a - d]
}

/// `idct::idct_add` with the columns, then the rows, as lanes: the same
/// 16-bit intermediates and rounding.
#[inline(always)]
pub(crate) fn idct_add(coeffs: &[i16; 16], buf: &mut [u8], pos: usize, stride: usize) {
    let row = |r: usize| {
        i32x4::new([
            coeffs[r * 4] as i32,
            coeffs[r * 4 + 1] as i32,
            coeffs[r * 4 + 2] as i32,
            coeffs[r * 4 + 3] as i32,
        ])
    };
    // Columns: lane c holds column c, so rows are the 1-D inputs.
    let v = idct1x4(row(0), row(1), row(2), row(3)).map(wrap16);
    // v[r], lane c: the column pass's output at row r, column c. The row
    // pass needs each row's four values as inputs: transpose.
    let [y0, y1, y2, y3] = i32x4::transpose(v);
    let w = idct1x4(y0, y1, y2, y3);
    // w[c], lane r: the result at row r, column c, before the final shift.
    let [o0, o1, o2, o3] = i32x4::transpose(w);
    for (r, o) in [o0, o1, o2, o3].iter().enumerate() {
        let res = wrap16((*o + i32x4::splat(4)) >> 3).to_array();
        let px = &mut buf[pos + r * stride..pos + r * stride + 4];
        for (x, &r) in px.iter_mut().zip(&res) {
            *x = (*x as i32 + r).clamp(0, 255) as u8;
        }
    }
}

/// The plain quantizer (`vp8::quantize_plain`) on four coefficients at a
/// time: the same reciprocal multiply (32 x 32 bits, the high half kept),
/// clamp and sign. `out` starts zeroed; returns the mask of non-zero scan
/// positions.
#[inline(always)]
pub(crate) fn quantize_plain(co: &[i32; 16], first: usize, q: [i32; 2], ac_bias: i32, out: &mut [i16; 16]) -> u32 {
    use crate::consts::UNZIGZAG;
    use crate::transform::{MAX_LEVEL, RECIPROCALS};
    let ac = (q[1] * ac_bias) as u32;
    let rac = RECIPROCALS[q[1] as usize] as u32;
    let rdc = RECIPROCALS[q[0] as usize] as u32;
    let max = u32x4::splat(MAX_LEVEL as u32);
    for k in 0..4 {
        let c = [co[k * 4], co[k * 4 + 1], co[k * 4 + 2], co[k * 4 + 3]];
        let a = i32x4::new(c).unsigned_abs();
        let (bias, recip) = if k == 0 {
            (
                u32x4::new([(q[0] * 128) as u32, ac, ac, ac]),
                u32x4::new([rdc, rac, rac, rac]),
            )
        } else {
            (u32x4::splat(ac), u32x4::splat(rac))
        };
        let l = ((a << 8_u32) + bias).mul_keep_high(recip).min(max).to_array();
        for ((o, &cj), &lj) in out[k * 4..k * 4 + 4].iter_mut().zip(&c).zip(&l) {
            let s = cj >> 31;
            *o = (((lj as i32) ^ s) - s) as i16;
        }
    }
    if first > 0 {
        out[0] = 0;
    }
    let mut mask = 0u32;
    for (i, &o) in out.iter().enumerate() {
        mask |= ((o != 0) as u32) << UNZIGZAG[i];
    }
    mask
}

/// The sum of squared differences of `a` and `b` (equal lengths), sixteen
/// samples at a time: the same integer sum as `vp8::sse_scalar`.
#[inline(always)]
pub(crate) fn sse(a: &[u8], b: &[u8]) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = i32x4::splat(0);
    let mut ca = a.chunks_exact(16);
    let mut cb = b.chunks_exact(16);
    for (x, y) in (&mut ca).zip(&mut cb) {
        let x = u8x16::new(x.try_into().expect("16 bytes"));
        let y = u8x16::new(y.try_into().expect("16 bytes"));
        let lo = i16x8::from_u8x16_low(x) - i16x8::from_u8x16_low(y);
        let hi = i16x8::from_u8x16_high(x) - i16x8::from_u8x16_high(y);
        acc += lo.dot(lo) + hi.dot(hi);
    }
    // An 8-byte rest (chroma rows) as one widened vector.
    let (mut ra, mut rb) = (ca.remainder(), cb.remainder());
    if ra.len() >= 8 {
        let d = load8(ra, 0) - load8(rb, 0);
        acc += d.dot(d);
        (ra, rb) = (&ra[8..], &rb[8..]);
    }
    let tail: u32 = ra
        .iter()
        .zip(rb)
        .map(|(&x, &y)| (x as i32 - y as i32).pow(2) as u32)
        .sum();
    acc.reduce_add() as u32 + tail
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loop_filter::normal_edge_scalar;

    #[test]
    fn the_vector_filter_equals_the_scalar_one() {
        let mut seed = 77u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let stride = 40;
        for case in 0..40_000 {
            // Flat-ish pictures with steps, so every branch is taken; some
            // fully random.
            let base = (rnd() % 256) as i32;
            let spread = [2, 6, 20, 255][case % 4];
            let mut buf: Vec<u8> = (0..stride * 40)
                .map(|_| (base + (rnd() % (2 * spread + 1)) as i32 - spread as i32).clamp(0, 255) as u8)
                .collect();
            if case % 3 == 0 {
                for (k, px) in buf.iter_mut().enumerate() {
                    if k % stride >= 20 {
                        *px = px.saturating_add((rnd() % 40) as u8);
                    }
                }
            }
            let level = (rnd() % 64) as u8;
            let sharpness = (rnd() % 8) as u8;
            let p = EdgeParams::new(level.max(1), sharpness);
            let mb_edge = rnd() % 2 == 0;
            let len = if rnd() % 2 == 0 { 16 } else { 8 };
            let (across, along) = if rnd() % 2 == 0 { (1, stride) } else { (stride, 1) };
            let pos = 20 * stride + 20;
            let mut want = buf.clone();
            normal_edge_scalar(&mut want, pos, across, along, len, &p, mb_edge);
            normal_edge(&mut buf, pos, across, along, len, &p, mb_edge);
            assert_eq!(
                buf, want,
                "case {case}: level {level} sharpness {sharpness} mb {mb_edge} len {len} across {across}"
            );
        }
    }

    #[test]
    fn the_vector_transforms_equal_the_scalar_ones() {
        let mut seed = 99u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for i in 0..100_000 {
            // Residuals over the full range, and some flat or extreme blocks.
            let src: [i32; 16] = std::array::from_fn(|_| match i % 4 {
                0 => (rnd() % 511) as i32 - 255,
                1 => [-255, 255][(rnd() & 1) as usize],
                2 => (rnd() % 21) as i32 - 10,
                _ => 0,
            });
            let (mut a, mut b) = ([0; 16], [0; 16]);
            crate::transform::fdct4x4_scalar(&src, &mut a);
            fdct4x4(&src, &mut b);
            assert_eq!(a, b, "fdct of {src:?}");
            // Dequantized coefficients, including values past the 16-bit
            // intermediates' comfortable range.
            let co: [i16; 16] = std::array::from_fn(|_| match i % 3 {
                0 => (rnd() % 4096) as i16 - 2048,
                1 => rnd() as i16,
                _ => (rnd() % 64) as i16 - 32,
            });
            let base: Vec<u8> = (0..4 * 7).map(|_| rnd() as u8).collect();
            let (mut p, mut q) = (base.clone(), base.clone());
            crate::idct::idct_add_scalar(&co, &mut p, 2, 7);
            idct_add(&co, &mut q, 2, 7);
            assert_eq!(p, q, "idct_add of {co:?}");
        }
    }

    #[test]
    fn the_vector_quantizer_equals_the_scalar_one() {
        let mut seed = 5u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for i in 0..200_000 {
            let co: [i32; 16] = std::array::from_fn(|_| match i % 4 {
                0 => (rnd() % 4096) as i32 - 2048,
                1 => (rnd() % 65536) as i32 - 32768,
                2 => (rnd() % 64) as i32 - 32,
                _ => [-1_000_000, 1_000_000, 0][(rnd() % 3) as usize],
            });
            let q = [4 + (rnd() % 300) as i32, 4 + (rnd() % 300) as i32];
            let bias = (rnd() % 129) as i32;
            let first = (i & 1) as usize;
            let (mut a, mut b) = ([0i16; 16], [0i16; 16]);
            let ma = crate::vp8::quantize_plain_scalar(&co, first, q, bias, &mut a);
            let mb = quantize_plain(&co, first, q, bias, &mut b);
            assert_eq!((a, ma), (b, mb), "quantize {co:?} q {q:?} bias {bias} first {first}");
        }
    }

    #[test]
    fn the_vector_sse_equals_the_scalar_one() {
        let mut seed = 31u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for len in [0usize, 4, 8, 15, 16, 17, 31, 64, 256, 1000] {
            for i in 0..200 {
                let a: Vec<u8> = (0..len).map(|_| if i % 3 == 0 { 255 } else { rnd() as u8 }).collect();
                let b: Vec<u8> = (0..len).map(|_| if i % 3 == 0 { 0 } else { rnd() as u8 }).collect();
                assert_eq!(sse(&a, &b), crate::vp8::sse_scalar(&a, &b), "len {len}");
            }
        }
    }
}
