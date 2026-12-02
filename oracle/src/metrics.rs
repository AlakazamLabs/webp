//! Quality metrics and the Bjontegaard rate difference.

/// PSNR over R, G and B.
pub fn psnr_rgb(a: &[u8], b: &[u8]) -> f64 {
    let err: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x as i64 - y as i64).pow(2) as u64)
        .sum();
    if err == 0 {
        return 99.0;
    }
    10.0 * (255.0f64 * 255.0 * a.len() as f64 / err as f64).log10()
}

fn luma(rgb: &[u8]) -> Vec<f32> {
    rgb.chunks_exact(3)
        .map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32)
        .collect()
}

/// Separable Gaussian blur (sigma 1.5, 11 taps), edges clamped.
fn blur(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let k: Vec<f32> = (-5i32..=5)
        .map(|i| (-(i * i) as f32 / (2.0 * 1.5 * 1.5)).exp())
        .collect();
    let sum: f32 = k.iter().sum();
    let k: Vec<f32> = k.iter().map(|v| v / sum).collect();
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for (i, kv) in k.iter().enumerate() {
                let xx = (x as i32 + i as i32 - 5).clamp(0, w as i32 - 1) as usize;
                s += kv * src[y * w + xx];
            }
            tmp[y * w + x] = s;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for (i, kv) in k.iter().enumerate() {
                let yy = (y as i32 + i as i32 - 5).clamp(0, h as i32 - 1) as usize;
                s += kv * tmp[yy * w + x];
            }
            out[y * w + x] = s;
        }
    }
    out
}

/// SSIM on luma (Gaussian window, the usual constants).
pub fn ssim_luma(a: &[u8], b: &[u8], w: usize, h: usize) -> f64 {
    ssim_plane(&luma(a), &luma(b), w, h)
}

/// SSIM of one 8-bit plane given as samples (Gaussian window, the usual
/// constants).
pub fn ssim_plane(x: &[f32], y: &[f32], w: usize, h: usize) -> f64 {
    let (x, y) = (x.to_vec(), y.to_vec());
    let xx: Vec<f32> = x.iter().map(|v| v * v).collect();
    let yy: Vec<f32> = y.iter().map(|v| v * v).collect();
    let xy: Vec<f32> = x.iter().zip(&y).map(|(p, q)| p * q).collect();
    let (mx, my) = (blur(&x, w, h), blur(&y, w, h));
    let (sxx, syy, sxy) = (blur(&xx, w, h), blur(&yy, w, h), blur(&xy, w, h));
    let c1 = (0.01f64 * 255.0).powi(2);
    let c2 = (0.03f64 * 255.0).powi(2);
    let mut total = 0f64;
    for i in 0..w * h {
        let (mx, my) = (mx[i] as f64, my[i] as f64);
        let vx = sxx[i] as f64 - mx * mx;
        let vy = syy[i] as f64 - my * my;
        let cxy = sxy[i] as f64 - mx * my;
        total += ((2.0 * mx * my + c1) * (2.0 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2));
    }
    total / (w * h) as f64
}

/// Multi-scale SSIM on luma (Wang, Simoncelli and Bovik 2003): five
/// scales, each halving the picture by 2x2 averaging, with the published
/// weights; the contrast-structure term at every scale and the luminance
/// term at the last. A held-out metric: reported, never tuned to.
pub fn ms_ssim_luma(a: &[u8], b: &[u8], w: usize, h: usize) -> f64 {
    const WEIGHTS: [f64; 5] = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];
    let c1 = (0.01f64 * 255.0).powi(2);
    let c2 = (0.03f64 * 255.0).powi(2);
    let (mut x, mut y, mut w, mut h) = (luma(a), luma(b), w, h);
    let mut result = 1f64;
    for (scale, &wt) in WEIGHTS.iter().enumerate() {
        let xx: Vec<f32> = x.iter().map(|v| v * v).collect();
        let yy: Vec<f32> = y.iter().map(|v| v * v).collect();
        let xy: Vec<f32> = x.iter().zip(&y).map(|(p, q)| p * q).collect();
        let (mx, my) = (blur(&x, w, h), blur(&y, w, h));
        let (sxx, syy, sxy) = (blur(&xx, w, h), blur(&yy, w, h), blur(&xy, w, h));
        let (mut cs, mut l) = (0f64, 0f64);
        for i in 0..w * h {
            let (mx, my) = (mx[i] as f64, my[i] as f64);
            let vx = sxx[i] as f64 - mx * mx;
            let vy = syy[i] as f64 - my * my;
            let cxy = sxy[i] as f64 - mx * my;
            cs += (2.0 * cxy + c2) / (vx + vy + c2);
            l += (2.0 * mx * my + c1) / (mx * mx + my * my + c1);
        }
        let n = (w * h) as f64;
        let term = if scale == 4 { (l / n) * (cs / n) } else { cs / n };
        result *= term.max(1e-6).powf(wt);
        if scale < 4 {
            let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
            let half = |s: &[f32]| -> Vec<f32> {
                let mut o = vec![0f32; nw * nh];
                for yy in 0..nh {
                    for xx in 0..nw {
                        let (x0, y0) = ((2 * xx).min(w - 1), (2 * yy).min(h - 1));
                        let (x1, y1) = ((2 * xx + 1).min(w - 1), (2 * yy + 1).min(h - 1));
                        o[yy * nw + xx] = (s[y0 * w + x0] + s[y0 * w + x1] + s[y1 * w + x0] + s[y1 * w + x1]) / 4.0;
                    }
                }
                o
            };
            x = half(&x);
            y = half(&y);
            w = nw;
            h = nh;
        }
    }
    result
}

/// SSIMULACRA2 from the `ssimulacra2` crate.
pub fn ssimulacra2(a: &[u8], b: &[u8], w: usize, h: usize) -> f64 {
    use ssimulacra2::{ColorPrimaries, Rgb, TransferCharacteristic};
    let conv = |p: &[u8]| -> Vec<[f32; 3]> {
        p.chunks_exact(3)
            .map(|c| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0])
            .collect()
    };
    let sa = Rgb::new(conv(a), w, h, TransferCharacteristic::SRGB, ColorPrimaries::BT709).expect("rgb");
    let sb = Rgb::new(conv(b), w, h, TransferCharacteristic::SRGB, ColorPrimaries::BT709).expect("rgb");
    ssimulacra2::compute_frame_ssimulacra2(sa, sb).expect("ssimulacra2")
}

/// Least-squares cubic fit y = c0 + c1 x + c2 x^2 + c3 x^3.
fn cubic_fit(x: &[f64], y: &[f64]) -> [f64; 4] {
    let mut m = [[0f64; 5]; 4];
    for (&xi, &yi) in x.iter().zip(y) {
        let pw = [1.0, xi, xi * xi, xi * xi * xi];
        for r in 0..4 {
            for c in 0..4 {
                m[r][c] += pw[r] * pw[c];
            }
            m[r][4] += pw[r] * yi;
        }
    }
    for col in 0..4 {
        let piv = (col..4)
            .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
            .expect("rows");
        m.swap(col, piv);
        let d = m[col][col];
        for c in col..5 {
            m[col][c] /= d;
        }
        for r in 0..4 {
            if r != col {
                let f = m[r][col];
                for c in col..5 {
                    m[r][c] -= f * m[col][c];
                }
            }
        }
    }
    [m[0][4], m[1][4], m[2][4], m[3][4]]
}

fn integral(c: &[f64; 4], a: f64, b: f64) -> f64 {
    let f = |x: f64| c[0] * x + c[1] * x * x / 2.0 + c[2] * x.powi(3) / 3.0 + c[3] * x.powi(4) / 4.0;
    f(b) - f(a)
}

/// The Bjontegaard rate difference of `test` against `anchor` in percent:
/// log-rate fitted as a cubic of the metric, averaged over the metric range
/// both cover. `None` without overlap or with fewer than four points.
pub fn bd_rate(anchor_rate: &[f64], anchor_metric: &[f64], test_rate: &[f64], test_metric: &[f64]) -> Option<f64> {
    if anchor_rate.len() < 4 || test_rate.len() < 4 {
        return None;
    }
    let la: Vec<f64> = anchor_rate.iter().map(|r| r.ln()).collect();
    let lt: Vec<f64> = test_rate.iter().map(|r| r.ln()).collect();
    let ca = cubic_fit(anchor_metric, &la);
    let ct = cubic_fit(test_metric, &lt);
    let min = |v: &[f64]| v.iter().cloned().fold(f64::MAX, f64::min);
    let max = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max);
    let lo = min(anchor_metric).max(min(test_metric));
    let hi = max(anchor_metric).min(max(test_metric));
    if !(hi > lo) {
        return None;
    }
    let avg = (integral(&ct, lo, hi) - integral(&ca, lo, hi)) / (hi - lo);
    Some((avg.exp() - 1.0) * 100.0)
}

/// A monotone piecewise cubic Hermite interpolant (Fritsch-Carlson) of
/// `y` against `x` (x strictly increasing), evaluated at `t`.
fn pchip(x: &[f64], y: &[f64], t: f64) -> f64 {
    let n = x.len();
    let h: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let d: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
    let mut m = vec![0f64; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..n - 1 {
        if d[i - 1] * d[i] > 0.0 {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
        }
    }
    let k = (0..n - 1).find(|&i| t <= x[i + 1]).unwrap_or(n - 2);
    let s = (t - x[k]) / h[k];
    let (h00, h10, h01, h11) = (
        2.0 * s.powi(3) - 3.0 * s * s + 1.0,
        s.powi(3) - 2.0 * s * s + s,
        -2.0 * s.powi(3) + 3.0 * s * s,
        s.powi(3) - s * s,
    );
    h00 * y[k] + h10 * h[k] * m[k] + h01 * y[k + 1] + h11 * h[k] * m[k + 1]
}

/// [`bd_rate`] with PCHIP interpolation of log-rate against the metric
/// instead of a cubic fit (the check column). Points are sorted by metric;
/// `None` without overlap, with fewer than two points, or with a metric
/// that repeats.
pub fn bd_rate_pchip(
    anchor_rate: &[f64],
    anchor_metric: &[f64],
    test_rate: &[f64],
    test_metric: &[f64],
) -> Option<f64> {
    let prep = |r: &[f64], m: &[f64]| -> Option<(Vec<f64>, Vec<f64>)> {
        let mut v: Vec<(f64, f64)> = m.iter().zip(r).map(|(&m, &r)| (m, r.ln())).collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        if v.len() < 2 || v.windows(2).any(|w| w[1].0 <= w[0].0) {
            return None;
        }
        Some(v.into_iter().unzip())
    };
    let (ma, la) = prep(anchor_rate, anchor_metric)?;
    let (mt, lt) = prep(test_rate, test_metric)?;
    let lo = ma[0].max(mt[0]);
    let hi = ma[ma.len() - 1].min(mt[mt.len() - 1]);
    if !(hi > lo) {
        return None;
    }
    // Simpson's rule on 1000 intervals.
    let n = 1000;
    let step = (hi - lo) / n as f64;
    let mut sum = 0.0;
    for i in 0..=n {
        let t = lo + i as f64 * step;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * (pchip(&mt, &lt, t) - pchip(&ma, &la, t));
    }
    let avg = sum * step / 3.0 / (hi - lo);
    Some((avg.exp() - 1.0) * 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_the_rate_is_minus_fifty_percent() {
        let m = [30.0, 33.0, 36.0, 39.0, 42.0];
        let a: Vec<f64> = m.iter().map(|x: &f64| (x / 6.0).exp()).collect();
        let t: Vec<f64> = a.iter().map(|r| r / 2.0).collect();
        let bd = bd_rate(&a, &m, &t, &m).expect("overlap");
        assert!((bd + 50.0).abs() < 1e-6, "{bd}");
        let bd = bd_rate_pchip(&a, &m, &t, &m).expect("overlap");
        assert!((bd + 50.0).abs() < 1e-6, "{bd}");
    }
}
