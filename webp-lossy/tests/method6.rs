//! Methods 5 and 6 produce the same output (since 0.2.0, method 6 runs
//! method 5's path until a slower search is shown to beat it). Any future divergence needs a deliberate new verdict against
//! method 5, and this test changed with it.

use webp_lossy::{Config, Encoder, Picture};

/// A deterministic test picture: gradients, edges and noise, with an alpha
/// ramp when `alpha` is set.
fn picture(w: u32, h: u32, seed: u32, alpha: bool) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for py in 0..h {
        for px in 0..w {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let noise = x & 31;
            let edge = if (px / 7 + py / 5) % 2 == 0 { 60 } else { 0 };
            let r = ((px * 255 / w.max(1)) + noise + edge).min(255) as u8;
            let g = ((py * 255 / h.max(1)) + noise / 2).min(255) as u8;
            let b = (((px + py) * 3 + seed) % 256) as u8;
            let a = if alpha {
                ((px + py * 2) * 255 / (w + 2 * h)).min(255) as u8
            } else {
                255
            };
            out.extend_from_slice(&[r, g, b, a]);
        }
    }
    out
}

fn encode(c: &Config, w: u32, h: u32, data: &[u8]) -> Vec<u8> {
    Encoder::new(*c)
        .encode(Picture::Rgba {
            width: w,
            height: h,
            data,
        })
        .expect("encode")
        .data
}

#[test]
fn methods_5_and_6_give_identical_files() {
    let sizes: &[(u32, u32)] = &[
        (1, 1),
        (2, 3),
        (15, 17),
        (16, 16),
        (33, 9),
        (100, 75),
        (257, 130),
        (640, 480),
    ];
    let mut n = 0;
    for (i, &(w, h)) in sizes.iter().enumerate() {
        for &quality in &[0.0f32, 30.0, 75.0, 95.0, 100.0] {
            if w * h > 100 * 100 && quality != 75.0 {
                continue;
            }
            for &(segments, simple, sharp, sns) in &[(4u8, false, 0u8, 50u8), (1, true, 3, 0), (3, false, 7, 100)] {
                for alpha in [false, true] {
                    let data = picture(w, h, i as u32 * 31 + segments as u32, alpha);
                    let mut c = Config::new(quality);
                    c.segments = segments;
                    c.simple_filter = simple;
                    c.filter_sharpness = sharp;
                    c.sns_strength = sns;
                    let m5 = encode(&c.with_method(5), w, h, &data);
                    let m6 = encode(&c.with_method(6), w, h, &data);
                    assert!(
                        m5 == m6,
                        "{w}x{h} q{quality} s{segments} simple {simple} sharp {sharp} sns {sns} alpha {alpha}"
                    );
                    n += 1;
                }
            }
        }
    }
    // A target size, which searches the quantizer.
    let data = picture(100, 75, 7, false);
    let mut c = Config::new(75.0);
    c.target_size = Some(2000);
    assert!(encode(&c.with_method(5), 100, 75, &data) == encode(&c.with_method(6), 100, 75, &data));
    assert_eq!(n, 5 * 6 * 3 * 2 + 2 * 3 * 2);
}
