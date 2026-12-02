# webp-lossy

A lossy and animated WebP encoder in pure, safe Rust (`#![forbid(unsafe_code)]`).
It writes standard WebP files (RFC 9649): VP8 key frames (RFC 6386) with
rate-distortion optimisation, an optional alpha channel, ICC, Exif and XMP
metadata, and animations. No dependencies by default.

```rust
use webp_lossy::{Config, Encoder};

fn to_webp(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, webp_lossy::EncodeError> {
    let mut config = Config::new(80.0); // quality 0 to 100
    config.method = 4; // 0 (fastest) to 6 (smallest)
    Encoder::new(config).encode_rgba(width, height, rgba)
}

let rgba = vec![200u8; 64 * 48 * 4];
let webp = to_webp(64, 48, &rgba)?;
assert_eq!(&webp[8..12], b"WEBP");
# Ok::<(), webp_lossy::EncodeError>(())
```

Animations take one full RGBA canvas per frame with its timestamp:

```rust
use webp_lossy::{AnimationConfig, AnimationEncoder, Config};

let mut anim = AnimationEncoder::new(32, 32, Config::new(75.0), AnimationConfig::default())?;
for i in 0..3u32 {
    let frame = vec![(i * 80) as u8; 32 * 32 * 4];
    anim.add_frame(&frame, i * 100)?; // milliseconds
}
let webp = anim.finish()?;
# Ok::<(), webp_lossy::EncodeError>(())
```

`examples/image_crate.rs` encodes anything the `image` crate reads.

## What it does

- **Input:** 8-bit RGBA, RGB, or Y'CbCr 4:2:0 (Rec. 601, studio range),
  any size from 1x1 to 16383x16383.
- **Settings (`Config`):** quality 0 to 100 (calibrated to give about the
  file size cwebp gives at the same number), method 0 to 6 (methods 5 and
  6 currently produce the same output; 6 is kept for compatibility and may
  get its own, slower search later; on CLIC-like photographs, method 3
  doesn't yet give smaller files than method 2 by SSIMULACRA2), a target file
  size or a target PSNR (searched over the quantizer), up to 4 segments,
  spatial noise shaping, loop-filter level and sharpness, the simple
  filter, and alpha quality.
- **Encoder:** rate-distortion choice of the luma, subblock and chroma
  modes; trellis quantization (method 3 and up); segments with their own
  quantizer and filter level; a search for the filter levels; token
  probabilities fitted to the picture, in up to three passes.
- **Alpha:** the ALPH chunk, stored raw, or with the `vp8l` feature
  filtered and compressed. Invisible (fully transparent) pixels get colours
  that are cheaper to code, unless `exact` is set.
- **Metadata:** ICC, Exif and XMP chunks, passed through.
- **Animation:** ANIM and ANMF chunks; only the rectangle that changed is
  encoded, and repeated frames are merged. Lossy frames, or with the `vp8l`
  feature lossless frames or the smaller of the two.
- `Encoder::encode` also returns the picture a decoder will make of the
  file (4:2:0), its PSNR and the quantizer used.

**Not included:** decoding (see `image-webp`), a lossless encoder of its
own, threads.

Errors, never panics: a zero or oversized dimension, a pixel buffer of the
wrong length, an out-of-range setting or an out-of-order animation frame is
an `EncodeError`.

## Features

| Feature | What it turns on |
|---|---|
| `vp8l` (optional, off by default) | Compressed alpha, and lossless animation frames (`FrameKind`), through the `image-webp` crate's lossless encoder. |
| `simd` (optional, off by default) | Vector kernels (SSE2 on x86-64, NEON on aarch64) through the `wide` crate. The output is byte-identical with or without it. |

## How it is checked

- **Quality and speed, measured:** against libwebp's `cwebp` at every
  method; see [Measured against cwebp](#measured-against-cwebp) below.
  Animation (8 clips of 24 frames, 320x240, qualities 35 to 85): -7.1%
  (PSNR) against `img2webp -lossy -m 4`. Compressed alpha (`vp8l`) is
  about twice the size of cwebp's (the lossless encoder's), and exact.

- **Valid everywhere:** a corpus of 739 files (every method and setting,
  sizes from 1x1, alpha, metadata, animations) decodes in libwebp's
  `dwebp` (also incrementally) to exactly the encoder's own reconstruction,
  in `image-webp` to exactly dwebp's pixels, and in Chromium 131 (WebCodecs)
  to exactly libwebp's pixels; `webpinfo` finds no problem in any file.
- **Fuzzed:** with cargo-fuzz on three targets (pictures of 1 to 48
  pixels a side with every setting, the target searches, and animations
  with fuzzed timestamps); a finding becomes a test in
  `tests/edge_cases.rs`. `#![forbid(unsafe_code)]`, and every size is
  checked before anything is allocated.

## Measured against cwebp

Measured on an Intel Xeon E-2236, one thread, turbo off; webp-lossy 0.2.0
(SIMD build) vs cwebp 1.5.0 (encode time only); Kodak (24 images) and CLIC
(2020 professional validation set, 41 images); qualities 20-92 (7 points);
BD-rate = the worse of piecewise-linear and PCHIP.

Without the `simd` feature (the default build), encoding takes 1.1-1.2x
as long at methods 0, 1, 5 and 6 and 1.4-1.5x as long at methods 2 to 4
(q75, same output); m1 is then about as fast as cwebp -m 4 (0.95x on
Kodak, 1.01x on CLIC).

PSNR is measured on the RGB picture. SSIM is the SSIM of the Y, U and V
planes of the Rec. 601 4:2:0 picture, weighted 6:1:1. Both encoders' files
are decoded by `dwebp`. Each BD-rate is the mean over the images.

Each method of this crate against `cwebp -m 4` (other options at their
defaults):

**Kodak**

| method | BD-rate vs cwebp -m 4: PSNR / SSIM / SSIMULACRA2 | time vs cwebp -m 4 at equal SSIMULACRA2 (q50 / q75 / q90) | closest cwebp method by SSIMULACRA2 file size (its BD vs -m 4) | our time / that method's time (q75) |
|---|---|---|---|---|
| 0 | +16.5 / +15.5 / +10.5% | 0.37x / 0.38x / 0.45x | -m 1 (+13.6%) | 1.34x |
| 1 | +6.0 / +4.5 / -0.1% | 0.82x / 0.82x / 0.87x | -m 4 (+0.0%) | 0.82x |
| 2 | +0.3 / -0.4 / -2.8% | 1.12x / 1.11x / 1.12x | -m 5 (-3.1%) | 0.98x |
| 3 | -1.3 / -1.9 / -2.9% | 1.98x / 1.99x / 2.09x | -m 5 (-3.1%) | 1.75x |
| 4 | -2.7 / -3.0 / -3.6% | 2.91x / 2.90x / 2.97x | -m 5 (-3.1%) | 2.54x |
| 5 | -3.7 / -4.1 / -4.2% | 5.39x / 5.71x / 6.50x | -m 5 (-3.1%) | 5.01x |
| 6 | -3.7 / -4.1 / -4.2% | 5.39x / 5.70x / 6.49x | -m 5 (-3.1%) | 5.00x |

**CLIC**

| method | BD-rate vs cwebp -m 4: PSNR / SSIM / SSIMULACRA2 | time vs cwebp -m 4 at equal SSIMULACRA2 (q50 / q75 / q90) | closest cwebp method by SSIMULACRA2 file size (its BD vs -m 4) | our time / that method's time (q75) |
|---|---|---|---|---|
| 0 | +19.7 / +17.5 / +10.3% | 0.39x / 0.40x / 0.45x | -m 1 (+13.5%) | 1.52x |
| 1 | +8.4 / +5.1 / -1.6% | 0.86x / 0.86x / 0.89x | -m 5 (-2.6%) | 0.76x |
| 2 | +2.1 / -0.8 / -4.3% | 1.20x / 1.19x / 1.16x | -m 6 (-5.0%) | 0.57x |
| 3 | +0.8 / -2.7 / -3.2% | 2.04x / 2.04x / 2.11x | -m 5 (-2.6%) | 1.82x |
| 4 | -1.2 / -3.9 / -4.4% | 3.01x / 2.99x / 3.01x | -m 6 (-5.0%) | 1.42x |
| 5 | -2.4 / -5.3 / -5.2% | 5.06x / 5.32x / 6.18x | -m 6 (-5.0%) | 2.53x |
| 6 | -2.4 / -5.3 / -5.2% | 5.03x / 5.32x / 6.20x | -m 6 (-5.0%) | 2.53x |

Positive BD-rate means bigger files at equal quality. cwebp's own methods
against its `-m 4` (PSNR / SSIM / SSIMULACRA2): Kodak -m 1 +14.3 / +17.9 /
+13.6%, -m 5 +0.4 / +1.4 / -3.1%, -m 6 -2.4 / -0.7 / -5.3%; CLIC -m 1
+15.0 / +19.2 / +13.5%, -m 5 +0.7 / +1.6 / -2.6%, -m 6 -2.5 / -0.7 / -5.0%.

Each method against `cwebp` at the same method number (BD-rate PSNR /
SSIM / SSIMULACRA2; time at the SSIMULACRA2 that `cwebp -m 4` reaches at
q75):

| method | Kodak | time | CLIC | time |
|---|---|---|---|---|
| 0 | -3.7 / -7.4 / -8.3% | 1.74x | -4.1 / -9.0 / -10.7% | 2.03x |
| 1 | -6.4 / -10.8 / -11.4% | 2.86x | -4.8 / -10.9 / -12.7% | 3.23x |
| 2 | -6.9 / -6.4 / -5.6% | 2.83x | -6.5 / -8.7 / -6.9% | 3.18x |
| 3 | -1.3 / -2.0 / -3.0% | 2.00x | +0.8 / -2.8 / -3.5% | 2.05x |
| 4 | -2.7 / -3.0 / -3.6% | 2.90x | -1.2 / -3.9 / -4.4% | 2.99x |
| 5 | -4.1 / -5.3 / -1.3% | 5.01x | -3.1 / -6.5 / -2.6% | 4.73x |
| 6 | -1.4 / -3.4 / +0.9% | 2.32x | +0.1 / -4.5 / -0.2% | 2.53x |

- m0 is this crate's fastest method, at 0.4-0.5x cwebp -m 4's time, with
  files 10-20% larger by all three metrics (Kodak and CLIC). cwebp -m 1,
  the nearest cwebp method by SSIMULACRA2 file size, is faster: m0 takes
  1.3-1.5x its time.
- m1 makes files about the size of cwebp -m 4's (Kodak) to -m 5's (CLIC)
  by SSIMULACRA2, in about 0.8-0.9x the time; by PSNR they are 6-8%
  larger, and by SSIM 4-5% larger.
- m2 makes files 3-4% smaller than cwebp -m 4 by SSIMULACRA2, within 1% by
  SSIM, and 0.3% (Kodak) to 2.1% (CLIC) larger by PSNR, at 1.1-1.2x its
  time.
- m3 to m5 make files 3-5% smaller than cwebp -m 4 by SSIMULACRA2 and 2-5%
  smaller by SSIM, at 2.0-6.5x its time; by PSNR they range from 0.8%
  larger (m3, CLIC) to 3.7% smaller (m5, Kodak).
- At the same method number we make smaller files on most metrics
  (exceptions in the table: m3 and m6 by PSNR on CLIC, m6 by SSIMULACRA2
  on Kodak) and take 1.7-5.0x longer.
- m6 currently gives the same results as m5.

These are single-thread measurements on one machine; results vary by
machine.

**Reproduce** (scripts in the [repository](https://github.com/AlakazamLabs/webp)'s
`ci/` folder):

```sh
# Rate-distortion, ours and cwebp at each method (PSNR, SSIMULACRA2):
SETS="kodak clic" METHODS=0,1,2,3,4,5,6 QUALITIES=20,35,50,65,75,85,92 bash ci/calib-rd.sh
# The same encodes per plane (SSIM 6:1:1):
SETS="kodak clic" METHODS=0,1,2,3,4,5,6 QUALITIES=20,35,50,65,75,85,92 bash ci/frontier-planes.sh
# Encode time, one thread, per set (run each set separately; quiet machine):
SET=kodak METHODS=0,1,2,3,4,5,6 QUALITIES=20,35,50,65,75,85,92 bash ci/calib-time.sh
# The tables:
python3 ci/frontier.py kodak out/calib out/frontier-planes out/calib-time/time.tsv
```

`ci/libwebp-tools.sh` fetches the libwebp 1.5.0 release binaries. The Kodak
images come from r0k.us/graphics/kodak, checked file by file against
`ci/kodak.sha256`; the CLIC set is the
`professional_valid_2020.zip` from data.vision.ee.ethz.ch, checked against
its SHA-256 in `ci/sets.sh`
(`00be38092ade2ab5163b65f7f6523d46c7bca147007f559adbb02c0afc236b7d`).

## MSRV and platforms

Rust 1.80.1 or later (checked with `cargo check` on default and all features; the tests and the example use newer dev-dependencies). Pure Rust with no `unsafe` and no platform code (the optional `simd` feature uses the `wide` crate's portable vector types), so any
target Rust supports.

## Licence

`MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
PROVENANCE.md records how the crate was written.

This is an independent implementation of the WebP format; no patent licence
is granted beyond Apache-2.0's grant for our own contributions.

## Issues and security

Bugs and requests: [open an issue](https://github.com/AlakazamLabs/webp/issues/new?labels=webp-lossy&template=webp-lossy.yml).

Please report vulnerabilities privately, as [SECURITY.md](https://github.com/AlakazamLabs/webp/blob/main/SECURITY.md)
describes; never in a public issue.
