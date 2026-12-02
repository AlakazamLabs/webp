# Changelog

## 0.2.0

Faster encoding at every method. Output bytes change at methods 2 to 6, so
this is 0.2.0. The README's "Measured against cwebp" section has this
release's speed and file sizes against cwebp 1.5.0 at every method.

Compatibility with 0.1.0:
- The public API is unchanged: no item was removed, renamed or changed in
  type, and `Config`'s fields and their ranges are the same.
- Output bytes change at methods 2 to 6 (methods 0 and 1 give the same
  bytes as 0.1.0). Files stay valid WebP; sizes at a given quality move.
- Method 6 now gives the same output as method 5.
- The minimum Rust version stays 1.80.1, with and without the new `simd`
  feature.

Speed against 0.1.0 (Intel Xeon E-2236, one thread, turbo off; Kodak and
CLIC at quality 75, the same settings in both versions; methods 0 and 1
give the same bytes as 0.1.0, methods 2 to 6 slightly different ones, see
Changed): the default build is faster at every method, 1.7-1.8x at method
0, 1.5x at 1, 1.8x at 2, 1.4x at 3, 1.8x at 4, 2.7-2.9x at 5 and 3.9-4.4x
at 6. With the new `simd` feature it is 1.7-5.2x as fast as 0.1.0.

Speed against cwebp 1.5.0 (same machine and quality; details in the
README): with the `simd` feature, method 1 makes files about the size of
`cwebp -m 4`'s (by SSIMULACRA2) in 0.8-0.9x its time, and methods 2 to 5
make files 3-5% smaller in 1.1-5.7x its time. Without `simd` (the default
build), encoding takes 1.1-1.2x as long as with it at methods 0, 1, 5 and
6, and 1.4-1.5x as long at methods 2 to 4; method 1 is then about as fast
as `cwebp -m 4`.

Changed:
- Method 5 is much faster at equal quality: methods 4 and 5 fit their
  token probabilities with a cheap statistics pass and then code once.
- Method 6 is now the same as method 5 (byte-identical output). Methods 5
  and 6 currently produce the same output; 6 is kept for compatibility and
  may get its own, slower search later. `method` still accepts 0 to 6.
- The trellis search stops shortly after the last coefficient of at least
  half a quantizer step (methods 3 and up).
- The trellis weights each coefficient's squared error by its scan
  position, so it smooths less: smaller files at equal PSNR and
  SSIMULACRA2 at methods 3 to 6 (against the trellis without the weight,
  Kodak / CLIC: method 4 PSNR −0.66% / −0.76%, SSIMULACRA2 −1.74% /
  −1.52%, SSIM −0.05% / −0.02%), and method 4 now gives smaller files than
  methods 2 and 3 on every metric. The weight alone costs methods 4 and 6
  about 2% and 8% in time; the speed figures above include it.
- Method 2 picks its loop-filter levels by measuring every third
  macroblock row instead of every row: about 1.38x faster at method 2,
  with files under 0.15% larger at equal quality on Kodak and CLIC (PSNR,
  SSIM, SSIMULACRA2; no image more than about 1% larger). Methods 3 and up
  still measure every row.
- On CLIC-like photographs, method 3 doesn't yet give smaller files than
  method 2 by SSIMULACRA2 (+0.5%); it does by PSNR and SSIM.

Added:
- An optional `simd` feature (off by default; the default build has no
  dependencies): the loop filter, the forward and inverse transforms, the
  plain quantizer and the squared-error sums in vectors through `wide`
  (SSE2 on x86-64, NEON on aarch64). Output is byte-identical with and
  without it.

Faster, with identical output:
- `encode_rgb`, `encode_rgba`, `encode_yuv420`, animation frames and
  target-size searches no longer build the decoder's picture they discard.
- Token costs are precomputed per band, context and level, and their
  tables are built at compile time.
- Branch-free rounding in the forward transforms.
- The bool encoder renormalises by whole shifts.
- The quantizers report where a block's last non-zero level is.
- The best few subblock modes are picked without a sort.
- RGB to 4:2:0 conversion by rows (method 0 about 5% faster).
- The bool encoder writes whole bytes and keeps a carry until its byte is
  written (method 0 about 8% faster).

## 0.1.0

First release.

- Lossy WebP from RGBA, RGB or Y'CbCr 4:2:0 input, 1x1 to 16383x16383.
- Quality 0 to 100, method 0 to 6, target file size or target PSNR.
- Rate-distortion mode decision, trellis quantization, up to four
  segments with spatial noise shaping, loop-filter level search, fitted
  token probabilities.
- Alpha (raw; filtered and compressed with the `vp8l` feature), ICC, Exif
  and XMP metadata.
- Animation: changed-rectangle frames, merged repeats; lossy frames, and
  lossless or smaller-of-both frames with the `vp8l` feature.
- `Encoder::encode` returns the decoder's picture, its PSNR and the
  quantizer.
