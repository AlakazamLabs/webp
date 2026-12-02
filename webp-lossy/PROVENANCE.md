# Provenance

How this crate was written, recorded so its licensing can be checked. The
crate is `MIT OR Apache-2.0` only: it contains no BSD-3-Clause code.

## Sources used

- **RFC 9649** (WebP), as text: the container (RIFF, VP8, VP8X, ALPH,
  ANIM, ANMF, ICCP, EXIF and XMP chunks), the alpha filters and the canvas
  assembly rules.
- **RFC 6386** (VP8), Sections 1 to 19 and 21 only: the prose, its tables and
  the inline descriptions of the decoding process. **Section 20 (Attachment
  One, the reference decoder source, BSD-3-Clause) was removed from the
  text before it was used and was never read.** The text was downloaded
  from rfc-editor.org and cut at the heading of Section 20 by a script, so
  the attachment was never displayed. The cut-out script is
  `scripts/rfc6386-without-s20.sh` (sha256
  `5764c878f4c7f2aa3efcfb68fb034d3491b1156fc2c8266cd5254175eb56398b`); the
  text it writes has sha256
  `f160b6875f4dc2d4db53865535dec034258becdd8853ae073797c56322706aa6`.
- General literature: the Rec. 601 colour matrix, rate-distortion
  optimisation (Lagrangian mode decision, trellis quantization), k-means
  clustering, the Bjontegaard rate difference.

## Reused from our own vp8-encoder

vp8-encoder (crates/vp8-encoder in the K2 repository) records in its
PROVENANCE.md that its encoder design is its own and that the parts derived
from RFC 6386 Section 20 live in vp8-decoder, which it depends on. Only
vp8-encoder's own files were reused; nothing was taken from vp8-decoder
(its source was not opened for this crate).

| File here | From vp8-encoder | Status there | Change |
|---|---|---|---|
| `src/transform.rs` | `src/transform.rs` | own work (forward DCT and WHT as transposes of the RFC inverses, quantization) | imports point at this crate's tables and inverse transforms |
| `src/tokens.rs` | `src/tokens.rs` | own work (the token writer and counter) | imports point at this crate's constants |
| `src/cost.rs` `bit_cost`, `src/vp8.rs` `fit_probabilities`, `copy_padded`, the frame-tag writing | `src/encoder.rs` | own work | adapted to key frames |

None of these files holds a table of its own. In vp8-encoder they took
their tables from vp8-decoder (whose tables were extracted from Section
20); here they use only this crate's tables, listed below and checked
against the RFC's prose.

## Rewritten from the RFC's prose (parts that vp8-encoder took from vp8-decoder)

| File | Written from |
|---|---|
| `src/bool_encoder.rs` | Section 7 (7.1 to 7.3): the coder's description and its inline encoder and decoder. The test-only decoder follows Section 7.3 too. |
| `src/predict.rs` | Section 12: the edge values (127 above, 129 left), the DC, V, H and TM modes, the ten subblock modes and the above-right rule. |
| `src/idct.rs` | Sections 14.3 and 14.4: the inverse WHT and DCT with 16-bit intermediates. |
| `src/loop_filter.rs` | Section 15: the simple, subblock and macroblock filters, the edge order and the control parameters. |

## Tables

No table comes from vp8-decoder's `tables.rs` or from any file whose
PROVENANCE says Section 20. Every table is transcribed from the RFC's prose
sections, and `scripts/check-tables.py` checks each one, value for value,
against the text with Section 20 cut out (it refuses text that still holds
it):

| Table | Source |
|---|---|
| `DC_QUANT`, `AC_QUANT` | Section 14.1, `dc_qlookup`, `ac_qlookup` |
| `DEFAULT_COEFF_PROBS` | Section 13.5, `default_coeff_probs` |
| `COEFF_UPDATE_PROBS` | Section 13.4, `coeff_update_probs` |
| `KF_BMODE_PROBS` | Section 11.5, `kf_bmode_prob` |
| `KF_YMODE_TREE`, `KF_YMODE_PROBS`, `BMODE_TREE`, the mode numbering | Section 11.2 |
| `UV_MODE_TREE`, `KF_UV_MODE_PROBS` | Section 11.4 |
| `SEGMENT_TREE` | Section 10, `mb_segment_tree` |
| `COEFF_TREE`, `PCAT1` to `PCAT6` | Section 13.2 (`coeff_tree`, `Pcat1` to `Pcat6`) |
| `COEFF_BANDS` | Section 13.3, `coeff_bands` |

The large tables (`src/tables.rs`) are generated from the same text by
`scripts/extract-tables.py`; the others (`src/consts.rs`) were typed from
it. Tests check that the token writer and the cost tables follow
`COEFF_TREE` exactly.

Format facts not tabulated in the prose, confirmed black-box:
- **The zig-zag scan order** (`ZIGZAG`): Section 13 names "a so-called
  zig-zag order" without the table. It is built from the zig-zag definition
  (alternate anti-diagonals, starting right), which the checker rebuilds.
- **Dequantization scaling:** the Y2 and chroma dequantization scaling
  isn't stated in RFC 6386's prose; the values were taken from our own vp8
  code and confirmed against dwebp's output; no code was copied.

dwebp decodes every file of the oracle corpus (qualities 0 to 100, every
method and segment setting) to exactly the encoder's own reconstruction,
which confirms both.

## Our own design

Everything that is an encoder decision: the rate-distortion mode decision
for the luma, subblock and chroma modes; the trellis quantizer; the
segmentation by local activity and the per-segment quantizers (spatial
noise shaping); the loop-filter level search; the token-probability passes;
the quality-to-quantizer mapping; the target-size and target-PSNR searches;
the RGB to 4:2:0 conversion and the treatment of invisible pixels; the
alpha level reduction and filter choice; the animation's changed-rectangle
search; the container writer.

### The speed pass (2026-12)

Each change below is this crate's own design, derived from its own code
and from the general literature on rate-distortion search. No other WebP
encoder's source was opened for it (libwebp, FFmpeg and others were run
only as separate processes, as oracles), and RFC 6386's code listings were
not read.

- Building the decoder's picture only when `Encoder::encode` or a
  target-PSNR probe asks for it.
- Token costs as one load from per-band rows built with the costs.
- Branch-free rounding in the forward DCT and WHT (the sign is taken off,
  the magnitude rounded and the sign put back: the same integers).
- Smaller luma candidate results.
- The bool encoder renormalising by whole shifts: derived from this
  crate's own bit-at-a-time loop. Shifting `bottom` left one bit at a
  time takes a carry whenever bit 31 is set before a shift, so k shifts
  equal one shift by k plus one carry per set bit among the top k bits,
  split where an output byte completes. A test keeps the old loop as the
  reference.
- The cost, reciprocal and extra-bits tables as statics built at compile
  time.
- The whole-block cost walking the token tables while the trellis reads
  the precomputed rows.
- The trellis search stopping after the last coefficient of at least half a
  step (a level below half a step only adds distortion past that point).
- Methods 4 and 5 fitting their token probabilities with a statistics pass
  (method 2's search, no trellis) and then coding once; method 6 mapped to
  method 5.
- The quantizers carrying out a mask of their non-zero levels, so a
  block's cost finds its last non-zero without a search.
- The best few subblock modes chosen by compare-exchange insertion of packed
  keys, in place of a sort.
- The trellis weighting each coefficient's squared error by its scan
  position (a frequency weight, general practice in rate-distortion
  quantization), with a slope tied to the quantizer step; its anchors were
  set from this crate's own measurements.
- The optional `simd` feature's loop filter: the same arithmetic as
  `src/loop_filter.rs` (Section 15), computed on eight edges' worth of
  lanes at once with `wide`'s portable vector types, and checked against
  the scalar filter on random edges.

### Strategy notes on libwebp (the 0.2.0 speed work)

For the 0.2.0 speed work there was one narrow exception to "no other WebP
encoder's source is opened": a separate reader, not the encoder's author,
read libwebp 1.6.0 (the official release archive) and answered nine
questions in prose strategy notes. The notes contain no code, no tables and
no constants, and give numbers in words unless RFC 6386 has them. Before
use, each note was reviewed by a maintainer other than the encoder's author
and confirmed to describe strategy only (no code, tables, identifiers or
tuned constants from libwebp). The encoder's author saw only the reviewed
notes, without file references, and never opened libwebp's source. The
encoder takes no table from libwebp: its tables are RFC 6386's (extracted
by the scripts in `scripts/`) or computed by its own code. The release read was the libwebp 1.6.0 archive from the official WebM project download location, verified against its detached PGP signature (gpg reported a good signature from key 6B0E 6B70 976D E303 EDF2 F601 F9C3 D6BD B823 2B5D, fetched by fingerprint from keyserver.ubuntu.com; the fingerprint was not separately matched against the project's download page). The libwebp
files each note drew on, as the reader recorded them:

- Note 1 (mode decision at methods 2 to 4): Provenance: libwebp-1.6.0/src/enc/quant_enc.c (mode decision, reconstruction, lambda setup), libwebp-1.6.0/src/enc/webp_enc.c (method-to-tool mapping), libwebp-1.6.0/src/enc/frame_enc.c (which rate-distortion level each pass uses), libwebp-1.6.0/src/enc/cost_enc.c (luma and chroma rate functions), libwebp-1.6.0/src/dsp/enc.c (spectral distortion kernel)
- Note 2 (work per macroblock): Provenance: libwebp-1.6.0/src/enc/quant_enc.c (trial loops, reconstruction, trellis use), libwebp-1.6.0/src/enc/analysis_enc.c (analysis pass), libwebp-1.6.0/src/enc/frame_enc.c (pass structure), libwebp-1.6.0/src/enc/webp_enc.c (method-to-tool mapping), libwebp-1.6.0/src/enc/config_enc.c (default segments and passes), libwebp-1.6.0/src/dsp/enc.c (histogram and distortion kernels)
- Note 3 (the trellis): Provenance: libwebp-1.6.0/src/enc/quant_enc.c (trellis, reconstruction, lambdas, mode decision entry), libwebp-1.6.0/src/enc/cost_enc.c and libwebp-1.6.0/src/enc/cost_enc.h (level-cost tables and bit cost), libwebp-1.6.0/src/enc/webp_enc.c (method-to-tool mapping)
- Note 4 (passes): Provenance: libwebp-1.6.0/src/enc/webp_enc.c (top-level order and method-to-tool mapping), libwebp-1.6.0/src/enc/frame_enc.c (statistics pass, final pass, token-buffer pass), libwebp-1.6.0/src/enc/analysis_enc.c (analysis pass), libwebp-1.6.0/src/enc/token_enc.c (token replay), libwebp-1.6.0/src/enc/syntax_enc.c (first-partition writing), libwebp-1.6.0/src/enc/config_enc.c (defaults)
- Note 5 (choosing the loop-filter level): Provenance: libwebp-1.6.0/src/enc/filter_enc.c (strength table, optional per-macroblock search, final adjustment), libwebp-1.6.0/src/enc/quant_enc.c (default strength setup, blocky-macroblock recording), libwebp-1.6.0/src/enc/frame_enc.c (where the filter statistics are gathered and finalised), libwebp-1.6.0/src/enc/config_enc.c and libwebp-1.6.0/src/enc/webp_enc.c (defaults; when the search is enabled)
- Note 6 (a block's rate during decisions): Provenance: libwebp-1.6.0/src/enc/cost_enc.c and libwebp-1.6.0/src/enc/cost_enc.h (level-cost tables, bit cost, block rate functions, mode cost tables), libwebp-1.6.0/src/dsp/cost.c (block rate walk), libwebp-1.6.0/src/enc/frame_enc.c (when tables are refreshed and probabilities finalised), libwebp-1.6.0/src/enc/tree_enc.c (default probabilities), libwebp-1.6.0/src/enc/quant_enc.c (where rate enters decisions)
- Note 7 (vectorised kernels): Provenance: libwebp-1.6.0/src/dsp/enc.c (runtime selection of encoder kernels), libwebp-1.6.0/src/dsp/enc_sse2.c, libwebp-1.6.0/src/dsp/enc_sse41.c, libwebp-1.6.0/src/dsp/enc_neon.c (encoder kernels), libwebp-1.6.0/src/dsp/dec_sse2.c, libwebp-1.6.0/src/dsp/dec_neon.c (loop-filter kernels), libwebp-1.6.0/src/enc/filter_enc.c (where the encoder uses the filter)
- Note 8 (how method 0 writes): Provenance: libwebp-1.6.0/src/enc/frame_enc.c (statistics probe, final pass, coefficient writing), libwebp-1.6.0/src/enc/webp_enc.c (method-to-tool mapping), libwebp-1.6.0/src/enc/syntax_enc.c and libwebp-1.6.0/src/enc/tree_enc.c (first-partition writing), libwebp-1.6.0/src/utils/bit_writer_utils.c (arithmetic coder)
- Note 9 (colour conversion): Provenance: libwebp-1.6.0/src/enc/picture_csp_enc.c (conversion driver, gamma tables, row and 2x2 accumulation), libwebp-1.6.0/src/dsp/yuv.h and libwebp-1.6.0/src/dsp/yuv.c (fixed-point matrix and row converters), libwebp-1.6.0/src/enc/webp_enc.c and libwebp-1.6.0/src/enc/config_enc.c (which conversion runs by default)

## Dependencies

- None by default.
- The optional `simd` feature uses `wide` 0.7.33 (Zlib OR Apache-2.0 OR
  MIT; with `safe_arch` and `bytemuck`, same licences) through its public
  API.
- The optional `vp8l` feature uses the `image-webp` crate (MIT OR
  Apache-2.0) through its public API, to make VP8L streams for compressed
  alpha and lossless animation frames. Its source was not read; the API was
  learnt from the compiler.

## Outside tools used in testing (never as code)

These run only as separate processes or as black-box libraries in the
unpublished `oracle/` tool. Their output is compared; their source was not
opened, and none of it is in this repository.

- libwebp 1.5.0's `cwebp`, `dwebp`, `webpinfo`, `anim_dump` and
  `img2webp`, the prebuilt binaries from Google's release archive (only
  `bin/` unpacked): decoding (plain and incremental), validation, and the
  still, alpha and animation comparisons.
- `image-webp` 0.2 as a decoder, in `oracle/`.
- Chromium 131 (Playwright 1.49.1), through WebCodecs' `ImageDecoder`.
- The `ssimulacra2` and `png` crates in `oracle/`, for metrics and test
  images.
- Test images: the Kodak set and the CLIC 2020 professional validation
  set, downloaded at test time by `ci/rd.sh`; not in the repository or the
  package.
- **The padding byte:** one zero byte at the end of the first partition
  (`src/vp8.rs`, commented there). Found by testing against libwebp's
  incremental decoder (`dwebp -incremental`) and Chromium, which refuse a
  first partition that ends right after the coder's flushed bytes; the
  RFC's prose and libwebp's non-incremental decoder accept either.

## Not used

No WebP or VP8 encoder or decoder source was opened: not libwebp, not
libvpx, not image-webp, not the `webp` crate, not zenwebp, not webp-rust,
not FFmpeg, and not our own vp8-decoder (whose code ports RFC 6386
Section 20).

## Statement

The author of this crate followed these rules throughout: the licence is
MIT OR Apache-2.0 only; only vp8-encoder files marked as our own work were
reused; every part that vp8-encoder took from Section 20 was rewritten
from the RFC's prose and tables, as listed above; the container was
written from RFC 9649 alone; and outside tools were used only as oracles.

Nothing here grants any patent licence beyond what Apache-2.0 grants for
our own contributions.
