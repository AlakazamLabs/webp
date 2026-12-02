//! The speed pass's harness (own code, no dependency):
//!
//! - `bench`: times `encode_rgb` over a set of PNGs already decoded into
//!   memory; one untimed warm-up rep, then timed reps, each in its own
//!   shuffled order (fixed seed per rep). TSV rows `label method rep image ns`.
//! - `speedcmp`: before/after statistics from bench TSVs: medians, MP/s,
//!   speed-up with a percentile-bootstrap 95% CI, MAD, per-image sign count.
//! - `manifest`: a byte manifest (name, length, 64-bit FNV-1a) of every
//!   encode in a quality x method sweep, or of every file under a folder.
//! - `buckets`: shares of profile time per bucket, from folded stacks.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use webp_lossy::{Config, Encoder, Picture};

use crate::{images_in, read_png_rgb};

/// xorshift64*, for shuffles and resampling.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].as_str())
}

fn positional(args: &[String]) -> Vec<&str> {
    let mut out = vec![];
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            i += 2;
        } else {
            out.push(args[i].as_str());
            i += 1;
        }
    }
    out
}

/// A loaded picture.
struct Img {
    name: String,
    w: u32,
    h: u32,
    rgb: Vec<u8>,
}

/// Y'CbCr 4:2:0 planes of `rgb` (BT.601, own conversion; only so that
/// `--api yuv` can time an encode without the encoder's colour conversion).
fn to_yuv420(w: usize, h: usize, rgb: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let px = |x: usize, y: usize| {
        let i = (y.min(h - 1) * w + x.min(w - 1)) * 3;
        (rgb[i] as f64, rgb[i + 1] as f64, rgb[i + 2] as f64)
    };
    let mut yp = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (r, g, b) = px(x, y);
            yp[y * w + x] = (16.0 + 0.257 * r + 0.504 * g + 0.098 * b).round() as u8;
        }
    }
    let (mut u, mut v) = (vec![0u8; cw * ch], vec![0u8; cw * ch]);
    for y in 0..ch {
        for x in 0..cw {
            let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = px(2 * x + dx, 2 * y + dy);
                r += p.0 / 4.0;
                g += p.1 / 4.0;
                b += p.2 / 4.0;
            }
            u[y * cw + x] = (128.0 - 0.148 * r - 0.291 * g + 0.439 * b).round().clamp(0.0, 255.0) as u8;
            v[y * cw + x] = (128.0 + 0.439 * r - 0.368 * g - 0.071 * b).round().clamp(0.0, 255.0) as u8;
        }
    }
    (yp, u, v)
}

fn load(dir: &Path) -> Vec<Img> {
    images_in(dir)
        .iter()
        .map(|p| {
            let (w, h, rgb) = read_png_rgb(p).expect("png");
            Img {
                name: p.file_stem().expect("name").to_string_lossy().into_owned(),
                w,
                h,
                rgb,
            }
        })
        .collect()
}

/// `bench --method M --quality Q --reps R [--warmup W] [--label L]
/// [--api rgb|yuv|full] IMAGES`. `--api`: `encode_rgb` (default),
/// `encode_yuv420` on planes converted beforehand, or `Encoder::encode`
/// (which also returns the decoder's picture).
pub fn bench(args: &[String]) -> i32 {
    let method: u8 = flag(args, "--method").unwrap_or("4").parse().expect("method");
    let quality: f32 = flag(args, "--quality").unwrap_or("75").parse().expect("quality");
    let reps: usize = flag(args, "--reps").unwrap_or("3").parse().expect("reps");
    let warmup: usize = flag(args, "--warmup").unwrap_or("1").parse().expect("warmup");
    let label = flag(args, "--label").unwrap_or("ours");
    let api = flag(args, "--api").unwrap_or("rgb");
    assert!(matches!(api, "rgb" | "yuv" | "full"), "--api rgb|yuv|full");
    let dir = positional(args);
    let imgs = load(Path::new(dir.first().expect("IMAGES")));
    assert!(!imgs.is_empty(), "no PNGs");
    let yuv: Vec<_> = if api == "yuv" {
        imgs.iter()
            .map(|i| to_yuv420(i.w as usize, i.h as usize, &i.rgb))
            .collect()
    } else {
        vec![]
    };
    let enc = Encoder::new(Config::new(quality).with_method(method));
    let mut pixels = 0u64;
    for i in &imgs {
        pixels += i.w as u64 * i.h as u64;
    }
    let mut totals = vec![];
    for rep in 0..warmup + reps {
        let mut order: Vec<usize> = (0..imgs.len()).collect();
        let mut rng = Rng::new(rep as u64 + 1);
        for k in (1..order.len()).rev() {
            order.swap(k, rng.below(k + 1));
        }
        let mut total = 0u128;
        let mut rows = vec![];
        for &k in &order {
            let im = &imgs[k];
            let t = Instant::now();
            match api {
                "rgb" => {
                    std::hint::black_box(enc.encode_rgb(im.w, im.h, &im.rgb).expect("encode"));
                }
                "yuv" => {
                    let (y, u, v) = &yuv[k];
                    std::hint::black_box(enc.encode_yuv420(im.w, im.h, y, u, v).expect("encode"));
                }
                _ => {
                    let pic = Picture::Rgb {
                        width: im.w,
                        height: im.h,
                        data: &im.rgb,
                    };
                    std::hint::black_box(enc.encode(pic).expect("encode"));
                }
            }
            let ns = t.elapsed().as_nanos();
            total += ns;
            rows.push((im.name.as_str(), ns));
        }
        if rep >= warmup {
            let r = rep - warmup;
            for (name, ns) in rows {
                println!("{label}\t{method}\t{r}\t{name}\t{ns}");
            }
            totals.push(total as f64);
        }
    }
    totals.sort_by(f64::total_cmp);
    let med = median_sorted(&totals);
    eprintln!(
        "BENCH {label} m{method} q{quality} api {api}: median {:.3} s/rep, {:.3} MP/s, {} images, {reps} reps",
        med / 1e9,
        pixels as f64 / 1e6 / (med / 1e9),
        imgs.len()
    );
    0
}

fn median_sorted(v: &[f64]) -> f64 {
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    median_sorted(&s)
}

/// Median absolute deviation over the median, in %.
fn mad_pct(v: &[f64]) -> f64 {
    let m = median(v);
    let dev: Vec<f64> = v.iter().map(|x| (x - m).abs()).collect();
    100.0 * median(&dev) / m
}

/// Rows of bench TSVs: (label, method) -> rep -> image -> ns.
type Runs = BTreeMap<(String, u8), BTreeMap<String, BTreeMap<String, f64>>>;

fn read_runs(files: &[&str]) -> Runs {
    let mut runs: Runs = BTreeMap::new();
    for f in files {
        let text = fs::read_to_string(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        for line in text.lines() {
            let c: Vec<&str> = line.split('\t').collect();
            if c.len() != 5 {
                continue;
            }
            let Ok(method) = c[1].parse::<u8>() else { continue };
            let ns: f64 = c[4].parse().expect("ns");
            // Each process numbers its reps from 0: key reps by file too.
            let rep = format!("{f}:{}", c[2]);
            runs.entry((c[0].to_string(), method))
                .or_default()
                .entry(rep)
                .or_default()
                .insert(c[3].to_string(), ns);
        }
    }
    runs
}

/// `speedcmp --a LABEL --b LABEL [--pixels N] TSV...`: for each method,
/// median rep times, MP/s, S = median(A)/median(B) with a 95% percentile
/// bootstrap CI (10,000 resamples, fixed seed), MAD/median per arm, and the
/// number of images whose median time is lower in B.
pub fn speedcmp(args: &[String]) -> i32 {
    let a = flag(args, "--a").expect("--a LABEL");
    let b = flag(args, "--b").expect("--b LABEL");
    let pixels: f64 = flag(args, "--pixels").unwrap_or("9437184").parse().expect("pixels");
    let files = positional(args);
    let runs = read_runs(&files);
    let methods: std::collections::BTreeSet<u8> = runs.keys().map(|k| k.1).collect();
    println!("method\tA\tB\tnA\tnB\tA_MPs\tB_MPs\tS\tCI_lo\tCI_hi\tMAD_A%\tMAD_B%\tfaster/images");
    for m in methods {
        let (Some(ra), Some(rb)) = (runs.get(&(a.to_string(), m)), runs.get(&(b.to_string(), m))) else {
            continue;
        };
        let ta: Vec<f64> = ra.values().map(|imgs| imgs.values().sum()).collect();
        let tb: Vec<f64> = rb.values().map(|imgs| imgs.values().sum()).collect();
        let (ma, mb) = (median(&ta), median(&tb));
        let s = ma / mb;
        let mut rng = Rng::new(20261128);
        let mut boots = Vec::with_capacity(10_000);
        for _ in 0..10_000 {
            let sa: Vec<f64> = (0..ta.len()).map(|_| ta[rng.below(ta.len())]).collect();
            let sb: Vec<f64> = (0..tb.len()).map(|_| tb[rng.below(tb.len())]).collect();
            boots.push(median(&sa) / median(&sb));
        }
        boots.sort_by(f64::total_cmp);
        let lo = boots[249];
        let hi = boots[9749];
        let per_image = |r: &BTreeMap<String, BTreeMap<String, f64>>| -> BTreeMap<String, f64> {
            let mut by: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for imgs in r.values() {
                for (k, v) in imgs {
                    by.entry(k.clone()).or_default().push(*v);
                }
            }
            by.into_iter().map(|(k, v)| (k, median(&v))).collect()
        };
        let (ia, ib) = (per_image(ra), per_image(rb));
        let faster = ia.iter().filter(|(k, v)| ib.get(*k).is_some_and(|x| x < *v)).count();
        println!(
            "{m}\t{a}\t{b}\t{}\t{}\t{:.3}\t{:.3}\t{:.4}\t{:.4}\t{:.4}\t{:.2}\t{:.2}\t{faster}/{}",
            ta.len(),
            tb.len(),
            pixels / 1e6 / (ma / 1e9),
            pixels / 1e6 / (mb / 1e9),
            s,
            lo,
            hi,
            mad_pct(&ta),
            mad_pct(&tb),
            ia.len()
        );
    }
    0
}

/// `toppm IMAGES OUT`: each PNG as a PPM (for cwebp, which then times its
/// encode without PNG decoding).
pub fn toppm(args: &[String]) -> i32 {
    let out = Path::new(&args[1]);
    fs::create_dir_all(out).expect("mkdir");
    for im in load(Path::new(&args[0])) {
        crate::write_ppm(&out.join(format!("{}.ppm", im.name)), im.w, im.h, &im.rgb);
    }
    0
}

/// 64-bit FNV-1a.
pub fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn files_under(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).expect("read dir") {
        let p = e.expect("entry").path();
        if p.is_dir() {
            files_under(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// `manifest sweep IMAGES` (env METHODS, QS, JOBS) or `manifest dir DIR`:
/// rows `name len fnv64`, sorted by name.
pub fn manifest(args: &[String]) -> i32 {
    let mode = args.first().map(String::as_str);
    let mut rows: Vec<(String, usize, u64)> = vec![];
    match mode {
        Some("dir") => {
            let root = Path::new(&args[1]);
            let mut files = vec![];
            files_under(root, &mut files);
            for f in files {
                let d = fs::read(&f).expect("read");
                let name = f.strip_prefix(root).expect("prefix").to_string_lossy().into_owned();
                rows.push((name, d.len(), fnv1a(&d)));
            }
        }
        Some("sweep") => {
            let imgs = load(Path::new(&args[1]));
            let methods: Vec<u8> = crate::env_list("METHODS", "0,1,2,3,4,5,6")
                .iter()
                .map(|s| s.parse().expect("method"))
                .collect();
            let qs: Vec<f32> = crate::env_list("QS", "20,35,50,65,75,85,92")
                .iter()
                .map(|s| s.parse().expect("q"))
                .collect();
            let jobs: usize = std::env::var("JOBS").ok().map_or(1, |j| j.parse().expect("jobs"));
            let mut work = vec![];
            for (i, _) in imgs.iter().enumerate() {
                for &m in &methods {
                    for &q in &qs {
                        work.push((i, m, q));
                    }
                }
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let out = std::sync::Mutex::new(vec![]);
            std::thread::scope(|s| {
                for _ in 0..jobs.max(1) {
                    s.spawn(|| loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(i, m, q)) = work.get(k) else { break };
                        let im = &imgs[i];
                        let d = Encoder::new(Config::new(q).with_method(m))
                            .encode_rgb(im.w, im.h, &im.rgb)
                            .expect("encode");
                        let row = (format!("{}_m{m}_q{q}", im.name), d.len(), fnv1a(&d));
                        out.lock().expect("lock").push(row);
                    });
                }
            });
            rows = out.into_inner().expect("lock");
        }
        _ => {
            eprintln!("usage: webp-oracle manifest sweep IMAGES | manifest dir DIR");
            return 2;
        }
    }
    rows.sort();
    for (n, l, h) in &rows {
        println!("{n}\t{l}\t{h:016x}");
    }
    eprintln!("MANIFEST {} files", rows.len());
    0
}

/// The bucket of one stack (frames root first, demangled): the first
/// override found anywhere in the stack, else the innermost frame that owns
/// a bucket. `search_filter_levels` and `fit_probabilities` are usually
/// inlined, so their callees name them.
fn bucket_of(frames: &[&str]) -> &'static str {
    let has = |pat: &str| frames.iter().any(|f| f.contains(pat));
    let is = |name: &str| frames.contains(&name);
    if has("Enc>::segment_sse") || has("search_filter_levels") {
        return "filter search";
    }
    if is("<webp_lossy::vp8::Enc>::write") || has("tokens::Writer") {
        return "bitstream writing";
    }
    if has("fit_probabilities") || has("tokens::Counter") || has("TokenCosts>::new") || has("ModeCosts") {
        return "probabilities";
    }
    if has("rgb_to_yuv420")
        || has("from_picture")
        || is("<webp_lossy::vp8::Enc>::segment")
        || has("Enc>::segment::")
        || has("webp_lossy::prepare")
        || has("copy_padded")
    {
        return "analysis";
    }
    if has("filter_into")
        || has("filter_frame")
        || has("webp_lossy::crop")
        || has("webp_lossy::psnr")
        || has("drop_glue::<webp_lossy::vp8::Encoded>")
    {
        return "decoder-picture output";
    }
    let owners: &[(&str, &str)] = &[
        ("quantize_trellis", "trellis"),
        ("quantize_plain", "plain quantize + token cost"),
        ("TokenCosts>::block", "plain quantize + token cost"),
        ("fdct4x4", "DCT / IDCT / WHT"),
        ("fwht4x4", "DCT / IDCT / WHT"),
        ("idct_add", "DCT / IDCT / WHT"),
        ("idct4x4", "DCT / IDCT / WHT"),
        ("iwht4x4", "DCT / IDCT / WHT"),
        ("predict_block", "prediction"),
        ("predict_subblock", "prediction"),
        ("fill_edges", "prediction"),
        ("spread_above_right", "prediction"),
        ("webp_lossy::vp8::sse", "SSE / SAD"),
        ("webp_lossy::vp8::sad", "SSE / SAD"),
        ("malloc", "allocation"),
        ("free", "allocation"),
        ("calloc", "allocation"),
        ("realloc", "allocation"),
        ("__rdl_alloc", "allocation"),
        ("sort", "RD control, sorting, moves"),
        ("code_mb", "RD control, sorting, moves"),
        ("luma16", "RD control, sorting, moves"),
        ("code_sub", "RD control, sorting, moves"),
        ("code_chroma", "RD control, sorting, moves"),
        ("quantize_block", "RD control, sorting, moves"),
        ("code_all", "RD control, sorting, moves"),
        ("encode_frame", "RD control, sorting, moves"),
    ];
    for f in frames.iter().rev() {
        for &(pat, b) in owners {
            if f.contains(pat) {
                return b;
            }
        }
    }
    "other"
}

/// `buckets FOLDED [--root PATTERN]`: per bucket, samples and % of the
/// samples whose stack contains PATTERN (default `encode_rgb`); then the
/// top 40 leaf functions (self time).
pub fn buckets(args: &[String]) -> i32 {
    let root = flag(args, "--root").unwrap_or("encode_rgb");
    let files = positional(args);
    let text = fs::read_to_string(files.first().expect("FOLDED")).expect("read folded");
    let mut by: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut leaf: BTreeMap<String, u64> = BTreeMap::new();
    let mut total = 0u64;
    let mut all = 0u64;
    for line in text.lines() {
        let Some((stack, n)) = line.rsplit_once(' ') else {
            continue;
        };
        let Ok(n) = n.parse::<u64>() else { continue };
        all += n;
        let frames: Vec<&str> = stack.split(';').collect();
        if !frames.iter().any(|f| f.contains(root)) {
            continue;
        }
        total += n;
        *by.entry(bucket_of(&frames)).or_default() += n;
        *leaf
            .entry(frames.last().copied().unwrap_or("?").to_string())
            .or_default() += n;
    }
    println!("# {total} of {all} samples under {root}");
    println!("bucket\tsamples\tpercent");
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (b, n) in v {
        println!("{b}\t{n}\t{:.1}", 100.0 * n as f64 / total.max(1) as f64);
    }
    println!();
    println!("leaf (self)\tsamples\tpercent");
    let mut l: Vec<_> = leaf.into_iter().collect();
    l.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (f, n) in l.into_iter().take(40) {
        println!("{f}\t{n}\t{:.1}", 100.0 * n as f64 / total.max(1) as f64);
    }
    0
}

/// `counters --method M --quality Q IMAGES` (profiling builds): the work
/// counters for one encode of every image, in total and per macroblock.
#[cfg(webp_profiling)]
pub fn counters(args: &[String]) -> i32 {
    let method: u8 = flag(args, "--method").unwrap_or("4").parse().expect("method");
    let quality: f32 = flag(args, "--quality").unwrap_or("75").parse().expect("quality");
    let imgs = load(Path::new(positional(args).first().expect("IMAGES")));
    webp_lossy::profiling::reset();
    webp_lossy::profiling::reset_histograms();
    let enc = Encoder::new(Config::new(quality).with_method(method));
    for im in &imgs {
        std::hint::black_box(enc.encode_rgb(im.w, im.h, &im.rgb).expect("encode"));
    }
    let snap = webp_lossy::profiling::snapshot();
    let mbs = snap.iter().find(|(n, _)| *n == "MACROBLOCKS").map_or(1, |x| x.1.max(1));
    let passes = snap.iter().find(|(n, _)| *n == "PASSES").map_or(1, |x| x.1.max(1));
    let frames = snap.iter().find(|(n, _)| *n == "FRAMES").map_or(1, |x| x.1.max(1));
    let mbs_per_pass = mbs as f64 / (passes as f64 / frames as f64);
    println!("# m{method} q{quality}, {} images", imgs.len());
    println!("counter\ttotal\tper MB coded\tper MB per frame");
    for (n, v) in snap {
        println!("{n}\t{v}\t{:.2}\t{:.2}", v as f64 / mbs as f64, v as f64 / mbs_per_pass);
    }
    println!(
        "B4 sums over changed blocks: rate {:+.0} bits, squared coefficient error {:+}",
        webp_lossy::profiling::B4_DRATE.load(std::sync::atomic::Ordering::Relaxed) as f64 / 256.0,
        webp_lossy::profiling::B4_DDIST.load(std::sync::atomic::Ordering::Relaxed)
    );
    for (n, h) in webp_lossy::profiling::histograms() {
        let total: u64 = h.iter().sum();
        let mean = h.iter().enumerate().map(|(i, &c)| i as f64 * c as f64).sum::<f64>() / total.max(1) as f64;
        let pct: Vec<String> = h
            .iter()
            .map(|&c| format!("{:.1}", 100.0 * c as f64 / total.max(1) as f64))
            .collect();
        println!("{n}\tmean {mean:.2}\t% by position 0..16: {}", pct.join(" "));
    }
    0
}

#[cfg(not(webp_profiling))]
pub fn counters(_: &[String]) -> i32 {
    eprintln!("counters needs a build with RUSTFLAGS=\"--cfg webp_profiling\"");
    2
}

/// `rdours IMAGES OUT.tsv` (env METHODS, QS, JOBS): our encodes only, at
/// every method and quality, decoded by dwebp (env DWEBP) and measured
/// against the source: `image method q bytes bpp psnr ssim_db ssimu2`.
/// `rdplanes IMAGES OUT.tsv` (env METHODS, QS, JOBS): our encodes, decoded
/// by dwebp, measured per plane of the Rec. 601 4:2:0 conversion of source
/// and decoded picture (the conversion the encoder uses): bytes, bpp, and
/// PSNR and SSIM (dB) of Y, U and V. With ENCODER=cwebp, cwebp (env CWEBP)
/// encodes instead, at the same -q and -m.
pub fn rdplanes(args: &[String]) -> i32 {
    let imgs = load(Path::new(&args[0]));
    let out = Path::new(&args[1]);
    let methods: Vec<u8> = crate::env_list("METHODS", "4")
        .iter()
        .map(|s| s.parse().expect("method"))
        .collect();
    let qs: Vec<f32> = crate::env_list("QS", "30,50,65,75,85,92")
        .iter()
        .map(|s| s.parse().expect("q"))
        .collect();
    let jobs: usize = std::env::var("JOBS").ok().map_or(1, |j| j.parse().expect("jobs"));
    let tmp = std::env::temp_dir().join(format!("webp-rdplanes-{}", std::process::id()));
    fs::create_dir_all(&tmp).expect("mkdir");
    let mut work = vec![];
    for i in 0..imgs.len() {
        for &m in &methods {
            for &q in &qs {
                work.push((i, m, q));
            }
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(vec![]);
    std::thread::scope(|s| {
        for t in 0..jobs.max(1) {
            let (work, imgs, next, rows, tmp) = (&work, &imgs, &next, &rows, &tmp);
            s.spawn(move || loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(i, m, q)) = work.get(k) else { break };
                let im = &imgs[i];
                let f = tmp.join(format!("p{t}.webp"));
                let d = if std::env::var("ENCODER").is_ok_and(|e| e == "cwebp") {
                    let ppm = tmp.join(format!("p{t}-src.ppm"));
                    crate::write_ppm(&ppm, im.w, im.h, &im.rgb);
                    crate::run(
                        std::process::Command::new(crate::tool("CWEBP"))
                            .arg("-quiet")
                            .arg("-q")
                            .arg(q.to_string())
                            .arg("-m")
                            .arg(m.to_string())
                            .arg(&ppm)
                            .arg("-o")
                            .arg(&f),
                    );
                    fs::read(&f).expect("read cwebp output")
                } else {
                    let d = Encoder::new(Config::new(q).with_method(m))
                        .encode_rgb(im.w, im.h, &im.rgb)
                        .expect("encode");
                    fs::write(&f, &d).expect("write");
                    d
                };
                let dec = crate::decode_dwebp(&f, &tmp.join(format!("p{t}.ppm")));
                let (w, h) = (im.w as usize, im.h as usize);
                let (sy, su, sv) = to_yuv420(w, h, &im.rgb);
                let (dy, du, dv) = to_yuv420(w, h, &dec);
                let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
                let psnr = |a: &[u8], b: &[u8]| {
                    let e: u64 = a
                        .iter()
                        .zip(b)
                        .map(|(&x, &y)| (x as i64 - y as i64).pow(2) as u64)
                        .sum();
                    if e == 0 {
                        99.0
                    } else {
                        10.0 * (255.0f64 * 255.0 * a.len() as f64 / e as f64).log10()
                    }
                };
                let f32s = |a: &[u8]| a.iter().map(|&v| v as f32).collect::<Vec<f32>>();
                let sdb = |s: f64| -10.0 * (1.0 - s).max(1e-10).log10();
                let row = format!(
                    "{}\t{m}\t{q}\t{}\t{:.6}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                    im.name,
                    d.len(),
                    d.len() as f64 * 8.0 / (w * h) as f64,
                    psnr(&sy, &dy),
                    psnr(&su, &du),
                    psnr(&sv, &dv),
                    sdb(crate::metrics::ssim_plane(&f32s(&sy), &f32s(&dy), w, h)),
                    sdb(crate::metrics::ssim_plane(&f32s(&su), &f32s(&du), cw, ch)),
                    sdb(crate::metrics::ssim_plane(&f32s(&sv), &f32s(&dv), cw, ch)),
                );
                rows.lock().expect("lock").push(row);
            });
        }
    });
    let mut rows = rows.into_inner().expect("lock");
    rows.sort();
    let mut text = String::from("image\tmethod\tq\tbytes\tbpp\tpsnr_y\tpsnr_u\tpsnr_v\tssim_y\tssim_u\tssim_v\n");
    for r in rows {
        text += &r;
        text.push('\n');
    }
    fs::write(out, text).expect("write tsv");
    let _ = fs::remove_dir_all(&tmp);
    0
}

pub fn rdours(args: &[String]) -> i32 {
    let imgs = load(Path::new(&args[0]));
    let out = Path::new(&args[1]);
    let methods: Vec<u8> = crate::env_list("METHODS", "4,5,6")
        .iter()
        .map(|s| s.parse().expect("method"))
        .collect();
    let qs: Vec<f32> = crate::env_list("QS", "20,35,50,65,75,85,92")
        .iter()
        .map(|s| s.parse().expect("q"))
        .collect();
    let jobs: usize = std::env::var("JOBS").ok().map_or(1, |j| j.parse().expect("jobs"));
    let tmp = std::env::temp_dir().join(format!("webp-rdours-{}", std::process::id()));
    fs::create_dir_all(&tmp).expect("mkdir");
    let mut work = vec![];
    for i in 0..imgs.len() {
        for &m in &methods {
            for &q in &qs {
                work.push((i, m, q));
            }
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(vec![]);
    std::thread::scope(|s| {
        for t in 0..jobs.max(1) {
            let (work, imgs, next, rows, tmp) = (&work, &imgs, &next, &rows, &tmp);
            s.spawn(move || loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(i, m, q)) = work.get(k) else { break };
                let im = &imgs[i];
                let d = Encoder::new(Config::new(q).with_method(m))
                    .encode_rgb(im.w, im.h, &im.rgb)
                    .expect("encode");
                let f = tmp.join(format!("t{t}.webp"));
                fs::write(&f, &d).expect("write");
                let dec = crate::decode_dwebp(&f, &tmp.join(format!("t{t}.ppm")));
                let p = crate::measure(&im.rgb, &dec, im.w, im.h, d.len());
                let mut row = format!(
                    "{}\t{m}\t{q}\t{}\t{:.6}\t{:.4}\t{:.4}\t{:.4}",
                    im.name,
                    d.len(),
                    p.bpp,
                    p.psnr,
                    p.ssim_db,
                    p.ssimu2
                );
                // Per-plane metrics (env PLANES=1), on the Rec. 601 4:2:0
                // planes of source and decoded picture: PSNR of Y, U and V;
                // SSIM (dB) of Y, U and V; and SSIM weighted 6:1:1 over the
                // planes (dB): the combined SSIM the measurements use.
                if std::env::var("PLANES").is_ok_and(|v| v == "1") {
                    let (w, h) = (im.w as usize, im.h as usize);
                    let (sy, su, sv) = to_yuv420(w, h, &im.rgb);
                    let (dy, du, dv) = to_yuv420(w, h, &dec);
                    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
                    let psnr = |a: &[u8], b: &[u8]| {
                        let e: u64 = a
                            .iter()
                            .zip(b)
                            .map(|(&x, &y)| (x as i64 - y as i64).pow(2) as u64)
                            .sum();
                        if e == 0 {
                            99.0
                        } else {
                            10.0 * (255.0f64 * 255.0 * a.len() as f64 / e as f64).log10()
                        }
                    };
                    let f32s = |a: &[u8]| a.iter().map(|&v| v as f32).collect::<Vec<f32>>();
                    let sdb = |s: f64| -10.0 * (1.0 - s).max(1e-10).log10();
                    let ssy = crate::metrics::ssim_plane(&f32s(&sy), &f32s(&dy), w, h);
                    let ssu = crate::metrics::ssim_plane(&f32s(&su), &f32s(&du), cw, ch);
                    let ssv = crate::metrics::ssim_plane(&f32s(&sv), &f32s(&dv), cw, ch);
                    row += &format!(
                        "\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                        psnr(&sy, &dy),
                        psnr(&su, &du),
                        psnr(&sv, &dv),
                        sdb(ssy),
                        sdb(ssu),
                        sdb(ssv),
                        sdb((6.0 * ssy + ssu + ssv) / 8.0)
                    );
                }
                // A held-out metric (env MSSSIM=1): luma MS-SSIM in dB.
                if std::env::var("MSSSIM").is_ok_and(|v| v == "1") {
                    let ms = crate::metrics::ms_ssim_luma(&im.rgb, &dec, im.w as usize, im.h as usize);
                    row += &format!("\t{:.4}", -10.0 * (1.0 - ms).max(1e-10).log10());
                }
                rows.lock().expect("lock").push(row);
            });
        }
    });
    let mut rows = rows.into_inner().expect("lock");
    rows.sort();
    let mut text = String::from("image\tmethod\tq\tbytes\tbpp\tpsnr\tssim_db\tssimu2\n");
    for r in rows {
        text += &r;
        text.push('\n');
    }
    fs::write(out, text).expect("write tsv");
    let _ = fs::remove_dir_all(&tmp);
    0
}

/// One encoder's curve per (image, method): (bpp, [psnr, ssim_db, ssimu2]), by q,
/// plus bytes at q75.
type Curves = BTreeMap<(String, u8), (Vec<(f64, [f64; 3])>, u64)>;

fn read_curves(path: &str) -> Curves {
    let mut c: Curves = BTreeMap::new();
    for line in fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .lines()
        .skip(1)
    {
        let f: Vec<&str> = line.split('\t').collect();
        let m: u8 = f[1].parse().expect("method");
        let q: f64 = f[2].parse().expect("q");
        let bytes: u64 = f[3].parse().expect("bytes");
        let v = |i: usize| f[i].parse::<f64>().expect("number");
        let e = c.entry((f[0].to_string(), m)).or_default();
        e.0.push((v(4), [v(5), v(6), v(7)]));
        if (q - 75.0).abs() < 1e-9 {
            e.1 = bytes;
        }
    }
    c
}

/// `bdcmp BEFORE.tsv AFTER.tsv` (from rdours): per method, BD-rate of after
/// against before for PSNR, SSIM and SSIMULACRA2 (cubic, and PCHIP as the
/// check), mean, median and worst image; bytes at q75; then the method
/// ladder: every method of each file against BEFORE's m4.
pub fn bdcmp(args: &[String]) -> i32 {
    let a = read_curves(&args[0]);
    let b = read_curves(&args[1]);
    let metric_names = ["PSNR", "SSIM", "SSIMU2"];
    let bd = |x: &[(f64, [f64; 3])], y: &[(f64, [f64; 3])], k: usize| {
        let (rx, mx): (Vec<f64>, Vec<f64>) = x.iter().map(|p| (p.0, p.1[k])).unzip();
        let (ry, my): (Vec<f64>, Vec<f64>) = y.iter().map(|p| (p.0, p.1[k])).unzip();
        (
            crate::metrics::bd_rate(&rx, &mx, &ry, &my),
            crate::metrics::bd_rate_pchip(&rx, &mx, &ry, &my),
        )
    };
    let methods: std::collections::BTreeSet<u8> = a.keys().map(|k| k.1).collect();
    println!("== after vs before (positive = after needs more bits)");
    println!("method\tmetric\tmean_cubic\tmean_pchip\tmedian_cubic\tworst_cubic\tworst_image\tdropped\tflag");
    for &m in &methods {
        for (k, name) in metric_names.iter().enumerate() {
            let mut cub = vec![];
            let mut pch = vec![];
            let mut dropped = 0;
            for ((img, mm), (ca, _)) in &a {
                if *mm != m {
                    continue;
                }
                let Some((cb, _)) = b.get(&(img.clone(), m)) else {
                    continue;
                };
                match bd(ca, cb, k) {
                    (Some(c), Some(p)) => {
                        cub.push((c, img.clone()));
                        pch.push(p);
                    }
                    _ => dropped += 1,
                }
            }
            if cub.is_empty() {
                continue;
            }
            let mean_c = cub.iter().map(|x| x.0).sum::<f64>() / cub.len() as f64;
            let mean_p = pch.iter().sum::<f64>() / pch.len() as f64;
            let mut sorted: Vec<f64> = cub.iter().map(|x| x.0).collect();
            sorted.sort_by(f64::total_cmp);
            let worst = cub.iter().max_by(|x, y| x.0.total_cmp(&y.0)).expect("one");
            let flag = if mean_c.signum() != mean_p.signum() || (mean_c - mean_p).abs() > 0.3 {
                "CHECK"
            } else {
                ""
            };
            println!(
                "{m}\t{name}\t{mean_c:+.3}%\t{mean_p:+.3}%\t{:+.3}%\t{:+.3}%\t{}\t{dropped}\t{flag}",
                median_sorted(&sorted),
                worst.0,
                worst.1
            );
        }
        let sa: u64 = a.iter().filter(|(k, _)| k.1 == m).map(|(_, v)| v.1).sum();
        let sb: u64 = b.iter().filter(|(k, _)| k.1 == m).map(|(_, v)| v.1).sum();
        println!(
            "{m}\tq75 bytes\t{sa} -> {sb} ({:+.3}%)",
            100.0 * (sb as f64 / sa as f64 - 1.0)
        );
    }
    println!("== per image, after vs before (cubic; PSNR / SSIM / SSIMU2)");
    for &m in &methods {
        for ((img, mm), (ca, _)) in &a {
            if *mm != m {
                continue;
            }
            let Some((cb, _)) = b.get(&(img.clone(), m)) else {
                continue;
            };
            let f = |k: usize| bd(ca, cb, k).0.map_or("n/a".to_string(), |v| format!("{v:+.3}%"));
            println!("m{m}\t{img}\t{}\t{}\t{}", f(0), f(1), f(2));
        }
    }
    println!("== method ladder: BD-rate against BEFORE's m4 (mean over images, cubic; PSNR / SSIM / SSIMU2)");
    for (label, c) in [("before", &a), ("after", &b)] {
        for &m in &methods {
            let mut sums = [0f64; 3];
            let mut n = [0usize; 3];
            for ((img, mm), (cv, _)) in c.iter() {
                if *mm != m {
                    continue;
                }
                let Some((anchor, _)) = a.get(&(img.clone(), 4)) else {
                    continue;
                };
                for k in 0..3 {
                    if let (Some(v), _) = bd(anchor, cv, k) {
                        sums[k] += v;
                        n[k] += 1;
                    }
                }
            }
            println!(
                "{label}\tm{m}\t{:+.3}%\t{:+.3}%\t{:+.3}%",
                sums[0] / n[0].max(1) as f64,
                sums[1] / n[1].max(1) as f64,
                sums[2] / n[2].max(1) as f64
            );
        }
    }
    0
}
