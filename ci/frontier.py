"""The README's measured tables: this crate against cwebp, from
ci/calib-rd.sh (PSNR of the RGB picture, SSIMULACRA2), ci/frontier-planes.sh
(SSIM weighted 6:1:1 over Y:U:V) and ci/calib-time.sh (encode time).

usage: frontier.py SET RD_DIRS PLANES_DIRS TIME_TSVS
  RD_DIRS      comma-separated folders with rd-SET-mM.tsv (calib-rd.sh)
  PLANES_DIRS  comma-separated folders with rd-SET-{ours,cwebp}.tsv
               (frontier-planes.sh)
  TIME_TSVS    comma-separated time.tsv files (calib-time.sh)

BD-rate is the worse of piecewise-linear and PCHIP (ci/bdgate.py's fits),
the mean over images; positive means bigger files at equal quality. Times
are for the whole set at the quality cwebp -m 4 reaches at q50 / q75 / q90
(by SSIMULACRA2), interpolated on each encoder's mean curve.
"""
import glob
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import planecols  # noqa: E402

_src = open(os.path.join(HERE, "bdgate.py")).read().split("mode = sys.argv[1]")[0]
_ns = {"__file__": os.path.join(HERE, "bdgate.py")}
exec(_src, _ns)
linear, pchip = _ns["linear"], _ns["pchip"]
METRICS = ("PSNR", "SSIM 6:1:1", "SSIMULACRA2")


def gate(ref, test):
    """ref, test: {image: [(rate, metric)]} -> (mean gate BD %, worst image %)."""
    vals = []
    for img, pt in test.items():
        pr = ref.get(img)
        if not pr:
            continue
        a = ([p[0] for p in pr], [p[1] for p in pr], [p[0] for p in pt], [p[1] for p in pt])
        lin, pch = linear(*a), pchip(*a)
        assert lin is not None and pch is not None, f"no overlap for {img}"
        vals.append((lin, pch))
    ml = sum(v[0] for v in vals) / len(vals)
    mp = sum(v[1] for v in vals) / len(vals)
    return max(ml, mp), max(max(v) for v in vals)


def main():
    st, rd_dirs, pl_dirs, tsvs = sys.argv[1:5]
    # curves[(encoder, method)][metric] = {image: [(bpp, value)]};
    # by_q[(encoder, method)] = {q: [ssimu2 per image]} for the time curves.
    curves, by_q = {}, {}
    for d in rd_dirs.split(","):
        for p in glob.glob(os.path.join(d, f"rd-{st}-m*.tsv")):
            for line in open(p).read().splitlines()[1:]:
                img, enc, q, bpp, psnr, _ssim, u2 = line.split("\t")
                m = int(os.path.basename(p)[len(f"rd-{st}-m"):-4])
                c = curves.setdefault((enc, m), {k: {} for k in METRICS})
                c["PSNR"].setdefault(img, []).append((float(bpp), float(psnr)))
                c["SSIMULACRA2"].setdefault(img, []).append((float(bpp), float(u2)))
                by_q.setdefault((enc, m), {}).setdefault(float(q), []).append(float(u2))
    for d in pl_dirs.split(","):
        for enc in ("ours", "cwebp"):
            p = os.path.join(d, f"rd-{st}-{enc}.tsv")
            if not os.path.exists(p):
                continue
            for line in open(p).read().splitlines()[1:]:
                f = line.split("\t")
                r = planecols.rdplanes_row(f)
                c = curves.setdefault((enc, int(f[1])), {k: {} for k in METRICS})
                c["SSIM 6:1:1"].setdefault(f[0], []).append((r["bpp"], r["ssim611"]))
    times = {}
    for t in tsvs.split(","):
        for line in open(t).read().splitlines()[1:]:
            e, m, q, s = line.split("\t")
            times.setdefault((e, int(m)), {})[float(q)] = float(s)
    methods = sorted({m for (_e, m) in curves})
    for key, c in curves.items():
        for k in METRICS:
            assert c[k], f"{st}: no {k} rows for {key}"
            n = {len(v) for v in c[k].values()}
            assert len(n) == 1, f"{st}: {key} {k}: uneven quality counts {n}"

    def mean_u2(enc, m):
        return {q: sum(v) / len(v) for q, v in sorted(by_q[(enc, m)].items())}

    def interp(xs, ys, x):
        pts = sorted(zip(xs, ys))
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y0
        return None

    ref_curve = mean_u2("cwebp", 4)
    targets = [interp(list(ref_curve), list(ref_curve.values()), tq) for tq in (50.0, 75.0, 90.0)]

    def secs(side, enc, m):
        cu = mean_u2(enc, m)
        t = times[(side, m)]
        out = []
        for tv in targets:
            lt = interp(list(cu.values()), [math.log(t[q]) for q in cu], tv)
            out.append(None if lt is None else math.exp(lt))
        return out

    ref = curves[("cwebp", 4)]
    nimg = len(ref["PSNR"])
    nq = len(by_q[("cwebp", 4)])
    print(f"## {st}: {nimg} images, {nq} qualities")
    cw = {}
    for m in methods:
        cw[m] = [gate(ref[k], curves[("cwebp", m)][k])[0] if m != 4 else 0.0 for k in METRICS]
    ref_t = secs("cwebp", "cwebp", 4)
    print(f"\ncwebp -m 4: {ref_t[1]:.2f} s for the set at q75's SSIMULACRA2.\n")
    print("| method | BD vs cwebp -m 4: PSNR / SSIM 6:1:1 / SSIMULACRA2 | time vs cwebp -m 4 at equal SSIMULACRA2 (q50 / q75 / q90) "
          "| closest cwebp method by SSIMULACRA2 file size (its BD vs -m 4) | our time / that method's time (q75) |")
    print("|---|---|---|---|---|")
    for m in methods:
        bd = [gate(ref[k], curves[("ours", m)][k])[0] for k in METRICS]
        ours_t = secs("ours-simd", "ours", m)
        ratio = " / ".join("–" if o is None or r is None else f"{o / r:.2f}x" for o, r in zip(ours_t, ref_t))
        c = min(methods, key=lambda c: abs(cw[c][2] - bd[2]))
        ct = secs("cwebp", "cwebp", c)[1]
        print(f"| {m} | {bd[0]:+.1f} / {bd[1]:+.1f} / {bd[2]:+.1f}% | {ratio} | -m {c} ({cw[c][2]:+.1f}%) | {ours_t[1] / ct:.2f}x |")
    print("\ncwebp's own methods against its -m 4 (PSNR / SSIM 6:1:1 / SSIMULACRA2): "
          + "; ".join(f"-m {m} {cw[m][0]:+.1f} / {cw[m][1]:+.1f} / {cw[m][2]:+.1f}%" for m in methods))
    print("\n### Same method: ours against cwebp at the same -m\n")
    print("| method | BD PSNR / SSIM 6:1:1 / SSIMULACRA2 | worst image | time ours / cwebp at q75's SSIMULACRA2 |")
    print("|---|---|---|---|")
    for m in methods:
        g = [gate(curves[("cwebp", m)][k], curves[("ours", m)][k]) for k in METRICS]
        o, c = secs("ours-simd", "ours", m)[1], secs("cwebp", "cwebp", m)[1]
        t = "–" if o is None or c is None else f"{o / c:.2f}x"
        print(f"| {m} | " + " / ".join(f"{x[0]:+.1f}" for x in g) + "% | "
              + " / ".join(f"{x[1]:+.1f}" for x in g) + f"% | {t} |")


main()
