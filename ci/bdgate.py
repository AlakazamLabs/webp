"""BD-rate under the project's measurement rule: the gate is the worse
(for the change judged) of piecewise-linear and PCHIP BD; cubic is reported
beside it and never gates. Mean over images, plus the worst image.

usage:
  bdboth.py ladder RD.tsv            (rdours rows: each method vs each faster one)
  bdboth.py pair BEFORE.tsv AFTER.tsv (rdours rows: after vs before per method)
  bdboth.py cwebp RD.tsv             (oracle rd rows: ours vs cwebp)
"""
import sys, math

def fit(x, y):
    m = [[0.0] * 5 for _ in range(4)]
    for xi, yi in zip(x, y):
        pw = [1, xi, xi * xi, xi ** 3]
        for r in range(4):
            for c in range(4): m[r][c] += pw[r] * pw[c]
            m[r][4] += pw[r] * yi
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(m[r][col])); m[col], m[piv] = m[piv], m[col]
        d = m[col][col]
        for c in range(col, 5): m[col][c] /= d
        for r in range(4):
            if r != col:
                f = m[r][col]
                for c in range(col, 5): m[r][c] -= f * m[col][c]
    return [m[i][4] for i in range(4)]
def integ(c, a, b):
    F = lambda x: c[0] * x + c[1] * x * x / 2 + c[2] * x ** 3 / 3 + c[3] * x ** 4 / 4
    return F(b) - F(a)
def cubic(ar, am, tr, tm):
    ca = fit(am, [math.log(r) for r in ar]); ct = fit(tm, [math.log(r) for r in tr])
    lo, hi = max(min(am), min(tm)), min(max(am), max(tm))
    if hi <= lo: return None
    return (math.exp((integ(ct, lo, hi) - integ(ca, lo, hi)) / (hi - lo)) - 1) * 100
def lin(pts, x):
    pts = sorted(pts)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1: return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y0
    return None
def linear(ar, am, tr, tm, n=200):
    xa = list(zip(am, [math.log(r) for r in ar])); xb = list(zip(tm, [math.log(r) for r in tr]))
    lo, hi = max(min(am), min(tm)), min(max(am), max(tm))
    if hi <= lo: return None
    s, c = 0.0, 0
    for i in range(n + 1):
        x = lo + (hi - lo) * i / n
        ya, yb = lin(xa, x), lin(xb, x)
        if ya is None or yb is None: continue
        s += yb - ya; c += 1
    return (math.exp(s / c) - 1) * 100 if c else None
def pchip_eval(xs, ys, x):
    """Monotone cubic Hermite (Fritsch-Carlson) through (xs, ys), xs sorted."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] if h[i] else 0.0 for i in range(n - 1)]
    m = [0.0] * n
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    for i in range(n - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / h[i] if h[i] else 0.0
            h00 = 2 * t ** 3 - 3 * t ** 2 + 1; h10 = t ** 3 - 2 * t ** 2 + t
            h01 = -2 * t ** 3 + 3 * t ** 2; h11 = t ** 3 - t ** 2
            return h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1]
    return None
def pchip(ar, am, tr, tm, n=200):
    pa = sorted(zip(am, [math.log(r) for r in ar])); pb = sorted(zip(tm, [math.log(r) for r in tr]))
    xa, ya = [p[0] for p in pa], [p[1] for p in pa]; xb, yb = [p[0] for p in pb], [p[1] for p in pb]
    if len(set(xa)) < len(xa) or len(set(xb)) < len(xb): return None
    lo, hi = max(xa[0], xb[0]), min(xa[-1], xb[-1])
    if hi <= lo: return None
    s, c = 0.0, 0
    for i in range(n + 1):
        x = lo + (hi - lo) * i / n
        u, v = pchip_eval(xa, ya, x), pchip_eval(xb, yb, x)
        if u is None or v is None: continue
        s += v - u; c += 1
    return (math.exp(s / c) - 1) * 100 if c else None
def both(A, B):
    """A, B: {image: [(rate, m1, m2, m3)]} -> [(cubic, linear)] per metric."""
    out = []
    for k in range(3):
        cv, lv, pv, worst = [], [], [], (-1e9, "")
        for img, pa in A.items():
            pb = B.get(img)
            if not pb: continue
            args = ([p[0] for p in pa], [p[1 + k] for p in pa], [p[0] for p in pb], [p[1 + k] for p in pb])
            c, l, h = cubic(*args), linear(*args), pchip(*args)
            if None not in (c, l, h):
                cv.append(c); lv.append(l); pv.append(h)
                worst = max(worst, (max(l, h), img))
        mc, ml, mp = sum(cv) / len(cv), sum(lv) / len(lv), sum(pv) / len(pv)
        out.append((mc, ml, mp, max(ml, mp), worst))
    return out
def fmt(r):
    return (" / ".join(f"{g:+.3f}" for _, _, _, g, _ in r)
            + "  worst " + " / ".join(f"{w[0]:+.2f}" for *_, w in r)
            + "   [gate = worse of linear and PCHIP; cubic|linear|pchip: "
            + " ; ".join(f"{c:+.3f}|{l:+.3f}|{p:+.3f}" for c, l, p, _, _ in r)
            + f"; linear-PCHIP gap max {max(abs(l - p) for _, l, p, _, _ in r):.3f}]")
def load_rdours(p):
    d = {}; qs = set()
    for line in open(p).read().splitlines()[1:]:
        f = line.split("\t")
        d.setdefault(int(f[1]), {}).setdefault(f[0], []).append((float(f[4]), float(f[5]), float(f[6]), float(f[7])))
        qs.add(f[2])
    return d, len(qs)
import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import planecols  # noqa: E402
planecols.selftest()


def load_planes(p):
    """rdours rows with PLANES=1: (rate, PSNR RGB, SSIM 6:1:1, SSIMU2) for the
    gate, plus (PSNR-Y, PSNR-U, PSNR-V, SSIM luma) reported."""
    g, r = {}, {}
    for line in open(p).read().splitlines()[1:]:
        f = line.split("\t")
        m, img = int(f[1]), f[0]
        row = planecols.rdours_planes_row(f)
        bpp, psnr, ssim, u2 = row["bpp"], row["psnr_rgb"], row["ssim_luma"], row["ssimu2"]
        py, pu, pv, s611 = row["psnr_y"], row["psnr_u"], row["psnr_v"], row["ssim611"]
        g.setdefault(m, {}).setdefault(img, []).append((bpp, psnr, s611, u2))
        r.setdefault(m, {}).setdefault(img, []).append((bpp, py, pu, pv))
        r.setdefault((m, "ssim"), {}).setdefault(img, []).append((bpp, ssim, ssim, ssim))
    return g, r
mode = sys.argv[1]
if mode in ("ladder", "ladder611"):
    if mode == "ladder611":
        # The plane rule: SSIM weighted 6:1:1 over Y:U:V.
        d, _ = load_planes(sys.argv[2])
        nq = len({line.split("\t")[2] for line in open(sys.argv[2]).read().splitlines()[1:]})
    else:
        d, nq = load_rdours(sys.argv[2])
    equal = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    corpus = sys.argv[4] if len(sys.argv) > 4 else ""
    # Recorded exceptions (ci/ladder-exceptions.tsv): corpus, slower method,
    # faster method, metric, the largest gap allowed. A pair over `equal` on
    # an excepted metric passes only while its gap stays at or under that.
    import os
    exc = {}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ladder-exceptions.tsv")
    for line in open(path).read().splitlines():
        if line.strip() and not line.startswith("#"):
            c, sm, fm, met, mx = line.split("\t")
            exc[(c, int(sm), int(fm), met)] = float(mx)
    print(f"# {nq} quality points; equal = within {equal}%; corpus {corpus or '?'}")
    ms = sorted(d)
    failed = False
    names = ["PSNR", "SSIM", "SSIMU2"]
    for i, s in enumerate(ms):
        for f in ms[:i]:
            r = both(d[f], d[s])
            verdict, notes = "ok", []
            for k, (_, _, _, g, _) in enumerate(r):
                if g <= equal:
                    continue
                mx = exc.get((corpus, s, f, names[k]))
                if mx is not None and g <= mx:
                    notes.append(f"recorded exception {names[k]} {g:+.3f}% (allowed up to {mx:+.2f}%)")
                else:
                    verdict = "FAIL (larger)"
            if verdict == "ok" and any(abs(g) <= equal for _, _, _, g, _ in r):
                verdict = "equal on some metric"
            if notes:
                verdict += "; " + "; ".join(notes)
            failed |= verdict.startswith("FAIL")
            print(f"m{s} vs m{f}\t{fmt(r)}\t{verdict}")
    print("LADDER", "FAILED" if failed else "OK")
    sys.exit(1 if failed else 0)
elif mode == "pair":
    a, nq = load_rdours(sys.argv[2]); b, _ = load_rdours(sys.argv[3])
    print(f"# {nq} quality points")
    for m in sorted(a):
        print(f"m{m}\t{fmt(both(a[m], b[m]))}")
elif mode == "cwebp":
    d = {}; qs = set()
    for line in open(sys.argv[2]).read().splitlines()[1:]:
        f = line.split("\t")
        d.setdefault(f[1], {}).setdefault(f[0], []).append(tuple(float(x) for x in f[3:7])); qs.add(f[2])
    print(f"# {len(qs)} quality points")
    print(f"ours vs cwebp\t{fmt(both(d['cwebp'], d['ours']))}")
elif mode == "pair611":
    ga, ra = load_planes(sys.argv[2]); gb, rb = load_planes(sys.argv[3])
    print("# gate PSNR (RGB) / SSIM 6:1:1 / SSIMU2; reported: PSNR-Y / PSNR-U / PSNR-V, and luma SSIM")
    for m in sorted(k for k in ga):
        print(f"m{m}\t{fmt(both(ga[m], gb[m]))}")
        print(f"m{m} planes\t{fmt(both(ra[m], rb[m]))}")
        ls = both(ra[(m, 'ssim')], rb[(m, 'ssim')])[0]
        print(f"m{m} luma SSIM\tgate {ls[3]:+.3f}%  worst {ls[4][0]:+.2f}% ({'within' if ls[4][0] <= 2.0 else 'OVER'} the 2% worst-image limit)")

