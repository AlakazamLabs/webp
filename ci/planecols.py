"""Column parsing for the per-plane quality rows, in one place, with a
self-test on a fixture whose Y, U and V values are all distinct, so a column
slip fails loudly instead of producing plausible numbers.

rdplanes rows:  image, method, q, bytes, bpp, PSNR-Y, PSNR-U, PSNR-V,
                SSIM-Y, SSIM-U, SSIM-V (dB)
rdours rows with PLANES=1: image, method, q, bytes, bpp, PSNR (RGB),
                SSIM (luma, dB), SSIMULACRA2, PSNR-Y, PSNR-U, PSNR-V,
                SSIM-Y, SSIM-U, SSIM-V, SSIM 6:1:1 (dB)
"""
import math


def ssim611_db(sy_db, su_db, sv_db):
    """SSIM weighted 6:1:1 over Y:U:V, from per-plane SSIM in dB, in dB."""
    lin = [1 - 10 ** (-x / 10) for x in (sy_db, su_db, sv_db)]
    return -10 * math.log10(max(1 - (6 * lin[0] + lin[1] + lin[2]) / 8, 1e-10))


def rdplanes_row(f):
    """-> dict for one rdplanes row (already split on tabs)."""
    bpp = float(f[4])
    py, pu, pv, sy, su, sv = (float(x) for x in f[5:11])
    return {"bpp": bpp, "psnr_y": py, "psnr_u": pu, "psnr_v": pv,
            "ssim_y": sy, "ssim_u": su, "ssim_v": sv, "ssim611": ssim611_db(sy, su, sv)}


def rdours_planes_row(f):
    """-> dict for one rdours PLANES=1 row (already split on tabs)."""
    bpp, psnr, ssim, u2 = (float(x) for x in f[4:8])
    py, pu, pv, sy, su, sv, s611 = (float(x) for x in f[8:15])
    return {"bpp": bpp, "psnr_rgb": psnr, "ssim_luma": ssim, "ssimu2": u2,
            "psnr_y": py, "psnr_u": pu, "psnr_v": pv,
            "ssim_y": sy, "ssim_u": su, "ssim_v": sv, "ssim611": s611}


def selftest():
    # Distinct values everywhere: a slip of one column shows.
    r = rdplanes_row("img\t4\t75\t1000\t1.25\t41.0\t42.0\t43.0\t11.0\t12.0\t13.0".split("\t"))
    assert (r["bpp"], r["psnr_y"], r["psnr_u"], r["psnr_v"]) == (1.25, 41.0, 42.0, 43.0), r
    assert (r["ssim_y"], r["ssim_u"], r["ssim_v"]) == (11.0, 12.0, 13.0), r
    assert abs(r["ssim611"] - ssim611_db(11.0, 12.0, 13.0)) < 1e-12, r
    assert 11.0 < r["ssim611"] < 13.0, r  # dominated by Y, pulled up by U and V
    o = rdours_planes_row(("img\t4\t75\t1000\t1.25\t35.0\t10.5\t70.0"
                           "\t41.0\t42.0\t43.0\t11.0\t12.0\t13.0\t11.7").split("\t"))
    assert (o["bpp"], o["psnr_rgb"], o["ssim_luma"], o["ssimu2"]) == (1.25, 35.0, 10.5, 70.0), o
    assert (o["psnr_y"], o["psnr_u"], o["psnr_v"]) == (41.0, 42.0, 43.0), o
    assert (o["ssim_y"], o["ssim_u"], o["ssim_v"], o["ssim611"]) == (11.0, 12.0, 13.0, 11.7), o
    print("PLANE COLUMNS selftest ok")


if __name__ == "__main__":
    selftest()
