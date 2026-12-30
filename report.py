"""Turns the analysis rows into the simple result shown to the user:
estimated sphere (spherical equivalent), confidence, and astigmatism present / not (no cylinder value)."""
import numpy as np
from optics import estimate_sweeps, fit_refraction, apply_simple_cal


def make_result(rows, wd_cm, lens_d=0.0, scal=None):
    g = lambda k: np.array([r.get(k, np.nan) for r in rows], float)
    t = g("t")
    dur = float(np.nanmax(t) - np.nanmin(t)) if len(t) > 2 and np.isfinite(t).any() else 0.0
    fps = (len(t) - 1) / dur if dur > 0 else 0.0
    found = float(np.nanmean(g("found"))) if len(rows) else 0.0
    sat = float(np.nanmean(g("sat_frac"))) if np.isfinite(g("sat_frac")).any() else 0.0
    ri = float(np.nanmedian(g("r_iris"))) if np.isfinite(g("r_iris")).any() else 0.0

    tips = []
    if dur < 8: tips.append("Record at least 10 seconds.")
    if found < 0.8: tips.append("Keep the eye in view and the camera steady.")
    if ri and ri < 18: tips.append("Move the camera closer or use a higher resolution.")
    if sat > 0.4: tips.append("Lower the camera exposure - the reflex is washed out.")
    if 0 < fps < 40: tips.append("Use 60 fps if the camera supports it.")

    est = apply_simple_cal(fit_refraction(estimate_sweeps(rows, wd_cm, lens_d, 0.0)), scal)
    out = dict(ok=False, kind=None, degree="", sphere=None, sigma=None, confidence="low", astig="unknown", tips=tips, rough=None,
               duration=dur, fps=fps, n_sweeps=0, n_meridians=0)
    if est is None:
        tips.insert(0, "No usable sweep found. Sweep the streak slowly across the eye, several times.")
        out["tips"] = tips[:3]
        return out
    q = str(est.get("quality", ""))
    conf = "high" if q == "GOOD" else ("medium" if q == "FAIR" else "low")
    M = float(est["M"])
    out.update(rough=round(M * 4) / 4, sigma=max(0.25, float(est.get("sigma", 0.5))), confidence=conf,
               n_sweeps=est["n_sweeps"], n_meridians=est["n_meridians"])
    if conf != "low":
        out.update(ok=True, sphere=round(M * 4) / 4)
        if M <= -0.5:
            deg = "mild" if M > -3 else ("moderate" if M > -6 else "high")
            out.update(kind="myopia", degree=deg)
        elif M >= 0.5:
            deg = "mild" if M < 2 else ("moderate" if M < 5 else "high")
            out.update(kind="hyperopia", degree=deg)
        else:
            out.update(kind="normal", degree="")
        if est["n_meridians"] < 3:
            out["astig"] = "unknown"
            tips.append("For astigmatism: rotate the streak and sweep in 3+ different directions.")
        else:
            C = abs(est.get("cyl") or 0.0)
            out["astig"] = "detected" if C >= 0.75 else ("possible" if C >= 0.4 else "none")
    else:
        tips.insert(0, "Sweeps disagree or are too fast. Sweep slower, several times, in 3+ directions.")
    out["tips"] = tips[:3]
    return out
