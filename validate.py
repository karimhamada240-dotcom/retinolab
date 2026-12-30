"""Compare the physics-based estimate with the reference refraction of recorded sessions (NO training).
Optionally fit a 2-parameter correction (scale a, offset b) of the spherical equivalent - needs only ~10 eyes.
python validate.py sessions [--fit]"""
import argparse, glob, json, os
import numpy as np
from train_calibration import load_rows
from optics import estimate_sweeps, fit_refraction


def to_minus(sph, cyl, axis):
    if cyl > 0: return sph + cyl, -cyl, (axis + 90) % 180
    return sph, cyl, axis


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("root", nargs="?", default="sessions"); ap.add_argument("--fit", action="store_true")
    ap.add_argument("--rot", type=float, default=0.0)
    a = ap.parse_args()
    est_M, ref_M, cyl_e, cyl_r, ax_err, names = [], [], [], [], [], []
    for mp in sorted(glob.glob(os.path.join(a.root, "*", "meta.json"))):
        d = os.path.dirname(mp); fp = os.path.join(d, "features.csv")
        if not os.path.exists(fp): continue
        m = json.load(open(mp))
        try:
            s, c = float(m["ref_sphere"]), float(m.get("ref_cyl") or 0); ax = float(m.get("ref_axis") or 0)
            wd, L = float(m["wd_cm"]), float(m.get("lens_d") or 0)
        except Exception:
            continue
        e = fit_refraction(estimate_sweeps(load_rows(fp), wd, L, a.rot))
        if not e: continue
        s, c, ax = to_minus(s, c, ax)
        est_M.append(e["M"]); ref_M.append(s + c / 2); names.append(os.path.basename(d))
        if e.get("cyl") is not None:
            cyl_e.append(e["cyl"]); cyl_r.append(c)
            if e["axis"] is not None and c < -0.5:
                dd = abs(e["axis"] - ax) % 180; ax_err.append(min(dd, 180 - dd))
    est_M, ref_M = np.array(est_M), np.array(ref_M)
    print("sessions with an estimate:", len(est_M))
    if len(est_M) < 3: raise SystemExit("not enough sessions")
    err = est_M - ref_M
    def rep(x): return "MAE %.2f D | within 0.5 D: %.0f%% | within 1.0 D: %.0f%%" % (np.mean(np.abs(x)), 100 * np.mean(np.abs(x) <= .5), 100 * np.mean(np.abs(x) <= 1))
    print("Spherical equivalent  :", rep(err), "| bias %+.2f D" % np.mean(err))
    if cyl_e: print("Cylinder (n=%d)       : MAE %.2f D" % (len(cyl_e), np.mean(np.abs(np.array(cyl_e) - np.array(cyl_r)))))
    if ax_err: print("Axis (ref cyl>=0.5, n=%d): median error %.0f deg" % (len(ax_err), np.median(ax_err)))
    if a.fit:
        if len(est_M) < 8: raise SystemExit("need >= 8 sessions to fit")
        loo = []
        for i in range(len(est_M)):
            k = np.arange(len(est_M)) != i
            A = np.column_stack([est_M[k], np.ones(k.sum())]); a_, b_ = np.linalg.lstsq(A, ref_M[k], rcond=None)[0]
            loo.append(a_ * est_M[i] + b_ - ref_M[i])
        print("After 2-parameter fit (leave-one-out):", rep(np.array(loo)))
        A = np.column_stack([est_M, np.ones(len(est_M))]); a_, b_ = np.linalg.lstsq(A, ref_M, rcond=None)[0]
        json.dump(dict(a=float(a_), b=float(b_), n=int(len(est_M))), open("calibration_simple.json", "w"))
        print("saved calibration_simple.json  (a=%.3f, b=%+.3f)" % (a_, b_))
