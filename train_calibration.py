"""Fit the calibration (reflex features -> net spherical equivalent) from recorded sessions.
Each session folder needs meta.json (with reference sphere/cyl) and features.csv.
python train_calibration.py sessions/ --out calibration.json"""
import argparse, csv, glob, json, os
import numpy as np
from analysis import aggregate, threshold_net

FEATS = ["share_with", "share_against", "share_neutral", "fill_mean", "partial_share", "width_mean", "corr_mean"]


def load_rows(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            d = {}
            for k, v in r.items():
                if k in ("state",): d[k] = v
                else:
                    try: d[k] = float(v)
                    except Exception: d[k] = np.nan
            rows.append(d)
    return rows


def collect(root):
    X, y, subj, names = [], [], [], []
    for mp in sorted(glob.glob(os.path.join(root, "*", "meta.json"))):
        d = os.path.dirname(mp)
        fp = os.path.join(d, "features.csv")
        if not os.path.exists(fp): continue
        m = json.load(open(mp))
        try:
            se = float(m["ref_sphere"]) + float(m.get("ref_cyl") or 0) / 2.0
            wd = float(m["wd_cm"]); L = float(m.get("lens_d") or 0)
        except Exception:
            continue
        f = aggregate(load_rows(fp), wd, L)
        X.append([f[k] for k in FEATS]); y.append(se - threshold_net(wd, L))
        subj.append(m.get("patient", os.path.basename(d))); names.append(os.path.basename(d))
    return np.array(X, float), np.array(y, float), subj, names


def ridge(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return mu, sd, float(y.mean()), w


def report(err):
    a = np.abs(err)
    return dict(n=len(err), MAE=round(float(a.mean()), 2), within_0_5=round(float((a <= 0.5).mean()), 2),
                within_1_0=round(float((a <= 1.0).mean()), 2), within_2_0=round(float((a <= 2.0).mean()), 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="sessions"); ap.add_argument("--out", default="calibration.json")
    ap.add_argument("--lam", type=float, default=3.0)
    a = ap.parse_args()
    X, y, subj, names = collect(a.root)
    print("usable sessions:", len(y))
    if len(y) < 12:
        print("Need at least ~12 sessions with reference refraction (30+ recommended). Not fitting."); raise SystemExit(1)
    # leave-one-PATIENT-out (both eyes of a patient stay together)
    errs = np.zeros(len(y)); subj = np.array(subj)
    for s in np.unique(subj):
        te = subj == s
        mu, sd, b, w = ridge(X[~te], y[~te], a.lam)
        errs[te] = (b + ((X[te] - mu) / sd) @ w) - y[te]
    base = report(y - y.mean())
    print("Leave-one-patient-out error of the model :", report(errs))
    print("Baseline (always predict the mean)       :", base)
    mu, sd, b, w = ridge(X, y, a.lam)
    json.dump(dict(features=FEATS, mean=mu.tolist(), std=sd.tolist(), intercept=b, coef=w.tolist(),
                   n_sessions=int(len(y)), cv=report(errs)), open(a.out, "w"), indent=2)
    print("saved", a.out)
