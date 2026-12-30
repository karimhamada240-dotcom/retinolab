"""Physics-based refraction estimate from retinoscopy sweeps (no training data needed).

Model (plano-mirror streak): the reflex edge moves in the pupil with a speed S times the speed of the
streak at the eye plane, and  S = 1 / (d * dV)  where d = working distance (m) and
dV = R_meridian - L + 1/d  is the residual vergence (D).  S>0 = WITH, S<0 = AGAINST, |S|->inf = neutral.
=>  R_meridian = L - 1/d + 1/(d*S)
Each sweep gives the power of the meridian along the sweep direction.  With >=3 different meridians
the sphere/cylinder/axis follow from  P(phi) = M + J0 cos2phi + J45 sin2phi."""
import math
import numpy as np
from analysis import threshold_net


def _circ_median_deg(angles_deg):
    a = np.radians(np.asarray(angles_deg, float)) * 2
    return (math.degrees(math.atan2(np.mean(np.sin(a)), np.mean(np.cos(a)))) / 2) % 180


def estimate_sweeps(rows, wd_cm, lens_d=0.0, rot_deg=0.0, min_travel_iris=0.35):
    d = wd_cm / 100.0
    thr = threshold_net(wd_cm, lens_d)
    n = len(rows)
    g = lambda k: np.array([r.get(k, np.nan) for r in rows], float)
    lit, plo, phi_e, sp, ang, ri = g("lit_frac"), g("ref_plo"), g("ref_phi"), g("streak_px"), g("streak_angle"), g("r_iris")
    rp = g("r_pupil")
    # sweeps = monotonic runs of the streak position (robust to the reflex being on/off)
    sp_i = sp.copy()
    good = np.isfinite(sp_i)
    if good.sum() < 6:
        return []
    sp_i = np.interp(np.arange(n), np.nonzero(good)[0], sp_i[good])
    k = np.ones(3) / 3.0
    sp_s = np.convolve(np.pad(sp_i, 1, mode="edge"), k, mode="valid")
    dsp = np.diff(sp_s)
    sg = np.where(np.abs(dsp) > 0.25, np.sign(dsp), 0)
    eps, cur_sign, start, opp = [], 0, None, 0
    for i, g_ in enumerate(sg):
        if cur_sign == 0:
            if g_ != 0: cur_sign, start, opp = g_, i, 0
        elif g_ == cur_sign or g_ == 0:
            opp = 0
        else:
            opp += 1
            if opp >= 2:
                eps.append((start, i - opp)); cur_sign, start, opp = g_, i - opp + 1, 0
    if cur_sign != 0 and start is not None:
        eps.append((start, n - 1))
    out = []
    for i0, i1 in eps:
        if i1 - i0 < 3: continue
        idx = np.arange(i0, min(i1 + 1, n))
        sidx = idx[np.isfinite(sp[idx])]
        if len(sidx) < 3: continue
        travel = abs(sp[sidx[-1]] - sp[sidx[0]])
        if np.nanmax(np.nan_to_num(lit[idx], nan=0.0)) < 0.08: continue          # no reflex during this sweep
        r_i = np.nanmedian(ri[idx])
        if not np.isfinite(r_i) or travel < min_travel_iris * r_i: continue
        phi_img = _circ_median_deg(ang[sidx][np.isfinite(ang[sidx])]) if np.isfinite(ang[sidx]).any() else np.nan
        if not np.isfinite(phi_img): continue
        theta = (-phi_img) % 180                               # streak orientation, counter-clockwise, image up = patient up
        phi = (theta + 90 + rot_deg) % 180                     # meridian measured = sweep direction
        a_l, b_l = [], []
        for i in range(i0, i1):
            j = i + 1
            if not (np.isfinite(sp[i]) and np.isfinite(sp[j])):
                continue
            for series in (plo, phi_e):                           # each free edge moves at S x streak speed
                if np.isfinite(series[i]) and np.isfinite(series[j]):
                    a_l.append(series[j] - series[i]); b_l.append(sp[j] - sp[i])
        a_l, b_l = np.array(a_l), np.array(b_l)
        sw = dict(i0=i0, i1=i1, phi=phi, n_inc=len(a_l))
        if len(a_l) >= 3 and np.sum(b_l ** 2) > 1e-6 and abs(np.sum(a_l)) > 0:
            S = float(np.sum(a_l * b_l) / np.sum(b_l ** 2))
            res = a_l - S * b_l
            se = math.sqrt(float(np.sum(res ** 2)) / max(len(a_l) - 1, 1) / float(np.sum(b_l ** 2)))
            rel = max(0.12, se / max(abs(S), 1e-3))
            S_c = S if abs(S) >= 0.1 else math.copysign(0.1, S if S != 0 else 1)
            dV = 1.0 / (d * S_c)
            sw.update(kind="slope", S=S, P=float(np.clip(thr + dV, -20, 20)), sigma=max(0.15, abs(dV) * rel))
            out.append(sw)
        elif np.nanmax(lit[i0:i1 + 1]) > 0.6 and np.nanmin(np.nan_to_num(lit[i0:i1 + 1], nan=0.0)) < 0.3:                  # reflex flashed across the pupil: near neutral
            n_part = int(np.sum((lit[i0:i1 + 1] > 0.03) & (lit[i0:i1 + 1] < 0.9)))
            v_s = float(np.nanmedian(np.abs(np.diff(sp[sidx])))) if len(sidx) > 2 else np.nan
            rpp = float(np.nanmedian(rp[idx]))
            if np.isfinite(v_s) and v_s > 0.2 and np.isfinite(rpp):
                S_low = 2 * rpp / (v_s * (n_part + 1))
                bound = 1.0 / (d * max(S_low, 0.5))
                sw.update(kind="flash", S=float("inf"), P=thr, sigma=max(0.35, bound))
                out.append(sw)
    return out


def _grade(res, sw):
    good = sum(1 for s in sw if s["kind"] == "slope" and s["sigma"] <= 1.0)
    rms = res.get("rms", 0.0)
    res["sigma"] = float(max(res["sigma"], rms / math.sqrt(max(len(sw), 1))))
    if good >= 3 and rms <= 0.75:
        res["quality"] = "GOOD"
    elif good >= 2 and rms <= 1.2:
        res["quality"] = "FAIR"
    else:
        res["quality"] = "UNRELIABLE: sweeps disagree or reflex too fast (sweep slower, >=60 fps, lower exposure)"
    return res


def fit_refraction(sweeps, min_sep_deg=25, max_sigma=2.5):
    sw = [s for s in sweeps if np.isfinite(s["P"]) and s["sigma"] <= max_sigma and (s["kind"] == "flash" or abs(s["S"]) >= 0.2)]
    if not sw:
        return None
    P = np.array([s["P"] for s in sw]); phi = np.radians([s["phi"] for s in sw]); sig = np.array([s["sigma"] for s in sw])
    w = 1.0 / sig ** 2
    # distinct meridians?
    ph = sorted(s["phi"] for s in sw)
    clusters = []
    for p in ph:
        if not clusters or min(min(abs(p - c), 180 - abs(p - c)) for c in clusters) > min_sep_deg:
            clusters.append(p)
    n_slope = sum(s["kind"] == "slope" for s in sw)
    res = dict(n_sweeps=len(sw), n_meridians=len(clusters), sweeps_slope=n_slope,
               sigma=float(1.0 / math.sqrt(np.sum(w))))
    if len(clusters) < 3:
        wm = float(np.sum(w * P) / np.sum(w))
        med = float(np.median(P))
        M = 0.5 * (wm + med)
        res.update(M=M, sph=M, cyl=None, axis=None, note="Only %d distinct meridian(s): sphere only. Rotate the streak and sweep >=3 meridians (e.g. 0, 60, 120 deg) for cylinder/axis." % len(clusters),
                   spread=float(np.max(P) - np.min(P)), rms=float(math.sqrt(np.sum(w * (P - M) ** 2) / np.sum(w))))
        return _grade(res, sw)
    A = np.column_stack([np.ones_like(phi), np.cos(2 * phi), np.sin(2 * phi)])
    ww = w.copy()
    for _ in range(4):                                           # Huber-style reweighting
        W = np.diag(ww)
        x = np.linalg.solve(A.T @ W @ A + 1e-6 * np.eye(3), A.T @ W @ P)
        r = P - A @ x
        k = 1.5 * max(np.median(np.abs(r)) * 1.4826, 0.2)
        ww = w * np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-9))
    M, J0, J45 = x
    C = 2 * math.hypot(J0, J45)
    alpha = (0.5 * math.degrees(math.atan2(-J45, -J0))) % 180 if C > 1e-6 else 0.0
    S_plus = M - C / 2
    res.update(M=float(M), rms=float(math.sqrt(np.mean(r ** 2))))
    if C < 0.25:
        res.update(sph=float(M), cyl=0.0, axis=None, note="No significant astigmatism (<0.25 D).")
    else:
        res.update(sph=float(M + C / 2), cyl=float(-C), axis=float((alpha + 90) % 180),
                   plus_form=dict(sph=float(S_plus), cyl=float(C), axis=float(alpha)))
    return _grade(res, sw)


def apply_simple_cal(est, cal):
    """Optional 2-parameter correction (scale a, offset b) of the spherical equivalent, fitted by validate.py."""
    if not est or not cal:
        return est
    M2 = cal["a"] * est["M"] + cal["b"]
    est = dict(est); delta = M2 - est["M"]
    est["M"] += delta; est["sph"] += delta
    return est


def format_estimate(est):
    if not est: return "No sweep detected yet"
    tail = "%d sweeps, %d meridian(s), +-%.2f D" % (est["n_sweeps"], est["n_meridians"], est.get("sigma", 0))
    if est.get("cyl") is None:
        t = "Sphere %+.2f D (%s)" % (est["sph"], tail)
    elif est["axis"] is None:
        t = "Sphere %+.2f D, no significant cyl (%s)" % (est["sph"], tail)
    else:
        t = "%+.2f / %+.2f x %d  (SE %+.2f D; %s)" % (est["sph"], est["cyl"], round(est["axis"]) % 180, est["M"], tail)
    q = str(est.get("quality", ""))
    if q.startswith("UNRELIABLE"):
        t = "UNRELIABLE - do not use: " + t
    elif q == "FAIR":
        t += "  [fair]"
    return t
