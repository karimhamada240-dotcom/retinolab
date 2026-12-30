"""RetinoLab - core analysis (no GUI).
Per-frame: find iris/pupil, measure retinal reflex inside the pupil, track the
streak light on the skin, then decide WITH / AGAINST / NEUTRAL from the
relative motion of the two (reflex vs streak)."""
import math
from collections import deque
import cv2
import numpy as np

FEATURE_COLS = ["t", "frame", "cx", "cy", "r_iris", "r_pupil", "found", "lit_frac",
                "sat_frac", "mean_in", "max_in", "ref_pos", "ref_width", "ref_angle",
                "streak_pos", "streak_angle", "streak_ok", "state", "corr", "ref_plo", "ref_phi", "streak_px"]


class FrameAnalyzer:
    def __init__(self, wd_cm=50.0, pupil_ratio=0.0, r_min_frac=0.015, r_max_frac=0.10):
        self.wd_cm = wd_cm
        self.pupil_ratio = pupil_ratio      # pupil radius / iris radius
        self.r_min_frac = r_min_frac        # iris radius range as fraction of frame width
        self.r_max_frac = r_max_frac
        self.center = None                  # smoothed (x, y, r)
        self.lost = 0
        self.hist = deque(maxlen=2400)       # rows of per-frame features
        self.axis = None                    # streak normal axis (unit vector), kept stable
        self._ang2 = None
        self._bg, self._D, self._sf = None, None, 1.0
        self._rej = 0
        self._rp_hist = deque(maxlen=240)

    # ---------- iris / pupil ----------
    def _find_eye(self, gray):
        h, w = gray.shape
        small_k = 0.5 if w > 700 else 1.0
        g = cv2.resize(gray, None, fx=small_k, fy=small_k) if small_k != 1 else gray
        g = cv2.GaussianBlur(g, (7, 7), 1.5)
        rmin = max(8, int(self.r_min_frac * g.shape[1]))
        rmax = max(rmin + 4, int(self.r_max_frac * g.shape[1]))
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=g.shape[1] // 3,
                             param1=80, param2=22, minRadius=rmin, maxRadius=rmax)
        if c is None:
            return None
        best, best_score = None, -1e9
        for x, y, r in c[0][:8]:
            xi, yi, ri = int(x), int(y), int(r)
            if ri < 3:
                continue
            m = np.zeros(g.shape, np.uint8)
            cv2.circle(m, (xi, yi), max(1, int(ri * 0.8)), 255, -1)
            ring = np.zeros(g.shape, np.uint8)
            cv2.circle(ring, (xi, yi), int(ri * 1.5), 255, -1)
            cv2.circle(ring, (xi, yi), int(ri * 1.1), 0, -1)
            inner = cv2.mean(g, mask=m)[0]
            outer = cv2.mean(g, mask=ring)[0]
            score = (outer - inner)                  # dark iris inside brighter surround
            if self.center is not None:              # prefer continuity
                score -= 0.8 * math.hypot(x / small_k - self.center[0], y / small_k - self.center[1])
            if score > best_score:
                best, best_score = (x / small_k, y / small_k, r / small_k), score
        return best

    def _update_center(self, det):
        """Robust, slowly-varying eye centre: single-frame detections that jump (e.g. when the streak
        lights the sclera) are ignored, because all positions are measured relative to this centre."""
        if det is None:
            self.lost += 1
            if self.lost > 45:
                self.center, self._rej = None, 0
            return False
        self.lost = 0
        if self.center is None:
            self.center, self._rej = list(det), 0
            return True
        dist = math.hypot(det[0] - self.center[0], det[1] - self.center[1])
        if dist > 0.3 * self.center[2] and self._rej < 8:
            self._rej += 1                      # outlier: keep the old centre
            return True
        if self._rej >= 8:                      # the eye really moved
            self.center, self._rej = list(det), 0
            return True
        self._rej = 0
        self.center = [0.15 * det[0] + 0.85 * self.center[0], 0.15 * det[1] + 0.85 * self.center[1],
                       0.08 * det[2] + 0.92 * self.center[2]]
        return True

    # ---------- adaptive reflex threshold / pupil size ----------
    def _lit_thr(self, gray, cx, cy, ri):
        h, w = gray.shape
        R = int(ri * 0.62) + 1
        x0, x1, y0, y1 = max(0, int(cx) - R), min(w, int(cx) + R + 1), max(0, int(cy) - R), min(h, int(cy) + R + 1)
        roi = gray[y0:y1, x0:x1].astype(np.float32)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        big = d2 <= (0.6 * ri) ** 2
        if big.sum() < 30:
            return None, np.nan
        ann = np.zeros_like(big)
        a0, a1 = max(0, int(cx - ri)), min(w, int(cx + ri) + 1)
        b0, b1 = max(0, int(cy - ri)), min(h, int(cy + ri) + 1)
        sub = gray[b0:b1, a0:a1]
        yy2, xx2 = np.mgrid[b0:b1, a0:a1]
        dd = (xx2 - cx) ** 2 + (yy2 - cy) ** 2
        iris = sub[(dd >= (0.7 * ri) ** 2) & (dd <= (0.95 * ri) ** 2)]
        base = float(np.median(iris)) if iris.size > 20 else float(np.median(roi[big]))
        p99 = float(np.percentile(roi[big], 99.5))
        if p99 - base < 40:
            return None, np.nan
        thr = base + max(30.0, 0.4 * (p99 - base))
        lit = (roi > thr) & big
        n = int(lit.sum())
        return thr, (math.sqrt(n / math.pi) if n >= 10 else np.nan)

    def _rp(self, ri):
        if self.pupil_ratio and self.pupil_ratio > 0:
            return ri * self.pupil_ratio
        if len(self._rp_hist) >= 15:
            return float(np.clip(np.percentile(self._rp_hist, 85), 0.18 * ri, 0.6 * ri))
        return 0.4 * ri

    # ---------- reflex inside pupil ----------
    def _reflex(self, gray, cx, cy, rp, n_vec=None, thr=None):
        h, w = gray.shape
        x0, x1 = max(0, int(cx - rp - 2)), min(w, int(cx + rp + 3))
        y0, y1 = max(0, int(cy - rp - 2)), min(h, int(cy + rp + 3))
        roi = gray[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= rp * rp
        if inside.sum() < 20:
            return None
        v = roi[inside].astype(np.float32)
        # glints: tiny saturated dots; ignore them for the reflex mask
        lit = (roi.astype(np.float32) > thr) & inside if thr is not None else np.zeros_like(inside)
        lit_u8 = lit.astype(np.uint8)
        lit_u8 = cv2.morphologyEx(lit_u8, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n_lit = int(lit_u8.sum())
        out = dict(lit_frac=n_lit / float(inside.sum()), sat_frac=float((v >= 250).mean()),
                   mean_in=float(v.mean()), max_in=float(v.max()),
                   ref_pos=np.nan, ref_width=np.nan, ref_angle=np.nan, ref_plo=np.nan, ref_phi=np.nan)
        if n_lit >= 12:
            ys, xs = np.nonzero(lit_u8)
            xs = xs + x0 - cx
            ys = ys + y0 - cy
            out["_cx"], out["_cy"] = float(xs.mean()), float(ys.mean())
            cov = np.cov(np.vstack([xs, ys])) if n_lit > 3 else np.eye(2)
            ev, evec = np.linalg.eigh(cov)
            major = evec[:, 1]
            out["ref_angle"] = math.degrees(math.atan2(major[1], major[0])) % 180
            out["ref_width"] = float(4 * math.sqrt(max(ev[0], 1e-6)) / max(rp, 1))
            if n_vec is not None:                       # free edge of the reflex band along the sweep normal (px)
                nx, ny = float(n_vec[0]), float(n_vec[1])
                p = xs * nx + ys * ny
                q = -xs * ny + ys * nx
                strip = np.abs(q) <= 0.35 * rp
                if strip.sum() >= 4:
                    plo, phi = float(p[strip].min()), float(p[strip].max())
                    bound, tol = 0.937 * rp, max(1.5, 0.1 * rp)
                    tlo, thi = plo <= -bound + tol, phi >= bound - tol
                    if not tlo:
                        out["ref_plo"] = plo            # trailing edge is free (not clipped by the pupil)
                    if not thi:
                        out["ref_phi"] = phi            # leading edge is free
        return out

    # ---------- streak on the skin ----------
    def _update_bg(self, gray):
        """Lower-envelope background (what the scene looks like WITHOUT the sweeping streak)."""
        w = gray.shape[1]
        self._sf = min(1.0, 320.0 / w)
        gs = cv2.resize(gray, None, fx=self._sf, fy=self._sf, interpolation=cv2.INTER_AREA) if self._sf < 1 else gray
        gs = cv2.GaussianBlur(gs, (5, 5), 1.2).astype(np.float32)
        if self._bg is None or self._bg.shape != gs.shape:
            self._bg = gs.copy()
        else:
            self._bg = np.minimum(gs, self._bg + 1.0)           # drops at once, rises slowly
        self._D = np.maximum(gs - self._bg, 0.0)

    def _streak(self, gray, cx, cy, ri):
        D, sf = self._D, self._sf
        h, w = D.shape
        cxs, cys, ris = cx * sf, cy * sf, ri * sf
        R = ris * 6
        x0, x1 = max(0, int(cxs - R)), min(w, int(cxs + R))
        y0, y1 = max(0, int(cys - R)), min(h, int(cys + R))
        roi = D[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - cxs) ** 2 + (yy - cys) ** 2
        ring = (d2 > (ris * 1.15) ** 2) & (d2 < R * R)
        if ring.sum() < 200:
            return None
        dm = float(np.percentile(roi[ring], 99))
        if dm < 20:
            return None                                          # no streak visible
        wgt = np.where(ring & (roi > 0.4 * dm), roi, 0.0)
        tot = float(wgt.sum())
        if tot <= 0 or (wgt > 0).sum() < 0.01 * ring.sum():
            return None
        xs, ys = xx - cxs, yy - cys
        mx, my = float((wgt * xs).sum() / tot), float((wgt * ys).sum() / tot)
        cxx = float((wgt * (xs - mx) ** 2).sum() / tot); cyy = float((wgt * (ys - my) ** 2).sum() / tot)
        cxy = float((wgt * (xs - mx) * (ys - my)).sum() / tot)
        ev, evec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
        if ev[1] < 1e-6 or (ev[1] / max(ev[0], 1e-6)) < 1.3:
            return None
        major = evec[:, 1]
        a2 = 2 * math.atan2(major[1], major[0])
        strong = (ev[1] / max(ev[0], 1e-6)) > 2.0
        if self._ang2 is None:
            self._ang2 = np.array([math.cos(a2), math.sin(a2)])
        elif strong:
            self._ang2 = 0.8 * self._ang2 + 0.2 * np.array([math.cos(a2), math.sin(a2)])
        ang_rad = 0.5 * math.atan2(self._ang2[1], self._ang2[0])
        major_s = np.array([math.cos(ang_rad), math.sin(ang_rad)])
        normal = np.array([-major_s[1], major_s[0]])
        if self.axis is None:
            self.axis = normal.copy()
        n_vec = normal if np.dot(normal, self.axis) >= 0 else -normal
        self.axis = n_vec
        pos = (mx * n_vec[0] + my * n_vec[1]) / sf / max(ri, 1)      # in iris radii
        return pos, math.degrees(ang_rad) % 180, n_vec

    # ---------- main ----------
    def process(self, frame, t, idx):
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._update_bg(gray)
        found = self._update_center(self._find_eye(gray))
        row = {k: np.nan for k in FEATURE_COLS}
        row.update(t=t, frame=idx, found=int(found), streak_ok=0, state="NO EYE")
        vis = {}
        if self.center is not None:
            cx, cy, ri = self.center
            thr, r_blob = self._lit_thr(gray, cx, cy, ri)
            if np.isfinite(r_blob):
                self._rp_hist.append(r_blob)
            rp = self._rp(ri)
            row.update(cx=cx, cy=cy, r_iris=ri, r_pupil=rp)
            st = self._streak(gray, cx, cy, ri)
            ref = self._reflex(gray, cx, cy, rp, st[2] if st is not None else None, thr)
            if ref:
                for k in ("lit_frac", "sat_frac", "mean_in", "max_in", "ref_width", "ref_angle", "ref_plo", "ref_phi"):
                    row[k] = ref[k]
                if "_cx" in ref and st is not None:
                    n_vec = st[2]
                    row["ref_pos"] = (ref["_cx"] * n_vec[0] + ref["_cy"] * n_vec[1]) / max(rp, 1)
                    vis["ref_pt"] = (cx + ref["_cx"], cy + ref["_cy"])
            if st is not None:
                row["streak_pos"], row["streak_angle"] = st[0], st[1]
                row["streak_px"] = st[0] * ri
                row["streak_ok"] = 1
                vis["axis"] = st[2]
        self.hist.append(row)
        info = self.decide()
        row["state"], row["corr"] = info["state"], info["corr"]
        return row, vis, info

    # ---------- decision over a sliding window ----------
    def decide(self, win=30):
        rows = list(self.hist)[-win:]
        info = dict(state="NO EYE", conf=0.0, corr=np.nan, fill=np.nan, warn=[], partial=0, transitions=0)
        if len(rows) < 8 or self.center is None:
            return info
        lit = np.array([r["lit_frac"] for r in rows], float)
        sat = np.array([r["sat_frac"] for r in rows], float)
        if np.isfinite(lit).any():
            info["fill"] = float(np.nanmean(lit))
        if np.isfinite(sat).any() and np.nanmean(sat) > 0.5:
            info["warn"].append("Reflex saturated: lower exposure/gain")
        if rows[-1]["r_iris"] < 14:
            info["warn"].append("Eye too small in image: move camera closer / higher resolution")
        if not np.isfinite(lit).any() or np.nanmax(lit) < 0.15:
            info["state"] = "NO REFLEX"
            return info
        on = lit > 0.5
        info["transitions"] = int(np.abs(np.diff(on.astype(int))).sum())
        partial = (lit > 0.10) & (lit < 0.90)
        info["partial"] = int(partial.sum())
        rp = np.array([r["ref_pos"] for r in rows], float)
        sp = np.array([r["streak_pos"] for r in rows], float)

        def smooth(v):
            k = np.ones(3) / 3.0
            v = np.where(np.isfinite(v), v, np.nan)
            good = np.isfinite(v)
            if good.sum() < 4:
                return v
            vv = np.interp(np.arange(len(v)), np.nonzero(good)[0], v[good])
            return np.convolve(vv, k, mode="same")
        dr, ds = np.gradient(smooth(rp)), np.gradient(smooth(sp))
        use = partial & np.isfinite(rp) & np.isfinite(sp)
        use[0] = use[-1] = False
        # reflex that flashes on/off over the whole pupil with few partial frames -> neutral-like
        if info["transitions"] >= 2 and info["partial"] <= 0.25 * len(rows):
            info["state"] = "NEUTRAL?"
            info["conf"] = 0.5
            return info
        if use.sum() < 4:
            info["state"] = "NO SWEEP"
            return info
        a, b = dr[use], ds[use]
        den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
        if den < 1e-9:
            info["state"] = "UNCLEAR"
            return info
        c = float((a * b).sum() / den)                      # cosine similarity (keeps the direction)
        info["corr"], info["conf"] = c, min(1.0, abs(c))
        info["state"] = "UNCLEAR" if abs(c) < 0.3 else ("WITH" if c > 0 else "AGAINST")
        return info



# ---------- interpretation / aggregation / calibrated estimate ----------
import json, os

STATES = ("WITH", "AGAINST", "NEUTRAL?", "UNCLEAR")


def threshold_net(wd_cm, lens_d=0.0):
    """Net refractive error (D) at which the reflex is neutral: L - 1/d."""
    return float(lens_d) - 100.0 / float(wd_cm)


def interpret(state, wd_cm, lens_d=0.0):
    thr = threshold_net(wd_cm, lens_d)
    if state == "WITH":
        return "WITH motion: net refraction is MORE PLUS than %+.2f D (emmetropia, hyperopia, or myopia smaller than that)" % thr
    if state == "AGAINST":
        return "AGAINST motion: net refraction is MORE MINUS than %+.2f D (myopia larger than that)" % thr
    if state == "NEUTRAL?":
        return "Near neutral: net refraction is close to %+.2f D" % thr
    return "No clear decision"


def aggregate(rows, wd_cm, lens_d=0.0):
    """Session/window level features used for the optional calibrated estimate."""
    st = [r.get("state") for r in rows if r.get("state") in STATES]
    n = max(len(st), 1)
    lit = np.array([r.get("lit_frac", np.nan) for r in rows], float)
    wid = np.array([r.get("ref_width", np.nan) for r in rows], float)
    sat = np.array([r.get("sat_frac", np.nan) for r in rows], float)
    cor = np.array([r.get("corr", np.nan) if r.get("state") in ("WITH", "AGAINST") else np.nan for r in rows], float)
    f = dict(share_with=st.count("WITH") / n, share_against=st.count("AGAINST") / n,
             share_neutral=st.count("NEUTRAL?") / n, fill_mean=float(np.nanmean(lit)) if np.isfinite(lit).any() else 0.0,
             partial_share=float(np.nanmean((lit > 0.1) & (lit < 0.9))) if np.isfinite(lit).any() else 0.0,
             width_mean=float(np.nanmean(wid)) if np.isfinite(wid).any() else 0.0,
             sat_mean=float(np.nanmean(sat)) if np.isfinite(sat).any() else 0.0,
             corr_mean=float(np.nanmean(cor)) if np.isfinite(cor).any() else 0.0)
    return f


def verdict(rows):
    st = [r.get("state") for r in rows]
    c = {k: st.count(k) for k in ("WITH", "AGAINST", "NEUTRAL?")}
    tot = sum(c.values())
    if tot < 8:
        return "UNCLEAR", 0.0, c
    k = max(c, key=c.get)
    return k, c[k] / tot, c


def load_calibration(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def estimate_net(cal, feats, wd_cm, lens_d=0.0):
    """Calibrated estimate of net spherical equivalent (D). Returns None if no calibration."""
    if not cal:
        return None
    x = np.array([feats[k] for k in cal["features"]], float)
    z = (x - np.array(cal["mean"])) / np.array(cal["std"])
    y = cal["intercept"] + float(np.dot(z, np.array(cal["coef"])))
    return threshold_net(wd_cm, lens_d) + y


# ---------- drawing ----------
STATE_COLOR = {"WITH": (80, 220, 80), "AGAINST": (60, 140, 255), "NEUTRAL?": (255, 200, 60),
               "NO REFLEX": (160, 160, 160), "NO EYE": (90, 90, 255), "NO SWEEP": (200, 200, 200),
               "UNCLEAR": (200, 200, 200)}


def draw_overlay(frame, row, vis, info, hist=None):
    img = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if np.isfinite(row.get("cx", np.nan)):
        c = (int(row["cx"]), int(row["cy"]))
        cv2.circle(img, c, int(row["r_iris"]), (0, 255, 255), 1)
        cv2.circle(img, c, int(row["r_pupil"]), (255, 0, 255), 1)
        if "ref_pt" in vis:
            cv2.circle(img, (int(vis["ref_pt"][0]), int(vis["ref_pt"][1])), 3, (0, 0, 255), -1)
        if "axis" in vis:
            a = vis["axis"]
            p2 = (int(c[0] + a[0] * row["r_iris"] * 3), int(c[1] + a[1] * row["r_iris"] * 3))
            cv2.arrowedLine(img, c, p2, (255, 128, 0), 2, tipLength=0.2)
    col = STATE_COLOR.get(info["state"], (255, 255, 255))
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, info["state"], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    cv2.putText(img, "conf %.2f  fill %.0f%%" % (info["conf"], 100 * (info["fill"] if np.isfinite(info["fill"]) else 0)),
                (190, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if hist is not None:
        img = np.vstack([img, graph_strip(hist, img.shape[1])])
    return img


def graph_strip(hist, width, height=90, n=150):
    g = np.zeros((height, width, 3), np.uint8)
    rows = list(hist)[-n:]
    for key, colr in (("ref_pos", (0, 0, 255)), ("streak_pos", (255, 160, 0))):
        v = np.array([r[key] for r in rows], float)
        if not np.isfinite(v).any():
            continue
        lo, hi = -2.5, 2.5
        pts = []
        for i, a in enumerate(v):
            if np.isfinite(a):
                x = int(i * (width - 1) / max(n - 1, 1))
                y = int(height - 1 - (np.clip(a, lo, hi) - lo) / (hi - lo) * (height - 1))
                pts.append((x, y))
        if len(pts) > 1:
            cv2.polylines(g, [np.array(pts, np.int32)], False, colr, 1)
    cv2.putText(g, "red: reflex pos   blue: streak pos", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    return g
