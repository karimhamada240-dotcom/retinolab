"""Self-test: synthetic retinoscopy videos with KNOWN refraction -> checks the estimator code.
(It validates the software logic against the optical model, NOT against real eyes.)
python selftest.py"""
import math, sys
import cv2
import numpy as np
from analysis import FrameAnalyzer
from optics import estimate_sweeps, fit_refraction, format_estimate

W, H, CX, CY, RI = 640, 480, 330, 250, 27


def render(ps, pr, nvec, theta_img, rng, wr=7.0, wb=30.0):
    img = np.empty((H, W, 3), np.float32); img[:] = (80, 90, 110)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - CX, yy - CY
    r2 = dx * dx + dy * dy
    scl = (dx / (1.9 * RI)) ** 2 + (dy / (1.1 * RI)) ** 2 <= 1
    img[scl] = (150, 160, 170)
    iris = r2 <= RI * RI
    img[iris] = (45, 55, 75)
    pup = r2 <= (0.45 * RI) ** 2
    img[pup] = (20, 25, 30)
    if ps is not None:
        p = dx * nvec[0] + dy * nvec[1]
        band = np.abs(p - ps) < wb / 2
        add = np.where(iris, 8, 90).astype(np.float32)
        img[band] += add[band][:, None]
        if pr is not None:
            rb = pup & (np.abs(p - pr) < wr / 2)
            img[rb] = (80, 150, 240)
    for gx, gy in ((CX, CY - RI - 3), (CX, CY + RI + 3)):                      # corneal glints
        cv2.circle(img, (gx, gy), 1, (255, 255, 255), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0.8) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def simulate(sph, cyl_minus, axis, wd_cm, meridians, fps=60, v=150.0, travel=75, lens=0.0, seed=0):
    d = wd_cm / 100.0
    rng = np.random.default_rng(seed)
    C = -cyl_minus
    M = sph + cyl_minus / 2
    J0, J45 = -(C / 2) * math.cos(2 * math.radians((axis + 90) % 180)), -(C / 2) * math.sin(2 * math.radians((axis + 90) % 180))
    an = FrameAnalyzer(wd_cm=wd_cm)
    idx, dirn = 0, 1
    for phi in meridians:
        R = M + J0 * math.cos(2 * math.radians(phi)) + J45 * math.sin(2 * math.radians(phi))
        dV = R - lens + 1.0 / d
        S = 1.0 / (d * dV) if abs(dV) > 0.02 else 50.0
        nvec = (math.cos(math.radians(phi)), -math.sin(math.radians(phi)))           # image coords (y down)
        theta_img = math.degrees(math.atan2(nvec[0], -nvec[1])) % 180
        n_fr = int(2 * travel / v * fps)
        for k in range(n_fr + 8):
            t = k / fps
            ps = dirn * (-travel + v * t) if k < n_fr else None
            pr = S * ps if ps is not None else None
            fr = render(ps, pr, nvec, theta_img, rng, wr=max(6.0, abs(S) * 30.0))
            an.process(fr, idx / fps, idx); idx += 1
        for _ in range(int(0.3 * fps)):
            an.process(render(None, None, nvec, theta_img, rng), idx / fps, idx); idx += 1
        dirn = -dirn
    return an, (R, M)


def run_case(name, sph, cyl, axis, wd=50, meridians=(0, 60, 120), **kw):
    an, _ = simulate(sph, cyl, axis, wd, meridians, **kw)
    sw = estimate_sweeps(list(an.hist), wd)
    est = fit_refraction(sw)
    kinds = "".join("S" if s["kind"] == "slope" else "F" for s in sw)
    print("%-28s truth %+.2f/%+.2f x%3d | est: %s  [%s]" % (name, sph, cyl, axis, format_estimate(est), kinds))
    return est


if __name__ == "__main__":
    fps = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    v = float(sys.argv[2]) if len(sys.argv) > 2 else 150.0
    print("fps", fps, "sweep speed", v, "px/s (WD 50 cm -> neutral at -2.00 D)")
    for sph in (-5.0, -3.0, -2.5, -1.0, 0.0, 1.0, 3.0):
        run_case("sphere only", sph, 0.0, 0, fps=fps, v=v)
    for sph, cyl, ax in ((-1.0, -1.5, 30), (0.5, -1.0, 90), (-2.0, -2.0, 160)):
        run_case("astigmatism", sph, cyl, ax, meridians=(0, 45, 90, 135), fps=fps, v=v)
