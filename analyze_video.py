"""Offline analysis of a recorded video.
python analyze_video.py video.mp4 --wd 50 --out results/"""
import argparse, csv, json, os
import cv2, numpy as np
from optics import estimate_sweeps, fit_refraction, format_estimate, apply_simple_cal
from analysis import FrameAnalyzer, FEATURE_COLS, draw_overlay, verdict, interpret, aggregate, estimate_net, load_calibration


def summarize(rows, states, fps, wd_cm, lens_d=0.0, cal=None, rot=0.0, simple_cal=None):
    warn = []
    n = len(rows)
    found = np.mean([r["found"] for r in rows]) if n else 0
    sat = np.nanmean([r["sat_frac"] for r in rows]) if n else np.nan
    ri = np.nanmedian([r["r_iris"] for r in rows]) if n else np.nan
    cnt = {s: states.count(s) for s in set(states)}
    if n / max(fps, 1) < 8: warn.append("Recording shorter than 8 s")
    if found < 0.8: warn.append("Eye found in only %.0f%% of frames" % (100 * found))
    if np.isfinite(sat) and sat > 0.4: warn.append("Reflex saturated (%.0f%% of pupil pixels): lower exposure/gain" % (100 * sat))
    if np.isfinite(ri) and ri < 18: warn.append("Iris radius only %.0f px: move closer or use higher resolution" % ri)
    sweeps = estimate_sweeps(rows, wd_cm, lens_d, rot)
    est = apply_simple_cal(fit_refraction(sweeps), simple_cal)
    v, share, votes = verdict(rows)
    est_ml = estimate_net(cal, aggregate(rows, wd_cm, lens_d), wd_cm, lens_d) if cal else None
    return dict(frames=n, fps=fps, wd_cm=wd_cm, wd_diopters=round(100.0 / wd_cm, 2), lens_d=lens_d,
                verdict=v, verdict_share=round(share, 2), votes=votes, interpretation=interpret(v, wd_cm, lens_d),
                refraction_estimate=None if est is None else {k: (round(x, 2) if isinstance(x, float) else x) for k, x in est.items() if k != 'plus_form'},
                refraction_text=format_estimate(est), sweeps=[{k: (round(x, 2) if isinstance(x, float) else x) for k, x in s.items() if k in ('phi', 'S', 'P', 'sigma', 'kind')} for s in sweeps],
                calibrated_estimate_net_D=None if est_ml is None else round(est_ml, 2),
                eye_found_frac=round(float(found), 3), median_iris_radius_px=round(float(ri), 1) if np.isfinite(ri) else None,
                state_counts=cnt, warnings=warn,
                note="Experimental. WITH/AGAINST is relative to the working-distance neutral point; not a diagnosis.")


def run(path, wd, out, lens_d=0.0, save_video=True, times=None, cal=None, progress=None, an_kwargs=None, rot=0.0, simple_cal=None):
    os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    an = FrameAnalyzer(wd_cm=wd, **(an_kwargs or {}))
    rows, states, writer, i = [], [], None, 0
    while True:
        ok, f = cap.read()
        if not ok: break
        t = times[i] if times is not None and i < len(times) else i / fps
        row, vis, info = an.process(f, t, i)
        rows.append(row); states.append(info["state"])
        if save_video:
            img = draw_overlay(f, row, vis, info, an.hist)
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(out, "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
            writer.write(img)
        i += 1
        if progress and i % 15 == 0: progress(i)
    if writer: writer.release()
    with open(os.path.join(out, "features.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FEATURE_COLS); w.writeheader()
        for r in rows: w.writerow({k: r.get(k) for k in FEATURE_COLS})
    s = summarize(rows, states, fps, wd, lens_d, cal, rot, simple_cal)
    with open(os.path.join(out, "summary.json"), "w") as fh: json.dump(s, fh, indent=2)
    return s, rows, states


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--wd", type=float, default=50.0); ap.add_argument("--out", default="results"); ap.add_argument("--lens", type=float, default=0.0); ap.add_argument("--cal", default="calibration.json"); ap.add_argument("--rot", type=float, default=0.0)
    a = ap.parse_args()
    s, _, _ = run(a.video, a.wd, a.out, a.lens, cal=load_calibration(a.cal), rot=a.rot, simple_cal=load_calibration('calibration_simple.json'))
    print(json.dumps(s, indent=2))
