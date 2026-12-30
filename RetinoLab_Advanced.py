"""RetinoLab - live capture + analysis for a streak retinoscope with a camera.
Run:  python retinolab_app.py"""
import csv, datetime, json, os, queue, subprocess, sys, threading, time
from collections import deque
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from analysis import FrameAnalyzer, draw_overlay, aggregate, estimate_net, load_calibration, interpret, STATE_COLOR
from optics import estimate_sweeps, fit_refraction, format_estimate, apply_simple_cal
import analyze_video
from capture import Capture

HERE = os.path.dirname(os.path.abspath(__file__))
SESSIONS = os.path.join(HERE, "sessions")
CAL_PATH = os.path.join(HERE, "calibration.json")
SIMPLE_CAL_PATH = os.path.join(HERE, "calibration_simple.json")
SETTINGS = os.path.join(HERE, "settings.json")


class App:
    def __init__(self, root):
        self.root = root
        root.title("RetinoLab - retinoscopy capture & analysis (experimental)")
        self.cap, self.an, self.last_fid = None, FrameAnalyzer(), -1
        self.recording, self.last_session = False, None
        self.cal = load_calibration(CAL_PATH)
        self.scal = load_calibration(SIMPLE_CAL_PATH)
        self.q = queue.Queue()
        self.cfg = {}
        try: self.cfg = json.load(open(SETTINGS))
        except Exception: pass
        self.build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<space>", lambda e: self.toggle_rec() if root.focus_get().winfo_class() not in ("Entry", "TEntry", "TCombobox", "Spinbox", "TSpinbox") else None)
        self.tick()

    # ---------------- UI ----------------
    def build(self):
        r = self.root
        left = ttk.Frame(r); left.grid(row=0, column=0, sticky="n", padx=6, pady=6)
        mid = ttk.Frame(r); mid.grid(row=0, column=1, sticky="n", padx=4, pady=6)
        right = ttk.Frame(r); right.grid(row=0, column=2, sticky="n", padx=4, pady=6)
        self.video = tk.Label(left, bg="black", width=60, height=30); self.video.pack()
        self.state_var = tk.StringVar(value="-"); self.interp_var = tk.StringVar(); self.stats_var = tk.StringVar()
        self.warn_var = tk.StringVar(); self.est_var = tk.StringVar(); self.refr_var = tk.StringVar(value="Refraction estimate: (sweep the streak)"); self.rec_var = tk.StringVar(value="Not recording")
        self.state_lbl = tk.Label(left, textvariable=self.state_var, font=("Arial", 22, "bold"), width=14)
        self.state_lbl.pack(pady=(6, 0))
        ttk.Label(left, textvariable=self.interp_var, wraplength=440).pack()
        ttk.Label(left, textvariable=self.stats_var).pack()
        self.refr_lbl = tk.Label(left, textvariable=self.refr_var, font=("Arial", 12, "bold"), wraplength=440, justify="center")
        self.refr_lbl.pack(pady=3)
        ttk.Label(left, textvariable=self.est_var, foreground="#0a5").pack()
        tk.Label(left, textvariable=self.warn_var, fg="#c00", wraplength=440, justify="left").pack()
        ttk.Label(left, textvariable=self.rec_var, font=("Arial", 11, "bold")).pack()

        def row(parent, label, widget_factory, rown):
            ttk.Label(parent, text=label).grid(row=rown, column=0, sticky="w", pady=1)
            w = widget_factory(parent); w.grid(row=rown, column=1, sticky="we", pady=1); return w

        cam = ttk.LabelFrame(mid, text="1. Camera / video"); cam.pack(fill="x", pady=3)
        self.src = row(cam, "Source (0,1.. / URL / file)", lambda p: ttk.Entry(p, width=26), 0)
        self.src.insert(0, self.cfg.get("source", "0"))
        self.res = row(cam, "Resolution", lambda p: ttk.Combobox(p, values=["default", "640x480", "1280x720", "1920x1080"], width=12, state="readonly"), 1)
        self.res.set(self.cfg.get("res", "1280x720"))
        self.fpsb = row(cam, "FPS", lambda p: ttk.Combobox(p, values=["default", "30", "60"], width=12, state="readonly"), 2)
        self.fpsb.set(self.cfg.get("fps", "60"))
        b = ttk.Frame(cam); b.grid(row=3, column=0, columnspan=2, pady=3)
        ttk.Button(b, text="Open", command=self.open_source).pack(side="left", padx=2)
        ttk.Button(b, text="Video file...", command=self.pick_file).pack(side="left", padx=2)
        ttk.Button(b, text="Close", command=self.close_source).pack(side="left", padx=2)
        self.manual = tk.IntVar(value=1)
        ttk.Checkbutton(cam, text="Manual exposure", variable=self.manual).grid(row=4, column=0, sticky="w")
        self.exp = tk.Scale(cam, from_=-13, to=0, orient="horizontal", label="Exposure (lower = darker)", length=220)
        self.exp.set(self.cfg.get("exp", -6)); self.exp.grid(row=5, column=0, columnspan=2)
        self.gain = tk.Scale(cam, from_=0, to=255, orient="horizontal", label="Gain", length=220)
        self.gain.set(self.cfg.get("gain", 0)); self.gain.grid(row=6, column=0, columnspan=2)
        ttk.Button(cam, text="Apply exposure", command=self.apply_exp).grid(row=7, column=0, columnspan=2)
        self.exp_msg = tk.StringVar(); ttk.Label(cam, textvariable=self.exp_msg, wraplength=240).grid(row=8, column=0, columnspan=2)

        ses = ttk.LabelFrame(right, text="2. Session"); ses.pack(fill="x", pady=3)
        self.f = {}
        for i, (k, lab, dflt) in enumerate([("patient", "Patient code (no name)", ""), ("eye", "Eye (OD/OS)", "OD"),
                                            ("wd", "Working distance (cm)", self.cfg.get("wd", "50")),
                                            ("sleeve", "Sleeve (plano/concave)", self.cfg.get("sleeve", "plano")),
                                            ("lens", "Trial lens in front of eye (D)", "0"),
                                            ("ref_sphere", "Reference sphere (D, minus-cyl)", ""), ("ref_cyl", "Reference cylinder (D)", ""),
                                            ("ref_axis", "Reference axis", ""), ("notes", "Notes", "")]):
            e = row(ses, lab, lambda p: ttk.Entry(p, width=16), i); e.insert(0, dflt); self.f[k] = e
        self.rec_btn = ttk.Button(right, text="START recording  (Space)", command=self.toggle_rec); self.rec_btn.pack(fill="x", pady=4)
        ttk.Button(right, text="Update reference of last session", command=self.update_ref).pack(fill="x")
        ttk.Button(right, text="Open sessions folder", command=self.open_folder).pack(fill="x", pady=2)

        adv = ttk.LabelFrame(mid, text="Advanced (analysis)"); adv.pack(fill="x", pady=3)
        self.rmin = row(adv, "Iris radius min % of width", lambda p: ttk.Spinbox(p, from_=1, to=20, increment=0.5, width=6), 0); self.rmin.set(1.5)
        self.rmax = row(adv, "Iris radius max % of width", lambda p: ttk.Spinbox(p, from_=2, to=30, increment=0.5, width=6), 1); self.rmax.set(10)
        self.pr = row(adv, "Pupil/iris radius (0=auto)", lambda p: ttk.Spinbox(p, from_=0.0, to=0.8, increment=0.05, width=6), 2); self.pr.set(0)
        self.rot = row(adv, "Image rotation offset (deg)", lambda p: ttk.Spinbox(p, from_=-180, to=180, increment=5, width=6), 3); self.rot.set(0)
        self.out = tk.Text(right, width=40, height=14, wrap="word"); self.out.pack(pady=4)

    # ---------------- source ----------------
    def open_source(self):
        self.close_source()
        w = h = 0
        if self.res.get() not in ("default", ""):
            w, h = map(int, self.res.get().split("x"))
        fps = int(self.fpsb.get()) if self.fpsb.get().isdigit() else 0
        c = Capture(self.src.get().strip(), w, h, fps)
        if not c.opened():
            messagebox.showerror("RetinoLab", "Could not open the source. Try another camera index, a URL, or a file path.")
            return
        self.cap = c; c.start()
        if not c.is_file and self.manual.get():
            time.sleep(0.3); self.exp_msg.set(c.set_exposure(True, self.exp.get(), self.gain.get()))
        self.an = FrameAnalyzer(); self.last_fid = -1
        self.save_cfg()

    def pick_file(self):
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
        if p:
            self.src.delete(0, "end"); self.src.insert(0, p); self.open_source()

    def close_source(self):
        if self.recording: self.toggle_rec()
        if self.cap:
            self.cap.stop_flag = True; self.cap = None

    def apply_exp(self):
        if self.cap and not self.cap.is_file:
            self.exp_msg.set(self.cap.set_exposure(bool(self.manual.get()), self.exp.get(), self.gain.get()))
        self.save_cfg()

    def save_cfg(self):
        try:
            json.dump(dict(source=self.src.get(), res=self.res.get(), fps=self.fpsb.get(), exp=self.exp.get(),
                           gain=self.gain.get(), wd=self.f["wd"].get(), sleeve=self.f["sleeve"].get()), open(SETTINGS, "w"))
        except Exception:
            pass

    # ---------------- recording ----------------
    def meta(self):
        m = {k: e.get().strip() for k, e in self.f.items()}
        m["wd_cm"] = m.pop("wd"); m["lens_d"] = m.pop("lens")
        return m

    def toggle_rec(self):
        if not self.recording:
            if not self.cap or self.cap.is_file:
                messagebox.showinfo("RetinoLab", "Open a live camera first (recording is for live camera only).")
                return
            m = self.meta()
            if not m["patient"]:
                messagebox.showinfo("RetinoLab", "Enter a patient code first."); return
            try: float(m["wd_cm"]); float(m["lens_d"] or 0)
            except ValueError:
                messagebox.showinfo("RetinoLab", "Working distance and lens must be numbers."); return
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            self.sdir = os.path.join(SESSIONS, "%s_%s_%s" % (m["patient"], m["eye"], stamp)); os.makedirs(self.sdir, exist_ok=True)
            if not self.cap.start_recording(os.path.join(self.sdir, "raw.avi")):
                messagebox.showerror("RetinoLab", "Could not start recording (no frames yet?)."); return
            self.rec_t0, self.recording, self.cur_meta = time.time(), True, m
            self.rec_btn.config(text="STOP & analyse  (Space)")
        else:
            times = self.cap.stop_recording(); self.recording = False
            self.rec_btn.config(text="START recording  (Space)"); self.rec_var.set("Analysing...")
            m = self.cur_meta; m["camera_source"] = self.src.get(); m["resolution"] = self.res.get()
            m["recorded"] = datetime.datetime.now().isoformat(timespec="seconds"); m["frames"] = len(times)
            json.dump(m, open(os.path.join(self.sdir, "meta.json"), "w"), indent=2)
            with open(os.path.join(self.sdir, "frame_times.csv"), "w") as fh:
                fh.write("t\n"); fh.writelines("%.5f\n" % t for t in times)
            self.last_session = self.sdir
            kw = dict(r_min_frac=float(self.rmin.get()) / 100, r_max_frac=float(self.rmax.get()) / 100, pupil_ratio=float(self.pr.get()))
            self.cur_rot = float(self.rot.get() or 0)
            threading.Thread(target=self.offline, args=(self.sdir, m, times, kw, self.cur_rot), daemon=True).start()

    def offline(self, d, m, times, kw, rot=0.0):
        try:
            s, _, _ = analyze_video.run(os.path.join(d, "raw.avi"), float(m["wd_cm"]), d, float(m["lens_d"] or 0),
                                        times=times, cal=self.cal, an_kwargs=kw, rot=rot, simple_cal=self.scal)
            self.q.put(("summary", s))
        except Exception as e:
            self.q.put(("error", str(e)))

    def update_ref(self):
        if not self.last_session:
            messagebox.showinfo("RetinoLab", "No session recorded yet."); return
        p = os.path.join(self.last_session, "meta.json"); m = json.load(open(p))
        for k in ("ref_sphere", "ref_cyl", "ref_axis", "notes"):
            m[k] = self.f[k].get().strip()
        json.dump(m, open(p, "w"), indent=2); self.out.insert("end", "Reference updated for %s\n" % os.path.basename(self.last_session))

    def open_folder(self):
        os.makedirs(SESSIONS, exist_ok=True)
        if sys.platform.startswith("win"): os.startfile(SESSIONS)
        elif sys.platform == "darwin": subprocess.call(["open", SESSIONS])
        else: subprocess.call(["xdg-open", SESSIONS])

    # ---------------- main loop ----------------
    def tick(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "summary":
                    self.rec_var.set("Saved: " + os.path.basename(self.last_session or ""))
                    self.out.insert("end", json.dumps({k: val[k] for k in ("refraction_text", "verdict", "verdict_share", "interpretation", "eye_found_frac", "median_iris_radius_px", "warnings")}, indent=1) + "\n")
                    self.out.see("end")
                else:
                    self.rec_var.set("Analysis error"); self.out.insert("end", "ERROR: %s\n" % val)
        except queue.Empty:
            pass
        c = self.cap
        if c is not None:
            if c.ended:
                self.rec_var.set("Video ended")
            with c.lock:
                item, fid = c.latest, c.fid
            if item is not None and fid != self.last_fid:
                self.last_fid = fid
                self.an.r_min_frac, self.an.r_max_frac = self.num(self.rmin, 1.5) / 100, self.num(self.rmax, 10) / 100
                self.an.pupil_ratio, self.an.wd_cm = self.num(self.pr, 0.0), self.num(self.f["wd"], 50)
                frame, t = item
                row, vis, info = self.an.process(frame, t, fid)
                img = draw_overlay(frame, row, vis, info, self.an.hist)
                self.show(img); self.update_info(row, info, c)
        if self.recording:
            self.rec_var.set("REC  %.0f s   (%d frames)" % (time.time() - self.rec_t0, len(self.cap.times)))
        self.root.after(15, self.tick)

    @staticmethod
    def num(w, default):
        try: return float(w.get())
        except ValueError: return default

    def show(self, img):
        h, w = img.shape[:2]
        s = min(480 / w, 560 / h)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        im = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.video.config(image=im, width=im.width(), height=im.height()); self.video.image = im

    def update_info(self, row, info, c):
        b, g, r = STATE_COLOR.get(info["state"], (255, 255, 255))
        self.state_var.set(info["state"]); self.state_lbl.config(fg="#%02x%02x%02x" % (r, g, b), bg="#202020")
        wd, lens = self.num(self.f["wd"], 50), self.num(self.f["lens"], 0)
        self.interp_var.set(interpret(info["state"], wd, lens))
        self.stats_var.set("conf %.2f | fill %s | iris r %.0f px | %.0f fps" % (
            info["conf"], "-" if not np.isfinite(info["fill"]) else "%.0f%%" % (100 * info["fill"]),
            row["r_iris"] if np.isfinite(row["r_iris"]) else 0, c.fps()))
        self.warn_var.set("\n".join(info["warn"]))
        est = None
        if self.cal and len(self.an.hist) >= 60:
            est = estimate_net(self.cal, aggregate(list(self.an.hist)[-90:], wd, lens), wd, lens)
        self.est_var.set("" if est is None else "ML calibrated estimate (net SE): %+.2f D  [experimental]" % est)
        self.nframes = getattr(self, "nframes", 0) + 1
        if self.nframes % 30 == 0 and len(self.an.hist) >= 40:
            e = apply_simple_cal(fit_refraction(estimate_sweeps(list(self.an.hist)[-1800:], wd, lens, self.num(self.rot, 0))), self.scal)
            q = str((e or {}).get("quality", ""))
            self.refr_var.set("Refraction estimate: " + format_estimate(e))
            self.refr_lbl.config(fg="#0a7a2f" if q == "GOOD" else ("#b36b00" if q == "FAIR" else "#c00000"))

    def close(self):
        self.close_source(); self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
