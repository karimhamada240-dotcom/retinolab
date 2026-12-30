"""RetinoLab - simple retinoscopy analysis.  Estimated sphere + astigmatism yes/no."""
import csv, datetime, json, os, queue, subprocess, sys, threading, time
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from analysis import FrameAnalyzer, FEATURE_COLS, load_calibration
from capture import Capture
from branding import make_logo
from report import make_result
import analyze_video


def app_dir():
    return os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))


HERE = app_dir()
SESSIONS = os.path.join(HERE, "Sessions")
SETTINGS = os.path.join(HERE, "settings.json")
SCAL = load_calibration(os.path.join(HERE, "calibration_simple.json"))

BG, PANEL, CARD, LINE = "#0A0D14", "#0F131C", "#151A25", "#262D3B"
TEXT, MUTED = "#EDEAE4", "#8A93A3"
ACCENT, ACCENT_D, SEL = "#D4B478", "#B8975A", "#6F5A33"          # champagne gold
GOOD, WARN, BAD, INFO, LILAC = "#7CCBA5", "#E2A85C", "#E5766F", "#7FB2E5", "#C4A6E8"
GOOD_BG, WARN_BG, BAD_BG, INFO_BG, LILAC_BG = "#15302A", "#372A16", "#38191A", "#15283A", "#2A2140"
FONT = "Segoe UI"

CHIPS = {  # state -> (text, bg, fg)
    "idle": ("Ready", LINE, MUTED), "WITH": ("Reflex moves WITH", GOOD_BG, GOOD),
    "AGAINST": ("Reflex moves AGAINST", WARN_BG, WARN), "NEUTRAL?": ("Near neutral", INFO_BG, INFO),
    "NO EYE": ("Looking for the eye...", LINE, MUTED), "NO REFLEX": ("Waiting for the reflex...", LINE, MUTED),
    "NO SWEEP": ("Tracking...", LINE, MUTED), "UNCLEAR": ("Tracking...", LINE, MUTED),
    "busy": ("Analysing...", INFO_BG, INFO), "done": ("Done", GOOD_BG, GOOD),
}


def simple_overlay(frame, row):
    img = frame.copy()
    if np.isfinite(row.get("cx", np.nan)):
        cv2.circle(img, (int(row["cx"]), int(row["cy"])), int(row["r_iris"]), (156, 222, 74), 2, cv2.LINE_AA)
    return img


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("RetinoLab")
        self.geometry("1180x730"); self.minsize(1020, 660); self.configure(fg_color=BG)
        try:
            self.iconphoto(True, ImageTk.PhotoImage(make_logo(64)))
        except Exception:
            pass
        self.mode, self.running, self.cap, self.an = "file", False, None, None
        self.file_path, self.stop_evt, self.t0, self.frames = None, threading.Event(), 0.0, 0
        self.frame_q, self.msg_q = queue.Queue(maxsize=2), queue.Queue()
        self.cfg = {}
        try: self.cfg = json.load(open(SETTINGS))
        except Exception: pass
        self.grid_columnconfigure(1, weight=1); self.grid_rowconfigure(0, weight=1)
        self.build_sidebar(); self.build_main()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(20, self.tick)

    # ------------------------------------------------ UI
    def section(self, parent, text):
        ctk.CTkLabel(parent, text=text, font=(FONT, 11, "bold"), text_color=MUTED).pack(anchor="w", padx=12, pady=(18, 6))

    def entry(self, parent, **kw):
        kw.setdefault("height", 36)
        return ctk.CTkEntry(parent, fg_color=CARD, border_color=LINE, border_width=1, text_color=TEXT, corner_radius=10,
                            placeholder_text_color="#5C6577", **kw)

    def ghost_btn(self, parent, text, cmd, h=40):
        return ctk.CTkButton(parent, text=text, command=cmd, height=h, corner_radius=12, fg_color=CARD, hover_color=LINE,
                             border_width=1, border_color=LINE, text_color=TEXT, font=(FONT, 13, "bold"))

    def build_sidebar(self):
        sb = ctk.CTkFrame(self, width=332, corner_radius=0, fg_color=PANEL); sb.grid(row=0, column=0, sticky="nsew")
        sb.grid_propagate(False); sb.pack_propagate(False)
        top = ctk.CTkFrame(sb, fg_color="transparent"); top.pack(fill="x", padx=24, pady=(26, 8))
        self.logo = ctk.CTkImage(make_logo(128), size=(46, 46))
        ctk.CTkLabel(top, image=self.logo, text="").pack(side="left")
        box = ctk.CTkFrame(top, fg_color="transparent"); box.pack(side="left", padx=12)
        ctk.CTkLabel(box, text="RetinoLab", font=(FONT, 23, "bold"), text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(box, text="Retinoscopy analysis", font=(FONT, 12), text_color=MUTED).pack(anchor="w")

        # buttons are pinned to the bottom so they never scroll away
        self.stop_btn = ctk.CTkButton(sb, text="Stop & show result", command=self.stop, height=44, corner_radius=14, state="disabled",
                                      fg_color=CARD, hover_color=LINE, border_width=1, border_color=LINE, text_color=TEXT, font=(FONT, 14, "bold"))
        self.stop_btn.pack(side="bottom", fill="x", padx=24, pady=(8, 24))
        self.start_btn = ctk.CTkButton(sb, text="Start analysis", command=self.start, height=48, corner_radius=14,
                                       fg_color=ACCENT, hover_color=ACCENT_D, text_color="#1A1405", font=(FONT, 15, "bold"))
        self.start_btn.pack(side="bottom", fill="x", padx=24)
        ctk.CTkFrame(sb, height=1, fg_color=LINE).pack(side="bottom", fill="x", padx=24, pady=(10, 14))

        sc = ctk.CTkScrollableFrame(sb, fg_color="transparent", corner_radius=0, scrollbar_button_color="#3A4254",
                                    scrollbar_button_hover_color=ACCENT_D, scrollbar_fg_color="transparent")
        sc.pack(fill="both", expand=True, padx=(12, 4), pady=(0, 0)); self.sc = sc

        self.section(sc, "SOURCE")
        self.seg = ctk.CTkSegmentedButton(sc, values=["Video file", "Live camera"], command=self.on_mode, height=38,
                                          fg_color=CARD, selected_color=SEL, selected_hover_color=SEL,
                                          unselected_color=CARD, unselected_hover_color=LINE, text_color=TEXT,
                                          font=(FONT, 13, "bold"), corner_radius=12)
        self.seg.set("Video file"); self.seg.pack(fill="x", padx=12)
        self.src_box = ctk.CTkFrame(sc, fg_color="transparent"); self.src_box.pack(fill="x", padx=12, pady=(10, 0))
        self.file_frame = ctk.CTkFrame(self.src_box, fg_color="transparent")
        self.ghost_btn(self.file_frame, "Choose video...", self.pick_file).pack(fill="x")
        self.file_lbl = ctk.CTkLabel(self.file_frame, text="No file selected", font=(FONT, 11), text_color=MUTED, anchor="w")
        self.file_lbl.pack(fill="x", pady=(6, 0))
        self.cam_frame = ctk.CTkFrame(self.src_box, fg_color="transparent")
        ctk.CTkLabel(self.cam_frame, text="Camera number or video link", font=(FONT, 11), text_color=MUTED).pack(anchor="w")
        self.cam_entry = self.entry(self.cam_frame); self.cam_entry.insert(0, self.cfg.get("cam", "0")); self.cam_entry.pack(fill="x", pady=(4, 8))
        self.prev_btn = self.ghost_btn(self.cam_frame, "Preview camera", self.toggle_preview, 38); self.prev_btn.pack(fill="x")
        self.file_frame.pack(fill="x")

        self.section(sc, "SETTINGS")
        row = ctk.CTkFrame(sc, fg_color="transparent"); row.pack(fill="x", padx=12)
        ctk.CTkLabel(row, text="Working distance", font=(FONT, 13), text_color=TEXT).pack(side="left")
        ctk.CTkLabel(row, text="cm", font=(FONT, 12), text_color=MUTED).pack(side="right", padx=(6, 0))
        self.wd = self.entry(row, width=72, justify="center"); self.wd.insert(0, self.cfg.get("wd", "50")); self.wd.pack(side="right")
        ctk.CTkLabel(sc, text="Distance between the retinoscope and the eye. Keep the sleeve on the plano-mirror position.",
                     font=(FONT, 11), text_color=MUTED, wraplength=262, justify="left").pack(anchor="w", padx=12, pady=(6, 0))

        self.more_open = False
        self.more_btn = ctk.CTkButton(sc, text="More options  +", command=self.toggle_more, fg_color="transparent", hover_color=CARD,
                                      text_color=ACCENT, anchor="w", height=32, font=(FONT, 12, "bold"))
        self.more_btn.pack(fill="x", padx=6, pady=(14, 0))
        self.more = ctk.CTkFrame(sc, fg_color=CARD, corner_radius=14, border_width=1, border_color=LINE)

        def sub(text):
            ctk.CTkLabel(self.more, text=text, font=(FONT, 12, "bold"), text_color=TEXT).pack(anchor="w", padx=14, pady=(14, 0))
        def cap(text):
            ctk.CTkLabel(self.more, text=text, font=(FONT, 11), text_color=MUTED, wraplength=236, justify="left").pack(anchor="w", padx=14, pady=(2, 6))
        sub("Patient")
        cap("Names the session folder. Use a code, not the real name.")
        self.f_patient = self.entry(self.more, placeholder_text="Patient code", height=34); self.f_patient.pack(fill="x", padx=14)
        self.f_eye = ctk.CTkSegmentedButton(self.more, values=["OD", "OS"], height=32, fg_color=LINE, selected_color=SEL, selected_hover_color=SEL,
                                            unselected_color=LINE, unselected_hover_color=CARD, text_color=TEXT, font=(FONT, 12, "bold"))
        self.f_eye.set("OD"); self.f_eye.pack(fill="x", padx=14, pady=(8, 0))
        cap("OD = right eye, OS = left eye.")
        sub("Reference (optional)")
        cap("The real measurement from an auto-refractor or optometrist. It is saved with the session to check the app's accuracy later. It does not change the result.")
        g = ctk.CTkFrame(self.more, fg_color="transparent"); g.pack(fill="x", padx=11)
        for c in range(3): g.grid_columnconfigure(c, weight=1)
        self.f_ref = self.entry(g, placeholder_text="Sphere", height=34); self.f_ref.grid(row=0, column=0, padx=3, sticky="ew")
        self.f_refc = self.entry(g, placeholder_text="Cyl", height=34); self.f_refc.grid(row=0, column=1, padx=3, sticky="ew")
        self.f_refa = self.entry(g, placeholder_text="Axis", height=34); self.f_refa.grid(row=0, column=2, padx=3, sticky="ew")
        cap("Sphere / Cylinder in diopters, Axis in degrees.")
        sub("Camera (live only)")
        self.manual = ctk.CTkSwitch(self.more, text="Manual exposure", font=(FONT, 12), text_color=TEXT, progress_color=ACCENT_D,
                                    button_color=TEXT, button_hover_color=TEXT, fg_color=LINE, switch_width=40, switch_height=20, command=self.apply_exp)
        self.manual.select(); self.manual.pack(anchor="w", padx=14, pady=(8, 4))
        self.exp = ctk.CTkSlider(self.more, from_=-13, to=0, number_of_steps=13, progress_color=ACCENT_D, button_color=ACCENT,
                                 button_hover_color=ACCENT_D, fg_color=LINE, command=lambda v: self.apply_exp())
        self.exp.set(self.cfg.get("exp", -6)); self.exp.pack(fill="x", padx=14)
        cap("Left = darker image. Use it when the white reflex looks washed out.")
        r2 = ctk.CTkFrame(self.more, fg_color="transparent"); r2.pack(fill="x", padx=14)
        self.res = ctk.CTkOptionMenu(r2, values=["1280x720", "1920x1080", "640x480"], width=116, height=30, fg_color=LINE, button_color=LINE,
                                     button_hover_color=SEL, dropdown_fg_color=CARD, text_color=TEXT, font=(FONT, 12))
        self.res.set(self.cfg.get("res", "1280x720")); self.res.pack(side="left")
        self.fps = ctk.CTkOptionMenu(r2, values=["60", "30"], width=76, height=30, fg_color=LINE, button_color=LINE,
                                     button_hover_color=SEL, dropdown_fg_color=CARD, text_color=TEXT, font=(FONT, 12))
        self.fps.set(self.cfg.get("fps", "60")); self.fps.pack(side="right")
        ctk.CTkLabel(self.more, text="Resolution and frames per second. 60 fps is best for measuring the reflex motion.",
                     font=(FONT, 11), text_color=MUTED, wraplength=236, justify="left").pack(anchor="w", padx=14, pady=(4, 14))

    def build_main(self):
        main = ctk.CTkFrame(self, fg_color="transparent"); main.grid(row=0, column=1, sticky="nsew", padx=22, pady=22)
        main.grid_rowconfigure(0, weight=1); main.grid_columnconfigure(0, weight=1)
        self.view = ctk.CTkFrame(main, corner_radius=24, fg_color=CARD, border_width=1, border_color=LINE)
        self.view.grid(row=0, column=0, sticky="nsew")
        self.vid = tk.Label(self.view, bg=CARD, bd=0, highlightthickness=0)
        self.empty = ctk.CTkFrame(self.view, fg_color="transparent")
        self.empty.place(relx=0.5, rely=0.5, anchor="center")
        self.logo_big = ctk.CTkImage(make_logo(256), size=(72, 72))
        ctk.CTkLabel(self.empty, image=self.logo_big, text="").pack()
        ctk.CTkLabel(self.empty, text="Ready when you are", font=(FONT, 20, "bold"), text_color=TEXT).pack(pady=(14, 2))
        ctk.CTkLabel(self.empty, text="Choose a video or preview your camera,\nthen press Start analysis.", font=(FONT, 13),
                     text_color=MUTED, justify="center").pack()
        self.result_card = None

        strip = ctk.CTkFrame(main, corner_radius=18, fg_color=CARD, border_width=1, border_color=LINE, height=74)
        strip.grid(row=1, column=0, sticky="ew", pady=(16, 0)); strip.grid_propagate(False)
        strip.grid_columnconfigure(1, weight=1); strip.grid_rowconfigure(0, weight=1)
        self.chip = ctk.CTkLabel(strip, text="Ready", font=(FONT, 13, "bold"), corner_radius=12, height=36, width=210, fg_color=LINE, text_color=MUTED)
        self.chip.grid(row=0, column=0, padx=(18, 14), pady=18)
        self.bar = ctk.CTkProgressBar(strip, height=8, progress_color=ACCENT, fg_color=LINE); self.bar.set(0)
        self.bar.grid(row=0, column=1, sticky="ew", padx=6)
        right = ctk.CTkFrame(strip, fg_color="transparent"); right.grid(row=0, column=2, padx=(14, 20))
        self.time_lbl = ctk.CTkLabel(right, text="00:00", font=(FONT, 22, "bold"), text_color=TEXT); self.time_lbl.pack(anchor="e")
        self.frames_lbl = ctk.CTkLabel(right, text="0 frames", font=(FONT, 11), text_color=MUTED); self.frames_lbl.pack(anchor="e")

    # ------------------------------------------------ small helpers
    def set_chip(self, key):
        text, bg, fg = CHIPS.get(key, CHIPS["idle"])
        self.chip.configure(text=text, fg_color=bg, text_color=fg)

    def toggle_more(self):
        self.more_open = not self.more_open
        if self.more_open:
            self.more.pack(fill="x", padx=8, pady=(6, 10), after=self.more_btn); self.more_btn.configure(text="More options  -")
        else:
            self.more.pack_forget(); self.more_btn.configure(text="More options  +")

    def on_mode(self, v):
        self.mode = "file" if v == "Video file" else "camera"
        if self.mode == "file":
            self.close_camera(); self.cam_frame.pack_forget(); self.file_frame.pack(fill="x")
        else:
            self.file_frame.pack_forget(); self.cam_frame.pack(fill="x")

    def pick_file(self):
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.m4v"), ("All files", "*.*")])
        if p:
            self.file_path = p; self.file_lbl.configure(text=os.path.basename(p), text_color=TEXT)

    def get_wd(self):
        try:
            v = float(self.wd.get())
            if 10 <= v <= 300: return v
        except ValueError:
            pass
        messagebox.showinfo("RetinoLab", "Enter the working distance in cm (for example 50)."); return None

    def save_cfg(self):
        try:
            json.dump(dict(cam=self.cam_entry.get(), wd=self.wd.get(), exp=self.exp.get(), res=self.res.get(), fps=self.fps.get()), open(SETTINGS, "w"))
        except Exception:
            pass

    def show_frame(self, img):
        self.empty.place_forget()
        self.vid.place(relx=0.5, rely=0.5, anchor="center")
        W, H = max(self.view.winfo_width() - 36, 200), max(self.view.winfo_height() - 36, 200)
        h, w = img.shape[:2]; s = min(W / w, H / h)
        img = cv2.resize(img, (max(2, int(w * s)), max(2, int(h * s))), interpolation=cv2.INTER_AREA)
        im = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.vid.configure(image=im); self.vid.image = im

    # ------------------------------------------------ camera
    def open_camera(self):
        if self.cap: return True
        src = self.cam_entry.get().strip() or "0"
        w, h = map(int, self.res.get().split("x"))
        c = Capture(src, w, h, int(self.fps.get()))
        if not c.opened():
            messagebox.showerror("RetinoLab", "Could not open the camera.\nTry another number (1, 2) or paste the phone video link."); return False
        self.cap = c; c.start(); self.save_cfg()
        if not c.is_file and self.manual.get():
            self.after(400, self.apply_exp)
        return True

    def close_camera(self):
        if self.running: return
        if self.cap: self.cap.stop_flag = True; self.cap = None
        self.prev_btn.configure(text="Preview camera")

    def toggle_preview(self):
        if self.cap: self.close_camera()
        elif self.open_camera(): self.prev_btn.configure(text="Stop preview")

    def apply_exp(self, *_):
        if self.cap and not self.cap.is_file:
            self.cap.set_exposure(bool(self.manual.get()), int(self.exp.get()), 0)

    # ------------------------------------------------ start / stop
    def meta(self, wd):
        return dict(patient=self.f_patient.get().strip(), eye=self.f_eye.get().strip(), wd_cm=str(wd), lens_d="0",
                    ref_sphere=self.f_ref.get().strip(), ref_cyl=self.f_refc.get().strip(), ref_axis=self.f_refa.get().strip())

    def new_dir(self, tag):
        name = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ("_" + self.f_patient.get().strip() if self.f_patient.get().strip() else "") + "_" + tag
        d = os.path.join(SESSIONS, name); os.makedirs(d, exist_ok=True); return d

    def start(self):
        if self.running: return
        wd = self.get_wd()
        if wd is None: return
        self.hide_result(); self.frames, self.t0 = 0, time.time()
        self.stop_evt = threading.Event(); self.bar.set(0)
        if self.mode == "file":
            if not self.file_path:
                messagebox.showinfo("RetinoLab", "Choose a video file first."); return
            self.running = True
            threading.Thread(target=self.run_file, args=(self.file_path, wd), daemon=True).start()
        else:
            if not self.open_camera(): return
            self.sdir = self.new_dir("cam")
            deadline = time.time() + 3
            while self.cap.latest is None and time.time() < deadline: time.sleep(0.05)
            if not self.cap.start_recording(os.path.join(self.sdir, "raw.avi")):
                messagebox.showerror("RetinoLab", "No frames from the camera yet."); return
            self.an = FrameAnalyzer(wd_cm=wd); self.last_fid = -1; self.running = True; self.cur_wd = wd
        self.start_btn.configure(state="disabled"); self.stop_btn.configure(state="normal"); self.set_chip("NO EYE")

    def stop(self):
        if not self.running: return
        self.stop_btn.configure(state="disabled")
        if self.mode == "file":
            self.stop_evt.set()
        else:
            times = self.cap.stop_recording(); self.running = False
            self.set_chip("busy"); self.bar.configure(mode="indeterminate"); self.bar.start()
            m = self.meta(self.cur_wd)
            json.dump(m, open(os.path.join(self.sdir, "meta.json"), "w"), indent=2)
            threading.Thread(target=self.analyse_camera, args=(self.sdir, self.cur_wd, times), daemon=True).start()

    # ------------------------------------------------ workers
    def run_file(self, path, wd):
        try:
            cap = cv2.VideoCapture(path); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            an, rows, i = FrameAnalyzer(wd_cm=wd), [], 0
            while not self.stop_evt.is_set():
                ok, f = cap.read()
                if not ok: break
                row, vis, info = an.process(f, i / fps, i); rows.append(row)
                if i % 2 == 0 and not self.frame_q.full():
                    self.frame_q.put_nowait((simple_overlay(f, row), info["state"], i, total))
                i += 1
            cap.release()
            self.msg_q.put(("file_done", rows, wd, path))
        except Exception as e:
            self.msg_q.put(("error", str(e)))

    def analyse_camera(self, d, wd, times):
        try:
            s, rows, _ = analyze_video.run(os.path.join(d, "raw.avi"), wd, d, 0.0, save_video=False, times=times, simple_cal=SCAL)
            self.msg_q.put(("cam_done", rows, wd, d))
        except Exception as e:
            self.msg_q.put(("error", str(e)))

    # ------------------------------------------------ main loop
    def tick(self):
        try:
            while True:
                m = self.msg_q.get_nowait()
                if m[0] == "error":
                    self.running = False; self.bar.stop(); self.bar.configure(mode="determinate"); self.set_chip("idle")
                    self.start_btn.configure(state="normal"); messagebox.showerror("RetinoLab", m[1])
                else:
                    self.finish(m)
        except queue.Empty:
            pass
        try:
            img, state, i, total = self.frame_q.get_nowait()
            if self.running:
                self.show_frame(img); self.set_chip(state); self.frames = i
                if total: self.bar.set(min(1.0, i / total))
        except queue.Empty:
            pass
        c = self.cap
        if c is not None and (self.running or True):
            with c.lock:
                item, fid = c.latest, c.fid
            if item is not None and fid != getattr(self, "last_fid", -1):
                self.last_fid = fid; frame, t = item
                if self.running and self.mode == "camera" and self.an:
                    row, vis, info = self.an.process(frame, t, fid)
                    self.show_frame(simple_overlay(frame, row)); self.set_chip(info["state"]); self.frames = len(c.times)
                elif self.result_card is None:
                    self.show_frame(frame)
        if self.running:
            e = int(time.time() - self.t0); self.time_lbl.configure(text="%02d:%02d" % (e // 60, e % 60))
            self.frames_lbl.configure(text="%d frames" % self.frames)
        self.after(15, self.tick)

    def finish(self, m):
        kind, rows, wd, src = m
        self.running = False; self.bar.stop(); self.bar.configure(mode="determinate"); self.bar.set(1.0)
        d = src if kind == "cam_done" else self.new_dir("file")
        if kind == "file_done":
            with open(os.path.join(d, "features.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FEATURE_COLS); w.writeheader()
                for r in rows: w.writerow({k: r.get(k) for k in FEATURE_COLS})
            json.dump(dict(self.meta(wd), source_video=src), open(os.path.join(d, "meta.json"), "w"), indent=2)
        res = make_result(rows, wd, 0.0, SCAL)
        json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=2)
        self.last_dir = d
        while not self.frame_q.empty():
            try: self.frame_q.get_nowait()
            except queue.Empty: break
        self.vid.place_forget()
        self.start_btn.configure(state="normal"); self.stop_btn.configure(state="disabled"); self.set_chip("done")
        self.show_result(res)

    # ------------------------------------------------ result card
    def hide_result(self):
        if self.result_card is not None:
            self.result_card.destroy(); self.result_card = None

    def show_result(self, r):
        self.hide_result()
        card = ctk.CTkFrame(self.view, corner_radius=22, fg_color=PANEL, border_width=1, border_color=LINE, width=430)
        card.place(relx=0.5, rely=0.5, anchor="center"); self.result_card = card
        pad = dict(padx=34)
        ctk.CTkLabel(card, text="RESULT", font=(FONT, 11, "bold"), text_color=MUTED).pack(anchor="w", pady=(26, 0), **pad)
        ctk.CTkLabel(card, text="Estimated sphere", font=(FONT, 15), text_color=TEXT).pack(anchor="w", **pad)
        if r["ok"]:
            txt = ("%+.2f" % r["sphere"]).replace("-", "\u2212") + " D"
            ctk.CTkLabel(card, text=txt, font=(FONT, 60, "bold"), text_color=ACCENT).pack(anchor="w", pady=(0, 0), **pad)
            ctk.CTkLabel(card, text="\u00b1 %.2f D   (spherical equivalent)" % r["sigma"], font=(FONT, 12), text_color=MUTED).pack(anchor="w", **pad)
        else:
            ctk.CTkLabel(card, text="\u2014", font=(FONT, 60, "bold"), text_color=MUTED).pack(anchor="w", **pad)
            if r["rough"] is not None:
                ctk.CTkLabel(card, text="Rough value %s D - do not rely on it" % ("%+.2f" % r["rough"]).replace("-", "\u2212"),
                             font=(FONT, 12), text_color=WARN).pack(anchor="w", **pad)
        conf = {"high": ("High confidence", GOOD_BG, GOOD), "medium": ("Medium confidence", WARN_BG, WARN),
                "low": ("Not reliable", BAD_BG, BAD)}[r["confidence"]]
        ctk.CTkLabel(card, text=conf[0], font=(FONT, 12, "bold"), fg_color=conf[1], text_color=conf[2], corner_radius=10, height=28, width=150).pack(anchor="w", pady=(10, 14), **pad)
        ctk.CTkFrame(card, height=1, fg_color=LINE).pack(fill="x", padx=34)
        if r.get("kind"):
            tm = {"myopia": ("Myopia", INFO_BG, INFO, "Short-sighted: distant objects look blurry."),
                  "hyperopia": ("Hyperopia", LILAC_BG, LILAC, "Long-sighted: near objects look blurry."),
                  "normal": ("Near normal", GOOD_BG, GOOD, "No significant spherical error.")}[r["kind"]]
            tr = ctk.CTkFrame(card, fg_color="transparent"); tr.pack(fill="x", pady=(14, 0), **pad)
            ctk.CTkLabel(tr, text="Type", font=(FONT, 15), text_color=TEXT).pack(side="left")
            label = tm[0] + (" \u00b7 " + r["degree"] if r["degree"] else "")
            ctk.CTkLabel(tr, text=label, font=(FONT, 12, "bold"), fg_color=tm[1], text_color=tm[2], corner_radius=10, height=28, width=170).pack(side="right")
            ctk.CTkLabel(card, text=tm[3], font=(FONT, 11), text_color=MUTED).pack(anchor="w", pady=(4, 0), **pad)
        row = ctk.CTkFrame(card, fg_color="transparent"); row.pack(fill="x", pady=(14, 6), **pad)
        ctk.CTkLabel(row, text="Astigmatism", font=(FONT, 15), text_color=TEXT).pack(side="left")
        a = {"detected": ("Detected", WARN_BG, WARN), "possible": ("Possible", WARN_BG, WARN),
             "none": ("Not detected", GOOD_BG, GOOD), "unknown": ("Not enough data", LINE, MUTED)}[r["astig"]]
        ctk.CTkLabel(row, text=a[0], font=(FONT, 12, "bold"), fg_color=a[1], text_color=a[2], corner_radius=10, height=28, width=130).pack(side="right")
        if r["tips"]:
            ctk.CTkLabel(card, text="\n".join("\u2022 " + t for t in r["tips"]), font=(FONT, 12), text_color=MUTED, justify="left", wraplength=360).pack(anchor="w", pady=(6, 0), **pad)
        ctk.CTkLabel(card, text="Estimate for screening only - confirm with a clinical refraction.", font=(FONT, 10), text_color=MUTED, wraplength=360, justify="left").pack(anchor="w", pady=(12, 0), **pad)
        btns = ctk.CTkFrame(card, fg_color="transparent"); btns.pack(fill="x", pady=(16, 26), **pad)
        ctk.CTkButton(btns, text="New session", command=self.reset, height=40, corner_radius=12, fg_color=ACCENT, hover_color=ACCENT_D, text_color="#1A1405", font=(FONT, 13, "bold")).pack(side="left", expand=True, fill="x", padx=(0, 6))
        ctk.CTkButton(btns, text="Open folder", command=self.open_folder, height=40, corner_radius=12, fg_color=CARD, hover_color=LINE, border_width=1, border_color=LINE, text_color=TEXT, font=(FONT, 13, "bold")).pack(side="left", expand=True, fill="x", padx=(6, 0))

    def reset(self):
        self.hide_result(); self.set_chip("idle"); self.bar.set(0); self.time_lbl.configure(text="00:00"); self.frames_lbl.configure(text="0 frames")
        if not self.cap:
            self.vid.place_forget(); self.empty.place(relx=0.5, rely=0.5, anchor="center")

    def open_folder(self):
        d = getattr(self, "last_dir", SESSIONS); os.makedirs(d, exist_ok=True)
        if sys.platform.startswith("win"): os.startfile(d)
        elif sys.platform == "darwin": subprocess.call(["open", d])
        else: subprocess.call(["xdg-open", d])

    def on_close(self):
        self.stop_evt.set(); self.running = False
        if self.cap: self.cap.stop_flag = True
        self.save_cfg(); self.destroy()


if __name__ == "__main__":
    App().mainloop()
