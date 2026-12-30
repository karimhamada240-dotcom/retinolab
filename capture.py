"""Camera / video reader thread (optionally records the raw frames)."""
import sys, threading, time
from collections import deque
import cv2


class Capture(threading.Thread):
    """Reads frames in the background; optionally writes the RAW frames to disk."""
    def __init__(self, source, width=0, height=0, fps=0):
        super().__init__(daemon=True)
        self.is_file = not (str(source).isdigit() or str(source).startswith(("http", "rtsp")))
        src = int(source) if str(source).isdigit() else source
        if isinstance(src, int) and sys.platform.startswith("win"):
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(src)
        if isinstance(src, int):
            if width and height:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps:
                self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.file_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.lock = threading.Lock()
        self.latest, self.fid, self.stop_flag, self.ended = None, 0, False, False
        self.stamps = deque(maxlen=60)
        self.writer, self.times, self.rec_path = None, [], None

    def opened(self):
        return self.cap.isOpened()

    def fps(self):
        s = list(self.stamps)
        return (len(s) - 1) / (s[-1] - s[0]) if len(s) > 5 and s[-1] > s[0] else 0.0

    def set_exposure(self, manual, exposure, gain):
        win = sys.platform.startswith("win")
        if manual:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if win else 1)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
            self.cap.set(cv2.CAP_PROP_GAIN, gain)
        else:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if win else 3)
        return "exposure=%s gain=%s auto=%s" % (self.cap.get(cv2.CAP_PROP_EXPOSURE), self.cap.get(cv2.CAP_PROP_GAIN),
                                               self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE))

    def start_recording(self, path):
        with self.lock:
            f = self.latest[0] if self.latest else None
        if f is None:
            return False
        h, w = f.shape[:2]
        fps = self.fps() or self.file_fps or 30.0
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        try:
            wr.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
        except Exception:
            pass
        if not wr.isOpened():
            return False
        self.times, self.rec_path, self.writer = [], path, wr
        self.t0 = time.perf_counter()
        return True

    def stop_recording(self):
        wr, self.writer = self.writer, None
        if wr: wr.release()
        return self.times

    def run(self):
        period = 1.0 / self.file_fps if self.is_file else 0
        while not self.stop_flag:
            t_start = time.perf_counter()
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:
                    self.ended = True
                    break
                time.sleep(0.01)
                continue
            now = time.perf_counter()
            self.stamps.append(now)
            wr = self.writer
            if wr is not None:
                wr.write(f)
                self.times.append(now - self.t0)
            with self.lock:
                self.latest, self.fid = (f, now), self.fid + 1
            if period:
                time.sleep(max(0.0, period - (time.perf_counter() - t_start)))
        self.cap.release()
