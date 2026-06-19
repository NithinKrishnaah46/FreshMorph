"""
Freshmorph - Fruit Freshness Grader
Requirements: pip install tensorflow opencv-python pillow numpy
Place fruit_model.h5 and class_indices.json in the same folder.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2, json, threading, os
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf

# ── Config ────────────────────────────────────────────────────
IMG_SIZE     = 224
MODEL_PATH   = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fruit_model.h5')
CLASSES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'class_indices.json')

def get_grade(label, conf):
    fresh = label.startswith('fresh')
    if fresh:
        if conf >= 0.85: return 'A', '#2ecc71', 'Excellent – Market Ready'
        if conf >= 0.65: return 'B', '#27ae60', 'Good – Sell Soon'
        return             'C', '#f39c12', 'Fair – Use Quickly'
    else:
        if conf >= 0.65: return 'F', '#e74c3c', 'Rotten – Discard'
        return             'D', '#e67e22', 'Borderline – Inspect'

# ── Model ─────────────────────────────────────────────────────
class FreshMorphModel:
    def __init__(self):
        self.model   = None
        self.idx2cls = {}

    def load(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        if not os.path.exists(CLASSES_PATH):
            raise FileNotFoundError(f"class_indices.json not found: {CLASSES_PATH}")
        self.model = tf.keras.models.load_model(MODEL_PATH)
        cls = json.load(open(CLASSES_PATH))
        self.idx2cls = {v: k for k, v in cls.items()}

    def predict_batch(self, pil_imgs):
        if not pil_imgs:
            return []
        batch = np.array([
            np.array(img.resize((IMG_SIZE, IMG_SIZE)).convert('RGB')) / 255.0
            for img in pil_imgs
        ])
        all_probs = self.model.predict(batch, verbose=0)
        results = []
        for probs in all_probs:
            idx   = int(np.argmax(probs))
            conf  = float(probs[idx])
            label = self.idx2cls.get(idx, 'unknown')
            parts = label.split('_', 1)
            freshness  = parts[0].capitalize()
            fruit_name = parts[1].capitalize() if len(parts) > 1 else label
            grade, color, advice = get_grade(label, conf)
            results.append((fruit_name, freshness, conf, grade, color, advice))
        return results


# ── Multi-fruit detection ──────────────────────────────────────
def nms_boxes(boxes, overlap_thresh=0.3):
    """Non-maximum suppression to remove duplicate overlapping boxes."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)
    kept = []
    for box in boxes:
        x1, y1, x2, y2 = box
        discard = False
        for kx1, ky1, kx2, ky2 in kept:
            ix1 = max(x1, kx1); iy1 = max(y1, ky1)
            ix2 = min(x2, kx2); iy2 = min(y2, ky2)
            iw = max(0, ix2-ix1); ih = max(0, iy2-iy1)
            inter = iw * ih
            area1 = (x2-x1)*(y2-y1)
            area2 = (kx2-kx1)*(ky2-ky1)
            iou = inter / float(area1 + area2 - inter + 1e-6)
            if iou > overlap_thresh:
                discard = True
                break
        if not discard:
            kept.append(box)
    return kept


def detect_fruit_regions(cv_img):
    """
    Priority-based fruit detector:
      1. HoughCircles  — tries first (best for separated round fruits)
      2. Watershed     — used if circles not found (handles touching fruits)
      3. Whole image   — last resort
    Only ONE strategy is used per image to avoid box explosion.
    """
    h, w   = cv_img.shape[:2]
    rgb    = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    gray   = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(cv_img, (5, 5), 0)
    min_side = min(h, w)
    min_area = (h * w) * 0.012   # fruit must be at least 1.2% of image

    # Foreground mask
    hsv  = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 25, 35]), np.array([180, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((12, 12), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  np.ones((6,  6),  np.uint8))

    boxes = []

    # ── Strategy 1: HoughCircles ─────────────────────────────
    gray_blur = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        gray_blur, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=int(min_side * 0.15),        # fruits must be this far apart
        param1=80, param2=35,
        minRadius=int(min_side * 0.06),
        maxRadius=int(min_side * 0.40)
    )
    if circles is not None and len(circles[0]) >= 2:
        for cx, cy, r in np.round(circles[0]).astype(int):
            pad = int(r * 0.12)
            boxes.append((max(0,cx-r-pad), max(0,cy-r-pad),
                          min(w,cx+r+pad),  min(h,cy+r+pad)))

    # ── Strategy 2: Watershed (only if circles failed) ───────
    if not boxes:
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        cv2.normalize(dist, dist, 0, 1.0, cv2.NORM_MINMAX)
        _, sure_fg = cv2.threshold(dist, 0.45 * dist.max(), 255, 0)
        sure_fg    = np.uint8(sure_fg)
        sure_bg    = cv2.dilate(mask, np.ones((15,15), np.uint8), iterations=2)
        unknown    = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers    = markers + 1
        markers[unknown == 255] = 0
        markers    = cv2.watershed(cv_img.copy(), markers)

        for lid in np.unique(markers):
            if lid <= 1: continue
            comp = np.zeros(mask.shape, np.uint8)
            comp[markers == lid] = 255
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts: continue
            cnt = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(cnt) < min_area: continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            pad = 10
            boxes.append((max(0,x-pad), max(0,y-pad), min(w,x+bw+pad), min(h,y+bh+pad)))

    # ── NMS to remove overlapping boxes ──────────────────────
    boxes = nms_boxes(boxes, overlap_thresh=0.25)

    crops, final_boxes = [], []
    for (x1, y1, x2, y2) in boxes:
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0: continue
        crops.append(Image.fromarray(crop))
        final_boxes.append((x1, y1, x2, y2))

    # Last resort: whole image
    if not crops:
        return [Image.fromarray(rgb)], [(0, 0, w, h)]

    return crops, final_boxes


# ── GUI ───────────────────────────────────────────────────────
class FreshMorphApp:
    def __init__(self, root):
        self.root  = root
        self.model = FreshMorphModel()
        self.cap   = None
        self.running_camera = False
        self._build_ui()
        self._load_model_async()

    def _build_ui(self):
        self.root.title("Freshmorph")
        self.root.configure(bg='#1a1a2e')
        self.root.geometry('1100x780')
        self.root.resizable(True, True)

        # Header
        hdr = tk.Frame(self.root, bg='#16213e', pady=8)
        hdr.pack(fill='x')
        tk.Label(hdr, text="🌿 Freshmorph", font=('Helvetica', 22, 'bold'),
                 fg='#2ecc71', bg='#16213e').pack(side='left', padx=20)
        self.status_lbl = tk.Label(hdr, text="⏳ Loading model...",
                                   font=('Helvetica', 11), fg='#f0a500', bg='#16213e')
        self.status_lbl.pack(side='right', padx=20)

        # Toolbar
        bar = tk.Frame(self.root, bg='#0f3460', pady=6)
        bar.pack(fill='x')
        btn = {'font':('Helvetica',11,'bold'), 'bg':'#2ecc71', 'fg':'#1a1a2e',
               'activebackground':'#27ae60', 'relief':'flat', 'padx':14, 'pady':6, 'cursor':'hand2'}
        tk.Button(bar, text="📁 Load Image(s)", command=self.load_images, **btn).pack(side='left', padx=6)
        self.cam_btn = tk.Button(bar, text="📷 Start Camera", command=self.toggle_camera, **btn)
        self.cam_btn.pack(side='left', padx=6)
        tk.Button(bar, text="🗑 Clear", command=self.clear_all,
                  font=('Helvetica',11,'bold'), bg='#444', fg='white',
                  activebackground='#666', relief='flat', padx=14, pady=6,
                  cursor='hand2').pack(side='right', padx=6)

        # Main pane
        pane = tk.Frame(self.root, bg='#1a1a2e')
        pane.pack(fill='both', expand=True, padx=10, pady=8)

        left = tk.Frame(pane, bg='#16213e', bd=2, relief='groove')
        left.pack(side='left', fill='both', expand=True)
        tk.Label(left, text="Preview", font=('Helvetica',12,'bold'),
                 fg='#aaa', bg='#16213e').pack(pady=(6,2))
        self.canvas = tk.Canvas(left, bg='#0d0d1a', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=6, pady=6)

        right = tk.Frame(pane, bg='#16213e', bd=2, relief='groove', width=360)
        right.pack(side='right', fill='y', padx=(8,0))
        right.pack_propagate(False)
        tk.Label(right, text="Results", font=('Helvetica',12,'bold'),
                 fg='#aaa', bg='#16213e').pack(pady=(6,2))
        sf = tk.Frame(right, bg='#16213e')
        sf.pack(fill='both', expand=True)
        sb = ttk.Scrollbar(sf)
        sb.pack(side='right', fill='y')
        self.result_list = tk.Listbox(sf, font=('Courier',10), bg='#0d0d1a', fg='white',
                                      selectbackground='#2ecc71', relief='flat',
                                      yscrollcommand=sb.set, activestyle='none',
                                      bd=0, highlightthickness=0)
        self.result_list.pack(fill='both', expand=True)
        sb.config(command=self.result_list.yview)

        self.summary_lbl = tk.Label(self.root, text="", font=('Helvetica',11),
                                    fg='white', bg='#0f3460', pady=6)
        self.summary_lbl.pack(fill='x', side='bottom')

    def _load_model_async(self):
        def _load():
            try:
                self.model.load()
                self.root.after(0, lambda: self.status_lbl.config(text="✅ Model ready", fg='#2ecc71'))
            except Exception as e:
                self.root.after(0, lambda: self.status_lbl.config(text=f"❌ {e}", fg='#e74c3c'))
        threading.Thread(target=_load, daemon=True).start()

    def load_images(self):
        if not self.model.model:
            messagebox.showwarning("Wait", "Model still loading."); return
        paths = filedialog.askopenfilenames(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not paths: return
        self.stop_camera()
        self.clear_all(clear_canvas=True)
        threading.Thread(target=self._process_images, args=(paths,), daemon=True).start()

    def _process_images(self, paths):
        all_results = []
        for path in paths:
            try:
                cv_img = cv2.imread(path)
                if cv_img is None: continue
                crops, boxes = detect_fruit_regions(cv_img)
                preds  = self.model.predict_batch(crops)
                rgb    = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
                for (x1,y1,x2,y2), (fruit,fresh,conf,grade,color,advice) in zip(boxes, preds):
                    hc = color.lstrip('#')
                    r,g,b = tuple(int(hc[i:i+2],16) for i in (0,2,4))
                    cv2.rectangle(rgb, (x1,y1),(x2,y2),(r,g,b), 3)
                    cv2.putText(rgb, f"{fruit}[{grade}]{conf*100:.0f}%",
                                (x1+4, max(y1-8,12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (r,g,b), 2)
                all_results.append((Image.fromarray(rgb), preds, os.path.basename(path)))
            except Exception as e:
                print(f"Error: {path} — {e}")
        self.root.after(0, lambda: self._show_results(all_results))

    def _show_results(self, all_results):
        if not all_results: return
        self._display_image(all_results[-1][0])
        total = fresh_c = rotten_c = 0
        for _, preds, fname in all_results:
            self.result_list.insert('end', f"── {fname} ──")
            for i, (fruit,fresh,conf,grade,color,advice) in enumerate(preds, 1):
                self.result_list.insert('end', f"  #{i} {fruit:12s}| {fresh:7s}| Gr:{grade} | {conf*100:.1f}%")
                self.result_list.insert('end', f"       {advice}")
                total += 1
                if fresh == 'Fresh': fresh_c += 1
                else: rotten_c += 1
        self.summary_lbl.config(
            text=f"  Total: {total}  |  🟢 Fresh: {fresh_c}  |  🔴 Rotten: {rotten_c}"
                 f"  |  Freshness Rate: {fresh_c/max(total,1)*100:.1f}%")

    def _display_image(self, pil_img):
        self.canvas.update_idletasks()
        cw = self.canvas.winfo_width()  or 700
        ch = self.canvas.winfo_height() or 560
        pil_img = pil_img.copy()
        pil_img.thumbnail((cw, ch), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.delete('all')
        self.canvas.create_image(cw//2, ch//2, image=self._tk_img, anchor='center')

    def toggle_camera(self):
        if self.running_camera: self.stop_camera()
        else: self.start_camera()

    def start_camera(self):
        if not self.model.model:
            messagebox.showwarning("Wait", "Model still loading."); return

        # Try camera indices 0, 1, 2 with different backends
        opened = False
        for index in [0, 1, 2]:
            for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
                cap = cv2.VideoCapture(index, backend)
                if cap.isOpened():
                    ret, frame = cap.read()   # confirm it actually delivers frames
                    if ret and frame is not None:
                        self.cap = cap
                        opened = True
                        break
                    cap.release()
            if opened:
                break

        if not opened:
            messagebox.showerror(
                "Camera Error",
                "Cannot open camera.\n\n"
                "• Make sure no other app (Teams, Zoom, etc.) is using it\n"
                "• Try unplugging and replugging the camera\n"
                "• Check camera permissions in Windows Settings → Privacy → Camera"
            )
            return

        self.running_camera = True
        self.cam_btn.config(text="⏹ Stop Camera", bg='#c0392b')
        self._frame_count = 0
        self._last_boxes  = []
        self._last_preds  = []
        self._camera_loop()

    def _camera_loop(self):
        if not self.running_camera: return
        ret, frame = self.cap.read()
        if not ret: self.stop_camera(); return

        self._frame_count += 1
        if self._frame_count % 25 == 0:
            try:
                crops, boxes = detect_fruit_regions(frame)
                preds = self.model.predict_batch(crops)
                self._last_boxes = boxes
                self._last_preds = preds
                self.result_list.delete(0, 'end')
                fresh_c = rotten_c = 0
                for (fruit,fresh,conf,grade,color,advice) in preds:
                    self.result_list.insert('end', f"{fruit:12s}| {fresh:7s}| Gr:{grade} | {conf*100:.1f}%")
                    self.result_list.insert('end', f"  → {advice}")
                    if fresh == 'Fresh': fresh_c += 1
                    else: rotten_c += 1
                self.summary_lbl.config(
                    text=f"  🟢 Fresh: {fresh_c}  |  🔴 Rotten: {rotten_c}  [LIVE]")
            except Exception as e:
                print(f"Camera predict error: {e}")

        # Draw last known boxes on every frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for (x1,y1,x2,y2), (fruit,fresh,conf,grade,color,advice) in zip(self._last_boxes, self._last_preds):
            hc = color.lstrip('#')
            r,g,b = tuple(int(hc[i:i+2],16) for i in (0,2,4))
            cv2.rectangle(rgb,(x1,y1),(x2,y2),(r,g,b),3)
            cv2.putText(rgb,f"{fruit}[{grade}]{conf*100:.0f}%",
                        (x1+4,max(y1-8,12)),cv2.FONT_HERSHEY_SIMPLEX,0.6,(r,g,b),2)
        self._display_image(Image.fromarray(rgb))
        self.root.after(30, self._camera_loop)

    def stop_camera(self):
        self.running_camera = False
        if self.cap: self.cap.release(); self.cap = None
        self.cam_btn.config(text="📷 Start Camera", bg='#2ecc71')

    def clear_all(self, clear_canvas=False):
        self.result_list.delete(0, 'end')
        self.summary_lbl.config(text="")
        if clear_canvas: self.canvas.delete('all')


if __name__ == '__main__':
    root = tk.Tk()
    app  = FreshMorphApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.stop_camera(), root.destroy()))
    root.mainloop()
