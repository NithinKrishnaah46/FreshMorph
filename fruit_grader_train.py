"""
FRUIT GRADER - Tkinter App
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
IMG_SIZE    = 224
MODEL_PATH  = 'fruit_model.h5'
CLASSES_PATH= 'class_indices.json'
CONF_THRESH = 0.45  # min confidence to show a detection

GRADE_RULES = {
    # (freshness, confidence) → grade label, color
    'A': ('fresh',  0.85, '#2ecc71'),
    'B': ('fresh',  0.65, '#27ae60'),
    'C': ('fresh',  0.45, '#f39c12'),
    'D': ('rotten', 0.65, '#e67e22'),
    'F': ('rotten', 0.00, '#e74c3c'),
}

def get_grade(label, conf):
    is_fresh = label.startswith('fresh')
    if is_fresh:
        if conf >= 0.85: return 'A', '#2ecc71', 'Excellent – Market Ready'
        if conf >= 0.65: return 'B', '#27ae60', 'Good – Sell Soon'
        return             'C', '#f39c12', 'Fair – Use Quickly'
    else:
        if conf >= 0.65: return 'F', '#e74c3c', 'Rotten – Discard'
        return             'D', '#e67e22', 'Borderline – Inspect'

# ── Model loader ──────────────────────────────────────────────
class FruitModel:
    def __init__(self):
        self.model   = None
        self.classes = {}   # name → index
        self.idx2cls = {}   # index → name

    def load(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        if not os.path.exists(CLASSES_PATH):
            raise FileNotFoundError(f"Class map not found: {CLASSES_PATH}")
        self.model   = tf.keras.models.load_model(MODEL_PATH)
        self.classes = json.load(open(CLASSES_PATH))
        self.idx2cls = {v: k for k, v in self.classes.items()}

    def predict_image(self, pil_img):
        """Returns list of (label, fruit_name, freshness, confidence, grade, color, advice)"""
        img = pil_img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img.convert('RGB')) / 255.0
        arr = np.expand_dims(arr, 0)
        probs = self.model.predict(arr, verbose=0)[0]
        idx   = np.argmax(probs)
        conf  = float(probs[idx])
        label = self.idx2cls[idx]
        parts = label.split('_', 1)  # fresh_apple → ['fresh', 'apple']
        freshness  = parts[0].capitalize()
        fruit_name = parts[1].capitalize() if len(parts) > 1 else label
        grade, color, advice = get_grade(label, conf)
        return fruit_name, freshness, conf, grade, color, advice

    def predict_batch(self, pil_imgs):
        """Batch predict multiple crops"""
        batch = []
        for img in pil_imgs:
            arr = np.array(img.resize((IMG_SIZE, IMG_SIZE)).convert('RGB')) / 255.0
            batch.append(arr)
        batch = np.array(batch)
        all_probs = self.model.predict(batch, verbose=0)
        results = []
        for probs in all_probs:
            idx   = np.argmax(probs)
            conf  = float(probs[idx])
            label = self.idx2cls[idx]
            parts = label.split('_', 1)
            freshness  = parts[0].capitalize()
            fruit_name = parts[1].capitalize() if len(parts) > 1 else label
            grade, color, advice = get_grade(label, conf)
            results.append((fruit_name, freshness, conf, grade, color, advice))
        return results


# ── Multi-fruit detector (watershed-based) ────────────────────
def detect_fruit_regions(cv_img):
    """Detects individual fruits using watershed segmentation."""
    h, w = cv_img.shape[:2]
    rgb  = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)

    # Step 1: Build foreground mask (remove background)
    blur = cv2.GaussianBlur(cv_img, (5, 5), 0)
    hsv  = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 25, 35]), np.array([180, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  np.ones((8,  8),  np.uint8))

    # Step 2: Distance transform to find sure foreground peaks
    dist  = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    cv2.normalize(dist, dist, 0, 1.0, cv2.NORM_MINMAX)

    # Adaptive threshold — works for both tight clusters and spread fruits
    _, sure_fg = cv2.threshold(dist, 0.35 * dist.max(), 255, 0)
    sure_fg    = np.uint8(sure_fg)

    # Sure background (dilated mask)
    sure_bg    = cv2.dilate(mask, np.ones((20, 20), np.uint8), iterations=2)
    unknown    = cv2.subtract(sure_bg, sure_fg)

    # Step 3: Label markers for watershed
    _, markers = cv2.connectedComponents(sure_fg)
    markers    = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(cv_img.copy(), markers)

    # Step 4: Extract bounding boxes per label
    min_area = (h * w) * 0.008
    crops, boxes = [], []

    for label_id in np.unique(markers):
        if label_id <= 1:   # 0 = unknown, 1 = background
            continue
        component = np.zeros_like(mask)
        component[markers == label_id] = 255

        cnts, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt  = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < min_area:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        pad = 12
        x1 = max(0, x - pad);  y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad); y2 = min(h, y + bh + pad)
        crops.append(Image.fromarray(rgb[y1:y2, x1:x2]))
        boxes.append((x1, y1, x2, y2))

    # Fallback: if watershed found nothing, try simple contours
    if not crops:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            if cv2.contourArea(cnt) < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            pad = 12
            x1 = max(0, x-pad); y1 = max(0, y-pad)
            x2 = min(w, x+bw+pad); y2 = min(h, y+bh+pad)
            crops.append(Image.fromarray(rgb[y1:y2, x1:x2]))
            boxes.append((x1, y1, x2, y2))

    # Last resort: whole image
    if not crops:
        crops = [Image.fromarray(rgb)]
        boxes = [(0, 0, w, h)]

    return crops, boxes


# ── GUI ───────────────────────────────────────────────────────
class FruitGraderApp:
    def __init__(self, root):
        self.root  = root
        self.model = FruitModel()
        self.cap   = None
        self.running_camera = False
        self._build_ui()
        self._load_model_async()

    # ── UI build ──────────────────────────────────────────────
    def _build_ui(self):
        self.root.title("🍎 Fruit Grader")
        self.root.configure(bg='#1a1a2e')
        self.root.geometry('1100x780')
        self.root.resizable(True, True)

        # ── Header
        hdr = tk.Frame(self.root, bg='#16213e', pady=8)
        hdr.pack(fill='x')
        tk.Label(hdr, text="🍎 Fruit Grader", font=('Helvetica', 22, 'bold'),
                 fg='#e94560', bg='#16213e').pack(side='left', padx=20)
        self.status_lbl = tk.Label(hdr, text="⏳ Loading model...",
                                   font=('Helvetica', 11), fg='#f0a500', bg='#16213e')
        self.status_lbl.pack(side='right', padx=20)

        # ── Toolbar
        bar = tk.Frame(self.root, bg='#0f3460', pady=6)
        bar.pack(fill='x')
        btn_style = {'font':('Helvetica',11,'bold'), 'bg':'#e94560', 'fg':'white',
                     'activebackground':'#c73652', 'relief':'flat',
                     'padx':14, 'pady':6, 'cursor':'hand2'}
        tk.Button(bar, text="📁 Load Image(s)", command=self.load_images, **btn_style).pack(side='left', padx=6)
        self.cam_btn = tk.Button(bar, text="📷 Start Camera", command=self.toggle_camera, **btn_style)
        self.cam_btn.pack(side='left', padx=6)
        tk.Button(bar, text="🗑 Clear", command=self.clear_all,
                  font=('Helvetica',11,'bold'), bg='#444', fg='white',
                  activebackground='#666', relief='flat', padx=14, pady=6,
                  cursor='hand2').pack(side='right', padx=6)

        # ── Main pane
        pane = tk.Frame(self.root, bg='#1a1a2e')
        pane.pack(fill='both', expand=True, padx=10, pady=8)

        # Left: canvas
        left = tk.Frame(pane, bg='#16213e', bd=2, relief='groove')
        left.pack(side='left', fill='both', expand=True)
        tk.Label(left, text="Preview", font=('Helvetica',12,'bold'),
                 fg='#aaa', bg='#16213e').pack(pady=(6,2))
        self.canvas = tk.Canvas(left, bg='#0d0d1a', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=6, pady=6)

        # Right: results
        right = tk.Frame(pane, bg='#16213e', bd=2, relief='groove', width=360)
        right.pack(side='right', fill='y', padx=(8,0))
        right.pack_propagate(False)
        tk.Label(right, text="Results", font=('Helvetica',12,'bold'),
                 fg='#aaa', bg='#16213e').pack(pady=(6,2))

        scroll_frame = tk.Frame(right, bg='#16213e')
        scroll_frame.pack(fill='both', expand=True)
        scrollbar = ttk.Scrollbar(scroll_frame)
        scrollbar.pack(side='right', fill='y')
        self.result_list = tk.Listbox(scroll_frame, font=('Courier',10),
                                      bg='#0d0d1a', fg='white', selectbackground='#e94560',
                                      relief='flat', yscrollcommand=scrollbar.set,
                                      activestyle='none', bd=0, highlightthickness=0)
        self.result_list.pack(fill='both', expand=True)
        scrollbar.config(command=self.result_list.yview)

        # Summary bar
        self.summary_lbl = tk.Label(self.root, text="",
                                    font=('Helvetica',11), fg='white', bg='#0f3460', pady=6)
        self.summary_lbl.pack(fill='x', side='bottom')

    # ── Model loading ─────────────────────────────────────────
    def _load_model_async(self):
        def _load():
            try:
                self.model.load()
                self.root.after(0, lambda: self.status_lbl.config(
                    text="✅ Model ready", fg='#2ecc71'))
            except Exception as e:
                self.root.after(0, lambda: self.status_lbl.config(
                    text=f"❌ {e}", fg='#e74c3c'))
        threading.Thread(target=_load, daemon=True).start()

    # ── Image loading ─────────────────────────────────────────
    def load_images(self):
        if not self.model.model:
            messagebox.showwarning("Wait", "Model still loading, please wait.")
            return
        paths = filedialog.askopenfilenames(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not paths:
            return
        self.stop_camera()
        self.clear_all(clear_canvas=True)
        threading.Thread(target=self._process_images, args=(paths,), daemon=True).start()

    def _process_images(self, paths):
        all_results = []
        for path in paths:
            try:
                cv_img = cv2.imread(path)
                if cv_img is None:
                    continue
                crops, boxes = detect_fruit_regions(cv_img)
                preds = self.model.predict_batch(crops)
                rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)

                # Draw boxes + labels on image
                for (x1,y1,x2,y2), (fruit, fresh, conf, grade, color, advice) in zip(boxes, preds):
                    hex_color = color.lstrip('#')
                    r,g,b = tuple(int(hex_color[i:i+2],16) for i in (0,2,4))
                    cv2.rectangle(rgb, (x1,y1), (x2,y2), (r,g,b), 3)
                    label_text = f"{fruit} [{grade}] {conf*100:.0f}%"
                    cv2.putText(rgb, label_text, (x1+4, y1-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (r,g,b), 2)

                annotated = Image.fromarray(rgb)
                all_results.append((annotated, preds, os.path.basename(path)))
            except Exception as e:
                print(f"Error processing {path}: {e}")

        self.root.after(0, lambda: self._show_results(all_results))

    def _show_results(self, all_results):
        if not all_results:
            return
        # Show last image on canvas
        img_pil = all_results[-1][0]
        self._display_image(img_pil)

        total = fresh_c = rotten_c = 0
        for _, preds, fname in all_results:
            self.result_list.insert('end', f"── {fname} ──")
            for i, (fruit, fresh, conf, grade, color, advice) in enumerate(preds, 1):
                line = f"  #{i} {fruit:10s} | {fresh:6s} | Gr:{grade} | {conf*100:.1f}%"
                self.result_list.insert('end', line)
                self.result_list.insert('end', f"       {advice}")
                total += 1
                if fresh == 'Fresh': fresh_c += 1
                else: rotten_c += 1

        self.summary_lbl.config(
            text=f"  Total: {total}  |  🟢 Fresh: {fresh_c}  |  🔴 Rotten: {rotten_c}  "
                 f"|  Freshness Rate: {fresh_c/max(total,1)*100:.1f}%")

    def _display_image(self, pil_img):
        self.canvas.update_idletasks()
        cw = self.canvas.winfo_width()  or 700
        ch = self.canvas.winfo_height() or 560
        pil_img.thumbnail((cw, ch), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.delete('all')
        self.canvas.create_image(cw//2, ch//2, image=self._tk_img, anchor='center')

    # ── Camera ────────────────────────────────────────────────
    def toggle_camera(self):
        if self.running_camera:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        if not self.model.model:
            messagebox.showwarning("Wait", "Model still loading.")
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Cannot open camera.")
            return
        self.running_camera = True
        self.cam_btn.config(text="⏹ Stop Camera", bg='#c0392b')
        self._analyze_interval = 30   # analyze every N frames
        self._frame_count = 0
        self._camera_loop()

    def _camera_loop(self):
        if not self.running_camera:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.stop_camera()
            return

        self._frame_count += 1
        display_frame = frame.copy()

        if self._frame_count % self._analyze_interval == 0:
            crops, boxes = detect_fruit_regions(frame)
            try:
                preds = self.model.predict_batch(crops)
                rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                self.result_list.delete(0, 'end')
                fresh_c = rotten_c = 0
                for (x1,y1,x2,y2), (fruit, fresh, conf, grade, color, advice) in zip(boxes, preds):
                    hex_color = color.lstrip('#')
                    r,g,b = tuple(int(hex_color[i:i+2],16) for i in (0,2,4))
                    cv2.rectangle(rgb, (x1,y1), (x2,y2), (r,g,b), 3)
                    cv2.putText(rgb, f"{fruit}[{grade}]{conf*100:.0f}%",
                                (x1+4, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (r,g,b), 2)
                    self.result_list.insert('end', f"{fruit:10s} | {fresh:6s} | Gr:{grade} | {conf*100:.1f}%")
                    self.result_list.insert('end', f"  → {advice}")
                    if fresh == 'Fresh': fresh_c += 1
                    else: rotten_c += 1
                self.summary_lbl.config(
                    text=f"  🟢 Fresh: {fresh_c}  |  🔴 Rotten: {rotten_c}  [LIVE]")
                pil_img = Image.fromarray(rgb)
            except Exception:
                pil_img = Image.fromarray(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
        else:
            pil_img = Image.fromarray(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))

        self._display_image(pil_img)
        self.root.after(30, self._camera_loop)

    def stop_camera(self):
        self.running_camera = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.cam_btn.config(text="📷 Start Camera", bg='#e94560')

    # ── Helpers ───────────────────────────────────────────────
    def clear_all(self, clear_canvas=False):
        self.result_list.delete(0, 'end')
        self.summary_lbl.config(text="")
        if clear_canvas:
            self.canvas.delete('all')


# ── Main ──────────────────────────────────────────────────────
if __name__ == '__main__':
    root = tk.Tk()
    app  = FruitGraderApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.stop_camera(), root.destroy()))
    root.mainloop()
