"""
Calibration Module — 4-dot pixel-to-mm/degree conversion.

"""

import math, json, os, tkinter as tk
from dataclasses import dataclass, field, asdict
from typing import List, Tuple

import cv2, numpy as np

try:
    import customtkinter as ctk
except ImportError as e:
    raise ImportError(f"customtkinter is required: {e}")

from PIL import Image, ImageTk, ImageDraw
from tkinter import filedialog, messagebox

#Theme 
_BLUE, _DARK_BLUE = "#0066FF", "#0052CC"
_C = dict(bg="#F0F2F5", card="#FFFFFF", border="#E0E4EA", accent=_BLUE,
          success="#28A745", danger="#DC3545", muted="#6C757D",
          text="#1A1A2E", warning="#FFC107")
_DOT_COLOURS = ["#E74C3C", "#27AE60", "#2980B9", "#F39C12"]
_DOT_LABELS  = ["TL", "TR", "BL", "BR"]

@dataclass
class CalibrationData:
    """Stores calibration parameters and provides pixel - mm/deg conversion."""

    points: List[Tuple[float, float]] = field(default_factory=list)  # TL, TR, BL, BR
    horizontal_mm: float = 2795.0
    vertical_mm:   float = 1919.0
    wall_distance_mm: float = 10000.0
    mm_per_px_x: float = 0.0
    mm_per_px_y: float = 0.0
    center_x: float = 0.0
    center_y: float = 0.0
    is_valid: bool = False

    def compute(self) -> bool:
        if len(self.points) != 4:
            self.is_valid = False
            return False
        tl, tr, bl, br = self.points
        h_px = (abs(tr[0] - tl[0]) + abs(br[0] - bl[0])) / 2.0
        v_px = (abs(bl[1] - tl[1]) + abs(br[1] - tr[1])) / 2.0
        if h_px < 1 or v_px < 1:
            self.is_valid = False
            return False
        self.mm_per_px_x = self.horizontal_mm / h_px
        self.mm_per_px_y = self.vertical_mm / v_px
        self.center_x = sum(p[0] for p in self.points) / 4.0
        self.center_y = sum(p[1] for p in self.points) / 4.0
        self.is_valid = True
        return True

    def pixel_to_mm(self, px_x: float, px_y: float) -> Tuple[float, float]:
        if not self.is_valid:
            return (0.0, 0.0)
        return ((px_x - self.center_x) * self.mm_per_px_x,
                -(px_y - self.center_y) * self.mm_per_px_y)

    def pixel_to_deg(self, px_x: float, px_y: float) -> Tuple[float, float]:
        if not self.is_valid or self.wall_distance_mm <= 0:
            return (0.0, 0.0)
        x_mm, y_mm = self.pixel_to_mm(px_x, px_y)
        return (math.degrees(math.atan(x_mm / self.wall_distance_mm)),
                math.degrees(math.atan(y_mm / self.wall_distance_mm)))

    def save(self, filepath: str):
        with open(filepath, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "CalibrationData":
        with open(filepath, "r") as f:
            data = json.load(f)
        data["points"] = [(p[0], p[1]) for p in data.get("points", [])]
        return cls(**data)


class CalibrationPopup(ctk.CTkToplevel):
    """Modal 4-dot calibration dialog"""

    def __init__(self, parent, calibration_data: CalibrationData):
        super().__init__(parent)
        self.title("📐  Pixel-to-mm Calibration")
        self.geometry("1100x720"); self.minsize(900, 620)

        self._cal     = calibration_data
        self._img_pil = None
        self._img_tk  = None
        self._scale   = 1.0
        self._offset  = (0, 0)
        self._clicks  = []
        self._pending = None

        self._build_ui()
        self._refresh_dot_table()

        if self._cal.is_valid:
            for var, val in [(self._dist_h_var, self._cal.horizontal_mm),
                             (self._dist_v_var, self._cal.vertical_mm),
                             (self._dist_wall_var, self._cal.wall_distance_mm)]:
                var.set(str(val))
            self._clicks = list(self._cal.points)
            self._refresh_dot_table()

    #UI helpers

    def _btn(self, parent, text, cmd, color=_BLUE, hover=_DARK_BLUE,
             h=34, bold=False, state="normal", text_color=None):
        kw = dict(text=text, command=cmd, fg_color=color, hover_color=hover,
                  height=h, corner_radius=8, state=state,
                  font=ctk.CTkFont(size=12 if h > 30 else 11,
                                   weight="bold" if bold else "normal"))
        if text_color:
            kw["text_color"] = text_color
        btn = ctk.CTkButton(parent, **kw)
        return btn

    def _separator(self, parent):
        ctk.CTkFrame(parent, height=1, fg_color=_C["border"]).pack(
            fill="x", padx=16, pady=4)

    def _heading(self, parent, text):
        ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=_C["text"]).pack(anchor="w", padx=16, pady=(14, 2))

    def _hint(self, parent, text):
        ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(size=10),
                     text_color=_C["muted"], wraplength=260).pack(
                         anchor="w", padx=16, pady=(0, 4))

    #Build UI
    def _build_ui(self):
        self.configure(fg_color=_C["bg"])
        self.grid_columnconfigure(0, weight=0, minsize=300)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_canvas_area()

    def _build_sidebar(self):
        sb = ctk.CTkFrame(self, width=300, fg_color=_C["card"],
                          corner_radius=0, border_width=1, border_color=_C["border"])
        sb.grid(row=0, column=0, sticky="nsew"); sb.grid_propagate(False)

        sc = ctk.CTkScrollableFrame(sb, fg_color=_C["card"],
                                    scrollbar_button_color=_C["border"])
        sc.pack(fill="both", expand=True)

        # Step 1 — Load image
        self._heading(sc, "1 · Load Calibration Image")
        self._hint(sc, "Select a lamp-OFF image with four visible marker dots.")
        self._btn(sc, "📂  Load Image", self._load_image).pack(
            padx=16, pady=(0, 4), fill="x")
        self._img_name_lbl = ctk.CTkLabel(sc, text="No image loaded",
            font=ctk.CTkFont(size=10), text_color=_C["muted"])
        self._img_name_lbl.pack(anchor="w", padx=16, pady=(0, 8))
        self._separator(sc)

        # Step 2 — Locate dots (auto / manual)
        self._heading(sc, "2 · Locate the Four Dots")
        self._mode_var = ctk.StringVar(value="auto")
        mf = ctk.CTkFrame(sc, fg_color="transparent")
        mf.pack(fill="x", padx=16, pady=(4, 4))
        for val, txt in [("auto", "Automatic"), ("manual", "Manual")]:
            ctk.CTkRadioButton(mf, text=txt, variable=self._mode_var, value=val,
                               command=self._on_mode_change, font=ctk.CTkFont(size=11),
                               radiobutton_width=16, radiobutton_height=16).pack(
                                   side="left", padx=(0, 12))

        self._auto_btn = self._btn(sc, "🔍  Auto Detect Dots",
                                   self._auto_detect_dots, "#6C3483", "#5B2C6F")
        self._auto_btn.pack(padx=16, pady=(4, 4), fill="x")
        self._manual_hint = ctk.CTkLabel(sc,
            text="Click on the image in order:  TL → TR → BL → BR",
            font=ctk.CTkFont(size=10), text_color=_C["muted"], wraplength=260)

        self._dot_frame = ctk.CTkFrame(sc, fg_color="#F8F9FA", corner_radius=8,
                                       border_width=1, border_color=_C["border"])
        self._dot_frame.pack(fill="x", padx=16, pady=(4, 4))
        self._btn(sc, "🗑  Clear Dots", self._clear_clicks,
                  _C["muted"], _C["text"], 28).pack(padx=16, pady=(0, 8), fill="x")
        self._separator(sc)

        # Step 3 — Physical distances
        self._heading(sc, "3 · Physical Distances")
        self._dist_h_var    = self._entry_row(sc, "Horizontal (TL→TR / BL→BR):", self._cal.horizontal_mm)
        self._dist_v_var    = self._entry_row(sc, "Vertical   (TL→BL / TR→BR):", self._cal.vertical_mm)
        self._dist_wall_var = self._entry_row(sc, "Wall distance:", self._cal.wall_distance_mm)
        self._separator(sc)

        # Step 4 — Calculate
        self._heading(sc, "4 · Calculate")
        self._btn(sc, "⚙  Calculate Scale", self._calculate,
                  _C["success"], "#218838", 36, True).pack(padx=16, pady=(0, 8), fill="x")

        rf = ctk.CTkFrame(sc, fg_color="#F8F9FA", corner_radius=8,
                          border_width=1, border_color=_C["border"])
        rf.pack(fill="x", padx=16, pady=(0, 8))
        self._result_lbl = ctk.CTkLabel(rf, text="No result yet",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=_C["muted"], justify="left")
        self._result_lbl.pack(anchor="w", padx=10, pady=8)
        self._separator(sc)

        # Action buttons
        self._apply_btn = self._btn(sc, "✅  Apply & Close", self._apply,
                                    h=38, bold=True, state="disabled")
        self._apply_btn.pack(padx=16, pady=(4, 4), fill="x")
        for txt, cmd in [("💾  Save to File", self._save_to_file),
                         ("📂  Load from File", self._load_from_file)]:
            self._btn(sc, txt, cmd, _C["muted"], _C["text"], 30).pack(
                padx=16, pady=(0, 4), fill="x")
        self._btn(sc, "Cancel", self.destroy, "#E0E4EA", _C["border"], 32,
                  text_color=_C["text"]).pack(padx=16, pady=(0, 16), fill="x")

    @staticmethod
    def _entry_row(parent, label, default):
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.pack(fill="x", padx=16, pady=(2, 0))
        ctk.CTkLabel(f, text=label, font=ctk.CTkFont(size=11),
                     text_color=_C["text"], width=160, anchor="w").pack(side="left")
        var = ctk.StringVar(value=str(default))
        ctk.CTkEntry(f, textvariable=var, width=80, height=28,
                     font=ctk.CTkFont(size=11)).pack(side="left", padx=(4, 2))
        ctk.CTkLabel(f, text="mm", font=ctk.CTkFont(size=10),
                     text_color=_C["muted"]).pack(side="left")
        return var

    def _build_canvas_area(self):
        right = ctk.CTkFrame(self, fg_color=_C["bg"], corner_radius=0)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(right, text="Left-click on each marker dot  (TL → TR → BL → BR)",
                     font=ctk.CTkFont(size=12), text_color=_C["muted"]).grid(
                         row=0, column=0, pady=(10, 4))

        cf = ctk.CTkFrame(right, fg_color=_C["card"], corner_radius=12,
                          border_width=1, border_color=_C["border"])
        cf.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        cf.grid_columnconfigure(0, weight=1); cf.grid_rowconfigure(0, weight=1)

        self._canvas = tk.Canvas(cf, bg="#1a1a2e", highlightthickness=0,
                                 cursor="crosshair")
        self._canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._canvas.create_text(10, 10, text="Load a calibration image to begin",
                                 fill="#555577", font=("Segoe UI", 13), anchor="nw")
        self._canvas.bind("<Configure>",     lambda _: self._render_canvas())
        self._canvas.bind("<ButtonPress-1>", self._on_canvas_click)

    #Image & Canvas
    def _load_image(self):
        path = filedialog.askopenfilename(title="Select Calibration Image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")])
        if not path:
            return
        try:
            self._img_pil = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Error", f"Cannot open image:\n{e}", parent=self)
            return
        self._clicks = []
        self._img_name_lbl.configure(
            text=f"{os.path.basename(path)}  ({self._img_pil.width}×{self._img_pil.height}px)",
            text_color=_BLUE)
        self._refresh_dot_table(); self._render_canvas()

    def _render_canvas(self):
        if self._img_pil is None:
            return
        self._canvas.update_idletasks()
        cw, ch = self._canvas.winfo_width(), self._canvas.winfo_height()
        if cw < 10 or ch < 10:
            return
        iw, ih = self._img_pil.size
        scale = min(cw / iw, ch / ih, 1.0) * 0.95
        nw, nh = max(int(iw * scale), 1), max(int(ih * scale), 1)
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        self._scale, self._offset = scale, (ox, oy)

        disp = self._img_pil.copy().resize((nw, nh), Image.LANCZOS)
        draw = ImageDraw.Draw(disp)

        for i, (ix, iy) in enumerate(self._clicks):
            cx_d, cy_d = int(ix * scale), int(iy * scale)
            r = max(8, int(12 * scale))
            col = _DOT_COLOURS[i]
            draw.ellipse([cx_d-r, cy_d-r, cx_d+r, cy_d+r], outline=col, width=3)
            draw.ellipse([cx_d-3, cy_d-3, cx_d+3, cy_d+3], fill=col)
            draw.text((cx_d + r + 4, cy_d - 8), _DOT_LABELS[i], fill=col)

        if len(self._clicks) >= 2:
            self._draw_cal_lines(draw, scale)

        self._img_tk = ImageTk.PhotoImage(disp)
        self._canvas.delete("all")
        self._canvas.create_image(ox, oy, image=self._img_tk, anchor="nw")

    def _draw_cal_lines(self, draw, scale):
        pts = [(int(x * scale), int(y * scale)) for x, y in self._clicks]
        pairs = [(0, 1), (0, 2)] + ([(1, 3), (2, 3)] if len(pts) == 4 else [])
        for a, b in pairs:
            if b < len(pts):
                self._dashed_line(draw, pts[a], pts[b])

    @staticmethod
    def _dashed_line(draw, p1, p2, col="#FFFF00", dash=8):
        x1, y1 = p1; x2, y2 = p2
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1:
            return
        steps = max(int(length / (dash * 2)), 1)
        dx, dy = (x2 - x1) / steps, (y2 - y1) / steps
        for s in range(steps):
            draw.line([(int(x1 + dx * s), int(y1 + dy * s)),
                       (int(x1 + dx * (s + 0.5)), int(y1 + dy * (s + 0.5)))],
                      fill=col, width=2)

    #Click / Clear / Mode
    def _on_canvas_click(self, event):
        if self._img_pil is None or self._mode_var.get() == "auto":
            return
        if len(self._clicks) >= 4:
            messagebox.showinfo("Info", "4 dots already placed.\n"
                                "Click 'Clear Dots' to start over.", parent=self)
            return
        ox, oy = self._offset
        img_x, img_y = (event.x - ox) / self._scale, (event.y - oy) / self._scale
        iw, ih = self._img_pil.size
        if 0 <= img_x <= iw and 0 <= img_y <= ih:
            self._clicks.append((img_x, img_y))
            self._refresh_dot_table(); self._render_canvas()

    def _clear_clicks(self):
        self._clicks = []
        self._refresh_dot_table(); self._render_canvas()
        self._result_lbl.configure(text="No result yet", text_color=_C["muted"])
        self._apply_btn.configure(state="disabled")
        self._pending = None

    def _on_mode_change(self):
        if self._mode_var.get() == "auto":
            self._auto_btn.pack(padx=16, pady=(4, 4), fill="x",
                                before=self._dot_frame)
            self._manual_hint.pack_forget()
            self._canvas.configure(cursor="arrow")
        else:
            self._auto_btn.pack_forget()
            self._manual_hint.pack(anchor="w", padx=16, pady=(4, 4),
                                   before=self._dot_frame)
            self._canvas.configure(cursor="crosshair")

    #Auto-detection
    def _auto_detect_dots(self):
        if self._img_pil is None:
            messagebox.showwarning("Warning",
                "Please load a calibration image first.", parent=self)
            return

        gray = cv2.cvtColor(np.array(self._img_pil), cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        mx, my = int(w * 0.25), int(h * 0.25)

        rois = [(0, my, 0, mx, "TL"),  (0, my, w - mx, w, "TR"),
                (h - my, h, 0, mx, "BL"), (h - my, h, w - mx, w, "BR")]

        selected, failed = [], []
        for rs, re, cs, ce, label in rois:
            pt = self._detect_marker_in_roi(gray[rs:re, cs:ce])
            if pt is None:
                failed.append(label)
            else:
                selected.append((pt[0] + cs, pt[1] + rs))

        if failed:
            messagebox.showerror("Detection Failed",
                f"Could not find marker in corner(s): {', '.join(failed)}.\n"
                "Switch to Manual mode and click the missing dots.", parent=self)
            return

        self._clicks = selected
        self._refresh_dot_table(); self._render_canvas()
        lines = "\n".join(f"  {_DOT_LABELS[i]}: ({s[0]:.0f}, {s[1]:.0f})"
                          for i, s in enumerate(selected))
        messagebox.showinfo("Auto Detect",
            f"4 markers detected:\n\n{lines}\n\nReview the overlay, then Calculate.",
            parent=self)

    @staticmethod
    def _detect_marker_in_roi(roi: np.ndarray):
        """Find the best calibration marker contour in a corner ROI."""
        rh, rw = roi.shape
        roi_area = rh * rw
        blurred = cv2.GaussianBlur(roi, (5, 5), 0)

        # Multiple threshold strategies for robustness
        _, bright   = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, dark     = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        adapt       = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 51, 8)
        binaries = [bright, dark, adapt, cv2.bitwise_not(adapt)]

        candidates = []
        for binary in binaries:
            contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 20 or area > roi_area * 0.15:
                    continue
                x_r, y_r, w_r, h_r = cv2.boundingRect(cnt)
                if max(w_r, h_r) / (min(w_r, h_r) + 1e-6) > 3.0:
                    continue
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                if hull_area < 1:
                    continue
                solidity = area / hull_area
                if solidity < 0.4:
                    continue
                M = cv2.moments(cnt)
                if M["m00"] < 1:
                    continue
                candidates.append((M["m10"] / M["m00"], M["m01"] / M["m00"],
                                   area, solidity))

        if not candidates:
            return None

        # Merge nearby detections (within 15 px), pick by vote count + solidity
        merged, used = [], [False] * len(candidates)
        for i in range(len(candidates)):
            if used[i]:
                continue
            cx, cy = candidates[i][0], candidates[i][1]
            grp = [candidates[i]]; used[i] = True
            for j in range(i + 1, len(candidates)):
                if not used[j] and math.hypot(candidates[j][0] - cx,
                                              candidates[j][1] - cy) < 15:
                    grp.append(candidates[j]); used[j] = True
            merged.append((sum(g[0] for g in grp) / len(grp),
                           sum(g[1] for g in grp) / len(grp),
                           len(grp), max(g[3] for g in grp)))

        best = max(merged, key=lambda m: (m[2], m[3]))
        return (best[0], best[1])

    #Dot table
    def _refresh_dot_table(self):
        for w in self._dot_frame.winfo_children():
            w.destroy()
        for i in range(4):
            f = ctk.CTkFrame(self._dot_frame, fg_color="transparent")
            f.pack(fill="x", padx=8, pady=2)
            col = _DOT_COLOURS[i]
            ctk.CTkLabel(f, text="●", font=ctk.CTkFont(size=14),
                         text_color=col, width=20).pack(side="left")
            ctk.CTkLabel(f, text=f"{_DOT_LABELS[i]}:", font=ctk.CTkFont(size=11),
                         text_color=_C["text"], width=30, anchor="w").pack(side="left")
            if i < len(self._clicks):
                x, y = self._clicks[i]
                txt, tc = f"({int(round(x))}, {int(round(y))}) px", col
            else:
                txt, tc = "— click on image —", _C["muted"]
            ctk.CTkLabel(f, text=txt, font=ctk.CTkFont(family="Consolas", size=11),
                         text_color=tc).pack(side="left", padx=(4, 0))

    #Calculate / Apply / Save / Load
    def _calculate(self):
        if len(self._clicks) < 4:
            messagebox.showwarning("Warning",
                f"Please place all 4 dots first.\n({len(self._clicks)}/4)", parent=self)
            return
        try:
            dh, dv, dw = (float(v.get()) for v in
                          (self._dist_h_var, self._dist_v_var, self._dist_wall_var))
        except ValueError:
            messagebox.showerror("Error", "Enter valid numbers for all distances.", parent=self)
            return
        if dh <= 0 or dv <= 0 or dw <= 0:
            messagebox.showerror("Error", "All distances must be positive.", parent=self)
            return

        tmp = CalibrationData(points=list(self._clicks),
                              horizontal_mm=dh, vertical_mm=dv, wall_distance_mm=dw)
        if not tmp.compute():
            messagebox.showerror("Error", "Calibration failed — pixel distances too small.", parent=self)
            return

        tl, tr, bl, br = self._clicks
        px_h = (abs(tr[0]-tl[0]) + abs(br[0]-bl[0])) / 2.0
        px_v = (abs(bl[1]-tl[1]) + abs(br[1]-tr[1])) / 2.0
        skew_h = abs(abs(tr[0]-tl[0]) - abs(br[0]-bl[0])) / px_h * 100 if px_h else 0
        skew_v = abs(abs(bl[1]-tl[1]) - abs(br[1]-tr[1])) / px_v * 100 if px_v else 0
        warn = f"\n⚠ Skew H={skew_h:.1f}%  V={skew_v:.1f}% — re-check dots" if skew_h > 5 or skew_v > 5 else ""

        self._result_lbl.configure(
            text=f"mm/px H : {tmp.mm_per_px_x:.4f}\nmm/px V : {tmp.mm_per_px_y:.4f}\n"
                 f"center  : ({tmp.center_x:.1f}, {tmp.center_y:.1f}) px\n"
                 f"wall    : {dw:.0f} mm\npx H/V  : {px_h:.1f} / {px_v:.1f} px avg{warn}",
            text_color=_C["success"] if not warn else "#E67E22")
        self._pending = tmp
        self._apply_btn.configure(state="normal")

    def _apply(self):
        if self._pending is None:
            return
        for attr in ("points", "horizontal_mm", "vertical_mm", "wall_distance_mm",
                     "mm_per_px_x", "mm_per_px_y", "center_x", "center_y"):
            setattr(self._cal, attr, getattr(self._pending, attr))
        self._cal.is_valid = True
        self.destroy()

    def _save_to_file(self):
        data = self._pending or (self._cal if self._cal.is_valid else None)
        if data is None:
            messagebox.showwarning("Warning", "No calibration to save.\nCalculate first.", parent=self)
            return
        path = filedialog.asksaveasfilename(title="Save Calibration",
            defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            data.save(path)
            messagebox.showinfo("Saved", f"Calibration saved to:\n{path}", parent=self)

    def _load_from_file(self):
        path = filedialog.askopenfilename(title="Load Calibration",
            filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            loaded = CalibrationData.load(path)
        except Exception as e:
            messagebox.showerror("Error", f"Could not load:\n{e}", parent=self)
            return
        self._pending = loaded
        self._clicks = list(loaded.points)
        self._dist_h_var.set(str(loaded.horizontal_mm))
        self._dist_v_var.set(str(loaded.vertical_mm))
        self._dist_wall_var.set(str(loaded.wall_distance_mm))
        self._refresh_dot_table(); self._render_canvas()
        self._result_lbl.configure(
            text=f"mm/px H : {loaded.mm_per_px_x:.4f}\nmm/px V : {loaded.mm_per_px_y:.4f}\n"
                 f"center  : ({loaded.center_x:.1f}, {loaded.center_y:.1f}) px\n"
                 f"wall    : {loaded.wall_distance_mm:.0f} mm",
            text_color=_C["success"])
        self._apply_btn.configure(state="normal")
        messagebox.showinfo("Loaded", f"Calibration loaded from:\n{path}", parent=self)
