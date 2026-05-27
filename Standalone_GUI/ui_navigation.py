"""
ui_navigation.py
================
NavigationMixin — handles image navigation, view-mode switching,
canvas rendering, crosshair overlay, and the intensity profile strip.

All methods expect to run as part of ``HeadlampApp`` (they use ``self``).
"""

import math
import cv2
from PIL import Image, ImageTk

from theme import COLORS, FORVIA_BLUE


class NavigationMixin:
    """Mixin that provides canvas, crosshair, intensity profile, and navigation."""
    #Logging helper                                                      
    def _log(self, msg: str):
        self.log_box.insert("end", f"• {msg}\n")
        self.log_box.see("end")

    def _update_status(self, text: str, color: str = None):
        self.status_label.configure(text=text)
        if color:
            self.status_dot.configure(text_color=color)

    
    #Image display (label-based, used for the original panel)   
    def _display_image(self, panel, img_rgb, max_size=None):
        """Fit-resize ``img_rgb`` into ``panel`` (a CTkLabel)."""
        h, w = img_rgb.shape[:2]
        if max_size is None:
            card = panel.master
            card.update_idletasks()
            cw = card.winfo_width()  - 16
            ch = card.winfo_height() - 16
            if cw < 20 or ch < 20:
                cw, ch = 550, 550
            scale = min(cw / w, ch / h, 1.0) * 0.85
        else:
            scale = min(max_size / w, max_size / h, 1.0) * 0.85

        nw, nh = int(w * scale), int(h * scale)
        pil_img = Image.fromarray(img_rgb).resize((nw, nh), Image.Resampling.LANCZOS)
        tk_img  = ImageTk.PhotoImage(pil_img)
        panel.configure(image=tk_img, text="")
        panel._image_ref = tk_img   # prevent GC

    # ------------------------------------------------------------------ #
    #  Canvas rendering                                                    
    # ------------------------------------------------------------------ #

    def _render_canvas(self):
        """Re-draw the prediction canvas (fit image + overlay crosshair)."""
        if self._canvas_pil is None:
            return
        cw = self.result_canvas.winfo_width()
        ch = self.result_canvas.winfo_height()
        if cw < 2 or ch < 2:
            return

        iw, ih = self._canvas_pil.size
        scale   = min(cw / iw, ch / ih, 1.0) * 0.85
        nw, nh  = max(int(iw * scale), 1), max(int(ih * scale), 1)

        resized = self._canvas_pil.resize((nw, nh), Image.Resampling.LANCZOS)
        self._canvas_tk = ImageTk.PhotoImage(resized)

        cx = cw // 2
        cy = ch // 2
        self.result_canvas.delete("all")
        self._canvas_image_id = self.result_canvas.create_image(
            cx, cy, image=self._canvas_tk, anchor="center"
        )
        self._placeholder_id = None
        self._draw_crosshair(cw, ch, cx, cy, nw, nh, scale)

    def _on_canvas_configure(self, event=None):
        """Re-render on canvas resize."""
        cw = self.result_canvas.winfo_width()
        ch = self.result_canvas.winfo_height()
        if self._canvas_pil is not None:
            self._render_canvas()
        elif self._placeholder_id:
            self.result_canvas.coords(self._placeholder_id, cw // 2, ch // 2)

    def _set_canvas_image(self, img_rgb):
        """Load a new prediction image onto the canvas and reset crosshair."""
        self._canvas_pil             = Image.fromarray(img_rgb)
        self._crosshair_canvas_pos   = None
        self._render_canvas()
        self._update_kink_info()
        self._intensity_canvas.delete("all")
        self._intensity_header.configure(
            text="Vertical Intensity Profile (right-click image to select column)"
        )

    # ------------------------------------------------------------------ #
    #  Crosshair                                                           #
    # ------------------------------------------------------------------ #

    def _on_crosshair_place(self, event):
        """Right-click / drag places the crosshair on the prediction canvas."""
        if self._canvas_pil is None:
            return
        self._crosshair_canvas_pos = (event.x, event.y)
        self._render_canvas()

    def _canvas_to_image_coords(self, canvas_x, canvas_y, cx, cy, nw, nh, scale):
        """Map canvas pixel coordinates back to original image pixel coordinates."""
        img_left = cx - nw / 2
        img_top  = cy - nh / 2
        rel_x    = canvas_x - img_left
        rel_y    = canvas_y - img_top
        if scale > 0:
            return rel_x / scale, rel_y / scale
        return 0.0, 0.0

    def _draw_crosshair(self, cw, ch, cx, cy, nw, nh, scale):
        """Overlay crosshair lines and coordinate label on the canvas."""
        if self._crosshair_canvas_pos is None:
            return

        hx, hy      = self._crosshair_canvas_pos
        line_color  = "#00FF00"
        dash_pattern = (6, 4)

        self.result_canvas.create_line(
            0, hy, cw, hy, fill=line_color, dash=dash_pattern, width=1, tags="crosshair"
        )
        self.result_canvas.create_line(
            hx, 0, hx, ch, fill=line_color, dash=dash_pattern, width=1, tags="crosshair"
        )

        img_x, img_y = self._canvas_to_image_coords(hx, hy, cx, cy, nw, nh, scale)
        iw, ih       = self._canvas_pil.size

        coord_text = (
            f"({int(round(img_x))}, {int(round(img_y))})"
            if 0 <= img_x <= iw and 0 <= img_y <= ih
            else f"({int(round(img_x))}, {int(round(img_y))}) ⚠"
        )

        lx = hx + 12
        ly = hy - 18
        if lx + 100 > cw:
            lx, anchor = hx - 12, "ne"
        else:
            anchor = "nw"
        if ly < 10:
            ly = hy + 12

        tid = self.result_canvas.create_text(
            lx, ly, text=coord_text, fill=line_color,
            font=("Consolas", 11, "bold"), anchor=anchor, tags="crosshair",
        )
        bbox = self.result_canvas.bbox(tid)
        if bbox:
            self.result_canvas.create_rectangle(
                bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2,
                fill="black", outline="", tags="crosshair",
            )
            self.result_canvas.tag_raise(tid)

        self.result_canvas.create_oval(
            hx - 3, hy - 3, hx + 3, hy + 3,
            fill=line_color, outline="", tags="crosshair",
        )

        self._draw_intensity_profile(img_x, img_y)

    # ------------------------------------------------------------------ #
    #  Intensity profile                                                   #
    # ------------------------------------------------------------------ #

    def _draw_intensity_profile(self, img_x: float, img_y: float):
        """Draw a vertical intensity profile for the selected image column."""
        self._intensity_canvas.delete("all")

        if self._view_mode != "prediction":
            return
        if self._nav_index < 0 or self._nav_index >= len(self._results_list):
            return

        entry    = self._results_list[self._nav_index]
        orig_rgb = entry.get("original_rgb")
        if orig_rgb is None:
            return

        h, w   = orig_rgb.shape[:2]
        col_x  = int(round(img_x))
        if col_x < 0 or col_x >= w:
            self._intensity_header.configure(
                text="Vertical Intensity Profile — column out of bounds"
            )
            return

        gray             = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
        col_data         = gray[:, col_x]
        row_y            = int(round(img_y))
        row_y_clamped    = max(0, min(row_y, h - 1))
        intensity_at_pt  = int(col_data[row_y_clamped])

        self._intensity_header.configure(
            text=f"Vertical Intensity @ col {col_x}  |  "
                 f"pixel ({col_x}, {row_y}) = {intensity_at_pt}"
        )

        self._intensity_canvas.update_idletasks()
        cw_c = self._intensity_canvas.winfo_width()
        ch_c = self._intensity_canvas.winfo_height()
        if cw_c < 10 or ch_c < 10:
            return

        pad_l, pad_r, pad_t, pad_b = 40, 10, 8, 18
        plot_w = cw_c - pad_l - pad_r
        plot_h = ch_c - pad_t - pad_b
        if plot_w < 10 or plot_h < 10:
            return

        # Y-axis grid lines
        for val in [0, 64, 128, 192, 255]:
            y = pad_t + plot_h - (val / 255.0) * plot_h
            self._intensity_canvas.create_line(
                pad_l, y, pad_l + plot_w, y, fill="#333355", width=1, dash=(2, 4)
            )
            self._intensity_canvas.create_text(
                pad_l - 4, y, text=str(val), fill="#888888",
                font=("Consolas", 7), anchor="e",
            )

        # Intensity line
        n      = len(col_data)
        points = []
        for i in range(n):
            x = pad_l + (i / max(n - 1, 1)) * plot_w
            y = pad_t + plot_h - (col_data[i] / 255.0) * plot_h
            points += [x, y]
        if len(points) >= 4:
            self._intensity_canvas.create_line(*points, fill="#00ccff", width=1.5)

        # Marker at selected row
        if 0 <= row_y < n:
            mx = pad_l + (row_y / max(n - 1, 1)) * plot_w
            my = pad_t + plot_h - (col_data[row_y_clamped] / 255.0) * plot_h
            self._intensity_canvas.create_line(
                mx, pad_t, mx, pad_t + plot_h, fill="#00FF00", width=1, dash=(4, 3)
            )
            self._intensity_canvas.create_oval(
                mx - 4, my - 4, mx + 4, my + 4,
                fill="#00FF00", outline="white", width=1,
            )
            self._intensity_canvas.create_text(
                mx, my - 10, text=str(intensity_at_pt),
                fill="#00FF00", font=("Consolas", 9, "bold"), anchor="s",
            )

        self._intensity_canvas.create_rectangle(
            pad_l, pad_t, pad_l + plot_w, pad_t + plot_h, outline="#555577", width=1
        )

    # ------------------------------------------------------------------ #
    #  Kink-points info bar                                                #
    # ------------------------------------------------------------------ #

    def _is_cutoff_mode(self) -> bool:
        """Return True when Cut-off Line Detection is the active mode."""
        return self.mode_var.get() == "Cut-off Line Detection"

    def _update_kink_info(self):
        """Refresh the kink-point annotation bar below the prediction canvas.

        Hidden in side-by-side mode and in Cut-off Line Detection mode.
        """
        if self._view_mode == "side" or self._is_cutoff_mode():
            self._kink_info_label.configure(text="")
            return

        if self._nav_index < 0 or self._nav_index >= len(self._results_list):
            self._kink_info_label.configure(text="")
            return

        entry  = self._results_list[self._nav_index]
        points = entry.get("points", [])
        if not points:
            self._kink_info_label.configure(
                text="No kink points detected", text_color=COLORS["text_muted"]
            )
            return

        parts = []
        for i, (px, py) in enumerate(points[:2]):
            label  = f"Kink {i + 1}"
            px_txt = f"({int(px)}, {int(py)}) px"
            if self._calibration_active and self._calibration.is_valid:
                x_mm, y_mm   = self._calibration.pixel_to_mm(px, py)
                x_deg, y_deg = self._calibration.pixel_to_deg(px, py)
                parts.append(
                    f"{label}: {px_txt}  |  "
                    f"({x_mm:.1f}, {y_mm:.1f}) mm  |  "
                    f"({x_deg:.2f}°, {y_deg:.2f}°)"
                )
            else:
                parts.append(f"{label}: {px_txt}")

        self._kink_info_label.configure(
            text="   •   ".join(parts), text_color="#CC0000"
        )

    # ------------------------------------------------------------------ #
    #  Image navigation                                                    #
    # ------------------------------------------------------------------ #

    def _nav_prev(self):
        if self._results_list and self._nav_index > 0:
            self._nav_index -= 1
            self._show_result_at_index(self._nav_index)

    def _nav_next(self):
        if self._results_list and self._nav_index < len(self._results_list) - 1:
            self._nav_index += 1
            self._show_result_at_index(self._nav_index)

    def _update_nav_buttons(self):
        total = len(self._results_list)
        idx   = self._nav_index
        self.nav_counter.configure(
            text=f"{idx + 1} / {total}" if total > 0 else "0 / 0"
        )
        self.prev_btn.configure(state="normal" if idx > 0            else "disabled")
        self.next_btn.configure(state="normal" if idx < total - 1    else "disabled")

    def _show_result_at_index(self, idx: int):
        """Display the result at ``idx`` and update all related UI elements."""
        if idx < 0 or idx >= len(self._results_list):
            return

        entry = self._results_list[idx]
        self._nav_index = idx
        total = len(self._results_list)

        self.nav_counter.configure(text=f"{idx + 1} / {total}")
        self.prev_btn.configure(state="normal" if idx > 0           else "disabled")
        self.next_btn.configure(state="normal" if idx < total - 1   else "disabled")

        fname = entry["fname"]
        beam  = entry.get("beam_class", "")
        if entry.get("skipped"):
            self.current_file_label.configure(
                text=f"⏭ {fname}  —  {entry.get('skip_reason', 'skipped')}",
                text_color=COLORS["text_muted"],
            )
        else:
            self.current_file_label.configure(
                text=f"📷 {fname}   |   Beam: {beam}",
                text_color=COLORS["text_primary"],
            )

        self.info_bar.configure(
            text=f"📷 {fname}  |  Beam: {beam}  •  Right-click for crosshair  •  ← → navigate"
        )
        self._refresh_view(entry)

    # ------------------------------------------------------------------ #
    #  View-mode management                                                #
    # ------------------------------------------------------------------ #

    def _on_view_mode_change(self, value: str):
        mode_map = {
            "Side-by-Side":   "side",
            "Prediction Only": "prediction",
        }
        self._view_mode = mode_map.get(value, "side")
        self._refresh_view()

    def _refresh_view(self, entry=None):
        """Show or hide panels based on the current view mode."""
        mode = self._view_mode

        self._img_container.grid(row=1, column=0, sticky="nsew")

        if entry is None:
            if self._nav_index < 0 or self._nav_index >= len(self._results_list):
                return
            entry = self._results_list[self._nav_index]

        orig_rgb = entry.get("original_rgb")
        pred_rgb = entry.get("result_rgb")

        if mode == "side":
            # Two-panel layout
            self._img_container.grid_columnconfigure(0, weight=1, uniform="imgcol")
            self._img_container.grid_columnconfigure(1, weight=1, uniform="imgcol")
            self._orig_header.grid(row=0, column=0, pady=(8, 4))
            self._pred_header.grid(row=0, column=1, pady=(8, 4))
            self.original_card.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=(0, 8))
            self.result_card.grid(  row=1, column=1, sticky="nsew", padx=(8, 16),  pady=(0, 8))
            # Hide panels irrelevant in side mode
            self._kink_info_label.grid_remove()
            self._intensity_header.grid_remove()
            self._intensity_canvas.grid_remove()
            self.result_card.grid_rowconfigure(3, weight=0)

            if orig_rgb is not None:
                self._display_image(self.original_panel, orig_rgb)
            if pred_rgb is not None:
                self._set_canvas_image(pred_rgb)

        elif mode == "prediction":
            # Full-width prediction with intensity strip
            self._img_container.grid_columnconfigure(0, weight=1)
            self._img_container.grid_columnconfigure(1, weight=0)
            self._orig_header.grid_forget()
            self._pred_header.grid(row=0, column=0, columnspan=2, pady=(8, 4))
            self.original_card.grid_forget()
            self.result_card.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=16, pady=(0, 8))

            # Kink info only shown in kink-detection modes
            if self._is_cutoff_mode():
                self._kink_info_label.grid_remove()
            else:
                self._kink_info_label.grid()

            self._intensity_header.grid()
            self._intensity_canvas.grid()
            self.result_card.grid_rowconfigure(3, weight=1)

            if pred_rgb is not None:
                self._set_canvas_image(pred_rgb)
