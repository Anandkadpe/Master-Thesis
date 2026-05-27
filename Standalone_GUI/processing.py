"""
processing.py
=============
ProcessingMixin — all inference processing logic plus sidebar callbacks
(beam toggle, folder selection, calibration, start/stop).
"""

import os
import csv
import threading
import time
from tkinter import filedialog, messagebox

import cv2

from theme import COLORS
from calibration import CalibrationData, CalibrationPopup

# Import engine lazily so the app still starts even without model files
try:
    from inference_engine_onnx import InferenceEngine
except Exception as _e:
    print(f"WARNING: Inference engine import failed: {_e}")
    InferenceEngine = None


class ProcessingMixin:
    """Mixin providing image processing, calibration, and sidebar callbacks."""
    def _on_beam_toggle(self):
        self.beam_classifier_enabled = self.beam_switch.get() == 1
        if self.beam_classifier_enabled:
            self.beam_status_label.configure(text="✅ Enabled — filters non Low-Beam images")
            self._log("🔄 Beam classifier: ON")
        else:
            self.beam_status_label.configure(text="⛔ Disabled — all images will be processed")
            self._log("🔄 Beam classifier: OFF")

    def _select_input(self):
        folder = filedialog.askdirectory(title="Select Input Image Folder")
        if not folder:
            return
        self.input_dir = folder
        display = folder if len(folder) < 45 else "..." + folder[-42:]
        self.input_path_label.configure(text=display)

        count = len([
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ])
        self.image_count_label.configure(text=f"🖼 {count} images found")
        self._log(f"📂 Input: {folder} ({count} images)")

    def _stop_processing(self):
        if self.processing:
            self.stop_requested = True
            self.stop_btn.configure(text="Stopping...", state="disabled")
            self._log("⏹ Stop requested — finishing current image...")

    def _open_output_folder(self):
        if self._last_output_dir and os.path.isdir(self._last_output_dir):
            os.startfile(self._last_output_dir)

    #  Calibration                                                       
    def _open_calibration_popup(self):
        """Open the 4-dot calibration dialog and apply the result."""
        popup = CalibrationPopup(self, self._calibration)
        popup.grab_set()
        self.wait_window(popup)

        if self._calibration.is_valid:
            self._calibration_active = True
            self._calib_status_label.configure(
                text=f"✅ Active — {self._calibration.mm_per_px_x:.3f} mm/px (H), "
                     f"{self._calibration.mm_per_px_y:.3f} mm/px (V)",
            )
            self._calib_status_dot.configure(text_color=COLORS["success"])
            self._calib_clear_btn.configure(state="normal")
            self._log(
                f"Calibration applied: "
                f"{self._calibration.mm_per_px_x:.3f} mm/px (H), "
                f"{self._calibration.mm_per_px_y:.3f} mm/px (V), "
                f"center=({self._calibration.center_x:.0f}, {self._calibration.center_y:.0f})"
            )
            self._update_kink_info()

    def _clear_calibration(self):
        """Reset calibration to uncalibrated state."""
        self._calibration        = CalibrationData()
        self._calibration_active = False
        self._calib_status_label.configure(text="Not calibrated")
        self._calib_status_dot.configure(text_color=COLORS["text_muted"])
        self._calib_clear_btn.configure(state="disabled")
        self._log("Calibration cleared.")
        self._update_kink_info()

    #  Processing entry point                                              
    def _start_processing(self):
        if self.processing:
            self._log("⚠ Already processing!")
            return
        if not self.input_dir:
            messagebox.showwarning("Warning", "Please select an input folder.")
            return
        if InferenceEngine is None:
            messagebox.showerror("Error", "Inference engine not loaded!")
            return

        mode_text = self.mode_var.get()
        try:
            self.engine = InferenceEngine(
                mode=mode_text,
                threshold=0.31,
                use_beam_classifier=self.beam_classifier_enabled,
            )
            # Apply current ROI slider value
            width = int(self.roi_slider.get())
            crop  = (100 - width) / 2
            self.engine.set_roi(left_crop=crop, right_crop=crop)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to initialize engine:\n{e}")
            return

        self.processing      = True
        self.stop_requested  = False
        self._results_list   = []
        self._nav_index      = -1
        self.run_btn.configure(state="disabled", text="⏳ Processing...")
        self.stop_btn.configure(state="normal",  text="⏹  Stop")

        threading.Thread(target=self._process_all, daemon=True).start()

    #  Worker thread                                                       
    def _process_all(self):
        """Background thread: run inference on all images and update the UI."""
        start_time = time.time()
        try:
            mode_text  = self.mode_var.get()
            # Both kink variants share the same "kink" output path
            mode = "kink" if "Kink" in mode_text else "cutoff"

            output_dir = os.path.join(
                self.input_dir,
                "Kink_predictions" if mode == "kink" else "COL_predictions",
            )
            os.makedirs(output_dir, exist_ok=True)

            image_files = sorted([
                f for f in os.listdir(self.input_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ])
            total = len(image_files)
            if total == 0:
                self.after(0, lambda: self._log("⚠ No images found."))
                return

            self.after(0, lambda: self._log(f"\n▶ Processing {total} images [{mode_text}]..."))
            self.after(0, lambda: self._update_status(
                f"Processing... | Mode: {mode_text}", COLORS["warning"]
            ))

            calib = self._calibration if self._calibration_active else None

            # Build CSV header
            if mode == "kink":
                header = ["image_name", "Beam_type",
                          "kink_1_x_px", "kink_1_y_px",
                          "kink_2_x_px", "kink_2_y_px"]
                if calib and calib.is_valid:
                    header += ["kink_1_x_mm", "kink_1_y_mm", "kink_1_x_deg", "kink_1_y_deg",
                               "kink_2_x_mm", "kink_2_y_mm", "kink_2_x_deg", "kink_2_y_deg"]
            else:
                header = ["image_name", "Beam_type", "cutoff_line_points"]

            csv_rows  = [header]
            processed = 0
            skipped   = 0

            for i, fname in enumerate(image_files):
                if self.stop_requested:
                    self.after(0, lambda: self._log("⏹ Stopped by user."))
                    break

                img_path = os.path.join(self.input_dir, fname)
                img_bgr  = cv2.imread(img_path)
                if img_bgr is None:
                    skipped += 1
                    self.after(0, lambda f=fname: self._log(f"⚠ Cannot read: {f}"))
                    continue

                result   = self.engine.process_image(img_bgr)
                orig_rgb = (cv2.cvtColor(result["original"], cv2.COLOR_BGR2RGB)
                            if result["original"] is not None else None)
                pred_rgb = (cv2.cvtColor(result["result"], cv2.COLOR_BGR2RGB)
                            if result["result"] is not None else None)

                # Compute mm coordinates for the drift chart
                pts       = result.get("points", [])
                kink_1_mm = None
                kink_2_mm = None
                if calib and calib.is_valid:
                    if len(pts) >= 1:
                        kink_1_mm = calib.pixel_to_mm(pts[0][0], pts[0][1])
                    if len(pts) >= 2:
                        kink_2_mm = calib.pixel_to_mm(pts[1][0], pts[1][1])

                nav_entry = {
                    "fname":        fname,
                    "original_rgb": orig_rgb,
                    "result_rgb":   pred_rgb,
                    "beam_class":   result.get("beam_class", ""),
                    "points":       pts,
                    "kink_1_mm":    kink_1_mm,
                    "kink_2_mm":    kink_2_mm,
                    "status":       result.get("status", ""),
                    "skipped":      result["skipped"],
                    "skip_reason":  result.get("skip_reason", ""),
                }

                if not result["skipped"]:
                    self._results_list.append(nav_entry)

                def _update(r=result, f=fname, idx=i, entry=nav_entry):
                    self.progress_bar.set((idx + 1) / total)
                    self.progress_text.configure(text=f"{idx + 1} / {total} images")
                    if r["skipped"]:
                        self._log(f"⏭ {f} — {r['skip_reason']}")
                    else:
                        self._log(f"✅ {f} — {r['status']}")
                        self._nav_index = len(self._results_list) - 1
                        self._show_result_at_index(self._nav_index)

                self.after(0, _update)

                # Save result image
                if not result["skipped"] and result["result"] is not None:
                    cv2.imwrite(os.path.join(output_dir, fname), result["result"])
                    processed += 1
                else:
                    skipped += 1

                # Build CSV row
                if mode == "kink":
                    if len(pts) >= 2:
                        row = [fname, result["beam_class"],
                               pts[0][0], pts[0][1], pts[1][0], pts[1][1]]
                    elif len(pts) == 1:
                        row = [fname, result["beam_class"],
                               pts[0][0], pts[0][1], "", ""]
                    else:
                        row = [fname, result["beam_class"], "", "", "", ""]
                    if calib and calib.is_valid:
                        for pt_idx in range(2):
                            if pt_idx < len(pts):
                                xm, ym = calib.pixel_to_mm(pts[pt_idx][0], pts[pt_idx][1])
                                xd, yd = calib.pixel_to_deg(pts[pt_idx][0], pts[pt_idx][1])
                                row += [f"{xm:.2f}", f"{ym:.2f}", f"{xd:.4f}", f"{yd:.4f}"]
                            else:
                                row += ["", "", "", ""]
                else:
                    pts_str = "; ".join(f"({x},{y})" for x, y in pts) if pts else ""
                    row = [fname, result["beam_class"], pts_str]

                csv_rows.append(row)

            # Write CSV
            csv_path = os.path.join(output_dir, "results.csv")
            with open(csv_path, "w", newline="") as fh:
                csv.writer(fh).writerows(csv_rows)

            elapsed = int(time.time() - start_time)

            def _done():
                self._last_output_dir = output_dir
                self.open_output_btn.configure(state="normal")
                self.summary_label.configure(
                    text=f"✅ Done — {processed}/{total} saved, {skipped} skipped ({elapsed}s)"
                )
                self._log(f"✅ Processed {processed}/{total} images, {skipped} skipped ({elapsed}s)")
                self._log(f"📁 Output → {output_dir}")
                self.info_bar.configure(text=f"✅ Complete!  Output → {output_dir}")
                self._update_status(
                    f"Complete | {processed} processed, {skipped} skipped | {elapsed}s",
                    COLORS["success"],
                )
                messagebox.showinfo(
                    "Complete",
                    f"Processing complete!\n\n"
                    f"Processed: {processed}\n"
                    f"Skipped:   {skipped}\n"
                    f"Time:      {elapsed}s\n\n"
                    f"Output: {output_dir}",
                )

            self.after(0, _done)

        except Exception as e:
            err = str(e)
            self.after(0, lambda m=err: self._log(f"❌ ERROR: {m}"))
            self.after(0, lambda m=err: self._update_status(f"Error: {m}", COLORS["danger"]))
            self.after(0, lambda m=err: messagebox.showerror("Error", f"Processing failed:\n{m}"))

        finally:
            def _reset():
                self.processing     = False
                self.stop_requested = False
                self.run_btn.configure(state="normal",   text="▶  Start")
                self.stop_btn.configure(state="disabled", text="⏹  Stop")

            self.after(0, _reset)
