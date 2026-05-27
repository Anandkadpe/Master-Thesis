"""
ui_sidebar.py (Enhanced)
========================
SidebarMixin — builds the left-hand control panel with dynamic ROI adjustment.

All methods expect to run as part of ``HeadlampApp`` (they use ``self``).
Features:
  - Dynamic ROI sliders (left/right crop percentages)
  - Live ROI preview panel in the main canvas area
  - Persistent ROI state integrated with inference engine
"""

import customtkinter as ctk
from theme import COLORS, FORVIA_BLUE, FORVIA_DARK_BLUE
from widgets import CardFrame, SectionLabel, SubLabel
from helpers import get_asset_path, load_logo


class SidebarMixin:
    """Mixin that provides ``_build_sidebar()`` for HeadlampApp."""

    def _build_sidebar(self):
        sidebar = ctk.CTkFrame(
            self,
            width=320,
            fg_color=COLORS["sidebar_bg"],
            corner_radius=0,
            border_width=1,
            border_color=COLORS["sidebar_border"],
        )
        sidebar.grid(row=0, column=0, rowspan=2, sticky="nsew")
        sidebar.grid_propagate(False)

        scroll = ctk.CTkScrollableFrame(
            sidebar,
            fg_color=COLORS["sidebar_bg"],
            scrollbar_button_color=COLORS["divider"],
            scrollbar_button_hover_color=COLORS["text_muted"],
        )
        scroll.pack(fill="both", expand=True)

        # ===== LOGO & TITLE =====
        logo_frame = ctk.CTkFrame(scroll, fg_color="transparent")
        logo_frame.pack(fill="x", padx=16, pady=(16, 4))

        logo_path = get_asset_path("Forvia image.png")
        logo_img  = load_logo(logo_path, target_height=60, bg_color=COLORS["sidebar_bg"])
        if logo_img:
            self._logo_ctk = ctk.CTkImage(
                light_image=logo_img,
                size=(logo_img.width, logo_img.height),
            )
            ctk.CTkLabel(logo_frame, image=self._logo_ctk, text="").pack(anchor="center")

        title_frame = ctk.CTkFrame(scroll, fg_color="transparent")
        title_frame.pack(fill="x", padx=16, pady=(8, 0))
        ctk.CTkLabel(
            title_frame, text="Headlight",
            font=ctk.CTkFont(family="Segoe UI", size=26, weight="bold"),
            text_color=FORVIA_BLUE,
        ).pack(anchor="center")
        ctk.CTkLabel(
            title_frame, text="Analysis Tool",
            font=ctk.CTkFont(family="Segoe UI", size=18),
            text_color=COLORS["text_secondary"],
        ).pack(anchor="center")

        ctk.CTkFrame(scroll, height=1, fg_color=COLORS["divider"]).pack(
            fill="x", padx=16, pady=(16, 16)
        )

        # ===== INFERENCE MODE =====
        SectionLabel(scroll, text="Inference Mode").pack(anchor="w", padx=16)

        self.mode_var = ctk.StringVar(value="Kink Points Detection")
        self.mode_menu = ctk.CTkOptionMenu(
            scroll,
            variable=self.mode_var,
            values=[
                "Kink Points Detection",
                "SAE Kink Points Detection",
                "Cut-off Line Detection",
            ],
            fg_color=FORVIA_BLUE,
            button_color=FORVIA_DARK_BLUE,
            button_hover_color=FORVIA_DARK_BLUE,
            dropdown_fg_color=COLORS["card_bg"],
            dropdown_text_color=COLORS["text_primary"],
            dropdown_hover_color=COLORS["accent_light"],
            width=288,
            height=36,
            font=ctk.CTkFont(size=12),
            corner_radius=8,
        )
        self.mode_menu.pack(padx=16, pady=(6, 16))

        # ===== BEAM CLASSIFIER =====
        beam_card   = CardFrame(scroll)
        beam_card.pack(fill="x", padx=16, pady=(0, 16))

        beam_header = ctk.CTkFrame(beam_card, fg_color="transparent")
        beam_header.pack(fill="x", padx=12, pady=(10, 2))
        SectionLabel(beam_header, text="Beam Classifier").pack(side="left")

        self.beam_switch = ctk.CTkSwitch(
            beam_header, text="",
            width=44, height=22, switch_width=40, switch_height=20,
            progress_color=FORVIA_BLUE,
            button_color=COLORS["text_primary"],
            button_hover_color=COLORS["text_secondary"],
            fg_color=COLORS["progress_bg"],
            command=self._on_beam_toggle,
        )
        self.beam_switch.pack(side="right")
        self.beam_switch.select()

        self.beam_status_label = SubLabel(
            beam_card,
            text="✅ Enabled — filters non Low-Beam images",
            wraplength=270,
        )
        self.beam_status_label.pack(anchor="w", padx=12, pady=(0, 10))

        # ===== REGION OF INTEREST (ROI) CONTROLS =====
        roi_card = CardFrame(scroll)
        roi_card.pack(fill="x", padx=16, pady=(0, 16))

        roi_header = ctk.CTkFrame(roi_card, fg_color="transparent")
        roi_header.pack(fill="x", padx=12, pady=(10, 4))
        SectionLabel(roi_header, text="ROI Width").pack(side="left")
        self.roi_width_value = ctk.CTkLabel(
            roi_header, text="60%",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=FORVIA_BLUE,
        )
        self.roi_width_value.pack(side="right")

        self.roi_slider = ctk.CTkSlider(
            roi_card,
            from_=20, to=100, number_of_steps=80,
            fg_color=COLORS["progress_bg"],
            progress_color=FORVIA_BLUE,
            button_color=FORVIA_BLUE,
            button_hover_color=FORVIA_DARK_BLUE,
            command=self._on_roi_changed,
            height=6,
        )
        self.roi_slider.set(60)
        self.roi_slider.pack(padx=12, pady=(4, 12), fill="x")

        # ===== INPUT FOLDER =====
        SectionLabel(scroll, text="Input Folder").pack(anchor="w", padx=16, pady=(0, 4))

        ctk.CTkButton(
            scroll, text="📂  Select Input Folder",
            command=self._select_input,
            fg_color=FORVIA_BLUE, hover_color=FORVIA_DARK_BLUE,
            height=36, width=288, font=ctk.CTkFont(size=12), corner_radius=8,
        ).pack(padx=16, pady=(0, 4))

        self.input_path_label = SubLabel(scroll, text="No folder selected", wraplength=280)
        self.input_path_label.pack(anchor="w", padx=16, pady=(0, 2))

        self.image_count_label = ctk.CTkLabel(
            scroll, text="",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=FORVIA_BLUE,
        )
        self.image_count_label.pack(anchor="w", padx=16, pady=(0, 8))

        # ===== OPEN OUTPUT FOLDER =====
        self.open_output_btn = ctk.CTkButton(
            scroll, text="📁  Open Output Folder",
            command=self._open_output_folder,
            fg_color=COLORS["text_secondary"], hover_color=COLORS["text_primary"],
            height=36, width=288, font=ctk.CTkFont(size=12), corner_radius=8,
            state="disabled",
        )
        self.open_output_btn.pack(padx=16, pady=(0, 16))

        # ===== CALIBRATION =====
        calib_card   = CardFrame(scroll)
        calib_card.pack(fill="x", padx=16, pady=(0, 16))

        calib_header = ctk.CTkFrame(calib_card, fg_color="transparent")
        calib_header.pack(fill="x", padx=12, pady=(10, 2))
        SectionLabel(calib_header, text="Calibration").pack(side="left")

        self._calib_status_dot = ctk.CTkLabel(
            calib_header, text="●",
            font=ctk.CTkFont(size=10), text_color=COLORS["text_muted"],
        )
        self._calib_status_dot.pack(side="right", padx=(0, 4))

        self._calib_btn = ctk.CTkButton(
            calib_card, text="📐  Calibrate (4-Dot)",
            command=self._open_calibration_popup,
            fg_color=FORVIA_BLUE, hover_color=FORVIA_DARK_BLUE,
            height=34, width=260, font=ctk.CTkFont(size=12), corner_radius=8,
        )
        self._calib_btn.pack(padx=12, pady=(4, 4))

        self._calib_status_label = SubLabel(calib_card, text="Not calibrated", wraplength=270)
        self._calib_status_label.pack(anchor="w", padx=12, pady=(0, 4))

        self._calib_clear_btn = ctk.CTkButton(
            calib_card, text="✕  Clear Calibration",
            command=self._clear_calibration,
            fg_color=COLORS["text_secondary"], hover_color=COLORS["danger"],
            height=28, width=260, font=ctk.CTkFont(size=11), corner_radius=6,
            state="disabled",
        )
        self._calib_clear_btn.pack(padx=12, pady=(0, 10))

        # ===== START / STOP BUTTONS =====
        btn_frame = ctk.CTkFrame(scroll, fg_color="transparent")
        btn_frame.pack(fill="x", padx=16, pady=(0, 12))
        btn_frame.grid_columnconfigure(0, weight=1)
        btn_frame.grid_columnconfigure(1, weight=1)

        self.run_btn = ctk.CTkButton(
            btn_frame, text="▶  Start",
            command=self._start_processing,
            fg_color=COLORS["success"], hover_color="#218838",
            height=42, font=ctk.CTkFont(size=14, weight="bold"), corner_radius=10,
        )
        self.run_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.stop_btn = ctk.CTkButton(
            btn_frame, text="⏹  Stop",
            command=self._stop_processing,
            fg_color=COLORS["danger"], hover_color=COLORS["danger_hover"],
            height=42, font=ctk.CTkFont(size=14, weight="bold"), corner_radius=10,
            state="disabled",
        )
        self.stop_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # ===== PROGRESS =====
        self.summary_label = SubLabel(scroll, text="Ready")
        self.summary_label.pack(anchor="w", padx=16, pady=(0, 4))

        self.progress_bar = ctk.CTkProgressBar(
            scroll, width=288, height=8,
            progress_color=FORVIA_BLUE, fg_color=COLORS["progress_bg"], corner_radius=4,
        )
        self.progress_bar.pack(padx=16, pady=(0, 2))
        self.progress_bar.set(0)

        self.progress_text = ctk.CTkLabel(
            scroll, text="0 / 0 images",
            font=ctk.CTkFont(size=11), text_color=COLORS["text_muted"],
        )
        self.progress_text.pack(anchor="e", padx=16, pady=(0, 12))

        # ===== LOG =====
        SectionLabel(scroll, text="Log").pack(anchor="w", padx=16, pady=(0, 4))

        self.log_box = ctk.CTkTextbox(
            scroll, height=140,
            fg_color=COLORS["log_bg"], text_color=COLORS["log_text"],
            font=ctk.CTkFont(family="Consolas", size=11),
            corner_radius=8, border_width=1, border_color=COLORS["card_border"],
            wrap="word",
        )
        self.log_box.pack(fill="x", padx=16, pady=(0, 16))

        self._log("Headlamp Analysis Tool ready.")
        if self.engine:
            self._log("✅ ONNX inference engine loaded.")
        else:
            self._log("⚠ Engine not loaded — check model files.")

    # ===== ROI CALLBACK METHOD =====

    def _on_roi_changed(self, value):
        """Update engine ROI symmetrically from the width slider."""
        width = int(value)
        self.roi_width_value.configure(text=f"{width}%")
        crop = (100 - width) / 2
        if hasattr(self, "engine") and self.engine:
            self.engine.set_roi(left_crop=crop, right_crop=crop)