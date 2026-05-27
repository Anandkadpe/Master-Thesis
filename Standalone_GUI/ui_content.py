"""
ui_content.py
=============
ContentMixin — builds the main content area (toolbar, image panels,
status bar).

All methods expect to run as part of ``HeadlampApp`` (they use ``self``).
"""

import tkinter as tk
from tkinter import messagebox

import customtkinter as ctk
from theme import COLORS, FORVIA_BLUE, FORVIA_DARK_BLUE
from widgets import CardFrame


class ContentMixin:
    """Mixin that provides content-area build methods."""
    def _build_content(self):
        content = ctk.CTkFrame(self, fg_color=COLORS["content_bg"], corner_radius=0)
        content.grid(row=0, column=1, sticky="nsew")
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(1, weight=1)
        
        toolbar = ctk.CTkFrame(content, fg_color="transparent", height=42)
        toolbar.grid(row=0, column=0, sticky="ew", padx=16, pady=(10, 4))
        toolbar.grid_columnconfigure(1, weight=1)

        self.view_mode_var = ctk.StringVar(value="Side-by-Side")
        self.view_seg = ctk.CTkSegmentedButton(
            toolbar,
            values=["Side-by-Side", "Prediction Only"],
            variable=self.view_mode_var,
            command=self._on_view_mode_change,
            selected_color=FORVIA_BLUE,
            selected_hover_color=FORVIA_DARK_BLUE,
            unselected_color=COLORS["card_bg"],
            unselected_hover_color=COLORS["accent_light"],
            text_color=COLORS["text_primary"],
            font=ctk.CTkFont(size=11, weight="bold"),
            height=32,
        )
        self.view_seg.grid(row=0, column=0, padx=(0, 12))

        self.current_file_label = ctk.CTkLabel(
            toolbar, text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLORS["text_primary"], anchor="center",
        )
        self.current_file_label.grid(row=0, column=1, sticky="ew")

        nav_frame = ctk.CTkFrame(toolbar, fg_color="transparent")
        nav_frame.grid(row=0, column=2)

        self.prev_btn = ctk.CTkButton(
            nav_frame, text="◀  Prev", command=self._nav_prev,
            fg_color=COLORS["card_bg"], hover_color=COLORS["accent_light"],
            text_color=COLORS["text_primary"],
            border_width=1, border_color=COLORS["card_border"],
            height=32, width=80, font=ctk.CTkFont(size=11), corner_radius=8,
            state="disabled",
        )
        self.prev_btn.pack(side="left", padx=(0, 4))

        self.nav_counter = ctk.CTkLabel(
            nav_frame, text="0 / 0",
            font=ctk.CTkFont(size=11), text_color=COLORS["text_secondary"], width=60,
        )
        self.nav_counter.pack(side="left", padx=4)

        self.next_btn = ctk.CTkButton(
            nav_frame, text="Next  ▶", command=self._nav_next,
            fg_color=COLORS["card_bg"], hover_color=COLORS["accent_light"],
            text_color=COLORS["text_primary"],
            border_width=1, border_color=COLORS["card_border"],
            height=32, width=80, font=ctk.CTkFont(size=11), corner_radius=8,
            state="disabled",
        )
        self.next_btn.pack(side="left", padx=(4, 0))

        # ── Image container (side-by-side / prediction view) ──────
        self._img_container = ctk.CTkFrame(content, fg_color=COLORS["content_bg"])
        self._img_container.grid(row=1, column=0, sticky="nsew")
        self._img_container.grid_columnconfigure(0, weight=1, uniform="imgcol")
        self._img_container.grid_columnconfigure(1, weight=1, uniform="imgcol")
        self._img_container.grid_rowconfigure(1, weight=1)

        # Column headers
        self._orig_header = ctk.CTkLabel(
            self._img_container, text="Original Image",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLORS["text_primary"],
        )
        self._orig_header.grid(row=0, column=0, pady=(8, 4))

        self._pred_header = ctk.CTkLabel(
            self._img_container, text="Prediction",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=FORVIA_BLUE,
        )
        self._pred_header.grid(row=0, column=1, pady=(8, 4))

        # Original image card (left)
        self.original_card  = CardFrame(
            self._img_container, border_width=2, border_color=COLORS["card_shadow"]
        )
        self.original_card.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=(0, 8))

        self.original_panel = ctk.CTkLabel(
            self.original_card,
            text="No image loaded\n\nSelect an input folder and press Start",
            font=ctk.CTkFont(size=13), text_color=COLORS["text_muted"],
            fg_color="transparent",
        )
        self.original_panel.pack(expand=True, padx=8, pady=8)

        # Prediction card (right) — canvas + intensity strip
        self.result_card = CardFrame(
            self._img_container, border_width=2, border_color=COLORS["card_shadow"]
        )
        self.result_card.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=(0, 8))
        self.result_card.grid_rowconfigure(0, weight=3)
        self.result_card.grid_rowconfigure(1, weight=0)
        self.result_card.grid_rowconfigure(2, weight=0)
        self.result_card.grid_rowconfigure(3, weight=1)
        self.result_card.grid_columnconfigure(0, weight=1)

        self.result_canvas = tk.Canvas(
            self.result_card, bg="white", highlightthickness=0, cursor="crosshair",
        )
        self.result_canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=(4, 2))
        self._canvas_image_id = None
        self._canvas_pil      = None

        # Kink points info bar
        self._kink_info_label = ctk.CTkLabel(
            self.result_card, text="",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color="#FF4444", fg_color="#f0f0f0",
            corner_radius=6, height=28,
        )
        self._kink_info_label.grid(row=1, column=0, sticky="ew", padx=8, pady=(2, 2))

        # Intensity profile header + canvas
        self._intensity_header = ctk.CTkLabel(
            self.result_card,
            text="Vertical Intensity Profile (right-click image to select column)",
            font=ctk.CTkFont(size=10), text_color=COLORS["text_muted"],
        )
        self._intensity_header.grid(row=2, column=0, sticky="ew", padx=8, pady=(2, 0))
        self._intensity_header.grid_remove()

        self._intensity_canvas = tk.Canvas(
            self.result_card, bg="#1a1a2e", highlightthickness=0, height=120,
        )
        self._intensity_canvas.grid(row=3, column=0, sticky="nsew", padx=4, pady=(0, 4))
        self._intensity_canvas.grid_remove()

        # Canvas event bindings
        self.result_canvas.bind("<Configure>", self._on_canvas_configure)
        self._placeholder_id = self.result_canvas.create_text(
            0, 0,
            text="No prediction yet\n\nResults will appear here",
            fill=COLORS["text_muted"], font=("Segoe UI", 13), justify="center",
        )
        self.result_canvas.bind("<ButtonPress-3>", self._on_crosshair_place)
        self.result_canvas.bind("<B3-Motion>",     self._on_crosshair_place)

        # ── Info bar ──────────────────────────────────────────────
        self.info_bar = ctk.CTkLabel(
            content,
            text="  Right-click to place crosshair  •  ← → navigate",
            font=ctk.CTkFont(size=10), text_color=COLORS["text_muted"],
            fg_color="transparent",
        )
        self.info_bar.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 4))

        self.bind("<Left>",  lambda e: self._nav_prev())
        self.bind("<Right>", lambda e: self._nav_next())

    #  Status bar                                                          
    def _build_status_bar(self):
        status_bar = ctk.CTkFrame(
            self, height=32, fg_color=COLORS["status_bar"], corner_radius=0,
        )
        status_bar.grid(row=1, column=1, sticky="ew")
        status_bar.grid_propagate(False)
        status_bar.grid_columnconfigure(1, weight=1)

        self.status_dot = ctk.CTkLabel(
            status_bar, text="●",
            font=ctk.CTkFont(size=10), text_color=COLORS["success"],
        )
        self.status_dot.grid(row=0, column=0, padx=(12, 4), pady=4)

        self.status_label = ctk.CTkLabel(
            status_bar,
            text="Ready | Mode: Kink Points Detection",
            font=ctk.CTkFont(size=11), text_color=COLORS["status_text"], anchor="w",
        )
        self.status_label.grid(row=0, column=1, sticky="w", pady=4)

        engine_text = "ONNX Engine ✓" if self.engine else "Engine ✗"
        ctk.CTkLabel(
            status_bar, text=engine_text,
            font=ctk.CTkFont(size=10), text_color=COLORS["status_text"],
        ).grid(row=0, column=2, padx=(0, 16), pady=4)


