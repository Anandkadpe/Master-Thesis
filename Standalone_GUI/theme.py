"""
theme.py
========
Brand palette, UI color map, and CustomTkinter appearance settings.
Import COLORS, FORVIA_BLUE, FORVIA_DARK_BLUE, FORVIA_LIGHT_BLUE from here.
"""

import customtkinter as ctk

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

# ---- FORVIA HELLA brand palette ----
FORVIA_BLUE       = "#0066FF"
FORVIA_DARK_BLUE  = "#0052CC"
FORVIA_LIGHT_BLUE = "#E8E8FF"

# ---- Full UI color map ----
COLORS = {
    "sidebar_bg":    "#FFFFFF",
    "sidebar_border":"#E0E4EA",
    "content_bg":    "#F0F2F5",
    "card_bg":       "#FFFFFF",
    "card_border":   "#E0E4EA",
    "card_shadow":   "#D0D4DA",
    "accent":        FORVIA_BLUE,
    "accent_hover":  FORVIA_DARK_BLUE,
    "accent_light":  FORVIA_LIGHT_BLUE,
    "danger":        "#DC3545",
    "danger_hover":  "#C82333",
    "success":       "#28A745",
    "warning":       "#FFC107",
    "text_primary":  "#1A1A2E",
    "text_secondary":"#6C757D",
    "text_muted":    "#ADB5BD",
    "progress_bg":   "#E0E4EA",
    "progress_fill": FORVIA_BLUE,
    "status_bar":    FORVIA_BLUE,
    "status_text":   "#FFFFFF",
    "log_bg":        "#F8F9FA",
    "log_text":      "#495057",
    "divider":       "#DEE2E6",
}
