"""
widgets.py
==========
Reusable custom CustomTkinter widget classes used throughout the app.
"""

import customtkinter as ctk
from theme import COLORS


class CardFrame(ctk.CTkFrame):
    """Card-style container with consistent border and background."""

    def __init__(self, master, title=None, **kwargs):
        kwargs.setdefault("fg_color",      COLORS["card_bg"])
        kwargs.setdefault("corner_radius", 12)
        kwargs.setdefault("border_width",  1)
        kwargs.setdefault("border_color",  COLORS["card_border"])
        super().__init__(master, **kwargs)

        if title:
            ctk.CTkLabel(
                self,
                text=title,
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color=COLORS["text_primary"],
            ).pack(anchor="w", padx=16, pady=(12, 4))


class SectionLabel(ctk.CTkLabel):
    """Bold header label used for sidebar section titles."""

    def __init__(self, master, **kwargs):
        kwargs.setdefault("font",       ctk.CTkFont(size=12, weight="bold"))
        kwargs.setdefault("text_color", COLORS["text_primary"])
        super().__init__(master, **kwargs)


class SubLabel(ctk.CTkLabel):
    """Muted subtitle / description label."""

    def __init__(self, master, **kwargs):
        kwargs.setdefault("font",       ctk.CTkFont(size=11))
        kwargs.setdefault("text_color", COLORS["text_secondary"])
        super().__init__(master, **kwargs)
