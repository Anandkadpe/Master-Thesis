"""
helpers.py
==========
Standalone utility functions (asset path resolution, logo loading).
No dependencies on the GUI state — safe to import anywhere.
"""

import os
import sys
import numpy as np
from PIL import Image


def get_asset_path(filename: str) -> str:
    """Return the absolute path to an asset file.

    Works both when running from source and when frozen by PyInstaller.
    All assets are expected inside an ``assets/`` sub-folder next to the
    executable / script.
    """
    if getattr(sys, "frozen", False):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "assets", filename)


def load_logo(path: str, target_height: int = 40, bg_color: str = None):
    """Load, resize and (optionally) background-substitute a logo image.

    Args:
        path:          Absolute path to the image file.
        target_height: Desired height in pixels (aspect ratio is preserved).
        bg_color:      Hex colour string (e.g. ``#FFFFFF``) to replace
                       near-black pixels with — useful when the logo has a
                       transparent or dark background.

    Returns:
        PIL ``Image`` in RGBA mode, or ``None`` on error.
    """
    try:
        img = Image.open(path).convert("RGBA")

        if bg_color:
            data = np.array(img)
            r, g, b, a = data[:, :, 0], data[:, :, 1], data[:, :, 2], data[:, :, 3]
            dark_mask = (r < 40) & (g < 40) & (b < 40) & (a > 200)

            bg_r = int(bg_color[1:3], 16)
            bg_g = int(bg_color[3:5], 16)
            bg_b = int(bg_color[5:7], 16)
            data[dark_mask] = [bg_r, bg_g, bg_b, 255]
            img = Image.fromarray(data)

        aspect = img.width / img.height
        new_w  = int(target_height * aspect)
        return img.resize((new_w, target_height), Image.LANCZOS)

    except Exception as e:
        print(f"  ⚠ Could not load logo {path}: {e}")
        return None
