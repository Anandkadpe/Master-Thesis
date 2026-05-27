"""
Headlamp Analysis Tool
=======================================
Standalone GUI
All UI building and logic is split across focused modules:
  theme.py         — color palette and CTk appearance settings
  widgets.py       — reusable CTk widget subclasses
  helpers.py       — utility functions (asset path, logo loading)
  ui_sidebar.py    — SidebarMixin  (left-hand control panel)
  ui_content.py    — ContentMixin  (main content area)
  ui_navigation.py — NavigationMixin (canvas, crosshair, nav, views)
  processing.py    — ProcessingMixin (inference loop + callbacks)
"""

import os
import sys
import multiprocessing

# ---- Startup banner (shown before any GUI loads) ----
print("=" * 60)
print("  Headlamp Analysis Tool - Starting...")
print("=" * 60)
print(f"  Python  : {sys.version.split()[0]}")
print(f"  Frozen  : {getattr(sys, 'frozen', False)}")
if getattr(sys, "frozen", False):
    print(f"  Bundle  : {sys._MEIPASS}")
print()

multiprocessing.freeze_support()

# ---- Step-by-step imports with user-visible feedback ----
print("Loading GUI framework...")
try:
    import customtkinter as ctk
    print("customtkinter loaded")
except Exception as e:
    print(f"FATAL: {e}")
    sys.exit(1)

print("Loading image libraries...")
try:
    from PIL import Image, ImageTk          
    print("PIL loaded")
except Exception as e:
    print(f"FATAL: {e}")
    sys.exit(1)

print("Loading ONNX inference engine...")


print("Initializing application...")

# ---- Application modules ----
from theme          import COLORS, FORVIA_BLUE, FORVIA_DARK_BLUE   
from widgets        import CardFrame, SectionLabel, SubLabel       
from helpers        import get_asset_path                           
from calibration    import CalibrationData                          
from ui_sidebar     import SidebarMixin                             
from ui_content     import ContentMixin                             
from ui_navigation  import NavigationMixin                          
from processing     import ProcessingMixin                          


# ======================= MAIN APP ===========================
class HeadlampApp(SidebarMixin, ContentMixin, NavigationMixin, ProcessingMixin, ctk.CTk):
    """Main application window"""

    def __init__(self):
        super().__init__()

        #Window
        self.title("Headlamp Analysis Tool")
        self.geometry("1500x920")
        self.minsize(1280, 800)

        icon_path = get_asset_path("logo.ico")
        if os.path.exists(icon_path):
            self.iconbitmap(icon_path)

        #Processing state 
        self.input_dir             = None
        self.processing            = False
        self.stop_requested        = False
        self.engine                = None
        self.beam_classifier_enabled = True
        self._last_output_dir      = None

        #Navigation state
        self._results_list          = []     # [{fname, original_rgb, result_rgb, …}, …]
        self._nav_index             = -1
        self._view_mode             = "side" # "side" | "prediction"

        #Crosshair state
        self._crosshair_canvas_pos  = None   # (cx, cy) on canvas; None = hidden

        #Calibration state
        self._calibration           = CalibrationData()
        self._calibration_active    = False

        #Pre-load inference engine (default mode)
        from processing import InferenceEngine as _IE
        if _IE is not None:
            try:
                self.engine = _IE()
                print("Inference engine ready")
            except Exception as e:
                print(f"Engine init failed: {e}")

        self._build_ui()

    #BUILD UI 
    def _build_ui(self):
        self.configure(fg_color=COLORS["content_bg"])

        #Main layout
        self.grid_columnconfigure(0, weight=0, minsize=320)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        self._build_sidebar()
        self._build_content()
        self._build_status_bar()

#MAIN 
if __name__ == "__main__":
    print("\nLaunching GUI...\n")
    app = HeadlampApp()
    app.mainloop()
 