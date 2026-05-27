# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for Headlamp Analysis Tool — ONNX Edition.
No PyTorch / torchvision / smp at runtime ➜ much smaller exe.
"""

import os
import sys
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

SCRIPT_DIR = SPECPATH  # SPECPATH is already the spec-file's directory

# ============================================================
# Hidden imports
# ============================================================
hidden = [
    "onnxruntime",
    "customtkinter",
    "PIL",
    "PIL._tkinter_finder",
    "scipy",
    "scipy.interpolate",
    "cv2",
    "numpy",
    "matplotlib",
    "matplotlib.backends.backend_tkagg",
    "matplotlib.backends.backend_agg",
]
hidden += collect_submodules("customtkinter")
hidden += collect_submodules("onnxruntime")
hidden += collect_submodules("matplotlib")

# ============================================================
# Data files
# ============================================================
datas = [
    # ONNX models
    (os.path.join(SCRIPT_DIR, "models_onnx"), "models_onnx"),
    # App assets (icons, logos)
    (os.path.join(SCRIPT_DIR, "assets"), "assets"),
    # Application modules (split from app_onnx.py)
    (os.path.join(SCRIPT_DIR, "theme.py"),         "."),
    (os.path.join(SCRIPT_DIR, "widgets.py"),        "."),
    (os.path.join(SCRIPT_DIR, "helpers.py"),        "."),
    (os.path.join(SCRIPT_DIR, "ui_sidebar.py"),     "."),
    (os.path.join(SCRIPT_DIR, "ui_content.py"),     "."),
    (os.path.join(SCRIPT_DIR, "ui_navigation.py"),  "."),
    (os.path.join(SCRIPT_DIR, "processing.py"),     "."),
    (os.path.join(SCRIPT_DIR, "calibration.py"),    "."),
    (os.path.join(SCRIPT_DIR, "inference_engine_onnx.py"), "."),
]
# CustomTkinter assets
datas += collect_data_files("customtkinter")
# Matplotlib data (fonts, style sheets)
datas += collect_data_files("matplotlib")

# ============================================================
# Exclude heavy packages we do NOT need
# ============================================================
excludes = [
    # PyTorch ecosystem (not needed for ONNX inference)
    "torch", "torchvision", "torchaudio",
    "segmentation_models_pytorch", "timm",
    # Other heavy / unnecessary
    "pandas", "IPython", "jupyter",
    "notebook", "nbconvert", "nbformat",
    "sphinx", "docutils", "pygments",
    "pytest",
    "tkinter.test",
    "xmlrpc",
    "pydoc_data",
    "lib2to3",
]

# ============================================================
# Analysis
# ============================================================
a = Analysis(
    [os.path.join(SCRIPT_DIR, "app_onnx.py")],
    pathex=[SCRIPT_DIR],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# ============================================================
# Build
# ============================================================
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="HeadlampAnalysisTool_ONNX",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,          # keep console for debug; change to False later
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(SCRIPT_DIR, "assets", "logo.ico"),
)
