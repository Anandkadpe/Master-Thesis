# Master Thesis - Forvia Hella

## Overview
Detection of Cut-off Line (COL) and Kink Points in headlight light distribution patterns using deep learning. This project implements state-of-the-art computer vision techniques for autonomous vehicle headlight analysis.

## Project Structure

### 📁 COL_segmentation/
Cutoff Line (COL) segmentation module using semantic segmentation networks.

**Directory:**
```
src/
├── dataloader.py       # Data loading utilities
├── dataset.py          # Dataset class definitions
├── json_to_heatmap.py  # Convert JSON annotations to heatmaps
├── json_to_mask.py     # Convert JSON annotations to masks
├── losses.py           # Custom loss functions for segmentation
├── metrics.py          # Evaluation metrics
├── model.py            # Segmentation model architecture
└── train.py            # Training script
```

**Key Features:**
- Semantic segmentation for precise cutoff line detection
- Custom loss functions optimized for line detection


### 📁 Standalone_GUI/
Complete standalone GUI application for headlight analysis with ONNX model inference.

**Files:**
```
├── app_onnx.py                          # Main GUI application
├── calibration.py                       # Calibration utilities
├── inference_engine_onnx.py            # ONNX model inference engine
├── helpers.py                           # Helper functions
├── processing.py                        # Image processing utilities
├── theme.py                             # UI theme configuration
├── ui_navigation.py                     # Navigation UI components
├── ui_sidebar.py                        # Sidebar UI components
├── ui_content.py                        # Content UI components
├── widgets.py                           # Custom widgets
├── requirements.txt                     # Python dependencies
├── assets/                              # UI assets (icons, images)
└── models_onnx/                         # ONNX model files
```

**Key Features:**
- PyQt/PySimpleGUI based user interface
- Real-time ONNX model inference
- Image calibration and analysis tools
- Complete headlight analysis pipeline

---

## Dependencies

### COL_segmentation
```
pip install -r COL_segmentation/requirements_new.txt
```

### Standalone_GUI
```
pip install -r Standalone_GUI/requirements.txt
```


---

## Model Information

- **COL Detection:** Semantic segmentation model for cutoff line detection
- **Kink Points:** Deep learning model for identifying kink points in light distribution
- **Classifiers:** Beam type classification models
- **Models Format:** ONNX (Open Neural Network Exchange) for cross-platform compatibility

---

## License
See [LICENSE](LICENSE) file for details.

---

## Author
Anand Kadpe
