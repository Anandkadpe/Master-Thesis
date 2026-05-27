import os, sys, cv2
import numpy as np
import onnxruntime as ort
from scipy.interpolate import UnivariateSpline


def _model_dir():
    base = sys._MEIPASS if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "models_onnx")


MODEL_DIR     = _model_dir()
KINK_ONNX     = os.path.join(MODEL_DIR, "kink_model.onnx")       # Standard kink detection model
SAE_KINK_ONNX = os.path.join(MODEL_DIR, "sae_kink_model.onnx")   # SAE kink detection model
SEG_ONNX      = os.path.join(MODEL_DIR, "COL_model.onnx")        # Cut-off line segmentation model
EMBED_ONNX    = os.path.join(MODEL_DIR, "mobilenet_embedder.onnx") # MobileNet feature extractor for beam classification
BEAM_DATA     = os.path.join(MODEL_DIR, "beam_classifier_data.npy") # Saved class centroids for beam classification

# --- Image/network size constants ---
NET_SIZE   = 1024   
EMBED_SIZE = 224    

# ImageNet normalisation values
IMG_MEAN   = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD    = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Default ROI: use centre 60% of image width for cut-off line detection
ROI_LEFT_DEFAULT   = 0.20   # 20% from left
ROI_RIGHT_DEFAULT  = 0.20   # 20% from right
SPLINE_S   = 200    # Smoothing factor for UnivariateSpline on extracted cut-off line
DEFAULT_THRESHOLD = 0.50  # Confidence threshold: pixels above this are considered cut-off line

#sigmoid function
def _sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _make_session(path):
    # Create an optimised ONNX Runtime session.
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(os.cpu_count() or 4, 4) 
    opts.inter_op_num_threads = 2                             
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


class BeamClassifier:
    def __init__(self):
        self.classes = self.centroids = self.session = None
        self.min_confidence = 0.05  # Minimum probability to accept a classification
        self.use_clahe = True      # Whether to apply contrast enhancement before embedding

    def load(self):
        # Load the precomputed class centroids
        if not (os.path.exists(BEAM_DATA) and os.path.exists(EMBED_ONNX)):
            return False
        d = np.load(BEAM_DATA, allow_pickle=True).item()
        self.classes        = d["classes"]               # List of class names, e.g. ["Low Beam", "High Beam"]
        self.centroids      = d["centroids"]             # Dict: class_name -> mean embedding vector
        self.min_confidence = d.get("min_confidence", 0.05)
        self.use_clahe      = d.get("use_clahe", True)
        self.session        = _make_session(EMBED_ONNX)
        return True

    @staticmethod
    def _clahe(rgb):
        # Apply CLAHE for robustness
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(2.0, (8, 8)).apply(l)  # clipLimit=2.0, tileGridSize=8x8
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

    @staticmethod
    def _embed_input(rgb):
        # Preprocess image for MobileNet embedding
        h, w = rgb.shape[:2]
        s = 256 / min(h, w)
        rh, rw = int(h * s), int(w * s)
        img = cv2.resize(rgb, (rw, rh))
        y0, x0 = (rh - EMBED_SIZE) // 2, (rw - EMBED_SIZE) // 2
        img = img[y0:y0+EMBED_SIZE, x0:x0+EMBED_SIZE].astype(np.float32) / 255.0
        return ((img - IMG_MEAN) / IMG_STD).transpose(2, 0, 1)[np.newaxis]

    def classify(self, bgr):
        if self.session is None:
            return "Unknown", 0.0, {}, {}
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.use_clahe:
            rgb = self._clahe(rgb)

        # Run MobileNet to get a 1D feature vector for the image
        (feat,) = self.session.run(None, {"input": self._embed_input(rgb)})
        feat = feat.squeeze(0)
        feat /= np.linalg.norm(feat) + 1e-12  # L2-normalise for cosine similarity

        # Compute cosine similarity of the feature vector against each class centroid
        sims = np.array([np.dot(feat, self.centroids[c]) for c in self.classes])

        # Softmax (scale factor 5) to convert similarities to probabilities
        probs = np.exp(5.0 * (sims - sims.max()))  # subtract max for numerical stability
        probs /= probs.sum() + 1e-12

        all_probs = {c: float(probs[i]) for i, c in enumerate(self.classes)}
        raw_sims = {c: float(sims[i]) for i, c in enumerate(self.classes)}
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx]), all_probs, raw_sims


class InferenceEngine:
    """
    Main inference engine — loads the correct ONNX model based on the selected mode
    and exposes a single process_image() method used by the GUI.
    
    Supports dynamic ROI adjustment via set_roi() method.
    """
    def __init__(self, mode="Cut-off Line Detection", threshold=DEFAULT_THRESHOLD, use_beam_classifier=True):
        self.mode = mode                              # One of the three detection mode strings
        self.threshold = threshold                    # Probability threshold for cut-off line mask
        self.use_beam_classifier = use_beam_classifier  # If True, skip non-Low-Beam images
        self.session = None          # ONNX session for the primary detection model
        self.beam_classifier = None  # BeamClassifier instance (loaded separately)
        
        # ROI parameters (as fractions, 0.0 to 1.0)
        self.roi_left_crop = ROI_LEFT_DEFAULT    # Crop from left (0.20 = 20%)
        self.roi_right_crop = ROI_RIGHT_DEFAULT  # Crop from right (0.20 = 20%)
        
        self._load_models()

    def _load_models(self):
        # Select the correct ONNX model file based on the chosen mode
        if self.mode == "Cut-off Line Detection":
            path = SEG_ONNX
        elif "SAE" in self.mode:
            path = SAE_KINK_ONNX
        else:
            path = KINK_ONNX
        if os.path.exists(path):
            self.session = _make_session(path)
            print(f"Model loaded: {os.path.basename(path)}")
        else:
            print(f"Model not found: {path}")
        # Always load the beam classifier (used for labelling even when filtering is OFF)
        bc = BeamClassifier()
        self.beam_classifier = bc if bc.load() else None

    def set_roi(self, left_crop=None, right_crop=None):
        """
        Update ROI crop parameters dynamically.
        
        Args:
            left_crop (float or int): Percentage to crop from left (0-100)
            right_crop (float or int): Percentage to crop from right (0-100)
        
        Example:
            engine.set_roi(left_crop=15, right_crop=25)  # 60% ROI width
        """
        if left_crop is not None:
            # Convert percentage (0-100) to fraction (0.0-1.0)
            self.roi_left_crop = max(0, min(100, float(left_crop))) / 100.0
        if right_crop is not None:
            self.roi_right_crop = max(0, min(100, float(right_crop))) / 100.0

    def get_roi_width(self):
        """Return current ROI width as a percentage (0-100)."""
        return (1.0 - self.roi_left_crop - self.roi_right_crop) * 100

    def _classify(self, bgr):
        # Convenience wrapper: classify beam type, or return Unknown if classifier unavailable
        return self.beam_classifier.classify(bgr) if self.beam_classifier else ("Unknown", 0.0, {}, {})

    # Raw cosine similarity threshold for Low Beam detection.
    # Images with LB similarity above this are accepted even if argmax picks another class.
    LB_SIM_THRESHOLD = 0.91

    def _should_skip(self, beam, conf, all_probs=None, raw_sims=None):
        # Decide whether to skip this image based on beam type and confidence.
        if not self.use_beam_classifier:
            return False
        if beam == "Low Beam":
            return False
        if raw_sims and raw_sims.get("Low Beam", 0) >= self.LB_SIM_THRESHOLD:
            return False
        return True

    def _crop_roi(self, img):
        """
        Crop the ROI region based on current roi_left_crop and roi_right_crop parameters.
        Returns: (cropped_img, x_offset, y_offset)
        """
        h, w = img.shape[:2]
        x1 = int(w * self.roi_left_crop)
        x2 = int(w * (1.0 - self.roi_right_crop))
        if x2 <= x1:
            # ROI is invalid; return full image as fallback
            return img, 0, 0
        return img[:, x1:x2], x1, 0

    def _prob_map(self, roi):
        h, w = roi.shape[:2]
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (cv2.resize(rgb, (NET_SIZE, NET_SIZE)) - IMG_MEAN) / IMG_STD
        (logits,) = self.session.run(None, {"input": rgb.transpose(2, 0, 1)[np.newaxis].astype(np.float32)})
        return cv2.resize(_sigmoid(logits[0, 0]), (w, h))

    def _centerline(self, prob):
        # Extract a single Y position per column from the probability map.
        W = prob.shape[1]
        y = np.full(W, np.nan)  # Y position per column; NaN if no mask found
        for x in range(W):
            col = prob[:, x]
            rows = np.where(col > self.threshold)[0]  # Rows above threshold
            if len(rows):
                span = rows[-1] - rows[0]
                # Focus on the central 25% of the mask span (37.5% to 62.5%)
                lo = rows[0] + int(span * 0.375)
                hi = rows[0] + int(span * 0.625)
                sel = rows[(rows >= lo) & (rows <= hi)]
                if not len(sel):
                    sel = rows  # Fallback to full span if centre is empty
                # Weighted average position using probability values as weights
                y[x] = np.average(sel, weights=col[sel])
        v = ~np.isnan(y)  # Columns where a y-value was found
        # Fill gaps in the line using linear interpolation across missing columns
        return np.interp(np.arange(W), np.where(v)[0], y[v]) if v.sum() >= 2 else None

    def _process_cutoff(self, bgr):
        beam, conf, all_probs, raw_sims = self._classify(bgr)
        if self._should_skip(beam, conf, all_probs, raw_sims):
            return None, f"Skipped ({beam})", beam, conf, []
        roi, ox, oy = self._crop_roi(bgr)
        y = self._centerline(self._prob_map(roi))
        if y is None:
            return None, "No cutoff detected", beam, conf, []
        xs = np.arange(len(y))
        ys = UnivariateSpline(xs, y, s=SPLINE_S)(xs)  # Smooth the noisy raw centreline
        # Translate ROI-relative coordinates back to full image coordinates
        pts = list(zip((xs + ox).astype(int).tolist(), (ys + oy).astype(int).tolist()))
        out = bgr.copy()
        for xi, yi in pts:
            cv2.circle(out, (xi, yi), 2, (0, 0, 255), -1)  # Draw line as red dots
        return out, "OK", beam, conf, pts

    @staticmethod
    def _pad_resize(img, size=1024):
        # Resize image to fit within size x size while preserving aspect ratio,
        h, w = img.shape[:2]
        sc = min(size / w, size / h)    
        nw, nh = int(w * sc), int(h * sc)
        px, py = (size - nw) // 2, (size - nh) // 2
        padded = np.zeros((size, size, 3), dtype=np.float32)
        padded[py:py+nh, px:px+nw] = cv2.resize(img, (nw, nh))
        return padded, sc, px, py

    @staticmethod
    def _kink_pts(hm):
        # Extract kink point coordinates from the heatmap output
        pts = []
        for c in range(hm.shape[0]):  # One channel per kink point (2 channels -> 2 points)
            idx = int(np.argmax(hm[c]))
            pts.append((idx % hm.shape[2], idx // hm.shape[2]))  # Convert flat index to (x, y)
        return pts

    def _process_kink(self, bgr):
        beam, conf, all_probs, raw_sims = self._classify(bgr)
        if self._should_skip(beam, conf, all_probs, raw_sims):
            return None, f"Skipped ({beam})", beam, conf, []
        img_f = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        net, sc, px, py = self._pad_resize(img_f)
        (logits,) = self.session.run(None, {"input": net.transpose(2, 0, 1)[np.newaxis].astype(np.float32)})
        pts_net = self._kink_pts(_sigmoid(logits[0]))  # Kink coords in 1024x1024 network space
        pts = [(int((x - px) / sc), int((y - py) / sc)) for x, y in pts_net]
        out = bgr.copy()
        for x, y in pts:
            cv2.circle(out, (x, y), 5, (0, 0, 255), -1)  # Red filled circle at each kink point
        return out, "OK", beam, conf, pts

    def process_image(self, bgr):
        if self.mode == "Cut-off Line Detection":
            res, status, beam, conf, pts = self._process_cutoff(bgr)
        else:  # Both kink modes share the same pipeline (different model loaded)
            res, status, beam, conf, pts = self._process_kink(bgr)
        return {
            "original": bgr,
            "result": res,
            "beam_class": beam,
            "beam_conf": conf,
            "points": pts,
            "status": status,
            "skipped": res is None,
            "skip_reason": status if res is None else "",
        }