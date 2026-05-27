import os
import json
import cv2
import numpy as np

# ============ CONFIGURATION ============
IMAGES_DIR = r"C:\Users\kadpan1\Master Thesis\Dataset_Jan 2026\SAE\Training dataset\Images"
LABELS_DIR = r"C:\Users\kadpan1\Master Thesis\Dataset_Jan 2026\SAE\Training dataset\Labels"
OUTPUT_DIR = r"C:\Users\kadpan1\Master Thesis\Dataset_Jan 2026\SAE\Training dataset\Heatmaps_kinks"

TARGET_SIZE = 1024
SIGMA = 10  
# =======================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]


def transform_point(x, y, img_w, img_h, target_size=1024):
    """Transform point from original image coordinates to resized+padded coordinates."""
    scale = min(target_size / img_w, target_size / img_h)
    new_w = int(img_w * scale)
    new_h = int(img_h * scale)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2

    new_x = x * scale + pad_x
    new_y = y * scale + pad_y
    return new_x, new_y


def generate_gaussian_heatmap(cx, cy, size=1024, sigma=10):
    """Generate a 2D Gaussian heatmap centered at (cx, cy)."""
    x = np.arange(0, size, dtype=np.float32)
    y = np.arange(0, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)  # yy = rows, xx = cols

    heatmap = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return heatmap.astype(np.float32)


# Get image files
images = sorted([
    f for f in os.listdir(IMAGES_DIR)
    if os.path.splitext(f)[1].lower() in IMAGE_EXTS
])

success = 0
skipped = 0

for img_name in images:
    base_name = os.path.splitext(img_name)[0]
    label_path = os.path.join(LABELS_DIR, base_name + ".json")

    if not os.path.exists(label_path):
        print(f"⚠️ Label missing for {img_name}, skipping...")
        skipped += 1
        continue

    # Load JSON label
    with open(label_path, "r") as f:
        label_data = json.load(f)

    # Get image dimensions from the JSON
    img_w = label_data["imageWidth"]
    img_h = label_data["imageHeight"]

    # Extract kink points (expect exactly 2)
    kink_shapes = [s for s in label_data["shapes"] if s["label"].lower() == "kink"]

    if len(kink_shapes) != 2:
        print(f"⚠️ {img_name}: expected 2 kink points, found {len(kink_shapes)}, skipping...")
        skipped += 1
        continue

    # Generate heatmap for each kink point (channel 0 = first point, channel 1 = second point)
    heatmap = np.zeros((2, TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

    for ch, shape in enumerate(kink_shapes):
        px, py = shape["points"][0]  # original coordinates
        tx, ty = transform_point(px, py, img_w, img_h, TARGET_SIZE)
        heatmap[ch] = generate_gaussian_heatmap(tx, ty, size=TARGET_SIZE, sigma=SIGMA)

    # Save as .npy
    out_path = os.path.join(OUTPUT_DIR, base_name + ".npy")
    np.save(out_path, heatmap)
    success += 1

print(f"\n✅ Done! Generated {success} heatmaps, skipped {skipped} files.")
print(f"Output directory: {OUTPUT_DIR}")
