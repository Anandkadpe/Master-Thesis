import os
import json
import numpy as np
import cv2

# Line thickness in pixels
LINE_THICKNESS = 40


def json_to_mask(json_path, image_path, output_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    h, w = image.shape[:2]

    with open(json_path, 'r') as f:
        data = json.load(f)

    mask = np.zeros((h, w), dtype=np.uint8)

    shapes = [s for s in data["shapes"] if s.get("label") == "COL"]

    for shape in shapes:
        if shape["shape_type"] == "linestrip":
            points = np.array(shape["points"], dtype=np.int32)

            # Safety clamp (important)
            points[:, 0] = np.clip(points[:, 0], 0, w - 1)
            points[:, 1] = np.clip(points[:, 1], 0, h - 1)

            cv2.polylines(
                mask,
                [points],
                isClosed=False,
                color=255,
                thickness=LINE_THICKNESS
            )

    cv2.imwrite(output_path, mask)


def process_folder(json_folder, image_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(json_folder):
        if not filename.endswith(".json"):
            continue

        base_name = os.path.splitext(filename)[0]

        json_path = os.path.join(json_folder, filename)

        # 🔁 Match image name (adjust extension if needed)
        image_name = base_name + ".jpg"
        image_path = os.path.join(image_folder, image_name)

        mask_name = base_name + "_COLmask.png"
        mask_path = os.path.join(output_folder, mask_name)

        if not os.path.exists(image_path):
            print(f"⚠️ Image missing for {filename}, skipping")
            continue

        json_to_mask(json_path, image_path, mask_path)
        print(f"✅ Converted: {filename} → {mask_name}")


if __name__ == "__main__":
    json_folder = r"C:\Users\kadpan1\Master Thesis\Dataset_Jan 2026\Audi Q5\new labels"
    image_folder = r"C:\Users\kadpan1\Master Thesis\Dataset_Jan 2026\Audi Q5\new Images"
    output_folder = r"C:\Users\kadpan1\Master Thesis\Dataset_Jan 2026\Audi Q5\Masks"

    process_folder(json_folder, image_folder, output_folder)
    print("All JSON annotations converted to image-aligned masks.")
