import os
import json
import cv2
from tqdm import tqdm
from insightface.app import FaceAnalysis

IMAGE_DIR = "images"
OUTPUT_DIR = "detections"
CROP_DIR = os.path.join(OUTPUT_DIR, "crops")
RESULT_FILE = os.path.join(OUTPUT_DIR, "detection_results.json")

CONFIDENCE_THRESHOLD = 0.7

os.makedirs(CROP_DIR, exist_ok=True)

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"],
    det_only=True
)

app.prepare(ctx_id=0, det_size=(640, 640))

results = []

image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

for img_name in tqdm(image_files):
    img_path = os.path.join(IMAGE_DIR, img_name)
    img = cv2.imread(img_path)

    if img is None:
        print(f" Could not read {img_name}")
        continue

    faces = app.get(img)

    image_result = {
        "image_name": img_name,
        "num_faces": 0,
        "faces": []
    }

    for idx, face in enumerate(faces):
        if face.det_score < CONFIDENCE_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, face.bbox)

        face_data = {
            "face_id": idx,
            "bbox": [x1, y1, x2, y2],
            "confidence": float(face.det_score),
            "landmarks": face.kps.tolist() if face.kps is not None else None
        }

        image_result["faces"].append(face_data)
        image_result["num_faces"] += 1

        face_crop = img[y1:y2, x1:x2]
        if face_crop.size > 0:
            crop_name = f"{os.path.splitext(img_name)[0]}_face_{idx}.jpg"
            cv2.imwrite(os.path.join(CROP_DIR, crop_name), face_crop)

    results.append(image_result)

with open(RESULT_FILE, "w") as f:
    json.dump(results, f, indent=4)

print(f"\n Face detection completed for {len(image_files)} images")
