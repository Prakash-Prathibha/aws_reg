import os
import json
import uuid
import cv2
import numpy as np
import faiss
from tqdm import tqdm
from insightface.model_zoo import get_model

CROP_DIR = "detections/crops"
INDEX_DIR = "index"

MODEL_PATH = r"C:\insightface_models\models\glintr100.onnx"

EMBEDDING_DIM = 512
BATCH_SIZE = 128
HNSW_M = 32

INDEX_FILE = os.path.join(INDEX_DIR, "faces.index")
META_FILE = os.path.join(INDEX_DIR, "metadata.json")

os.makedirs(INDEX_DIR, exist_ok=True)

print("Loading ArcFace ResNet100 (glintr100)...")

arcface = get_model(MODEL_PATH)
arcface.prepare(ctx_id=0)

print("ArcFace model loaded successfully")


def preprocess(img):
    img = cv2.resize(img, (112, 112))
    img = img.astype(np.float32)
    img = (img - 127.5) / 127.5
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, axis=0)
    return img


index = faiss.IndexHNSWFlat(EMBEDDING_DIM, HNSW_M)
index.hnsw.efConstruction = 200

metadata = []
batch_embeddings = []

crop_files = [
    f for f in os.listdir(CROP_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print(f"Total face crops found: {len(crop_files)}")

for crop_name in tqdm(crop_files):

    img_path = os.path.join(CROP_DIR, crop_name)
    img = cv2.imread(img_path)

    if img is None:
        continue

    face_id = uuid.uuid4().hex

    blob = preprocess(img)

    embedding = arcface.forward(blob)
    embedding = embedding.reshape(-1)

    embedding = embedding / np.linalg.norm(embedding)
    embedding = embedding.astype("float32")

    batch_embeddings.append(embedding)

    metadata.append({
        "face_id": face_id,
        "image_name": crop_name,
        "faiss_index_id": index.ntotal + len(batch_embeddings) - 1
    })

    if len(batch_embeddings) >= BATCH_SIZE:
        index.add(np.vstack(batch_embeddings))
        batch_embeddings.clear()

if batch_embeddings:
    index.add(np.vstack(batch_embeddings))

faiss.write_index(index, INDEX_FILE)

with open(META_FILE, "w") as f:
    json.dump(metadata, f, indent=4)

print(f"\nSUCCESS: Indexed {index.ntotal} faces")
