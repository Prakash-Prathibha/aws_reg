import os
import json
import numpy as np
import faiss
from insightface.app import FaceAnalysis
from tqdm import tqdm
import cv2

IMAGE_DIR = "images"
INDEX_DIR = "index"
INDEX_FILE = os.path.join(INDEX_DIR, "faces.index")
META_FILE = os.path.join(INDEX_DIR, "metadata.json")

EMBEDDING_DIM = 512
HNSW_M = 32
BATCH_SIZE = 128

os.makedirs(INDEX_DIR, exist_ok=True)

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])

app.prepare(ctx_id=0, det_size=(160, 160))

index = faiss.IndexHNSWFlat(EMBEDDING_DIM, HNSW_M)
index.hnsw.efConstruction = 200

metadata = []
batch_embeddings = []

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

    faces = app.get(img, max_num=1)

    if len(faces) == 0:
        print(f" No embedding returned for {img_name}")
        continue

    emb = faces[0].embedding.astype("float32")
    batch_embeddings.append(emb)

    metadata.append({
        "index_id": index.ntotal + len(batch_embeddings) - 1,
        "image_name": img_name
    })

    if len(batch_embeddings) >= BATCH_SIZE:
        index.add(np.array(batch_embeddings))
        batch_embeddings.clear()

if batch_embeddings:
    index.add(np.array(batch_embeddings))

faiss.write_index(index, INDEX_FILE)

with open(META_FILE, "w") as f:
    json.dump(metadata, f, indent=4)

print(f"\n Indexed {index.ntotal} faces successfully")
