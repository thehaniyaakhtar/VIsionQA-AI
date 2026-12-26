import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("VISIONQA_DATA_DIR", BASE_DIR))

UPLOAD_FOLDER = DATA_DIR / "uploads"
FAISS_FOLDER = DATA_DIR / "faiss"
INDEX_FILE = FAISS_FOLDER / "image.index"
METADATA_FILE = FAISS_FOLDER / "metadata.json"
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

for folder in (UPLOAD_FOLDER, FAISS_FOLDER):
    folder.mkdir(parents=True, exist_ok=True)

CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
VQA_MODEL = "Salesforce/blip-vqa-base"
CLIP_MODEL = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512  # CLIP ViT-B/32

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_SIDE = 1600
