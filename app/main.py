from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles

from app import vector_store
from app.config import FRONTEND_DIST, UPLOAD_FOLDER
from app.embeddings import get_image_embedding, get_text_embedding
from app.inference import answer_question, generate_caption
from app.models import ImageRecord, QuestionResponse, SearchResponse
from app.utils import delete_image, read_image, save_image

app = FastAPI(title="VisionQA AI")

# Endpoints are plain functions, not async, so FastAPI runs the slow model calls
# in worker threads and the server stays responsive.


@app.get("/health")
def health():
    return {"status": "ok", "images": len(vector_store.metadata)}


@app.post("/caption", response_model=ImageRecord)
def caption_image(image: UploadFile = File(...)):
    """Caption an image and add it to the searchable library."""
    picture = read_image(image)
    caption = generate_caption(picture)
    embedding = get_image_embedding(picture)
    image_id = save_image(picture)
    record = {
        "id": image_id,
        "filename": image.filename or "image",
        "caption": caption,
        "url": f"/uploads/{image_id}.jpg",
    }
    vector_store.add_image(record, embedding)
    return record


@app.post("/ask", response_model=QuestionResponse)
def ask_question(
    image: UploadFile = File(...),
    question: str = Form(..., min_length=1, max_length=300),
):
    answer = answer_question(read_image(image), question)
    return {"question": question, "answer": answer}


@app.post("/search", response_model=SearchResponse)
def search_by_image(
    image: UploadFile = File(...),
    top_k: int = Form(5, ge=1, le=20),
    exclude_id: str | None = Form(None),
):
    embedding = get_image_embedding(read_image(image))
    return {"matches": vector_store.search(embedding, top_k, exclude_id)}


@app.get("/search/text", response_model=SearchResponse)
def search_by_text(
    q: str = Query(..., min_length=1, max_length=200),
    top_k: int = Query(8, ge=1, le=20),
):
    return {"matches": vector_store.search(get_text_embedding(q), top_k)}


@app.get("/images", response_model=list[ImageRecord])
def images():
    return vector_store.list_images()


@app.delete("/images/{image_id}", status_code=204)
def remove(image_id: str):
    record = vector_store.remove_image(image_id)
    if record is None:
        raise HTTPException(404, "That image is no longer in the library.")
    delete_image(record["id"])


app.mount("/uploads", StaticFiles(directory=UPLOAD_FOLDER), name="uploads")

if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="ui")
else:
    @app.get("/")
    def home():
        return {"message": "VisionQA API is running. Build the frontend to see the UI."}
