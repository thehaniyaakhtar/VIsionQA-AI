# VisionQA AI

Upload an image, get a caption, ask questions about it, and find it again later by
describing it.

**Built with:** Python, FastAPI, PyTorch, Hugging Face Transformers (BLIP, CLIP), FAISS, React, Vite, Docker

- **Captions** and **answers** come from BLIP.
- **Search** uses CLIP, which places images and text in the same space, so you can
  search with a picture or with words ("a dog on a beach").
- **FAISS** stores the embeddings, and the library is saved to disk between runs.

```text
React UI ──> FastAPI ──> BLIP   caption, visual question answering
                    ├──> CLIP   image and text embeddings
                    └──> FAISS  nearest images by cosine similarity
```

## Run it

You need Python 3.10 or newer and Node 20.19 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

cd frontend
npm install
npm run build
cd ..

uvicorn app.main:app
```

Open http://127.0.0.1:8000. The models (about 2.5 GB in total) download the first
time each one is used, so the first caption, question and search are slow.

To work on the interface, keep the server running and use `npm run dev` in
`frontend/`.

## API

Interactive docs are at `/docs`.

| Method | Route | What it does |
| --- | --- | --- |
| `POST` | `/caption` | Caption an image and add it to the library |
| `POST` | `/ask` | Answer a question about an image |
| `POST` | `/search` | Find library images similar to an image |
| `GET` | `/search/text?q=` | Find library images that match a description |
| `GET` | `/images` | List the library |
| `DELETE` | `/images/{id}` | Remove an image |

## Deploy

The `Dockerfile` builds the interface and the API into one container listening on
port 7860, which is what Hugging Face Spaces (Docker) expects. The three models
need several GB of memory, so small free web hosts will not fit them.

The library is shared by everyone who uses a deployment. Don't upload private
images to a public one.

## Test

```bash
python -m unittest discover -s tests -t .
```

The tests use simple stand-ins for the models, so they run in seconds.

## Limits

- BLIP gives short answers and can be confidently wrong, especially on counting,
  text in images and anything needing outside knowledge.
- Search always returns the nearest images, even when nothing really matches. The
  score is cosine similarity, not a probability.
