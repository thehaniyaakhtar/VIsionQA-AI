"""API tests. The models are replaced by simple stand-ins, so no downloads."""
import io
import os
import tempfile
import unittest
from unittest.mock import patch

os.environ["VISIONQA_DATA_DIR"] = tempfile.mkdtemp()

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import main, vector_store
from app.embeddings import _to_unit_vector

COLORS = {"red": 0, "green": 1, "blue": 2}


def picture(color, size=(40, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return {"image": (f"../{color}.png", buffer.getvalue(), "image/png")}


def unit(values):
    vector = np.zeros(512, dtype="float32")
    vector[:3] = values
    return vector / (np.linalg.norm(vector) or 1)


def image_vector(image):
    return unit(np.asarray(image).reshape(-1, 3).mean(axis=0))


def text_vector(text):
    return unit([float(name in text) for name in COLORS])


class ApiTests(unittest.TestCase):
    def setUp(self):
        for target, fake in {
            "generate_caption": lambda image: "a plain square",
            "answer_question": lambda image, question: f"answer to {question}",
            "get_image_embedding": image_vector,
            "get_text_embedding": text_vector,
        }.items():
            patcher = patch.object(main, target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(main.app)
        for record in vector_store.list_images():
            self.client.delete(f"/images/{record['id']}")

    def test_captioned_images_become_searchable_by_image_and_text(self):
        ids = {c: self.client.post("/caption", files=picture(c)).json()["id"] for c in COLORS}
        by_image = self.client.post("/search", files=picture("red")).json()["matches"]
        self.assertEqual(by_image[0]["id"], ids["red"])
        self.assertAlmostEqual(by_image[0]["similarity"], 1, places=2)
        by_text = self.client.get("/search/text", params={"q": "something blue"}).json()
        self.assertEqual(by_text["matches"][0]["id"], ids["blue"])
        self.assertEqual(self.client.get(by_image[0]["url"]).status_code, 200)

        others = self.client.post(
            "/search", files=picture("red"), data={"exclude_id": ids["red"], "top_k": 5}
        ).json()["matches"]
        self.assertNotIn(ids["red"], [m["id"] for m in others])

        self.assertEqual(self.client.delete(f"/images/{ids['red']}").status_code, 204)
        left = self.client.post("/search", files=picture("blue")).json()["matches"]
        self.assertEqual(left[0]["id"], ids["blue"])
        self.assertEqual(len(left), 2)

    def test_library_survives_a_restart(self):
        self.client.post("/caption", files=picture("green"))
        index, metadata = vector_store._load()
        self.assertEqual((index.ntotal, len(metadata)), (1, 1))

    def test_ask_and_bad_uploads(self):
        body = self.client.post("/ask", files=picture("red"), data={"question": "why?"}).json()
        self.assertEqual(body["answer"], "answer to why?")
        bad = self.client.post("/caption", files={"image": ("a.png", b"nope", "image/png")})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.client.post("/search", files=picture("red")).json(), {"matches": []})

    def test_both_transformers_output_shapes_are_handled(self):
        class Output:
            pooler_output = torch.tensor([[3.0, 4.0]])
        for value in (Output(), Output.pooler_output):
            np.testing.assert_allclose(_to_unit_vector(value), [0.6, 0.8], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
