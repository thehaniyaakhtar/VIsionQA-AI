import io
import uuid

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import MAX_IMAGE_SIDE, MAX_UPLOAD_BYTES, UPLOAD_FOLDER


def read_image(upload: UploadFile) -> Image.Image:
    """Decode an upload, or raise an error the user can act on."""
    data = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Images can be up to 10 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "That file isn't an image we can read.") from None
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return image


def save_image(image: Image.Image) -> str:
    """Save under a generated name, so uploads can't overwrite each other."""
    image_id = uuid.uuid4().hex
    image.save(UPLOAD_FOLDER / f"{image_id}.jpg", quality=88)
    return image_id


def delete_image(image_id: str):
    (UPLOAD_FOLDER / f"{image_id}.jpg").unlink(missing_ok=True)
