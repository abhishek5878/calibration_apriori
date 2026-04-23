"""
Cloudinary upload helper.

Uploads image bytes to Cloudinary and returns the secure URL.
Requires CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET in env/.env.local.
"""

import logging

import cloudinary
import cloudinary.uploader

from src.utils.config import CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET

logger = logging.getLogger(__name__)

_configured = False


def _ensure_configured():
    global _configured
    if _configured:
        return
    if not all([CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET]):
        raise RuntimeError(
            "Cloudinary not configured. Set CLOUDINARY_CLOUD_NAME, "
            "CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET in .env.local"
        )
    cloudinary.config(
        cloud_name=CLOUDINARY_CLOUD_NAME,
        api_key=CLOUDINARY_API_KEY,
        api_secret=CLOUDINARY_API_SECRET,
        secure=True,
    )
    _configured = True


def upload_image(file_bytes: bytes, folder: str, public_id: str) -> str:
    """
    Upload image bytes to Cloudinary.

    Returns the secure URL of the uploaded image.
    folder: Cloudinary folder path, e.g. "apriori/users/{uid}/product_flows"
    public_id: unique identifier for the image within the folder.
    """
    _ensure_configured()
    result = cloudinary.uploader.upload(
        file_bytes,
        folder=folder,
        public_id=public_id,
        resource_type="image",
        overwrite=True,
    )
    return result["secure_url"]


def delete_image(public_id: str) -> bool:
    """Delete an image from Cloudinary by its full public_id. Returns True on success."""
    _ensure_configured()
    try:
        result = cloudinary.uploader.destroy(public_id, resource_type="image")
        return result.get("result") == "ok"
    except Exception:
        logger.warning("Cloudinary delete failed for %s", public_id, exc_info=True)
        return False
