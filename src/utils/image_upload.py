"""
Download an image from Figma's CDN and upload it to Cloudinary.

Returns the permanent Cloudinary URL.
"""

import logging

import cloudinary
import cloudinary.uploader
import httpx

from src.utils.config import CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET, CLOUDINARY_CLOUD_NAME

logger = logging.getLogger(__name__)

# Configure Cloudinary (idempotent — safe to call multiple times)
if CLOUDINARY_CLOUD_NAME:
    cloudinary.config(
        cloud_name=CLOUDINARY_CLOUD_NAME,
        api_key=CLOUDINARY_API_KEY,
        api_secret=CLOUDINARY_API_SECRET,
        secure=True,
    )


async def download_and_upload(figma_url: str, frame_id: str, project_id: str) -> str:
    """
    1. Download image buffer from Figma CDN (temporary ~30 min URL).
    2. Upload to Cloudinary under figma-screens/<project_id>/.
    3. Return the permanent Cloudinary URL.
    """
    # Download from Figma CDN
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.get(figma_url)
        resp.raise_for_status()
        image_bytes = resp.content

    # Upload to Cloudinary (sync SDK — run in thread if needed, but it's fast)
    public_id = frame_id.replace(":", "-")  # colons not allowed in public_id

    result = cloudinary.uploader.upload(
        image_bytes,
        folder=f"figma-screens/{project_id}",
        public_id=public_id,
        format="png",
        overwrite=True,
        resource_type="image",
    )

    permanent_url = result["secure_url"]
    logger.info("Uploaded frame %s to Cloudinary: %s", frame_id, permanent_url)
    return permanent_url
