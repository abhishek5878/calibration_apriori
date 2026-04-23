"""
Asset management routes — folder-based CRUD with Cloudinary image hosting.

Folder structure in Firestore:
  apriori_users/{profileId}/assetFolders/{folderId}
  apriori_users/{profileId}/assetFolders/{folderId}/assets/{assetId}

Image upload flow:
  Frontend sends multipart images → Backend uploads to Cloudinary → saves URL in Firestore.
"""

import logging
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status

from src.api.cloudinary_client import upload_image, delete_image
from src.api.firebase.client import (
    create_asset_folder,
    create_folder_asset,
    delete_asset_folder,
    delete_folder_asset,
    get_asset_folder,
    get_folder_asset,
    get_folder_assets,
    list_asset_folders,
    update_asset_folder,
    update_folder_asset,
)
from src.api.middleware.auth import get_current_user
from src.api.models.requests import CreateFolderRequest, UpdateAssetMetadataRequest, UpdateFolderRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/assets", tags=["Assets"])

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per file (per API contract)

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/gif",
}


# ---------------------------------------------------------------------------
# Folder endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/folders",
    summary="List asset folders for the current user",
)
async def list_folders(current_user: dict = Depends(get_current_user)):
    uid = current_user["uid"]
    folders = list_asset_folders(uid)
    return folders


@router.post(
    "/folders",
    status_code=status.HTTP_201_CREATED,
    summary="Create a new asset folder",
)
async def create_folder(
    body: CreateFolderRequest,
    current_user: dict = Depends(get_current_user),
):
    uid = current_user["uid"]
    folder_id, folder_data = create_asset_folder(uid, body.model_dump(exclude_none=True))
    return {"id": folder_id, **folder_data}


@router.patch(
    "/folders/{folder_id}",
    summary="Update an asset folder",
)
async def update_folder(
    folder_id: str,
    body: UpdateFolderRequest,
    current_user: dict = Depends(get_current_user),
):
    uid = current_user["uid"]
    folder = get_asset_folder(uid, folder_id)
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")
    update_data = body.model_dump(exclude_none=True)
    if not update_data:
        raise HTTPException(status_code=422, detail="No fields to update")
    update_asset_folder(uid, folder_id, update_data)
    return {"id": folder_id, "updated": True}


@router.delete(
    "/folders/{folder_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an asset folder and all its assets",
)
async def delete_folder(
    folder_id: str,
    current_user: dict = Depends(get_current_user),
):
    uid = current_user["uid"]
    folder = get_asset_folder(uid, folder_id)
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")
    delete_asset_folder(uid, folder_id)


# ---------------------------------------------------------------------------
# Asset-in-folder endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/folders/{folder_id}/assets",
    summary="List assets in a folder (sorted by stepNumber)",
)
async def list_folder_assets(
    folder_id: str,
    current_user: dict = Depends(get_current_user),
):
    uid = current_user["uid"]
    folder = get_asset_folder(uid, folder_id)
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")
    return get_folder_assets(uid, folder_id)


@router.post(
    "/folders/{folder_id}/assets",
    status_code=status.HTTP_201_CREATED,
    summary="Upload images to a folder (Cloudinary + Firestore)",
)
async def upload_folder_assets(
    folder_id: str,
    files: List[UploadFile] = File(..., description="Image file(s) to upload"),
    current_user: dict = Depends(get_current_user),
):
    uid = current_user["uid"]
    folder = get_asset_folder(uid, folder_id)
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")

    asset_type = folder.get("assetType", "product-flow")
    results = []

    # Determine starting step number from existing assets
    existing = get_folder_assets(uid, folder_id)
    next_step = max((a.get("stepNumber", 0) for a in existing), default=0) + 1

    for i, upload in enumerate(files):
        content_type = upload.content_type or "application/octet-stream"
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported file type '{content_type}' for '{upload.filename}'.",
            )

        file_bytes = await upload.read()
        if len(file_bytes) > MAX_FILE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File '{upload.filename}' exceeds the 10 MB limit.",
            )

        # Upload to Cloudinary
        public_id = f"apriori/{uid}/{folder_id}/{uuid.uuid4().hex[:8]}"
        try:
            cloudinary_url = upload_image(
                file_bytes,
                folder=f"apriori/{uid}/{folder_id}",
                public_id=uuid.uuid4().hex[:8],
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Cloudinary upload failed for '{upload.filename}': {exc}",
            )

        # Save to Firestore
        asset_data = {
            "name": upload.filename or f"screen_{next_step + i}",
            "url": cloudinary_url,
            "assetType": asset_type,
            "cloudinaryPublicId": public_id,
            "stepNumber": next_step + i,
            "productFlowMetadata": {
                "stepNumber": next_step + i,
                "stepName": upload.filename or f"Screen {next_step + i}",
                "pageType": "other",
            },
        }
        try:
            asset_id, saved_data = create_folder_asset(uid, folder_id, asset_data)
        except Exception as exc:
            logger.warning("Firestore save failed for asset in folder %s: %s", folder_id, exc)
            asset_id = uuid.uuid4().hex
            saved_data = asset_data

        results.append({"id": asset_id, **saved_data})

    return results


@router.patch(
    "/{asset_id}",
    summary="Update asset metadata (requires folder_id query param)",
)
async def update_asset_metadata(
    asset_id: str,
    body: UpdateAssetMetadataRequest,
    folder_id: str = Query(..., description="Folder ID the asset belongs to"),
    current_user: dict = Depends(get_current_user),
):
    uid = current_user["uid"]
    asset = get_folder_asset(uid, folder_id, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")
    update_data = body.model_dump(exclude_none=True)
    if not update_data:
        raise HTTPException(status_code=422, detail="No fields to update")
    update_folder_asset(uid, folder_id, asset_id, update_data)
    return {"id": asset_id, "updated": True}


@router.delete(
    "/{asset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an asset (requires folder_id query param)",
)
async def delete_asset(
    asset_id: str,
    folder_id: str = Query(..., description="Folder ID the asset belongs to"),
    current_user: dict = Depends(get_current_user),
):
    uid = current_user["uid"]
    asset = get_folder_asset(uid, folder_id, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    # Try to delete from Cloudinary
    cpid = asset.get("cloudinaryPublicId")
    if cpid:
        delete_image(cpid)

    delete_folder_asset(uid, folder_id, asset_id)
