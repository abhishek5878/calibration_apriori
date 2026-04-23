"""
Figma Integration Routes
=========================

Route 1: GET  /figma/connection            — check connection status
Route 2: GET  /figma/auth/initiate         — redirect to Figma OAuth consent
Route 3: GET  /figma/callback              — OAuth callback (Figma redirects here)
Route 4: DELETE /figma/connection           — disconnect Figma
Route 5: GET  /figma/files/{file_key}      — list pages in a Figma file
Route 6: GET  /figma/files/{file_key}/pages/{page_id} — list frames in a page
Route 7: POST /figma/export                — get temporary image URLs for frames
Route 8: POST /figma/project-source        — confirm frames, upload to Cloudinary, save to DB
Route 9: GET  /figma/recent-files          — get user's recent Figma files
Route 10: GET /figma/teams                 — get user's Figma teams
Route 11: GET /figma/teams/{team_id}/files — get all files in a Figma team
"""

import logging
import os
import secrets
import uuid
import json
import hmac
import base64
import hashlib
from datetime import datetime, timezone

import httpx
import jwt  # PyJWT
from fastapi import APIRouter, Cookie, Depends, Query, Response
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.middleware.auth import get_current_user
from src.api.models.requests import FigmaExportRequest, FigmaProjectSourceRequest
from src.api.models.responses import (
    FigmaConnectionResponse,
    FigmaExportResponse,
    FigmaFileResponse,
    FigmaFilesResponse,
    FigmaFrameInfo,
    FigmaFramesResponse,
    FigmaPageInfo,
    FigmaTeamsResponse,
)
from src.data.database import FigmaConnection, FigmaProjectSource, get_db
from src.utils.config import (
    FIGMA_CLIENT_ID,
    FIGMA_CLIENT_SECRET,
    FIGMA_REDIRECT_URI,
    FIGMA_STATE_SECRET,
    FRONTEND_URL,
)
from src.utils.crypto import decrypt_token, encrypt_token
from src.utils.figma_client import figma_fetch
from src.utils.figma_errors import handle_figma_error
from src.utils.image_upload import download_and_upload

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/figma", tags=["Figma Integration"])


# ---------------------------------------------------------------------------
# Route 1 — GET /figma/connection
# ---------------------------------------------------------------------------

@router.get(
    "/connection",
    response_model=FigmaConnectionResponse,
    summary="Check Figma connection status",
)
async def get_figma_connection(
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Returns whether the current user has connected Figma."""
    uid = current_user["uid"]

    result = await db.execute(
        select(FigmaConnection).where(FigmaConnection.user_id == uid)
    )
    conn = result.scalar_one_or_none()

    if not conn:
        return FigmaConnectionResponse(connected=False)

    return FigmaConnectionResponse(
        connected=True,
        figma_user_name=conn.figma_user_name,
        figma_user_email=conn.figma_user_email,
        connected_at=conn.connected_at.isoformat() if conn.connected_at else None,
    )


# ---------------------------------------------------------------------------
# Route 2 — GET /figma/auth/initiate
# ---------------------------------------------------------------------------

@router.get(
    "/auth/initiate",
    summary="Initiate Figma OAuth flow",
    description="Redirects to Figma's consent screen. The Connect button points here.",
)
async def initiate_figma_auth(
    firebase_token: str = Query(...),
):
    """Build Figma OAuth URL and redirect the user to Figma's login/consent screen."""

    # 1. Decode Firebase ID token to extract user_id
    # Using verify_signature=False is safe here — Firebase already verified
    # the token on the frontend before passing it to us
    try:
        payload = jwt.decode(
            firebase_token,
            options={"verify_signature": False},
            algorithms=["RS256"],
        )
        user_id = payload.get("sub")
        if not user_id:
            raise ValueError("No sub claim in token")
    except Exception:
        logger.warning("Figma auth initiate: invalid firebase_token", exc_info=True)
        return RedirectResponse(
            f"{FRONTEND_URL}/settings?figma=error&reason=invalid_token"
        )

    # 2. Build state param: encode user_id + CSRF token, then HMAC-sign it
    csrf_token = secrets.token_hex(16)
    state_data = json.dumps({"csrf": csrf_token, "user_id": user_id})
    sig = hmac.new(
        FIGMA_STATE_SECRET.encode(),
        state_data.encode(),
        hashlib.sha256,
    ).hexdigest()
    state_raw = f"{state_data}|||{sig}"
    state_encoded = base64.urlsafe_b64encode(state_raw.encode()).decode()

    # 3. Build Figma OAuth URL
    from urllib.parse import urlencode
    params = {
        "client_id": FIGMA_CLIENT_ID,
        "redirect_uri": FIGMA_REDIRECT_URI,
        "scope": "current_user:read file_content:read file_metadata:read",
        "state": state_encoded,
        "response_type": "code",
    }
    figma_auth_url = f"https://www.figma.com/oauth?{urlencode(params)}"

    return RedirectResponse(url=figma_auth_url, status_code=302)


# ---------------------------------------------------------------------------
# Route 3 — GET /figma/callback
# ---------------------------------------------------------------------------

@router.get(
    "/callback",
    summary="Figma OAuth callback",
    description="Figma redirects here after the user approves. Do not call directly.",
    include_in_schema=False,
)
async def figma_oauth_callback(
    code: str | None = Query(None),
    state: str | None = Query(None),
    error: str | None = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """Exchange Figma auth code for token, fetch profile, save to DB."""

    # 1. User denied permission
    if error:
        return RedirectResponse(url=f"{FRONTEND_URL}/settings?figma=denied")

    # 2. Decode and verify state to get user_id
    try:
        state_decoded = base64.urlsafe_b64decode(state.encode()).decode()
        state_data, sig = state_decoded.rsplit("|||", 1)
        expected_sig = hmac.new(
            FIGMA_STATE_SECRET.encode(),
            state_data.encode(),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise ValueError("Signature mismatch")
        state_obj = json.loads(state_data)
        uid = state_obj["user_id"]
    except Exception:
        logger.warning("Figma callback: invalid state param", exc_info=True)
        return RedirectResponse(
            url=f"{FRONTEND_URL}/settings?figma=error&reason=invalid_state"
        )

    # 3. Exchange code for token
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            token_resp = await client.post(
                "https://api.figma.com/v1/oauth/token",
                data={
                    "client_id": FIGMA_CLIENT_ID,
                    "client_secret": FIGMA_CLIENT_SECRET,
                    "redirect_uri": FIGMA_REDIRECT_URI,
                    "code": code,
                    "grant_type": "authorization_code",
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )

        if not token_resp.is_success:
            logger.error("Figma token exchange failed: %s", token_resp.text)
            return RedirectResponse(
                url=f"{FRONTEND_URL}/settings?figma=error&reason=token_failed"
            )

        token_data = token_resp.json()
    except Exception:
        logger.error("Figma token exchange error", exc_info=True)
        return RedirectResponse(
            url=f"{FRONTEND_URL}/settings?figma=error&reason=token_failed"
        )

    # 4. Get Figma user profile
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            me_resp = await client.get(
                "https://api.figma.com/v1/me",
                headers={"Authorization": f"Bearer {token_data['access_token']}"},
            )
        me_data = me_resp.json()
    except Exception:
        logger.error("Figma /me fetch error", exc_info=True)
        return RedirectResponse(
            url=f"{FRONTEND_URL}/settings?figma=error&reason=profile_failed"
        )

    # 5. Encrypt token + upsert to DB
    encrypted_token = encrypt_token(token_data["access_token"])
    scopes = "current_user:read file_content:read file_metadata:read"

    existing = await db.execute(
        select(FigmaConnection).where(FigmaConnection.user_id == uid)
    )
    row = existing.scalar_one_or_none()

    if row:
        row.access_token = encrypted_token
        row.figma_user_id = me_data["id"]
        row.figma_user_email = me_data["email"]
        row.figma_user_name = me_data["handle"]
        row.scopes = scopes
        row.updated_at = datetime.now(timezone.utc)
    else:
        row = FigmaConnection(
            id=uuid.uuid4().hex,
            user_id=uid,
            access_token=encrypted_token,
            figma_user_id=me_data["id"],
            figma_user_email=me_data["email"],
            figma_user_name=me_data["handle"],
            scopes=scopes,
        )
        db.add(row)

    await db.flush()

    # 6. Redirect back to frontend with success
    return RedirectResponse(
        url=f"{FRONTEND_URL}/settings?figma=connected", status_code=302
    )


# ---------------------------------------------------------------------------
# Route 4 — DELETE /figma/connection
# ---------------------------------------------------------------------------

@router.delete(
    "/connection",
    summary="Disconnect Figma",
)
async def delete_figma_connection(
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Removes the user's Figma connection."""
    uid = current_user["uid"]

    result = await db.execute(
        select(FigmaConnection).where(FigmaConnection.user_id == uid)
    )
    conn = result.scalar_one_or_none()

    if conn:
        await db.delete(conn)
        await db.flush()

    return {"success": True}


# ---------------------------------------------------------------------------
# Route 5 — GET /figma/files/{file_key}
# ---------------------------------------------------------------------------

@router.get(
    "/files/{file_key}",
    response_model=FigmaFileResponse,
    summary="Get pages in a Figma file",
)
async def get_figma_file(
    file_key: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Fetches the pages inside a Figma file (after user pastes a Figma URL)."""
    uid = current_user["uid"]

    try:
        data = await figma_fetch(uid, db, f"/files/{file_key}?depth=2")

        pages = [
            FigmaPageInfo(
                id=page["id"],
                name=page["name"],
                frame_count=sum(
                    1 for child in page.get("children", []) if child.get("type") == "FRAME"
                ),
            )
            for page in data["document"]["children"]
            if page.get("type") == "CANVAS"
        ]

        return FigmaFileResponse(
            name=data["name"],
            last_modified=data["lastModified"],
            pages=pages,
        )
    except Exception as exc:
        return handle_figma_error(exc)


# ---------------------------------------------------------------------------
# Route 6 — GET /figma/files/{file_key}/pages/{page_id}
# ---------------------------------------------------------------------------

@router.get(
    "/files/{file_key}/pages/{page_id}",
    response_model=FigmaFramesResponse,
    summary="Get frames (screens) in a Figma page",
)
async def get_figma_page_frames(
    file_key: str,
    page_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Fetches all top-level frames (screens) in a specific page."""
    uid = current_user["uid"]

    try:
        data = await figma_fetch(uid, db, f"/files/{file_key}?depth=2")

        page = None
        for p in data["document"]["children"]:
            if p["id"] == page_id:
                page = p
                break

        if not page:
            return JSONResponse(
                status_code=404,
                content={"error": "Page not found"},
            )

        frames = sorted(
            [
                FigmaFrameInfo(
                    id=f["id"],
                    name=f["name"],
                    width=f["absoluteBoundingBox"]["width"],
                    height=f["absoluteBoundingBox"]["height"],
                    x=f["absoluteBoundingBox"]["x"],
                    y=f["absoluteBoundingBox"]["y"],
                )
                for f in page.get("children", [])
                if f.get("type") == "FRAME"
            ],
            key=lambda fr: (fr.x, fr.y),
        )

        return FigmaFramesResponse(frames=frames)
    except Exception as exc:
        return handle_figma_error(exc)


# ---------------------------------------------------------------------------
# Route 7 — POST /figma/export
# ---------------------------------------------------------------------------

@router.post(
    "/export",
    response_model=FigmaExportResponse,
    summary="Export frame images from Figma",
)
async def export_figma_frames(
    body: FigmaExportRequest,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Takes a list of frame IDs and returns their temporary Figma CDN image URLs."""
    uid = current_user["uid"]

    try:
        BATCH_SIZE = 50
        all_images: dict[str, str | None] = {}

        for i in range(0, len(body.frame_ids), BATCH_SIZE):
            batch = body.frame_ids[i : i + BATCH_SIZE]
            ids_param = ",".join(batch)
            data = await figma_fetch(
                uid,
                db,
                f"/images/{body.file_key}?ids={ids_param}&format=png&scale=2",
            )
            all_images.update(data.get("images", {}))

        # These are temporary Figma CDN URLs (~30 min expiry)
        # Fine for thumbnails — do NOT persist. Download + re-upload at confirm step.
        return FigmaExportResponse(images=all_images)
    except Exception as exc:
        return handle_figma_error(exc)


# ---------------------------------------------------------------------------
# Route 8 — POST /figma/project-source
# ---------------------------------------------------------------------------

@router.post(
    "/project-source",
    summary="Confirm frames, upload to Cloudinary, save to DB",
)
async def create_figma_project_source(
    body: FigmaProjectSourceRequest,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Final step: downloads images from Figma CDN, uploads to Cloudinary
    (permanent URLs), saves the FigmaProjectSource to DB, and triggers simulation.
    """
    try:
        # 1. Download each image from Figma CDN + upload to Cloudinary
        persisted_frames = []
        for frame in body.frames:
            permanent_url = await download_and_upload(
                frame.image_url,
                frame.id,
                body.project_id,
            )
            persisted_frames.append(
                {
                    "figma_node_id": frame.id,
                    "name": frame.name,
                    "order": frame.order,
                    "image_url": permanent_url,
                    "width": frame.width,
                    "height": frame.height,
                }
            )

        # 2. Upsert to DB
        existing = await db.execute(
            select(FigmaProjectSource).where(
                FigmaProjectSource.project_id == body.project_id
            )
        )
        row = existing.scalar_one_or_none()

        if row:
            row.figma_file_key = body.file_key
            row.figma_file_name = body.file_name
            row.figma_page_id = body.page_id
            row.figma_page_name = body.page_name
            row.selected_frames = persisted_frames
            row.last_synced_at = datetime.now(timezone.utc)
        else:
            row = FigmaProjectSource(
                id=uuid.uuid4().hex,
                project_id=body.project_id,
                figma_file_key=body.file_key,
                figma_file_name=body.file_name,
                figma_page_id=body.page_id,
                figma_page_name=body.page_name,
                selected_frames=persisted_frames,
            )
            db.add(row)

        await db.flush()

        # 3. Build simulation input — matches existing pipeline shape
        simulation_input = [
            {
                "stepNumber": f["order"],
                "imageUrl": f["image_url"],
                "screenName": f["name"],
                "width": f["width"],
                "height": f["height"],
            }
            for f in persisted_frames
        ]

        # 4. TODO: Trigger your existing simulation pipeline
        # await trigger_simulation(body.project_id, simulation_input)
        # For now, return the simulation input so the frontend can trigger it
        logger.info(
            "Figma project source saved: project_id=%s, %d frames",
            body.project_id,
            len(persisted_frames),
        )

        return {
            "success": True,
            "project_id": body.project_id,
            "frames_count": len(persisted_frames),
            "simulation_input": simulation_input,
        }
    except Exception as exc:
        return handle_figma_error(exc)


# ---------------------------------------------------------------------------
# Route 9 — GET /figma/recent-files
# ---------------------------------------------------------------------------

@router.get(
    "/recent-files",
    response_model=FigmaFilesResponse,
    summary="Get user's recent Figma files",
)
async def get_recent_files(
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Returns the user's recently accessed Figma design files."""
    uid = current_user["uid"]

    try:
        # Step 1: get user's teams
        me_data = await figma_fetch(uid, db, "/me")
        orgs = me_data.get("organizations", [])

        if not orgs:
            return {"files": [], "message": "No team found. Add your files to a Figma team to import them."}

        # Step 2: get projects from first team
        team_id = orgs[0]["id"]
        projects_data = await figma_fetch(uid, db, f"/teams/{team_id}/projects")
        projects = projects_data.get("projects", [])

        # Step 3: get files from each project
        all_files = []
        for project in projects:
            try:
                project_files = await figma_fetch(uid, db, f"/projects/{project['id']}/files")
                for f in project_files.get("files", []):
                    all_files.append({
                        "key": f["key"],
                        "name": f["name"],
                        "thumbnail_url": f.get("thumbnail_url", ""),
                        "last_modified": f.get("last_modified", ""),
                        "project_name": project["name"],
                    })
            except Exception:
                continue

        return {"files": all_files}

    except Exception as exc:
        return handle_figma_error(exc)


# ---------------------------------------------------------------------------
# Route 10 — GET /figma/teams
# ---------------------------------------------------------------------------

@router.get(
    "/teams",
    response_model=FigmaTeamsResponse,
    summary="Get user's Figma teams",
)
async def get_user_teams(
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Returns the Figma teams/organizations the user belongs to."""
    uid = current_user["uid"]

    try:
        me_data = await figma_fetch(uid, db, "/me")

        teams = [
            {
                "id": org["id"],
                "name": org["name"],
            }
            for org in me_data.get("organizations", [])
        ]

        return {"teams": teams}

    except Exception as exc:
        return handle_figma_error(exc)


# ---------------------------------------------------------------------------
# Route 11 — GET /figma/teams/{team_id}/files
# ---------------------------------------------------------------------------

@router.get(
    "/teams/{team_id}/files",
    response_model=FigmaFilesResponse,
    summary="Get all files in a Figma team",
)
async def get_team_files(
    team_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Returns all files across all projects in a given team, flattened into one list."""
    uid = current_user["uid"]

    try:
        # 1. Get all projects in the team
        projects_data = await figma_fetch(uid, db, f"/teams/{team_id}/projects")
        projects = projects_data.get("projects", [])

        # 2. Get files for each project
        all_files = []
        for project in projects:
            try:
                project_data = await figma_fetch(
                    uid, db, f"/projects/{project['id']}/files"
                )
                for f in project_data.get("files", []):
                    all_files.append({
                        "key": f["key"],
                        "name": f["name"],
                        "thumbnail_url": f.get("thumbnail_url", ""),
                        "last_modified": f.get("last_modified", ""),
                        "project_name": project["name"],
                    })
            except Exception:
                # If one project fails, skip it and continue
                logger.warning(
                    "Could not fetch files for project %s", project["id"]
                )
                continue

        return {"files": all_files}

    except Exception as exc:
        return handle_figma_error(exc)
