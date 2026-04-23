"""
Auth routes:

  POST /api/v1/auth/signup        — email/password account creation (legacy, unused by current frontend)
  POST /api/v1/auth/profile       — Google OAuth profile bootstrap: ensures apriori_users/{uid}
                                    exists after Google sign-in. Safe to call on every login.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from firebase_admin import auth as firebase_auth

logger = logging.getLogger(__name__)

from src.api.firebase.client import create_user, create_user_profile, ensure_apriori_user_profile
from src.api.middleware.auth import get_current_user
from src.api.models.requests import SignupRequest
from src.api.models.responses import SignupResponse

router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post(
    "/signup",
    response_model=SignupResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Sign up a new user",
    description=(
        "Creates a Firebase Auth account and initialises a Firestore user profile. "
        "Returns the new user's UID and basic profile info."
    ),
)
async def signup(body: SignupRequest) -> SignupResponse:
    # 1. Create Firebase Auth user
    try:
        user_record = create_user(
            email=body.email,
            password=body.password,
            display_name=body.display_name,
        )
    except firebase_auth.EmailAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create account: {exc}",
        )

    # 2. Persist profile in Firestore
    profile_data = {
        "uid": user_record.uid,
        "email": body.email,
        "display_name": body.display_name,
        "company_name": body.company_name,
        "role": body.role,
        "plan": "free",
        "simulations_run": 0,
    }
    try:
        create_user_profile(user_record.uid, profile_data)
    except Exception as exc:
        # Auth user was created; profile persistence failed — log but don't block
        # The profile can be lazily created on first login
        logger.warning("Failed to create Firestore profile for %s", user_record.uid, exc_info=True)

    return SignupResponse(
        uid=user_record.uid,
        email=body.email,
        display_name=body.display_name,
    )


@router.post(
    "/profile",
    summary="Bootstrap Firestore profile after Google OAuth sign-in",
    description=(
        "Call this once after every Google (or any OAuth) sign-in. "
        "If a profile already exists in `apriori_users/{uid}`, it is returned as-is. "
        "If not, one is created from the verified token claims (email, name, picture). "
        "Safe to call on every login — idempotent."
    ),
)
async def ensure_profile(current_user: dict = Depends(get_current_user)):
    """
    Idempotent profile bootstrap for OAuth users.

    The frontend calls this immediately after `signInWithPopup` / `signInWithRedirect`
    to guarantee a Firestore profile document exists before any asset or simulation
    API call is made.
    """
    uid = current_user["uid"]
    try:
        profile = ensure_apriori_user_profile(uid, current_user)
    except Exception as exc:
        logger.error("Failed to ensure profile for uid=%s: %s", uid, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create or fetch profile: {exc}",
        )
    return profile
