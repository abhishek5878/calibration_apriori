"""Configuration management for Apriori."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project Paths (before load_dotenv so BASE_DIR is available for .env.local path)
BASE_DIR = Path(__file__).parent.parent.parent

# Load environment variables: .env first, then .env.local (local overrides)
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR / ".env.local")
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# API Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Anthropic API (takes precedence over OpenRouter when set)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_PRO_MODEL = os.getenv("CLAUDE_PRO_MODEL", "claude-sonnet-4-5")
CLAUDE_FLASH_MODEL = os.getenv("CLAUDE_FLASH_MODEL", "claude-sonnet-4-5")

# Model Configuration (OpenRouter model IDs — used as fallback when ANTHROPIC_API_KEY not set)
GEMINI_PRO_MODEL = os.getenv("GEMINI_PRO_MODEL", "google/gemini-3-flash-preview")
GEMINI_FLASH_MODEL = os.getenv("GEMINI_FLASH_MODEL", "google/gemini-3-flash-preview")

# Simulation Configuration
TIER1_SAMPLE_SIZE = int(os.getenv("TIER1_SAMPLE_SIZE", "100"))
TIER2_SAMPLE_SIZE = int(os.getenv("TIER2_SAMPLE_SIZE", "900"))
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "5"))

# Hugging Face — optional; higher rate limits and faster model downloads (sentence-transformers, etc.)
HF_TOKEN = os.getenv("HF_TOKEN", "")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

# DuckDB Configuration
DB_PATH = os.getenv("DB_PATH", str(DATA_DIR / "apriori.db"))

# Persona embedding index — India (built by build_embeddings.py)
EMBEDDINGS_PATH = DATA_DIR / "persona_embeddings.npy"
UUID_INDEX_PATH = DATA_DIR / "persona_uuid_index.npy"

# Persona embedding index — US (built by build_embeddings_us.py)
EMBEDDINGS_PATH_US = DATA_DIR / "persona_embeddings_us.npy"
UUID_INDEX_PATH_US = DATA_DIR / "persona_uuid_index_us.npy"

# Firestore (frontend / Clerk integration)
FIRESTORE_USERS_COLLECTION = os.getenv("FIRESTORE_USERS_COLLECTION", "apriori_users")

# Firebase (optional: path to service account JSON; default backend/firebase-credentials.json)
FIREBASE_SERVICE_ACCOUNT_PATH = os.getenv(
    "FIREBASE_SERVICE_ACCOUNT_PATH",
    str(BASE_DIR / "firebase-credentials.json"),
)
FIREBASE_STORAGE_BUCKET = os.getenv("FIREBASE_STORAGE_BUCKET", "")

# Cloudinary (optional: for signed URLs or API if asset URLs need auth)
CLOUDINARY_CLOUD_NAME = os.getenv("CLOUDINARY_CLOUD_NAME", "")
CLOUDINARY_API_KEY = os.getenv("CLOUDINARY_API_KEY", "")
CLOUDINARY_API_SECRET = os.getenv("CLOUDINARY_API_SECRET", "")

# Figma OAuth
FIGMA_CLIENT_ID = os.getenv("FIGMA_CLIENT_ID", "")
FIGMA_CLIENT_SECRET = os.getenv("FIGMA_CLIENT_SECRET", "")
FIGMA_REDIRECT_URI = os.getenv("FIGMA_REDIRECT_URI", "")
FIGMA_STATE_SECRET = os.getenv("FIGMA_STATE_SECRET", "")

# Neon PostgreSQL
DATABASE_URL = os.getenv("DATABASE_URL", "")

# Frontend URL (for OAuth redirect)
FRONTEND_URL = os.getenv("FRONTEND_URL", "https://apriori.work")

# Model Generation Parameters
GENERATION_CONFIG = {
    "temperature": float(os.getenv("GENERATION_TEMPERATURE", "0.7")),
    "max_output_tokens": int(os.getenv("MAX_OUTPUT_TOKENS", "8192")),
}

# Validation Thresholds
TRUST_SCORE_THRESHOLD = 3
MIN_LITERACY_FOR_COMPLEX_FORM = 5

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = os.getenv("LOG_FORMAT", "text")
