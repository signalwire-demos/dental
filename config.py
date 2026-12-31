"""Configuration loader for Dental Voice AI Agent."""

import os
from dotenv import load_dotenv

load_dotenv()

# SignalWire
SIGNALWIRE_PROJECT_ID = os.getenv("SIGNALWIRE_PROJECT_ID", "")
SIGNALWIRE_TOKEN = os.getenv("SIGNALWIRE_TOKEN", "")
# A host (yourspace.signalwire.com). Dokku's org config has only the space
# name (SIGNALWIRE_SPACE_NAME), so that works too.
_space = os.getenv("SIGNALWIRE_SPACE") or os.getenv("SIGNALWIRE_SPACE_NAME", "")
SIGNALWIRE_SPACE = _space if (not _space or "." in _space) else f"{_space}.signalwire.com"
SIGNALWIRE_PHONE_NUMBER = os.getenv("SIGNALWIRE_PHONE_NUMBER", "")
DISPLAY_PHONE_NUMBER = os.getenv("DISPLAY_PHONE_NUMBER", "")
# The SDK's own default user when only the password is set.
SWML_BASIC_AUTH_USER = os.getenv("SWML_BASIC_AUTH_USER") or "signalwire"
SWML_BASIC_AUTH_PASSWORD = os.getenv("SWML_BASIC_AUTH_PASSWORD", "")
SWML_PROXY_URL_BASE = os.getenv("SWML_PROXY_URL_BASE") or os.getenv("APP_URL", "")


def e164(number):
    """A US number in E.164. Dokku strips the leading + from config values,
    and "+1" in front of an 11-digit number would dial the wrong thing."""
    digits = "".join(c for c in str(number or "") if c.isdigit())
    if len(digits) == 10:
        return f"+1{digits}"
    return f"+{digits}" if digits else ""

# OpenDental API
OPENDENTAL_BASE_URL = os.getenv("OPENDENTAL_BASE_URL", "https://api.opendental.com/api/v1")
OPENDENTAL_DEVELOPER_KEY = os.getenv("OPENDENTAL_DEVELOPER_KEY", "")
OPENDENTAL_CUSTOMER_KEY = os.getenv("OPENDENTAL_CUSTOMER_KEY", "")

# Practice Info
PRACTICE_NAME = os.getenv("PRACTICE_NAME", "our dental office")

# AI Model
AI_MODEL = os.getenv("AI_MODEL", "gpt-6-luna")
AI_TOP_P = float(os.getenv("AI_TOP_P", "0.5"))
AI_TEMPERATURE = float(os.getenv("AI_TEMPERATURE", "0.5"))

# Server
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "3000"))

# Mock mode: the built-in SQLite data instead of the OpenDental API. When
# MOCK_MODE isn't set, it's on whenever the OpenDental keys are missing,
# since the real API can't be reached without them. (On Dokku, app.json's
# default doesn't survive the deploy workflow resetting the config.)
_mock = os.getenv("MOCK_MODE", "").strip().lower()
MOCK_MODE = (_mock in ("true", "1", "yes")) if _mock else not (
    OPENDENTAL_DEVELOPER_KEY and OPENDENTAL_CUSTOMER_KEY)

# Outbound Confirmation Agent
OUTBOUND_ENABLED = os.getenv("OUTBOUND_ENABLED", "false").lower() in ("true", "1", "yes")
OUTBOUND_SCHEDULE = os.getenv("OUTBOUND_SCHEDULE", "0 9 * * 1-5")
CONFIRM_WINDOW_DAYS = int(os.getenv("CONFIRM_WINDOW_DAYS", "3"))
RECALL_WINDOW_DAYS = int(os.getenv("RECALL_WINDOW_DAYS", "14"))
MAX_OUTBOUND_CONCURRENT = int(os.getenv("MAX_OUTBOUND_CONCURRENT", "2"))
OUTBOUND_CALLER_ID = os.getenv("OUTBOUND_CALLER_ID", "") or SIGNALWIRE_PHONE_NUMBER


def validate():
    """Validate required configuration is present."""
    if MOCK_MODE:
        print("*** MOCK MODE enabled — using local SQLite instead of OpenDental API ***")
        return

    missing = []
    if not OPENDENTAL_DEVELOPER_KEY:
        missing.append("OPENDENTAL_DEVELOPER_KEY")
    if not OPENDENTAL_CUSTOMER_KEY:
        missing.append("OPENDENTAL_CUSTOMER_KEY")
    if not SIGNALWIRE_PHONE_NUMBER:
        missing.append("SIGNALWIRE_PHONE_NUMBER")
    if missing:
        print(f"WARNING: Missing config: {', '.join(missing)}")
        print("Some features may not work. Copy .env.example to .env and fill in values.")
