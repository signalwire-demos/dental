"""Keep an External SWML Handler named after this app pointed at its /swml.

At startup the app finds the handler named AGENT_NAME in its SignalWire
project (creating it if it's missing) and sets its URL to this app's /swml
with the SWML basic-auth user and password. A phone number is attached to
the handler once in the dashboard; after that every deploy keeps the URL and
password current, so the number keeps working.

On Dokku, AGENT_NAME is the app name: "dental" in production and
"dental-pr-N" for a PR preview, so a preview manages its own handler and
never touches production's. Without SignalWire credentials (local runs,
tests) it does nothing.

Production (APP_ENV=production) also points SIGNALWIRE_PHONE_NUMBER's
inbound calls at the same URL, so no dashboard step is needed. Previews
never touch the number: a PR would otherwise take the real line.
"""
import logging
import os
import threading
import warnings

logger = logging.getLogger(__name__)

# What the last attempt did, for /api/phone. Never holds the URL: it carries
# the basic-auth password.
status = {"name": None, "ok": False, "action": None, "error": None, "number": None}


def _host():
    space = os.getenv("SIGNALWIRE_SPACE") or os.getenv("SIGNALWIRE_SPACE_NAME", "")
    if not space:
        return None
    return space if "." in space else f"{space}.signalwire.com"


def _client():
    host = _host()
    project = os.getenv("SIGNALWIRE_PROJECT_ID", "")
    token = os.getenv("SIGNALWIRE_TOKEN", "")
    if not all([host, project, token]):
        return None
    from signalwire.rest import RestClient
    return RestClient(project=project, token=token, host=host)


def _swml_url():
    base = (os.getenv("SWML_PROXY_URL_BASE") or os.getenv("APP_URL", "")).rstrip("/")
    if "://" not in base:
        return None
    # The SDK's own default user when only the password is set.
    user = os.getenv("SWML_BASIC_AUTH_USER") or "signalwire"
    password = os.getenv("SWML_BASIC_AUTH_PASSWORD", "")
    scheme, rest = base.split("://", 1)
    return f"{scheme}://{user}:{password}@{rest}/swml"


def _find(client, name):
    for handler in client.fabric.swml_webhooks.list(page_size=1000).get("data", []):
        webhook = handler.get("swml_webhook") or {}
        if (webhook.get("name") or handler.get("display_name")) == name:
            return handler.get("id")
    return None


def _e164(number):
    """Dokku strips a leading + from config values, so put it back."""
    digits = "".join(c for c in str(number or "") if c.isdigit())
    if len(digits) == 10:
        return f"+1{digits}"
    return f"+{digits}" if digits else None


def _attach_number(client, url):
    """Point the production number's inbound calls at our /swml.

    Writes only when the number isn't already set to this URL, so a restart
    doesn't touch it.
    """
    e164 = _e164(os.getenv("SIGNALWIRE_PHONE_NUMBER"))
    result = {"e164": e164, "ok": False, "action": None, "error": None}
    if os.getenv("APP_ENV") != "production":
        result["action"] = "skipped (not production)"
        return result
    if not e164:
        result["error"] = "SIGNALWIRE_PHONE_NUMBER not set"
        return result
    try:
        # Matched exactly below, so this still works if the filter is ignored.
        found = client.phone_numbers.list(
            filter_number=e164, page_size=1000).get("data", [])
        record = next((n for n in found if n.get("number") == e164), None)
        if record is None:
            result["error"] = "number not found in this project"
        elif (record.get("call_handler") == "relay_script"
              and record.get("call_relay_script_url") == url):
            result.update(ok=True, action="already set")
        else:
            client.phone_numbers.set_swml_webhook(record["id"], url)
            result.update(ok=True, action="set")
    except Exception as e:
        result["error"] = f"API call failed ({type(e).__name__})"
    logger.info("Phone number %s: %s", e164, result["action"] or result["error"])
    return result


def setup_swml_handler():
    name = os.getenv("AGENT_NAME", "dental")
    status.update(name=name, ok=False, action=None, error=None, number=None)

    client = _client()
    if client is None:
        status["error"] = "SignalWire credentials not set"
        logger.info("SWML handler: %s, skipping", status["error"])
        return status
    url = _swml_url()
    if url is None:
        status["error"] = "SWML_PROXY_URL_BASE / APP_URL not set"
        logger.warning("SWML handler: %s, skipping", status["error"])
        return status
    if not os.getenv("SWML_BASIC_AUTH_PASSWORD"):
        # The SDK makes up a random password when this is unset, so a
        # handler without it would be refused on every call.
        status["error"] = "SWML_BASIC_AUTH_PASSWORD not set"
        logger.warning("SWML handler: %s, skipping", status["error"])
        return status

    try:
        handler_id = _find(client, name)
        if handler_id:
            client.fabric.swml_webhooks.update(
                handler_id, primary_request_url=url, primary_request_method="POST")
            status["action"] = "updated"
        else:
            with warnings.catch_warnings():
                # create() steers phone-number setups toward
                # phone_numbers.set_swml_webhook; a named handler the number
                # is attached to is what's intended here.
                warnings.simplefilter("ignore", DeprecationWarning)
                client.fabric.swml_webhooks.create(
                    name=name, used_for="calling",
                    primary_request_url=url, primary_request_method="POST")
            status["action"] = "created"
        status["ok"] = True
        logger.info("SWML handler '%s' %s", name, status["action"])
    except Exception as e:  # never let this stop the app starting
        # Type only: the message can echo the request, URL and password included.
        status["error"] = f"API call failed ({type(e).__name__})"
        logger.error("SWML handler '%s': %s", name, status["error"])

    status["number"] = _attach_number(client, url)
    return status


def start():
    """Run setup in the background so a slow API never delays startup."""
    threading.Thread(target=setup_swml_handler, name="swml-handler", daemon=True).start()
