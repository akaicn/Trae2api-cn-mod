"""Stable device identity for Trae model requests.

Ported from the legacy ``trae_client`` device logic.  Trae risk control binds
model requests to the device that registered the account; rotating the device
id per request (or generating an unrelated id) can make the gateway answer with
business code 4011 (ABNORMAL_ACCOUNT_LIMIT).  Keep one stable fingerprint per
account instead.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import random
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SOLO_DEVICE_BRAND = "83DG"
_DEVICE_BRANDS = ("83DG", "All Series")

_TRAE_APP_DIR_NAMES = ("Trae CN", "TRAE SOLO CN", "Trae", "TRAE SOLO")

_DEVICE_CACHE: Optional["DeviceInfo"] = None
_DEVICE_CACHE_KEY: tuple[str, str] = ("", "")
_DEVICE_FALLBACK_LOCK = threading.Lock()
_DEVICE_DISCOVERY_DONE = False
_DISCOVERED_DEVICE: Optional["DeviceInfo"] = None


@dataclass
class DeviceInfo:
    machine_id: str
    device_id: str
    brand: str = SOLO_DEVICE_BRAND
    use_count: int = 0
    max_uses: int = 0


def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _trae_appdata_roots() -> list[Path]:
    appdata = (
        os.environ.get("APPDATA")
        or os.environ.get("XDG_CONFIG_HOME")
        or str(Path.home() / ".config")
    )
    return [Path(appdata) / name for name in _TRAE_APP_DIR_NAMES]


def _discover_registered_device() -> Optional[DeviceInfo]:
    """Read the desktop client's TTNet device id from its local config.

    The official client registers this id when it signs in, so reusing it
    keeps relay requests inside the same device identity as the desktop app.
    """
    global _DEVICE_DISCOVERY_DONE, _DISCOVERED_DEVICE
    if _DEVICE_DISCOVERY_DONE:
        return _DISCOVERED_DEVICE
    _DEVICE_DISCOVERY_DONE = True

    candidates: list[tuple[float, Path, Path, str]] = []
    for root in _trae_appdata_roots():
        config = root / "ahanet" / "tt_net_config.config"
        try:
            modified = config.stat().st_mtime
        except OSError:
            continue
        text = _read_text_file(config)
        match = re.search(r"device_id&#\*([^@$*&#\s]+)", text)
        if not match:
            continue
        device_id = match.group(1).strip()
        if device_id:
            candidates.append((modified, root, config, device_id))

    if not candidates:
        return None

    _, root, config, device_id = max(candidates, key=lambda item: item[0])
    machine_id = ""
    machine_file = root / "machineid"
    if machine_file.exists():
        machine_id = _read_text_file(machine_file).strip()
    if not machine_id:
        storage = root / "User" / "globalStorage" / "storage.json"
        raw = _read_text_file(storage)
        if raw:
            try:
                machine_id = str(
                    json.loads(raw).get("telemetry.machineId") or ""
                ).strip()
            except (TypeError, ValueError):
                machine_id = ""
    if not machine_id:
        machine_id = hashlib.sha256(device_id.encode("utf-8")).hexdigest()[:32]

    brand = (
        os.environ.get("TRAE_DEVICE_BRAND", "").strip()
        or SOLO_DEVICE_BRAND
        or random.choice(_DEVICE_BRANDS)
    )
    _DISCOVERED_DEVICE = DeviceInfo(
        machine_id=machine_id,
        device_id=device_id,
        brand=brand,
    )
    logger.info("discovered registered Trae device identity from %s", config)
    return _DISCOVERED_DEVICE


def _derive_device_id(identity: str, generation: int = 0) -> str:
    material = identity if generation <= 0 else f"{identity}#gen{generation}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return str(int(digest, 16) % 10**16).zfill(16)


def _valid_chat_device_id(value: str) -> str:
    """Return a device id the model endpoint accepts.

    Trae rejects numeric ``x-device-id`` values longer than 16 digits with
    4011; keep explicit inputs from reintroducing old 17-19 digit ids.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    if text.isdigit() and len(text) > 16:
        return ""
    return text


def _numeric_account_device_id(identity: str) -> str:
    value = str(identity or "").strip()
    if value.isdigit() and 1 <= len(value) <= 16:
        return value
    return ""


def _configured_device_id(identity: str, account_id: str = "") -> str:
    raw_mapping = os.environ.get("TRAE_CHECKIN_DEVICE_IDS_JSON", "").strip()
    if raw_mapping:
        try:
            mapping = json.loads(raw_mapping)
        except (TypeError, ValueError, json.JSONDecodeError):
            mapping = None
        if isinstance(mapping, dict):
            for key in (identity, account_id):
                value = mapping.get(str(key)) if key else None
                if value is not None and str(value).strip():
                    return str(value).strip()
    return os.environ.get("TRAE_CHECKIN_DEVICE_ID", "").strip()


def _jwt_identity(token: str) -> str:
    if not token:
        return ""
    try:
        parts = token.split(".")
        if len(parts) >= 2:
            encoded = parts[1] + "=" * (-len(parts[1]) % 4)
            payload = json.loads(base64.urlsafe_b64decode(encoded.encode("ascii")))
            data = payload.get("data")
            if isinstance(data, dict) and data.get("id"):
                return str(data["id"])
            for key in ("user_id", "userId", "sub"):
                if payload.get(key):
                    return str(payload[key])
    except (ValueError, TypeError, UnicodeError, binascii.Error, json.JSONDecodeError):
        pass
    return ""


def _persisted_device_id() -> str:
    path = Path(
        os.environ.get("TRAE_DEVICE_STATE_FILE")
        or Path(__file__).resolve().parent.parent / "data" / "device.json"
    )
    with _DEVICE_FALLBACK_LOCK:
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            value = str(stored.get("device_id") or "").strip()
            if value:
                return value
        except (OSError, TypeError, ValueError):
            pass
        value = str(random.randint(10**15, 10**16 - 1)).zfill(16)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"device_id": value}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            logger.warning("could not persist fallback device id")
        return value


def get_current_device(token: str = "", user_id: str = "") -> DeviceInfo:
    """Return a stable, registered device fingerprint for one account.

    Priority:
      1. ``TRAE_DEVICE_ID`` (explicit operator override).
      2. A configured per-account check-in device id.
      3. The account's own 14-16 digit numeric uid (per-account isolation).
      4. The desktop client's registered TTNet id from ``tt_net_config.config``.
      5. A derived 16-digit id from the account identity.
      6. A persisted 16-digit fallback.
    """
    global _DEVICE_CACHE, _DEVICE_CACHE_KEY
    key = (str(token or ""), str(user_id or ""))
    if _DEVICE_CACHE is not None and _DEVICE_CACHE_KEY == key:
        return _DEVICE_CACHE

    explicit_raw = next(
        (
            os.environ.get(name, "").strip()
            for name in ("TRAE_DEVICE_ID", "TRAE_CODE_DEVICE_ID", "TRAE_IDE_DEVICE_ID")
            if os.environ.get(name, "").strip()
        ),
        "",
    )
    explicit = _valid_chat_device_id(explicit_raw)
    identity = _jwt_identity(token) or str(user_id or "").strip()
    configured = _valid_chat_device_id(_configured_device_id(identity, str(user_id or "")))
    account_device = _numeric_account_device_id(identity)
    discovered = _discover_registered_device()
    discovered_id = _valid_chat_device_id(discovered.device_id if discovered else "")
    device_id = explicit or configured or account_device or discovered_id
    if not device_id and identity:
        device_id = _derive_device_id(identity, 0)
    if not device_id:
        device_id = _persisted_device_id()

    using_official = bool(
        discovered
        and discovered_id
        and device_id == discovered_id
        and not explicit
        and not configured
        and not account_device
    )
    machine_id = (
        os.environ.get("TRAE_MACHINE_ID", "").strip()
        or (discovered.machine_id if using_official else "")
        or hashlib.sha256(f"trae-machine:{device_id}".encode("utf-8")).hexdigest()
    )
    brand = (
        os.environ.get("TRAE_DEVICE_BRAND", "").strip()
        or (discovered.brand if discovered else "")
        or SOLO_DEVICE_BRAND
    )
    _DEVICE_CACHE = DeviceInfo(
        machine_id=machine_id,
        device_id=device_id,
        brand=brand,
    )
    _DEVICE_CACHE_KEY = key
    return _DEVICE_CACHE


def reset_device_cache() -> None:
    """Reset process caches (used by tests and diagnostics)."""
    global _DEVICE_CACHE, _DEVICE_CACHE_KEY, _DEVICE_DISCOVERY_DONE, _DISCOVERED_DEVICE
    _DEVICE_CACHE = None
    _DEVICE_CACHE_KEY = ("", "")
    _DEVICE_DISCOVERY_DONE = False
    _DISCOVERED_DEVICE = None
