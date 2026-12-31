"""
main.py - Trae CN Relay 中转站
提供 OpenAI 兼容的 REST API:  GET  /v1/models
  POST /v1/chat/completions
  POST /v1/responses
  POST /v1/chat
  POST /v1

上游模式:  UPSTREAM_MODE=solo - SOLO llm_utils_chat（默认）：原生 tools + 结构化 tool_calls
  UPSTREAM_MODE=cli  - 只使用本地 Trae CLI 子进程
  UPSTREAM_MODE=auto - 与 raw 相同，所有模型请求直达 Trae 原生 chat 协议
  UPSTREAM_MODE=raw  - 直连 Trae 原生 chat 协议（direct 为别名）
  UPSTREAM_MODE=web  - 只用旧版 CN remote 会话（兼容保留）
  UPSTREAM_MODE=ide  - 只用 trae2api 风格 /api/ide/v1/chat
  UPSTREAM_MODE=traework-native - Windows helper 承载 TraeWork ai-agent.dll
"""

import asyncio
import base64
import binascii
import codecs
import gzip
import hashlib
import html as html_mod
import json
import logging
import os
import re
import threading
import time
import secrets
import subprocess
import sys
import uuid as uuid_mod
import zlib
from collections import OrderedDict
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

import dotenv

# Several transport modules cache environment-derived defaults at import time.
# Load the project .env before importing them so local and Docker startup use
# the same configuration order.
dotenv.load_dotenv()

import httpx
from fastapi import BackgroundTasks, FastAPI, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.responses import FileResponse

from . import (
    auth,
    cli_client,
    continuation,
    images,
    log_rotate,
    raw_client,
    reasoning_effort,
    responses_api,
    trae_agent_v3,
    trae_client,
    trae_solo,
    traework_native_bridge,
)
from .auth_helper import (
    SUPPORTED_KINDS as HELPER_KINDS,
    RelayURLError,
    candidate_hosts as _helper_candidate_hosts,
    file_name as _helper_file_name,
    media_type as _helper_media_type,
    normalize_listener_port as _normalize_listener_port,
    normalize_relay_url as _normalize_relay_url,
    pick_relay_url as _pick_relay_url,
    render as _render_auth_helper,
)
from .model_limits import (
    MULTIMODAL_FALLBACK_ORDER,
    clamp_max_completion_tokens,
    configured_multimodal_model,
    descriptor_max_context,
    descriptor_max_profile,
    descriptor_multimodal,
    descriptor_supports_max_mode,
)
from .stats_agg import stats_agg
from .sse import (
    EmptyUpstreamResponse,
    ModelProviderMismatch,
    RepeatedCompletedToolResponse,
    ToolCallAccumulator,
    _finish_reason,
    _map_usage,
    _payload_finish_reason,
    collect_nonstream_cli,
    collect_nonstream_ide,
    collect_nonstream_web,
    make_id,
    openai_chunk,
    openai_completion,
    translate_cli_stream,
    translate_ide_stream,
    translate_web_events,
)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("trae-cn-relay")

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
API_KEYS = [k.strip() for k in os.environ.get("RELAY_API_KEYS", "").split(",") if k.strip()]
# Optional model allowlist (comma-separated model ids, lowercase compare).
# Empty = expose everything the upstream offers; otherwise /v1/models and
# dispatch only accept listed ids. Compare lowercase so catalog casing
# variants (DeepSeek-V4-Flash vs deepseek-v4-flash) behave uniformly.
# Runtime edits from the web console persist to data/model-allowlist.json,
# which overrides the .env value on the next start.
MODEL_ALLOWLIST: set[str] = {
    m.strip().lower()
    for m in os.environ.get("TRAE_MODEL_ALLOWLIST", "").split(",")
    if m.strip()
}
ALLOWLIST_PATH = os.path.join("data", "model-allowlist.json")


def _load_allowlist_file() -> None:
    if not os.path.isfile(ALLOWLIST_PATH):
        return
    try:
        with open(ALLOWLIST_PATH, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        ids = payload.get("ids") if isinstance(payload, dict) else payload
        if isinstance(ids, list):
            MODEL_ALLOWLIST.clear()
            MODEL_ALLOWLIST.update(
                str(m).strip().lower() for m in ids if str(m).strip()
            )
    except (OSError, ValueError):
        pass


def _save_allowlist_file() -> None:
    try:
        os.makedirs(os.path.dirname(ALLOWLIST_PATH) or ".", exist_ok=True)
        with open(ALLOWLIST_PATH, "w", encoding="utf-8") as fh:
            json.dump(sorted(MODEL_ALLOWLIST), fh, ensure_ascii=False, indent=2)
    except OSError:
        pass


_load_allowlist_file()
UPSTREAM_MODE = (os.environ.get("UPSTREAM_MODE", "solo") or "solo").lower()

FORWARD_USAGE = (os.environ.get("FORWARD_USAGE", "true") or "true").lower() == "true"
CHECKIN_INTERVAL = float(os.environ.get("TRAE_CHECKIN_INTERVAL_SECONDS", "60") or "60")
CHECKIN_RETRY_AFTER = float(
    os.environ.get("TRAE_CHECKIN_9074_RETRY_SECONDS", "60") or "60"
)
CHECKIN_9074_MAX_BACKOFF = float(
    os.environ.get("TRAE_CHECKIN_9074_MAX_BACKOFF_SECONDS", "3600") or "3600"
)
# Cap the doubling so a long 9074 streak settles at minutes, not the ceiling.
CHECKIN_9074_BACKOFF_EXPONENT_CAP = max(
    0,
    int(os.environ.get("TRAE_CHECKIN_9074_BACKOFF_EXPONENT_CAP", "3") or "3"),
)
CHECKIN_AUTO_RETRY_INTERVAL = float(
    os.environ.get("TRAE_CHECKIN_AUTO_RETRY_INTERVAL_SECONDS", "60") or "60"
)
# The console polls its account endpoint while it is open.  Probing Trae on
# every poll would turn an idle dashboard into a steady upstream heartbeat, so
# a recently probed account is served from cache; the manual refresh button and
# every post-action reload pass fresh=1 to force a real probe.  Two minutes
# keeps the credits card visibly live at ~24x less upstream traffic than
# probing on each 10s poll.
CONSOLE_ACCOUNT_TTL = max(
    5.0, float(os.environ.get("TRAE_CONSOLE_ACCOUNT_TTL_SECONDS", "120") or "120")
)
WEB_BASE = (os.environ.get("TRAE_WEB_BASE_URL", "https://trae-api-cn.mchost.guru/api/remote/v1")).rstrip("/")
CHAT_OPTION_FIELDS = (
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "client_context",
    "clientContext",
    "session_id",
    "sessionId",
    "max_tokens",
    "maxTokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "reasoning_effort",
    "trae_max_mode",
    "max_mode",
    "stream_options",
    "response_format",
    "service_tier",
    "user",
    "logprobs",
    "top_logprobs",
    # TraeWork model-selection aliases passed through to the raw transport.
    # Raw session ids are intentionally not caller-overridable: the relay pins
    # one upstream conversation to each account/model pair.
    "traeRawConfigName",
    "traeRawModelName",
    "rawModelName",
    "configName",
    "displayName",
    "modelName",
    "provider",
    "configSource",
    # TraeWork native Ode/Gpt payload aliases. These are ignored by raw/remote
    # transports and are consumed only by the opt-in Windows helper route.
    "native_data",
    "native_user_info",
    "native_common_params",
    "native_streamlined_common_params",
    "native_client_info",
    "connect_session_id",
    "connectSessionId",
    "native_session_id",
    "native_channel_id",
    "channel_id",
    "workspace_folder",
    "workspacePath",
    "workspace_id",
    "workspaceId",
    "device_id",
    "deviceId",
    "agent_type",
    "shell_execute_strategy",
    "model_auto_selection",
    "custom_model",
    "model_config_source",
    "modelConfigSource",
    "model_is_preset",
    "modelIsPreset",
    "model_provider",
    "modelProvider",
    "ppe_env_name",
    "ppeEnvName",
    "envLane",
    "agentEnv",
    "forceSandboxType",
    "version_code",
    "versionCode",
)

# Per-request usage tracking. Records are stored separately from account data so
# a dashboard/deploy change can never rewrite the saved login cache.
_USAGE_HISTORY: list[dict] = []
_USAGE_MAX_HISTORY = 100
_USAGE_LOCK = threading.RLock()
_USAGE_RECORDS_PATH = Path(
    os.environ.get("TRAE_USAGE_RECORDS_PATH", "")
    or (Path(__file__).resolve().parent.parent / "data" / "usage_records.json")
)
_USAGE_TRACKER: ContextVar[Any] = ContextVar("trae_usage_tracker", default=None)
_USAGE_ENRICH_TASKS: set[asyncio.Task] = set()
_USAGE_SNAPSHOT_TASKS: set[asyncio.Task] = set()
_USAGE_ACTIVE_ACCOUNTS: dict[str, int] = {}
_USAGE_UNSAFE_ACCOUNTS: set[str] = set()
# Accounts with an in-flight chat request (streaming or non-streaming).
# Kept separate from _USAGE_ACTIVE_ACCOUNTS because that dict stays occupied
# while post-response credit enrichment runs. The console uses this for the
# account-card breathing indicator.
_ACTIVE_CHAT_ACCOUNTS: dict[str, int] = {}
_CHECKIN_ACCOUNT_LOCKS: dict[str, asyncio.Lock] = {}
_CHECKIN_CLAIM_GATE: asyncio.Lock | None = None
_CHECKIN_CLAIM_GATE_LOOP: asyncio.AbstractEventLoop | None = None
_CHECKIN_NEXT_CLAIM_AT = 0.0
_CHECKIN_COOLDOWN_UNTIL: dict[str, float] = {}
# The claim endpoint and the status endpoint are throttled independently: 9074
# ("too many users, retry later") on claim does not stop status from answering
# code=0. Track the status-side window separately so a claim cooldown cannot
# freeze the dashboard on a stale checked_in value.
_CHECKIN_STATUS_COOLDOWN_UNTIL: dict[str, float] = {}
_CHECKIN_ACCEPTED_UNTIL: dict[str, float] = {}
# Wall-clock of the last console-driven status probe per account.  Records a
# failed probe too, so an unreachable account is not re-probed on every poll.
_CONSOLE_PROBE_AT: dict[str, float] = {}
_CHECKIN_TIMEZONE = timezone(timedelta(hours=8), name="Asia/Shanghai")
# Kept as a compatibility knob for older integrations; claim no longer runs
# automatic verification probes.
_CHECKIN_VERIFY_DELAYS: tuple[float, ...] = ()

# OpenAI clients normally replay the complete conversation instead of sending
# a relay-specific session id. Tool execution can legitimately take several
# minutes, so keep the credential/session binding long enough for those
# continuations to return to the same upstream account.
_CHAT_SESSION_TTL = max(
    1.0,
    float(
        os.environ.get(
            "TRAE_SESSION_IDLE_TIMEOUT_SECONDS",
            os.environ.get("TRAE_CHAT_SESSION_TTL_SECONDS", "3600"),
        )
        or "3600"
    ),
)
_CHAT_SESSION_MAX = max(64, int(os.environ.get("TRAE_CHAT_SESSION_CACHE_SIZE", "2048") or "2048"))
_CHAT_SESSION_LOCK = threading.RLock()
_CHAT_HISTORY_SESSIONS: OrderedDict[str, tuple[str, float]] = OrderedDict()


@dataclass
class _UpstreamSessionLease:
    account_id: str
    billing_id: str
    auth_token: str
    last_client_activity: float
    active_streams: int = 0
    provider_specific: dict[str, Any] = field(default_factory=dict)


_UPSTREAM_SESSION_LEASES: OrderedDict[str, _UpstreamSessionLease] = OrderedDict()


def _credit_settle_seconds() -> float:
    try:
        value = float(os.environ.get("TRAE_USAGE_CREDIT_SETTLE_SECONDS", "1"))
    except (TypeError, ValueError):
        value = 1.0
    return max(0.0, min(value, 10.0))


def _session_usage_enabled() -> bool:
    return str(os.environ.get("TRAE_USAGE_SESSION_QUERY", "true")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

# Web login auth
TRAE_AUTH_URL = os.environ.get("TRAE_AUTH_URL", "https://www.trae.cn/authorization")
TRAE_CLIENT_ID = os.environ.get("TRAE_CLIENT_ID") or "ono9krqynydwx5"
LOCAL_LISTENER_PORT = int(os.environ.get("WEB_LOGIN_LISTENER_PORT", "8765"))
PUBLIC_PATHS = {
    "/healthz",
    "/v1/status",
    "/v1/models",
    "/web/login",
    "/web/login/download",
    "/authorize",
    "/api/web-auth",
    "/api/logout",
    "/api/accounts",
    "/api/accounts/remove",
    "/api/settings",
    "/api/polling",
    "/api/polling-mode",
    "/api/auto-checkin",
    "/api/auto-route",
    "/api/reasoning-output",
    "/api/max-mode",
    "/api/max-mode/models",
    "/web/login/helper-info",
    "/api/checkin/status",
    "/api/checkin/claim",
    "/api/checkin/accounts",
    "/api/checkin/claim-all",
    "/api/checkin/claim-credits",
    "/api/checkin/account",
    "/api/checkin/work-credits",
    "/api/usage/last",
    "/api/usage/records",
    "/api/usage/summary",
    "/api/stats",
    "/api/checkin/history",
    "/api/allowlist",
    "/api/model-test",
    "/api/stop",
    "/api/restart",
    "/api/cooldown",
}
PUBLIC_PATH_PREFIXES = ("/api/checkin", "/api/accounts", "/web/assets/")
WEB_LOGIN_SCRIPT = Path(__file__).resolve().parent.parent / "web_login.py"


class _RequestBodyError(ValueError):
    """A client request body could not be decoded as an OpenAI JSON object."""

    def __init__(self, message: str, *, raw_bytes: int = 0):
        super().__init__(message)
        self.raw_bytes = max(0, int(raw_bytes))


def _request_body_charset(content_type: str) -> str:
    """Return a safe charset from Content-Type, defaulting to UTF-8."""

    match = re.search(r"(?:^|;)\s*charset\s*=\s*['\"]?([^;\"']+)", content_type, re.I)
    candidate = (match.group(1).strip() if match else "utf-8")
    try:
        return codecs.lookup(candidate).name
    except LookupError:
        return "utf-8"


def _decode_request_content(raw: bytes, content_encoding: str) -> bytes:
    """Decode common HTTP content codings before JSON parsing.

    httpx/zcode may gzip the request body while the relay is served directly
    by uvicorn. Starlette intentionally leaves Content-Encoding untouched, so
    ``Request.json()`` would reject an otherwise valid payload. Decode only
    codings available in the standard library; unknown codings are reported to
    the caller instead of silently forwarding an empty prompt.
    """

    codings = [
        item.strip().lower()
        for item in (content_encoding or "").split(",")
        if item.strip() and item.strip().lower() != "identity"
    ]
    decoded = raw
    for coding in reversed(codings):
        if coding in ("gzip", "x-gzip"):
            try:
                decoded = gzip.decompress(decoded)
            except (OSError, EOFError) as exc:
                raise _RequestBodyError(
                    "Invalid gzip request body", raw_bytes=len(raw)
                ) from exc
        elif coding == "deflate":
            try:
                decoded = zlib.decompress(decoded)
            except zlib.error:
                try:
                    # A few clients send a raw DEFLATE stream without zlib
                    # framing. Accept it when the standard form fails.
                    decoded = zlib.decompress(decoded, -zlib.MAX_WBITS)
                except zlib.error as exc:
                    raise _RequestBodyError(
                        "Invalid deflate request body", raw_bytes=len(raw)
                    ) from exc
        else:
            raise _RequestBodyError(
                f"Unsupported request Content-Encoding: {coding}",
                raw_bytes=len(raw),
            )
    return decoded


async def _read_json_body(
    request: Request,
    *,
    endpoint: str = "",
    trace_id: str = "",
) -> tuple[dict[str, Any], int]:
    """Read and normalize one incoming JSON body without losing client data.

    The raw byte count is returned for diagnostics. We deliberately do not log
    body contents or token-bearing fields. A small compatibility allowance for
    double-encoded JSON helps clients that pass a serialized request through a
    generic transport wrapper.
    """

    try:
        raw = await request.body()
    except Exception as exc:
        # A client that disconnects while still uploading must never look like
        # an accepted empty task. Report it as a request-body failure, before
        # any upstream route is selected.
        raise _RequestBodyError(
            "Request body could not be read before the upload completed"
        ) from exc
    raw_size = len(raw)
    content_encoding = request.headers.get("content-encoding", "")
    decoded = _decode_request_content(raw, content_encoding)
    if not decoded.strip():
        raise _RequestBodyError("Request body is empty", raw_bytes=raw_size)
    charset = _request_body_charset(request.headers.get("content-type", ""))
    try:
        text = decoded.decode(charset).lstrip("\ufeff").strip()
    except UnicodeDecodeError as exc:
        raise _RequestBodyError(
            f"Request body is not valid {charset} JSON", raw_bytes=raw_size
        ) from exc
    try:
        payload: Any = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise _RequestBodyError(
            "Invalid JSON body", raw_bytes=raw_size
        ) from exc
    if isinstance(payload, str):
        nested = payload.lstrip("\ufeff").strip()
        if nested.startswith("{"):
            try:
                payload = json.loads(nested)
            except json.JSONDecodeError as exc:
                raise _RequestBodyError(
                    "Invalid nested JSON body", raw_bytes=raw_size
                ) from exc
    if not isinstance(payload, Mapping):
        raise _RequestBodyError(
            "JSON body must be an object", raw_bytes=raw_size
        )
    body = dict(payload)
    logger.info(
        "request body received id=%s endpoint=%s bytes=%d decoded_bytes=%d content_type=%s "
        "content_encoding=%s keys=%s",
        trace_id or "-",
        endpoint or request.url.path,
        raw_size,
        len(decoded),
        request.headers.get("content-type", ""),
        content_encoding or "identity",
        ",".join(sorted(str(key) for key in body.keys())),
    )
    return body, raw_size


def _message_content_fallback(message: Mapping[str, Any]) -> Any:
    """Extract common non-OpenAI aliases used by zcode/OpenCode adapters."""

    for key in ("parts", "text", "prompt", "message", "input"):
        value = message.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def _normalize_chat_messages(value: Any) -> list[dict[str, Any]]:
    """Coerce compatible chat message wrappers while preserving tool fields."""

    if isinstance(value, str):
        candidate = value.strip()
        if candidate.startswith("["):
            try:
                value = json.loads(candidate)
            except json.JSONDecodeError:
                value = [value]
        else:
            value = [value]
    if isinstance(value, Mapping):
        value = [value]
    if not isinstance(value, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, str):
            normalized.append({"role": "user", "content": item})
            continue
        if not isinstance(item, Mapping):
            continue
        message = dict(item)
        role = str(message.get("role") or message.get("speaker") or "user")
        if role not in ("system", "developer", "user", "assistant", "tool", "function"):
            role = "user"
        message["role"] = role
        if (
            message.get("content") in (None, "", [])
            and not message.get("tool_calls")
        ):
            fallback = _message_content_fallback(message)
            if fallback is not None:
                message["content"] = fallback
        normalized.append(message)
    return cli_client.repair_tool_call_history(normalized)


def _json_loads_safe(value: str) -> dict:
    if not value:
        return {}
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return {}


async def _parse_oauth_params(query: dict) -> dict:
    """解析 Trae 授权回调参数。

    Trae 网页授权页实际会走两套流程：
      1. 新流程 (code_challenge): callback 会带 authCodeInfo / code 等参数
      2. 老流程 (refreshToken): callback 直接带 refreshToken=xxx
    对于老流程，本地不会拥有 Cloud-IDE-JWT，需要拿到 refreshToken 后通过
    oauth/ExchangeToken 向 api.trae.cn 兑换 Cloud-IDE-JWT。
    """
    user_jwt = _json_loads_safe(query.get("userJwt", ""))
    token = user_jwt.get("Token") or user_jwt.get("token") or ""
    refresh = user_jwt.get("RefreshToken") or user_jwt.get("refreshToken") or query.get("refreshToken") or query.get("data") or ""
    token_exp = user_jwt.get("TokenExpireAt") or user_jwt.get("tokenExpireAt") or ""
    refresh_exp = user_jwt.get("RefreshExpireAt") or user_jwt.get("refreshExpireAt") or query.get("refreshExpireAt") or ""

    user_info = _json_loads_safe(query.get("userInfo", ""))
    user_id = user_info.get("UserID") or user_info.get("userId") or user_info.get("userID") or query.get("userId") or ""
    region = user_info.get("Region") or user_info.get("region") or query.get("region") or "CN"
    ai_region = user_info.get("AIRegion") or user_info.get("aiRegion") or region
    client_id = user_jwt.get("ClientID") or user_jwt.get("clientId") or query.get("clientID") or query.get("clientId") or query.get("client_id") or ""
    host = query.get("host") or user_info.get("Host") or user_info.get("host") or ""

    if not token and refresh:
        exchange = await _exchange_refresh_token(
            refresh_token=refresh,
            client_id=client_id or TRAE_CLIENT_ID,
            host=host,
        )
        if exchange.get("token"):
            token = exchange["token"]
            refresh = exchange.get("refresh_token") or refresh
            token_exp = exchange.get("expired_at") or token_exp
            refresh_exp = exchange.get("refresh_expired_at") or refresh_exp
            client_id = exchange.get("client_id") or client_id
            host = exchange.get("host") or host
            user_id = exchange.get("user_id") or user_id
            user_info = exchange.get("user_info") or user_info
            region = exchange.get("region") or region
            ai_region = exchange.get("ai_region") or region

    if not token:
        return {}

    uid = user_id or ""
    return {
        "token": token,
        "refresh_token": refresh,
        "user_id": uid,
        "tenant_id": user_info.get("TenantID") or user_info.get("tenantId") or "",
        "region": region,
        "ai_region": ai_region,
        "host": host,
        "expired_at": str(token_exp) if token_exp else "",
        "refresh_expired_at": str(refresh_exp) if refresh_exp else "",
        "client_id": client_id,
        "web_id": user_info.get("WebId") or user_info.get("webId") or uid,
        "biz_user_id": user_info.get("BizUserId") or user_info.get("bizUserId") or uid,
        "user_unique_id": user_info.get("UserUniqueId") or user_info.get("userUniqueId") or uid,
        "scope": query.get("scope") or user_info.get("Scope") or user_info.get("scope") or "",
        "tenant": user_info.get("Tenant") or user_info.get("tenant") or "",
        "app_language": user_info.get("AppLanguage") or user_info.get("appLanguage") or "",
        "user_region": query.get("userRegion") or user_info.get("UserRegion") or user_info.get("userRegion") or "",
        "user_identity": user_info.get("UserIdentity") or user_info.get("userIdentity") or "",
        "screen_name": user_info.get("ScreenName") or user_info.get("screenName") or "",
    }

async def _exchange_refresh_token(refresh_token: str, client_id: str, host: str = "") -> dict:
    """使用 refreshToken 向 Trae CN 兑换 Cloud-IDE-JWT。

    与 Trae 官网实现一致:
      POST https://api.trae.cn/cloudide/api/v3/trae/oauth/ExchangeToken
      {"ClientID":..., "RefreshToken":..., "ClientSecret":"-", "UserID":""}
    """
    if not refresh_token:
        return {}
    base = host or "https://api.trae.cn"
    base = base.rstrip("/")
    url = base + "/cloudide/api/v3/trae/oauth/ExchangeToken"
    payload = {
        "ClientID": client_id,
        "RefreshToken": refresh_token,
        "ClientSecret": "-",
        "UserID": "",
    }
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.post(url, json=payload)
            body = resp.text
            status = resp.status_code
    except Exception as e:
        logger.warning("ExchangeToken failed: %s", e)
        return {}

    if status != 200:
        logger.warning("ExchangeToken HTTP %s: %s", status, body[:500])
        return {}

    result = _json_loads_safe(body)
    data = result.get("Result") or result.get("result") or result
    if not isinstance(data, dict):
        logger.warning("ExchangeToken unexpected result: %s", body[:500])
        return {}

    token = data.get("Token") or data.get("token") or data.get("AccessToken") or data.get("accessToken") or ""
    if not token:
        logger.warning("ExchangeToken missing Token: %s", body[:500])
        return {}

    refresh2 = data.get("RefreshToken") or data.get("refreshToken") or refresh_token
    user_info = _json_loads_safe(str(data.get("UserInfo") or data.get("userInfo") or ""))
    return {
        "token": token,
        "refresh_token": refresh2,
        "expired_at": str(data.get("TokenExpireAt") or data.get("tokenExpireAt") or ""),
        "refresh_expired_at": str(data.get("RefreshExpireAt") or data.get("refreshExpireAt") or ""),
        "client_id": data.get("ClientID") or data.get("clientId") or client_id,
        "host": host or base,
        "user_id": user_info.get("UserID") or user_info.get("userId") or data.get("UserID") or data.get("userId") or "",
        "user_info": user_info,
        "region": user_info.get("Region") or user_info.get("region") or data.get("Region") or data.get("region") or "CN",
        "ai_region": user_info.get("AIRegion") or user_info.get("aiRegion") or data.get("AIRegion") or data.get("aiRegion") or "",
    }


def _web_login_html() -> str:
    """Render the admin console from the static template.

    The page is plain HTML/JS talking to the JSON admin API; only runtime values
    are substituted here.  Keeping the script out of f-strings avoids the escape
    hazard class of bugs (a literal ``\n`` inside a JS regex used to break the
    whole ``<script>`` block and kill every button).
    """
    template_path = Path(__file__).resolve().parent / "web" / "admin.html"
    html = template_path.read_text("utf-8")
    api_key = API_KEYS[0] if API_KEYS else ""
    masked = (api_key[:12] + "…" + api_key[-4:]) if len(api_key) > 20 else (api_key or "未设置")
    values = {
        "UPSTREAM_MODE": html_mod.escape(UPSTREAM_MODE),
        "LISTENER_PORT": str(LOCAL_LISTENER_PORT),
        "CLIENT_ID": html_mod.escape(TRAE_CLIENT_ID),
        "AUTH_URL": html_mod.escape(TRAE_AUTH_URL),
        "API_KEY_MASKED": html_mod.escape(masked),
        "API_KEY_FULL": api_key,
        "CHECKIN_INTERVAL": str(int(CHECKIN_INTERVAL)),
    }
    for key, value in values.items():
        html = html.replace("{{" + key + "}}", value)
    return html


def _oauth_result_html(success: bool, message: str, login_trace_id: str = "") -> str:
    safe_msg = html_mod.escape(message)
    safe_trace = html_mod.escape(login_trace_id)
    return f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>Trae 授权</title>
<style>
body {{ font:16px -apple-system,sans-serif;background:#0f1117;color:#e8eaed;padding:40px; }}
.msg {{ padding:20px;border-radius:8px;margin-bottom:16px; }}
.ok {{ background:#1f6c3a; }}
.err {{ background:#6c1f1f; }}
</style>
</head>
<body>
<div class="msg {'ok' if success else 'err'}">
  <h2 style="margin:0 0 8px">{'成功' if success else '失败'}</h2>
  <p>{safe_msg}</p>
</div>
<script>
(function(){{
  // 授权回调由 Trae 授权页直接跳转到服务器 /authorize。
  // 成功后回到控制台自动刷新，失败则停留展示错误。
  if ({str(success).lower()}) {{
    setTimeout(function(){{ window.location.href = '/web/login'; }}, 1200);
  }}
}})();
</script>
</body>
</html>"""


async def _peek_async(ait):
    try:
        first = await ait.__anext__()
    except StopAsyncIteration:
        return None, ait

    async def chain():
        yield first
        async for item in ait:
            yield item

    return first, chain()


async def _empty_cli_events():
    if False:
        yield None


def _sse_headers() -> dict:
    return {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        "X-Content-Type-Options": "nosniff",
    }


def _stream_heartbeat_seconds() -> float:
    try:
        value = float(os.environ.get("SSE_HEARTBEAT_SECONDS", "1"))
    except (TypeError, ValueError):
        value = 1.0
    return max(0.0, value)


def _stream_error_event(response) -> str:
    """Turn a late upstream failure into an OpenAI-compatible SSE error."""
    raw = getattr(response, "body", b"")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    try:
        payload = json.loads(raw or "{}")
    except Exception:
        payload = {}
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        error = {
            "message": str(payload or "Upstream stream failed"),
            "type": "api_error",
        }
    return "data: " + json.dumps({"error": error}, ensure_ascii=False) + "\n\n"


def _stream_start_event(model: str) -> str:
    """Send a parseable SSE frame while the first Trae frame is pending.

    A comment-only keepalive is legal SSE, but a few terminal clients treat it
    as an empty response and close/retry before the upstream request finishes.
    An empty OpenAI delta keeps those clients attached without exposing text or
    inventing a completion.

    The delta is deliberately empty: emitting ``role`` here would duplicate the
    translator's own opening frame, and the OpenAI stream contract carries the
    assistant role exactly once.
    """
    return (
        "data: "
        + json.dumps(
            {
                "id": "",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": ""},
                        "finish_reason": None,
                    }
                ],
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )


async def _deferred_dispatch_stream(
    messages: list[dict], model: str, options: Optional[dict] = None
):
    """Open the public SSE stream before waiting for Trae's upstream headers.

    This keeps fallback routing intact because `_dispatch_chat` still performs
    the complete route selection in one task.  The task itself is awaited with
    keepalives, so a slow upstream cannot leave the client staring at a blank
    connection or freeze the event loop.
    """
    # Start routing before emitting any keepalive.  Some terminal clients
    # (notably zcode) treat a comment-only first frame as an empty cached
    # response and close the HTTP stream before asking for the next frame. The
    # old ordering created the upstream task *after* that first yield, so the
    # request could be cancelled without ever reaching Trae.
    task = asyncio.create_task(_dispatch_chat(messages, model, True, options))
    # Give the task one event-loop turn to enter the selected upstream path
    # (and, for raw/remote transports, begin opening the provider request).
    await asyncio.sleep(0)
    response = None
    iterator = None
    request_id = str((options or {}).get("_relay_request_id") or "")
    started_at = time.monotonic()
    upstream_chunks = 0
    saw_done = False
    stream_status = "opening"
    sent_start_event = False
    try:
        # The task may still be establishing the Trae request.  Emit one real
        # data frame before comment heartbeats so zcode/OpenCode does not treat
        # the stream as an empty cached response and cancel the task.
        if not task.done():
            yield _stream_start_event(model)
            sent_start_event = True
        interval = _stream_heartbeat_seconds()
        while True:
            try:
                if interval > 0:
                    response = await asyncio.wait_for(
                        asyncio.shield(task), interval
                    )
                else:
                    response = await task
                break
            except asyncio.TimeoutError:
                yield ": relay-keepalive\n\n"

        if getattr(response, "status_code", 200) >= 400:
            stream_status = "upstream_error"
            yield _stream_error_event(response)
            yield "data: [DONE]\n\n"
            saw_done = True
            return

        iterator = getattr(response, "body_iterator", None)
        if iterator is None:
            body = getattr(response, "body", b"")
            if body:
                yield body.decode("utf-8", errors="replace") if isinstance(body, bytes) else str(body)
            return
        async for chunk in iterator:
            if isinstance(chunk, bytes):
                chunk = chunk.decode("utf-8", errors="replace")
            if chunk:
                upstream_chunks += 1
                if "data: [DONE]" in chunk:
                    saw_done = True
                    stream_status = "completed"
                # When headers arrived quickly but the model has not produced
                # its first data frame, the raw translator emits a comment
                # heartbeat. Put one parseable OpenAI start event before that
                # first comment so zcode does not classify the stream as empty.
                if not sent_start_event and chunk.lstrip().startswith(":"):
                    yield _stream_start_event(model)
                    sent_start_event = True
                yield chunk
        stream_status = "completed"
    except asyncio.CancelledError:
        if saw_done:
            # The upstream already emitted [DONE]; a client disconnecting
            # during final teardown is not an aborted model turn.
            stream_status = "completed"
            logger.info(
                "public stream cancelled after done id=%s chunks=%d elapsed_ms=%d",
                request_id,
                upstream_chunks,
                int((time.monotonic() - started_at) * 1000),
            )
        else:
            stream_status = "client_cancelled"
            logger.warning(
                "public stream cancelled id=%s upstream_ready=%s task_done=%s chunks=%d elapsed_ms=%d",
                request_id,
                response is not None,
                task.done(),
                upstream_chunks,
                int((time.monotonic() - started_at) * 1000),
            )
        if not task.done():
            task.cancel()
        raise
    except GeneratorExit:
        stream_status = "client_closed" if not saw_done else "completed"
        raise
    except Exception as exc:
        stream_status = "error"
        logger.warning("deferred stream dispatch failed: %s", exc)
        # httpx transport errors wrap anyio exceptions whose str() is empty;
        # the exception class name is then the only useful detail to forward.
        yield "data: " + json.dumps(
            {"error": {"message": str(exc) or type(exc).__name__, "type": "api_error"}},
            ensure_ascii=False,
        ) + "\n\n"
        yield "data: [DONE]\n\n"
        saw_done = True
    finally:
        if iterator is not None:
            close_iterator = getattr(iterator, "aclose", None)
            if close_iterator is not None:
                try:
                    await close_iterator()
                except Exception:
                    pass
        close_response = getattr(response, "close", None)
        if close_response is not None:
            try:
                close_response()
            except Exception:
                pass
        logger.info(
            "public stream closed id=%s status=%s chunks=%d done=%s elapsed_ms=%d",
            request_id,
            stream_status,
            upstream_chunks,
            saw_done,
            int((time.monotonic() - started_at) * 1000),
        )


def _tool_translation_options(
    options: Optional[dict], messages: Optional[list[dict]] = None
) -> dict:
    options = options or {}
    tool_catalog = (
        options["tools"]
        if "tools" in options
        else options.get("_inherited_tools", [])
    )
    return {
        # API callers execute tools. With no tools field, suppress any internal
        # Trae tool event instead of exposing a call the client cannot handle.
        "allowed_tools": tool_catalog,
        "tool_choice": options.get("tool_choice"),
        "parallel_tool_calls": options.get("parallel_tool_calls"),
        # Protect the continuation turn from an upstream model that echoes an
        # already completed call with a fresh id. A new user message after the
        # result clears this set in cli_client.completed_tool_signatures().
        "completed_tool_signatures": cli_client.completed_tool_signatures(
            messages or []
        ),
    }


def _tool_protocol_requested(
    options: Optional[dict], messages: Optional[list[dict]] = None
) -> bool:
    options = options or {}
    if options.get("_tool_protocol_requested") or any(
        key in options for key in ("tools", "tool_choice", "parallel_tool_calls")
    ):
        return True
    return any(
        isinstance(message, dict)
        and (
            message.get("role") == "tool"
            or (
                message.get("role") == "assistant"
                and isinstance(message.get("tool_calls"), list)
                and bool(message["tool_calls"])
            )
        )
        for message in (messages or [])
    )


def _with_auto_client_context(
    req: Request,
    body: Mapping[str, Any],
    messages: list[dict],
    options: dict,
) -> dict:
    """Infer caller environment and plugin catalog when the client omitted it."""

    if not _tool_protocol_requested(options, messages):
        return options
    if "client_context" in options or "clientContext" in options:
        return options
    # OpenAI clients commonly send `metadata`, while new-api's Responses DTO
    # preserves the equivalent caller hints under `client_metadata`.
    metadata = body.get("client_metadata") or body.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    enriched = dict(options)
    enriched["client_context"] = raw_client.build_client_context(
        enriched,
        request_headers=dict(req.headers),
        metadata=metadata,
    )
    return enriched


def _request_session_hint(req: Request, body: Mapping[str, Any]) -> str:
    """Read common conversation-id aliases without exposing them downstream."""
    for key in ("session_id", "sessionId", "conversation_id", "conversationId"):
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    metadata = body.get("client_metadata") or body.get("metadata")
    if isinstance(metadata, Mapping):
        for key in ("session_id", "sessionId", "conversation_id", "conversationId"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    for key in (
        "x-session-id",
        "x-conversation-id",
        "x-chat-session-id",
        "conversation-id",
    ):
        value = req.headers.get(key)
        if value and value.strip():
            return value.strip()
    return ""


def _apply_tool_header_hints(req: Request, options: dict) -> dict:
    """Accept optional tool-policy hints used by nonstandard terminal clients.

    OpenAI places tool definitions in JSON, not headers. Some adapters still
    send a small ``Tool``/``X-Tools`` hint; treat it as a routing signal and,
    when it contains JSON, restore the same options that would have appeared in
    the request body. Arbitrary client headers are never forwarded upstream.
    """

    enriched = dict(options)
    saw_hint = False
    for header in ("tools", "tool", "x-tools", "x-tool"):
        value = req.headers.get(header)
        if not value:
            continue
        saw_hint = True
        if "tools" in enriched:
            continue
        try:
            parsed = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, list):
            enriched["tools"] = parsed
    for header in ("tool-choice", "x-tool-choice"):
        value = req.headers.get(header)
        if not value:
            continue
        saw_hint = True
        if "tool_choice" in enriched:
            continue
        try:
            enriched["tool_choice"] = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            enriched["tool_choice"] = value
    for header in ("parallel-tool-calls", "x-parallel-tool-calls"):
        value = req.headers.get(header)
        if not value:
            continue
        saw_hint = True
        if "parallel_tool_calls" not in enriched:
            enriched["parallel_tool_calls"] = value.strip().lower() in {
                "1", "true", "yes", "on",
            }
    if saw_hint:
        enriched["_tool_protocol_requested"] = True
    return enriched


def _chat_history_key(messages: list[dict], length: int | None = None) -> str:
    selected = messages if length is None else messages[:length]
    encoded = json.dumps(
        selected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _chat_has_prior_turn(messages: list[dict]) -> bool:
    return any(
        isinstance(message, dict)
        and message.get("role") in {"assistant", "tool", "function"}
        for message in messages
    )


def _prune_chat_sessions(now: float) -> None:
    cutoff = now - _CHAT_SESSION_TTL
    while _CHAT_HISTORY_SESSIONS:
        key, (_session_id, touched) = next(iter(_CHAT_HISTORY_SESSIONS.items()))
        if touched >= cutoff and len(_CHAT_HISTORY_SESSIONS) <= _CHAT_SESSION_MAX:
            break
        _CHAT_HISTORY_SESSIONS.pop(key, None)

    for session_id, lease in list(_UPSTREAM_SESSION_LEASES.items()):
        expired = lease.last_client_activity < cutoff
        oversized = len(_UPSTREAM_SESSION_LEASES) > _CHAT_SESSION_MAX
        if lease.active_streams or (not expired and not oversized):
            continue
        _UPSTREAM_SESSION_LEASES.pop(session_id, None)
        for key, (history_session_id, _touched) in list(
            _CHAT_HISTORY_SESSIONS.items()
        ):
            if history_session_id == session_id:
                _CHAT_HISTORY_SESSIONS.pop(key, None)


def _touch_chat_session(session_id: str, now: Optional[float] = None) -> None:
    """Record client activity without looking up or refreshing authentication."""

    if not session_id:
        return
    now = time.monotonic() if now is None else now
    with _CHAT_SESSION_LOCK:
        lease = _UPSTREAM_SESSION_LEASES.get(session_id)
        if lease is None:
            return
        lease.last_client_activity = now
        _UPSTREAM_SESSION_LEASES.move_to_end(session_id)
        for key, (history_session_id, _touched) in list(
            _CHAT_HISTORY_SESSIONS.items()
        ):
            if history_session_id == session_id:
                _CHAT_HISTORY_SESSIONS[key] = (session_id, now)
                _CHAT_HISTORY_SESSIONS.move_to_end(key)


def _capture_chat_session_auth(session_id: str, token: str) -> None:
    """Persist the token obtained on a first turn for later continuations."""

    if not session_id or not token:
        return
    with _CHAT_SESSION_LOCK:
        lease = _UPSTREAM_SESSION_LEASES.get(session_id)
        if lease is not None and not lease.auth_token:
            lease.auth_token = token
    _touch_chat_session(session_id)


def _rebind_chat_session_account(
    session_id: str,
    account_id: str,
    billing_id: str,
    token: str,
    provider_specific: Optional[Mapping[str, Any]] = None,
) -> None:
    """Keep the relay session lease aligned with a retry account."""

    if not session_id:
        return
    with _CHAT_SESSION_LOCK:
        lease = _UPSTREAM_SESSION_LEASES.get(session_id)
        if lease is None:
            return
        lease.account_id = str(account_id or lease.account_id)
        lease.billing_id = str(billing_id or lease.billing_id or lease.account_id)
        lease.auth_token = str(token or lease.auth_token)
        if provider_specific is not None:
            lease.provider_specific = dict(provider_specific)
        lease.last_client_activity = time.monotonic()
        _UPSTREAM_SESSION_LEASES.move_to_end(session_id)


def _begin_chat_stream(session_id: str) -> None:
    if not session_id:
        return
    with _CHAT_SESSION_LOCK:
        lease = _UPSTREAM_SESSION_LEASES.get(session_id)
        if lease is None:
            return
        lease.active_streams += 1
    _touch_chat_session(session_id)


def _end_chat_stream(session_id: str) -> None:
    if not session_id:
        return
    with _CHAT_SESSION_LOCK:
        lease = _UPSTREAM_SESSION_LEASES.get(session_id)
        if lease is None:
            return
        lease.active_streams = max(0, lease.active_streams - 1)
    _touch_chat_session(session_id)


async def _lease_stream(source, session_id: str):
    """Keep the session lease alive while the API client consumes an SSE body."""

    _begin_chat_stream(session_id)
    try:
        async for chunk in source:
            _touch_chat_session(session_id)
            yield chunk
    finally:
        _end_chat_stream(session_id)


async def _reap_idle_chat_sessions() -> int:
    now = time.monotonic()
    with _CHAT_SESSION_LOCK:
        before = len(_UPSTREAM_SESSION_LEASES)
        _prune_chat_sessions(now)
        return before - len(_UPSTREAM_SESSION_LEASES)


def _select_session_account() -> tuple[str, dict]:
    """Pick an available account for a brand-new session from the pool."""
    account_id, record = auth.select_account(
        exclude_ids=trae_solo.cooling_account_ids()
    )
    if not account_id:
        # Single-account / all-cooling fallback: still honour model_enabled
        # and valid credentials, just without the cooling preference.
        account_id, record = auth.select_account()
    return str(account_id or ""), dict(record or {})


def _bind_chat_session(
    messages: list[dict],
    options: dict,
    *,
    requested_session_id: str = "",
    rotate_for_new: bool = True,
) -> dict:
    """Attach a stable upstream session and account to one API request."""
    now = time.monotonic()
    with _CHAT_SESSION_LOCK:
        _prune_chat_sessions(now)
        session_id = requested_session_id.strip()
        if not session_id and _chat_has_prior_turn(messages):
            # Prefer the most specific known prefix, then fall back to the full
            # replay for idempotent retries of the same request.  A session
            # stays on the account chosen for its first turn; there is no
            # manual active-account switch that could invalidate its lease.
            for length in range(len(messages), 0, -1):
                found = _CHAT_HISTORY_SESSIONS.get(_chat_history_key(messages, length))
                if found is not None:
                    session_id = found[0]
                    _CHAT_HISTORY_SESSIONS.move_to_end(_chat_history_key(messages, length))
                    break
        if not session_id:
            session_id = uuid_mod.uuid4().hex

        lease = _UPSTREAM_SESSION_LEASES.get(session_id)
        if lease is None:
            if rotate_for_new and UPSTREAM_MODE in (
                "raw",
                "direct",
                "web",
                "auto",
                "solo",
                "solo-lite",
                "llm_utils_chat",
            ):
                account_id, record = _select_session_account()
            else:
                # Non-session callers (catalog lookups or callers choosing
                # not to consume a rotation slot) peek the same strategy
                # without advancing the cursor.
                account_id, record = auth.select_account(advance=False)
                record = dict(record or {})
            account_id = str(account_id or "")
            token = str(record.get("token") or "")
            if not token and not account_id:
                # CLI upstreams need no JWT; legacy env-only tests/builds may
                # still have a configured token without a pool row.
                token = str(auth.get_token() or "")
            billing_id = _account_id_from_token(token) or account_id
            lease = _UpstreamSessionLease(
                account_id=account_id,
                billing_id=billing_id,
                auth_token=token,
                last_client_activity=now,
                provider_specific=dict(
                    record.get("provider_specific")
                    or record.get("providerSpecificData")
                    or {}
                ),
            )
            _UPSTREAM_SESSION_LEASES[session_id] = lease
        else:
            # A continuation stays on the credential captured for its first
            # turn. Do not rotate accounts or call refresh here.
            lease.last_client_activity = now
            _UPSTREAM_SESSION_LEASES.move_to_end(session_id)

        _CHAT_HISTORY_SESSIONS[_chat_history_key(messages)] = (session_id, now)
        _CHAT_HISTORY_SESSIONS.move_to_end(_chat_history_key(messages))

    bound = dict(options)
    bound["session_id"] = session_id
    if lease.account_id:
        bound["_account_id"] = lease.account_id
        if UPSTREAM_MODE in ("raw", "direct", "auto"):
            bound["_auth_user_id"] = lease.billing_id or lease.account_id
    if lease.billing_id:
        bound["_billing_id"] = lease.billing_id
    if lease.auth_token:
        bound["_auth_token"] = lease.auth_token
    if UPSTREAM_MODE != "cli":
        # Keep account metadata pinned with the credential. There is no
        # mutable global selection to fall back to.
        # An explicit empty mapping prevents fallback to another account's
        # mutable global metadata.
        bound["provider_specific"] = dict(lease.provider_specific)
    return bound


def _validate_chat_options(options: dict) -> Optional[JSONResponse]:
    """Validate the OpenAI tool surface before choosing an upstream route."""

    tool_names: set[str] = set()
    if "tools" in options:
        tools = options["tools"]
        if not isinstance(tools, list):
            return _openai_error(
                400, "tools must be an array", "invalid_request_error", "tools"
            )
        normalized_tools = []
        for index, tool in enumerate(tools):
            param = f"tools.{index}"
            if not isinstance(tool, dict) or tool.get("type") != "function":
                return _openai_error(
                    400,
                    f"{param} must be an OpenAI function tool",
                    "invalid_request_error",
                    param,
                )
            function = tool.get("function")
            if not isinstance(function, dict):
                # Accept the compact Responses-style flat tool shape and
                # normalize it to the Chat-completions nested function shape.
                function = {
                    key: tool.get(key)
                    for key in ("name", "description", "parameters", "strict")
                    if key in tool
                }
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                return _openai_error(
                    400,
                    f"{param}.function.name must be a non-empty string",
                    "invalid_request_error",
                    f"{param}.function.name",
                )
            if name in tool_names:
                return _openai_error(
                    400,
                    f"Duplicate tool name: {name}",
                    "invalid_request_error",
                    f"{param}.function.name",
                )
            parameters = function.get("parameters")
            if parameters is not None and not isinstance(parameters, dict):
                return _openai_error(
                    400,
                    f"{param}.function.parameters must be an object",
                    "invalid_request_error",
                    f"{param}.function.parameters",
                )
            tool_names.add(name)
            normalized_tools.append({"type": "function", "function": dict(function)})
        if normalized_tools:
            options["tools"] = normalized_tools

    if "tool_choice" in options:
        tool_choice = options["tool_choice"]
        if isinstance(tool_choice, str):
            if tool_choice not in ("none", "auto", "required"):
                return _openai_error(
                    400,
                    "tool_choice must be none, auto, required, or a named function",
                    "invalid_request_error",
                    "tool_choice",
                )
            if tool_choice == "required" and not tool_names:
                return _openai_error(
                    400,
                    "tool_choice=required requires at least one tool",
                    "invalid_request_error",
                    "tool_choice",
                )
        elif isinstance(tool_choice, dict):
            function = tool_choice.get("function")
            if not isinstance(function, dict):
                # Accept the compact Responses-style flat tool_choice shape too.
                function = tool_choice
            name = function.get("name") if isinstance(function, dict) else None
            if tool_choice.get("type") != "function" or not isinstance(name, str):
                return _openai_error(
                    400,
                    "tool_choice must select a named function",
                    "invalid_request_error",
                    "tool_choice",
                )
            if name not in tool_names:
                return _openai_error(
                    400,
                    f"tool_choice references undeclared tool: {name}",
                    "invalid_request_error",
                    "tool_choice",
                )
            options["tool_choice"] = {"type": "function", "function": {"name": name}}
        else:
            return _openai_error(
                400,
                "tool_choice must be a string or object",
                "invalid_request_error",
                "tool_choice",
            )

    if "parallel_tool_calls" in options and not isinstance(
        options["parallel_tool_calls"], bool
    ):
        return _openai_error(
            400,
            "parallel_tool_calls must be a boolean",
            "invalid_request_error",
            "parallel_tool_calls",
        )

    for key in ("client_context", "clientContext"):
        if key in options and not isinstance(options[key], dict):
            return _openai_error(
                400,
                f"{key} must be an object",
                "invalid_request_error",
                key,
            )

    alias_pairs = (
        ("client_context", "clientContext"),
        ("session_id", "sessionId"),
        ("max_tokens", "maxTokens"),
    )
    for canonical, alias in alias_pairs:
        if canonical in options and alias in options and options[canonical] != options[alias]:
            return _openai_error(
                400,
                f"{canonical} and {alias} must not conflict",
                "invalid_request_error",
                canonical,
            )

    for key in ("session_id", "sessionId"):
        if key in options:
            value = options[key]
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 256
                or "\x00" in value
            ):
                return _openai_error(
                    400,
                    f"{key} must be a non-empty string of at most 256 characters",
                    "invalid_request_error",
                    key,
                )

    for key in ("max_tokens", "maxTokens", "max_completion_tokens"):
        if key in options:
            value = options[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                return _openai_error(
                    400,
                    f"{key} must be a positive integer",
                    "invalid_request_error",
                    key,
                )
    return None


def _number_value(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(0, value)



def _credit_round(value: int | float | None) -> int | float | None:
    """Round credit values to 2 decimal places for consistent display."""
    if value is None:
        return None
    try:
        return round(float(value), 2)
    except (TypeError, ValueError):
        return None

def _first_number(data: Mapping[str, Any], *keys: str) -> int | float | None:
    for key in keys:
        value = _number_value(data.get(key))
        if value is not None:
            return value
    return None


def _usage_values(usage: Any) -> dict[str, Any]:
    if not isinstance(usage, Mapping):
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "credits_consumed": None,
        }
    prompt = _first_number(
        usage, "prompt_tokens", "input_tokens", "input_token", "inputTokens"
    ) or 0
    completion = _first_number(
        usage,
        "completion_tokens",
        "output_tokens",
        "output_token",
        "outputTokens",
    ) or 0
    total = _first_number(usage, "total_tokens", "total_token", "totalTokens")
    if total is None:
        total = prompt + completion
    credits = _first_number(
        usage,
        "credits_consumed",
        "consumed_credits",
        "credit_cost",
        "credits_cost",
        "credits_float",
    )
    billing = usage.get("billing") or usage.get("cost")
    if credits is None and isinstance(billing, Mapping):
        credits = _first_number(
            billing,
            "credits_consumed",
            "consumed_credits",
            "credit_cost",
            "credits_cost",
            "credits_float",
        )
    source = usage.get("credits_source") if isinstance(usage, Mapping) else None
    prompt_details = (
        usage.get("prompt_tokens_details")
        or usage.get("input_tokens_details")
        or {}
    )
    prompt_details = prompt_details if isinstance(prompt_details, Mapping) else {}
    cached_tokens = _first_number(
        prompt_details, "cached_tokens", "cache_read_tokens", "cache_read_input_tokens"
    )
    if cached_tokens is None:
        cached_tokens = _first_number(
            usage, "cached_tokens", "cache_read_tokens", "cache_read_input_tokens"
        )
    cache_write_tokens = _first_number(
        prompt_details,
        "cache_write_tokens",
        "cache_creation_tokens",
        "cache_creation_input_tokens",
    )
    if cache_write_tokens is None:
        cache_write_tokens = _first_number(
            usage,
            "cache_write_tokens",
            "cache_creation_tokens",
            "cache_creation_input_tokens",
        )
    return {
        "prompt_tokens": int(prompt),
        "completion_tokens": int(completion),
        "total_tokens": int(total),
        "cached_tokens": int(cached_tokens or 0),
        "cache_write_tokens": int(cache_write_tokens or 0),
        "credits_consumed": credits,
        "credits_source": str(source) if source else None,
    }


def _request_account_identity() -> tuple[str, str]:
    token = auth.get_token() or ""
    token_identity = _account_id_from_token(token)
    if token_identity:
        return token_identity, token
    account_id = (
        auth.get_user_id()
        or token[:16]
        or "default"
    )
    return str(account_id), token


def _account_id_from_token(token: str) -> str:
    """Extract the immutable Trae account id carried by a JWT, if present."""

    raw_token = str(token or "").strip()
    if not raw_token:
        return ""
    try:
        parts = raw_token.split(".")
        if len(parts) < 2:
            return ""
        encoded = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(encoded.encode("ascii")))
    except (ValueError, TypeError, UnicodeError, binascii.Error, json.JSONDecodeError):
        return ""
    if not isinstance(payload, Mapping):
        return ""
    data = payload.get("data")
    if isinstance(data, Mapping):
        for key in ("id", "user_id", "userId", "sub"):
            value = data.get(key)
            if value not in (None, ""):
                return str(value)
    for key in ("user_id", "userId", "sub"):
        value = payload.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


async def _fetch_used_credits(token: str) -> int | float | None:
    if not token:
        return None
    try:
        raw = await trae_client.fetch_account_total_credits(token)
        parsed = trae_client.parse_account_credits(raw)
        return _number_value(parsed.get("used"))
    except Exception as exc:
        logger.debug("usage credit snapshot unavailable: %s", exc)
        return None


def _begin_credit_snapshot(account_id: str, token: str) -> bool:
    if not account_id or account_id == "default" or not token:
        return False
    with _USAGE_LOCK:
        active = _USAGE_ACTIVE_ACCOUNTS.get(account_id, 0)
        if active:
            _USAGE_UNSAFE_ACCOUNTS.add(account_id)
        _USAGE_ACTIVE_ACCOUNTS[account_id] = active + 1
        # A delta is only attributable when this account has one request in
        # flight. Concurrent calls share the same upstream counter.
        return active == 0


def _end_credit_snapshot(account_id: str) -> None:
    if not account_id:
        return
    with _USAGE_LOCK:
        active = _USAGE_ACTIVE_ACCOUNTS.get(account_id, 0)
        if active <= 1:
            _USAGE_ACTIVE_ACCOUNTS.pop(account_id, None)
            _USAGE_UNSAFE_ACCOUNTS.discard(account_id)
        else:
            _USAGE_ACTIVE_ACCOUNTS[account_id] = active - 1


def _credit_snapshot_is_safe(account_id: str) -> bool:
    with _USAGE_LOCK:
        return account_id not in _USAGE_UNSAFE_ACCOUNTS


def _begin_active_chat(account_id: str) -> str:
    key = str(account_id or "").strip()
    if not key:
        return ""
    with _USAGE_LOCK:
        _ACTIVE_CHAT_ACCOUNTS[key] = _ACTIVE_CHAT_ACCOUNTS.get(key, 0) + 1
    return key


def _end_active_chat(account_id: str) -> None:
    key = str(account_id or "").strip()
    if not key:
        return
    with _USAGE_LOCK:
        active = _ACTIVE_CHAT_ACCOUNTS.get(key, 0)
        if active <= 1:
            _ACTIVE_CHAT_ACCOUNTS.pop(key, None)
        else:
            _ACTIVE_CHAT_ACCOUNTS[key] = active - 1


def _active_chat_account_ids() -> set[str]:
    with _USAGE_LOCK:
        return {aid for aid, count in _ACTIVE_CHAT_ACCOUNTS.items() if count > 0}


def _spawn_usage_task(
    coro,
    registry: set[asyncio.Task] | None = None,
) -> asyncio.Task:
    registry = registry if registry is not None else _USAGE_ENRICH_TASKS
    task = asyncio.create_task(coro)
    registry.add(task)

    def done(completed: asyncio.Task) -> None:
        registry.discard(completed)
        try:
            completed.result()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("usage enrichment failed: %s", exc)

    task.add_done_callback(done)
    return task


async def _cancel_usage_task(
    task: asyncio.Task | None,
    registry: set[asyncio.Task] | None = None,
) -> None:
    """Cancel and drain one background usage task without leaking exceptions."""
    if task is None:
        return
    try:
        if not task.done():
            task.cancel()
        await task
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        logger.debug("usage background task stopped with error: %s", exc)
    finally:
        if registry is not None:
            registry.discard(task)


async def _cancel_usage_tasks() -> None:
    """Cancel and await all usage enrichment/snapshot tasks during shutdown."""
    tasks = set(_USAGE_ENRICH_TASKS) | set(_USAGE_SNAPSHOT_TASKS)
    if not tasks:
        return
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    _USAGE_ENRICH_TASKS.difference_update(tasks)
    _USAGE_SNAPSHOT_TASKS.difference_update(tasks)


async def _enrich_usage_credits(
    request_id: str,
    account_id: str,
    token: str,
    before_task: asyncio.Task | None,
    *,
    usage_turn_id: str = "",
    credit_safe: bool = True,
) -> None:
    try:
        settle = _credit_settle_seconds()
        if settle:
            await asyncio.sleep(settle)
        if usage_turn_id and _session_usage_enabled():
            try:
                session_usage = await trae_client.fetch_session_usage(
                    usage_turn_id,
                    token,
                )
                credits = _number_value(session_usage.get("credits_consumed"))
                if credits is not None and credits >= 0:
                    await _cancel_usage_task(
                        before_task,
                        _USAGE_SNAPSHOT_TASKS,
                    )
                    before_task = None
                    _update_usage_record(
                        request_id,
                        credits_consumed=_credit_round(credits),
                        credits_source="session_usage",
                    )
                    return
            except Exception as exc:
                logger.debug("session usage enrichment unavailable: %s", exc)
        if not credit_safe or not _credit_snapshot_is_safe(account_id):
            return
        before = None
        if before_task is not None:
            try:
                before = await before_task
            except Exception:
                before = None
        after = await _fetch_used_credits(token)
        if before is None or after is None or after < before:
            return
        _update_usage_record(
            request_id,
            credits_consumed=_credit_round(after - before),
            credits_source="snapshot_delta",
            credits_before=_credit_round(before),
            credits_after=_credit_round(after),
        )
    finally:
        await _cancel_usage_task(before_task, _USAGE_SNAPSHOT_TASKS)
        _end_credit_snapshot(account_id)


def _usage_thinking_summary(options: Optional[Mapping[str, Any]]) -> Any:
    options = options or {}
    raw = options.get("thinking")
    if isinstance(raw, Mapping):
        out: dict[str, Any] = {}
        for key in ("type", "effort", "level", "budget_tokens", "budgetTokens"):
            if raw.get(key) not in (None, ""):
                out[key] = raw.get(key)
        if raw.get("enabled") is not None:
            out["enabled"] = bool(raw.get("enabled"))
        return out or None
    if raw in (None, ""):
        return None
    if isinstance(raw, bool):
        return {"enabled": raw}
    return {"value": str(raw)[:80]}


def _requested_max_mode(options: Optional[Mapping[str, Any]]) -> bool:
    options = options or {}
    requested: Optional[bool] = None
    for key in ("trae_max_mode", "max_mode"):
        if key in options:
            requested = _truthy(options.get(key))
            break
    if requested is None:
        try:
            requested = bool(auth.get_max_mode_settings().get("enabled"))
        except Exception:
            requested = False
    return bool(requested)


class _UsageTracker:
    def __init__(
        self,
        model: str,
        endpoint: str,
        stream: bool,
        options: Optional[Mapping[str, Any]] = None,
    ):
        self.request_id = "req-" + uuid_mod.uuid4().hex
        options = options or {}
        self.account_id = str(options.get("_account_id") or "")
        self.billing_id = str(options.get("_billing_id") or "")
        self.token = str(options.get("_auth_token") or "")
        if self.account_id and not self.token:
            # An explicitly bound account owns the lookup.  Never fill its
            # token from the mutable global auth state.
            record = auth.get_account_record(self.account_id)
            self.token = str(record.get("token") or "")
        token_identity = _account_id_from_token(self.token)
        if token_identity:
            # The JWT is the credential that the upstream actually bills. It
            # is authoritative over a stale UI-selected account id.
            if self.account_id and self.account_id != token_identity:
                logger.warning(
                    "usage account corrected from bound id=%s to token id=%s",
                    self.account_id,
                    token_identity,
                )
            self.account_id = token_identity
        if self.billing_id:
            # billing_id overrides account_id for usage records so the
            # deducted credits are attributed to the token owner.
            self.account_id = self.billing_id
        if not self.account_id or not self.token:
            fallback_account_id, fallback_token = _request_account_identity()
            self.account_id = self.account_id or fallback_account_id
            self.token = self.token or fallback_token
        self.model = model
        self.endpoint = endpoint
        self.stream = bool(stream)
        self.started = time.perf_counter()
        self.first_token_ms: int | float | None = None
        self.usage = _usage_values({})
        self.usage_turn_id = ""
        self.saw_usage = False
        self.status = "in_progress"
        self.truncated_suspect = False
        self.out_chars: int | None = None
        self.requested_model = str(options.get("_requested_model") or model)
        self.reasoning_effort_requested = reasoning_effort.requested_level(options) or ""
        self.reasoning_effort_applied = ""
        self.thinking = _usage_thinking_summary(options)
        self.max_mode_requested = _requested_max_mode(options)
        self.max_mode_applied = False
        self.max_context_tokens: int | None = None
        self.tools_requested = bool(
            options.get("tools")
            or options.get("tool_choice")
            or options.get("_tool_protocol_requested")
        )
        self.tool_used = False
        self.tool_calls_returned = False
        self.multimodal_switch: dict[str, Any] | None = None
        self._finished = False
        self._credit_snapshot_started = bool(
            self.account_id and self.account_id != "default" and self.token
        )
        self._credit_safe = _begin_credit_snapshot(self.account_id, self.token)
        self._before_task = (
            _spawn_usage_task(
                _fetch_used_credits(self.token),
                _USAGE_SNAPSHOT_TASKS,
            )
            if self._credit_safe
            else None
        )
        self._active_account_id = _begin_active_chat(
            str(options.get("_account_id") or "").strip() or self.account_id
        )

    def update(self, usage: Any) -> None:
        self.saw_usage = True
        values = _usage_values(usage)
        # Upstream streams may send cumulative usage more than once. Keep the
        # latest complete token snapshot instead of creating duplicate records.
        # A later token-only frame must not erase explicit credit evidence
        # reported by an earlier frame.
        if values["total_tokens"] >= self.usage["total_tokens"]:
            explicit_credits = self.usage.get("credits_consumed")
            self.usage.update(values)
            if (
                values.get("credits_consumed") is None
                and explicit_credits is not None
            ):
                self.usage["credits_consumed"] = explicit_credits
        elif values.get("credits_consumed") is not None:
            self.usage["credits_consumed"] = values["credits_consumed"]

    def bind_usage_turn(self, usage_turn_id: Any) -> None:
        value = str(usage_turn_id or "").strip()
        if value and not self.usage_turn_id:
            self.usage_turn_id = value

    async def rebind(self, options: Optional[Mapping[str, Any]] = None) -> None:
        """Move billing/credit tracking to the account used by a retry.

        Remote account rotation can happen after the tracker has started its
        before-credit snapshot.  Cancel that snapshot and restart it for the
        new JWT so the eventual usage row and credit delta follow the account
        that actually handled the request.
        """
        options = options or {}
        token = str(options.get("_auth_token") or "").strip()
        account_id = str(options.get("_account_id") or "").strip()
        billing_id = str(options.get("_billing_id") or "").strip()
        token_identity = _account_id_from_token(token)
        if token_identity:
            billing_id = token_identity
            account_id = token_identity
        elif billing_id:
            account_id = billing_id
        if not account_id and token:
            account_id = _account_id_from_token(token) or str(auth.get_user_id() or "default")
        if not token and account_id:
            token = str((auth.get_account_record(account_id) or {}).get("token") or "").strip()
        if not account_id and not token:
            return
        if account_id == self.account_id and token == self.token:
            return

        old_account = self.account_id
        await _cancel_usage_task(self._before_task, _USAGE_SNAPSHOT_TASKS)
        self._before_task = None
        if self._credit_snapshot_started:
            _end_credit_snapshot(old_account)

        self.account_id = account_id or self.account_id
        self.billing_id = billing_id or self.account_id
        self.token = token or self.token
        self.usage_turn_id = ""
        next_active_account = (
            str(options.get("_account_id") or "").strip() or self.account_id
        )
        if next_active_account != self._active_account_id:
            _end_active_chat(self._active_account_id)
            self._active_account_id = _begin_active_chat(next_active_account)
        self._credit_snapshot_started = bool(
            self.account_id and self.account_id != "default" and self.token
        )
        self._credit_safe = _begin_credit_snapshot(self.account_id, self.token)
        if self._credit_safe:
            self._before_task = _spawn_usage_task(
                _fetch_used_credits(self.token),
                _USAGE_SNAPSHOT_TASKS,
            )

    async def finish(self, status: str | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        _end_active_chat(self._active_account_id)
        self._active_account_id = ""
        final_status = status or self.status or "completed"
        values = self.usage
        explicit_credits = values.get("credits_consumed")
        credits_source = (
            values.get("credits_source")
            or ("upstream" if explicit_credits is not None else "unknown")
        )
        _record_usage(
            self.account_id,
            self.model,
            values["prompt_tokens"],
            values["completion_tokens"],
            credits_consumed=explicit_credits,
            credits_source=credits_source,
            request_id=self.request_id,
            endpoint=self.endpoint,
            stream=self.stream,
            status=final_status,
            duration_ms=round((time.perf_counter() - self.started) * 1000, 1),
            ttfb_ms=self.first_token_ms,
            tokens_source="upstream" if self.saw_usage else "unknown",
            truncated_suspect=self.truncated_suspect,
            out_chars=self.out_chars,
            cached_tokens=int(values.get("cached_tokens") or 0),
            cache_write_tokens=int(values.get("cache_write_tokens") or 0),
            requested_model=self.requested_model,
            reasoning_effort_requested=self.reasoning_effort_requested,
            reasoning_effort_applied=self.reasoning_effort_applied,
            thinking=self.thinking,
            max_mode_requested=self.max_mode_requested,
            max_mode_applied=self.max_mode_applied,
            max_context_tokens=self.max_context_tokens,
            tools_requested=self.tools_requested,
            tool_used=self.tool_used,
            tool_calls_returned=self.tool_calls_returned,
            multimodal_switch=self.multimodal_switch,
        )
        if explicit_credits is not None:
            try:
                await _cancel_usage_task(self._before_task, _USAGE_SNAPSHOT_TASKS)
            finally:
                self._before_task = None
                if self._credit_snapshot_started:
                    _end_credit_snapshot(self.account_id)
        elif self.usage_turn_id or self._credit_safe:
            _spawn_usage_task(
                _enrich_usage_credits(
                    self.request_id,
                    self.account_id,
                    self.token,
                    self._before_task,
                    usage_turn_id=self.usage_turn_id,
                    credit_safe=self._credit_safe,
                )
            )
        else:
            try:
                await _cancel_usage_task(self._before_task, _USAGE_SNAPSHOT_TASKS)
            finally:
                self._before_task = None
                if self._credit_snapshot_started:
                    _end_credit_snapshot(self.account_id)

    async def begin(self) -> None:
        if self._before_task is not None:
            # Let the before-snapshot request start without delaying the first
            # model frame on the result of a separate billing endpoint.
            await asyncio.sleep(0)


def _track_usage_from_result(result: dict, model: str) -> None:
    """Pass non-stream usage to the request tracker, or keep legacy fallback."""
    usage = result.get("usage") or {}
    tracker = _USAGE_TRACKER.get()
    if tracker is not None:
        tracker.update(usage)
        return
    values = _usage_values(usage)
    account_id, _ = _request_account_identity()
    _record_usage(
        account_id,
        model,
        values["prompt_tokens"],
        values["completion_tokens"],
        credits_consumed=values.get("credits_consumed"),
        credits_source=values.get("credits_source")
        or ("upstream" if values.get("credits_consumed") is not None else "unknown"),
    )


def _track_usage_from_chunk(chunk: str, model: str) -> None:
    """Pass SSE usage to the request tracker without duplicating rows."""
    if not chunk.startswith("data: "):
        return
    try:
        data = json.loads(chunk[len("data: "):].strip())
    except Exception:
        return
    usage = data.get("usage")
    if not usage:
        return
    tracker = _USAGE_TRACKER.get()
    if tracker is not None:
        tracker.update(usage)
        return
    values = _usage_values(usage)
    account_id, _ = _request_account_identity()
    _record_usage(
        account_id,
        model,
        values["prompt_tokens"],
        values["completion_tokens"],
        credits_consumed=values.get("credits_consumed"),
        credits_source=values.get("credits_source")
        or ("upstream" if values.get("credits_consumed") is not None else "unknown"),
    )


def _bind_usage_turn(usage_turn_id: Any) -> None:
    tracker = _USAGE_TRACKER.get()
    if tracker is not None:
        tracker.bind_usage_turn(usage_turn_id)


def _bind_usage_turn_from_metadata(metadata: Any) -> None:
    if isinstance(metadata, Mapping):
        _bind_usage_turn(metadata.get("usage_turn_id"))


def _chunk_marks_terminal(chunk: Any) -> bool:
    """Whether an SSE chunk proves the response reached its end.

    Chat Completions ends with ``data: [DONE]``; the Responses translation
    ends with a ``response.completed``/``response.incomplete`` event.  Both
    mean the upstream finished and billed the turn even if the API client
    disconnects a moment later.
    """
    if isinstance(chunk, (bytes, bytearray)):
        try:
            text = bytes(chunk).decode("utf-8", errors="replace")
        except Exception:
            text = ""
    elif isinstance(chunk, str):
        text = chunk
    else:
        text = str(chunk)
    return (
        "data: [DONE]" in text
        or "event: response.completed" in text
        or "event: response.incomplete" in text
    )


async def _tracked_stream(source, tracker: _UsageTracker):
    context_token = _USAGE_TRACKER.set(tracker)
    status = "completed"
    saw_terminal = False
    try:
        await tracker.begin()
        async for chunk in source:
            if tracker.first_token_ms is None:
                tracker.first_token_ms = round(
                    (time.perf_counter() - tracker.started) * 1000, 1
                )
            if not saw_terminal and _chunk_marks_terminal(chunk):
                saw_terminal = True
            yield chunk
    except asyncio.CancelledError:
        status = "completed" if saw_terminal else "cancelled"
        raise
    except GeneratorExit:
        status = "completed" if saw_terminal else "cancelled"
        raise
    except Exception:
        status = "error"
        raise
    finally:
        _USAGE_TRACKER.reset(context_token)
        await tracker.finish(status)


async def _tracked_dispatch(
    messages: list[dict],
    model: str,
    options: dict,
    tracker: _UsageTracker,
):
    context_token = _USAGE_TRACKER.set(tracker)
    status = "completed"
    try:
        await tracker.begin()
        response = await _dispatch_chat(messages, model, False, options)
        if getattr(response, "status_code", 200) >= 400:
            status = "error"
        return response
    except Exception:
        status = "error"
        raise
    finally:
        _USAGE_TRACKER.reset(context_token)
        await tracker.finish(status)


async def run_cli_chat(messages, model, stream: bool, options: Optional[dict] = None):
    """本地 Trae CLI 子进程上游。"""
    event_iter = cli_client.stream_cli_chat(messages, model, options=options)
    translation_options = _tool_translation_options(options, messages)
    if not stream:
        result = await collect_nonstream_cli(event_iter, model, **translation_options)
        _track_usage_from_result(result, model)
        return JSONResponse(content=result)

    first, rest = await _peek_async(event_iter)
    if first is None:
        async def empty_gen():
            async for chunk in translate_cli_stream(
                _empty_cli_events(), model, FORWARD_USAGE, **translation_options
            ):
                yield chunk
        return StreamingResponse(empty_gen(), media_type="text/event-stream", headers=_sse_headers())
    if first.type == "error":
        raise RuntimeError(first.error or "Trae CLI failed before output")

    async def gen():
        async def chain():
            yield first
            async for item in rest:
                yield item
        async for chunk in translate_cli_stream(
            chain(), model, FORWARD_USAGE, **translation_options
        ):
            _track_usage_from_chunk(chunk, model)
            yield chunk

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_sse_headers())


async def run_web_session(messages, model, stream: bool, options: Optional[dict] = None):
    """OmniRoute 风格网页版 remote 会话，带账号并发槽和空闲回收。"""
    options = dict(options or {})
    token = str(options.get("_auth_token") or "").strip()
    account_id = str(options.get("_account_id") or "").strip()
    record = auth.get_account_record(account_id) if account_id else {}
    if not token and account_id:
        token = str((record or {}).get("token") or "").strip()
    if not token and not account_id:
        token = str(auth.get_token() or "").strip()
    token_identity = _account_id_from_token(token)
    if token_identity:
        account_id = token_identity
    if not account_id:
        account_id = str(auth.get_user_id() or token[:16] or "default")
    if not token:
        token = str((auth.get_account_record(account_id) or {}).get("token") or "").strip()
    if not token:
        raise RuntimeError("No Cloud-IDE-JWT token available")
    await trae_client.acquire_web_slot(account_id, timeout=float(os.environ.get("TRAE_WEB_SLOT_TIMEOUT", "60")))
    client = httpx.AsyncClient(timeout=60)
    session_id = ""
    translation_options = _tool_translation_options(options, messages)
    bound_options = {**options, "_auth_token": token, "_account_id": account_id}
    provider_specific = bound_options.get("provider_specific")
    if provider_specific is None and "providerSpecificData" in bound_options:
        provider_specific = bound_options.get("providerSpecificData")
    if not isinstance(provider_specific, Mapping):
        provider_specific = (record or {}).get("provider_specific") or (
            record or {}
        ).get("providerSpecificData")
    bound_options["provider_specific"] = (
        dict(provider_specific) if isinstance(provider_specific, Mapping) else {}
    )
    try:
        session_id, message_id = await trae_client.create_web_session(
            client,
            model,
            messages,
            options=bound_options,
        )
        _bind_usage_turn(message_id)
        trae_client.register_web_lease(
            account_id,
            session_id,
            message_id,
            client,
            token=token,
            provider_specific=bound_options.get("provider_specific"),
        )
        event_iter = trae_client.stream_web_events(
            client, session_id, message_id, options=bound_options
        )
        if stream:
            async def gen():
                try:
                    async for chunk in translate_web_events(
                        event_iter, model, FORWARD_USAGE, **translation_options
                    ):
                        _track_usage_from_chunk(chunk, model)
                        yield chunk
                finally:
                    # Actively interrupt the upstream session so it stops
                    # occupying a running slot, then close local resources.
                    await trae_client.stop_web_session(
                        client, session_id, message_id, options=bound_options
                    )
                    await client.aclose()
                    if trae_client.unregister_web_lease(session_id):
                        trae_client.release_web_slot(account_id)
            return StreamingResponse(
                gen(),
                media_type="text/event-stream",
                headers=_sse_headers(),
            )
        try:
            result = await collect_nonstream_web(
                event_iter, model, **translation_options
            )
            _track_usage_from_result(result, model)
            return JSONResponse(content=result)
        finally:
            await trae_client.stop_web_session(
                client, session_id, message_id, options=bound_options
            )
            await client.aclose()
            if trae_client.unregister_web_lease(session_id):
                trae_client.release_web_slot(account_id)
    except Exception:
        if session_id:
            try:
                await trae_client.stop_web_session(
                    client, session_id, message_id, options=bound_options
                )
            except Exception:
                pass
        await client.aclose()
        if session_id:
            if trae_client.unregister_web_lease(session_id):
                trae_client.release_web_slot(account_id)
        else:
            trae_client.release_web_slot(account_id)
        raise


async def run_ide_chat(messages, model, stream: bool, options: Optional[dict] = None):
    """trae2api 风格 IDE chat，流式响应消费完成后关闭 response 和 client。"""
    ide_resp = await trae_client.send_chat_request(messages, model, stream, options=options)
    response = ide_resp.response
    translation_options = _tool_translation_options(options, messages)
    upstream_metadata: dict[str, Any] = {}
    if stream:
        async def gen():
            try:
                async for chunk in translate_ide_stream(
                    response,
                    model,
                    FORWARD_USAGE,
                    upstream_metadata=upstream_metadata,
                    **translation_options,
                ):
                    _bind_usage_turn_from_metadata(upstream_metadata)
                    _track_usage_from_chunk(chunk, model)
                    yield chunk
            finally:
                _bind_usage_turn_from_metadata(upstream_metadata)
                ide_resp.close()
        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )
    try:
        result = await collect_nonstream_ide(
            response,
            model,
            upstream_metadata=upstream_metadata,
            **translation_options,
        )
        _bind_usage_turn_from_metadata(upstream_metadata)
        _track_usage_from_result(result, model)
        return JSONResponse(content=result)
    finally:
        _bind_usage_turn_from_metadata(upstream_metadata)
        ide_resp.close()


async def run_traework_native_chat(
    messages, model, stream: bool, options: Optional[dict] = None
):
    """TraeWork native AHA bridge backed by an external Windows helper.

    The helper owns ai_agent.dll and sscronet.dll and returns the native SSE
    event stream. Linux deployments receive a clear 502 instead of attempting
    to load a Windows PE DLL.
    """

    native_resp = await traework_native_bridge.send_native_chat_request(
        messages,
        model,
        stream=stream,
        options=options,
    )
    translation_options = _tool_translation_options(options, messages)
    upstream_metadata: dict[str, Any] = {}
    if stream:
        async def gen():
            try:
                async for chunk in translate_ide_stream(
                    native_resp.response,
                    model,
                    FORWARD_USAGE,
                    upstream_metadata=upstream_metadata,
                    **translation_options,
                ):
                    _bind_usage_turn_from_metadata(upstream_metadata)
                    _track_usage_from_chunk(chunk, model)
                    yield chunk
            finally:
                _bind_usage_turn_from_metadata(upstream_metadata)
                native_resp.close()

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )
    try:
        result = await collect_nonstream_ide(
            native_resp.response,
            model,
            upstream_metadata=upstream_metadata,
            **translation_options,
        )
        _bind_usage_turn_from_metadata(upstream_metadata)
        _track_usage_from_result(result, model)
        return JSONResponse(content=result)
    finally:
        _bind_usage_turn_from_metadata(upstream_metadata)
        native_resp.close()


async def run_raw_chat(messages, model, stream: bool, options: Optional[dict] = None):
    """直连 Trae 原生 chat 协议，响应暂复用 IDE SSE 翻译器。"""
    logger.info(
        "raw send start id=%s model=%s messages=%d last_chars=%d",
        str((options or {}).get("_relay_request_id") or ""),
        model,
        len(messages),
        len(str(messages[-1].get("content") or "")) if messages else 0,
    )
    raw_resp = await raw_client.send_raw_chat_request(messages, model, options)
    logger.info(
        "raw send ok id=%s status=%s",
        str((options or {}).get("_relay_request_id") or ""),
        getattr(raw_resp.response, "status_code", 0),
    )
    _capture_chat_session_auth(
        str((options or {}).get("session_id") or ""),
        str(getattr(raw_resp, "auth_token", "") or ""),
    )
    translation_options = _tool_translation_options(options, messages)
    upstream_metadata: dict[str, Any] = {}
    if stream:
        async def gen():
            current = raw_resp
            request_id = str((options or {}).get("_relay_request_id") or "")
            started_at = time.monotonic()
            chunk_count = 0
            tool_chunk_count = 0
            saw_done = False
            stream_status = "running"
            try:
                retry_options = dict(options or {})
                for attempt in range(2):
                    try:
                        async for chunk in translate_ide_stream(
                            current.response,
                            model,
                            FORWARD_USAGE,
                            fail_on_empty=True,
                            require_terminal=False,
                            upstream_metadata=upstream_metadata,
                            **translation_options,
                        ):
                            _bind_usage_turn_from_metadata(upstream_metadata)
                            chunk_count += 1
                            if '"tool_calls"' in chunk:
                                tool_chunk_count += 1
                            if "data: [DONE]" in chunk:
                                saw_done = True
                                stream_status = "completed"
                            _track_usage_from_chunk(chunk, model)
                            yield chunk
                        stream_status = "completed"
                        return
                    except RepeatedCompletedToolResponse as exc:
                        if exc.usage is not None:
                            _track_usage_from_result({"usage": exc.usage}, model)
                        logger.warning(
                            "raw upstream repeated an already completed tool call; "
                            "automatic replay is disabled to avoid a second billed turn"
                        )
                        raise RuntimeError(str(exc)) from exc
                    except EmptyUpstreamResponse as exc:
                        _bind_usage_turn_from_metadata(upstream_metadata)
                        if exc.usage is not None:
                            _track_usage_from_result({"usage": exc.usage}, model)
                        if attempt or not exc.retryable:
                            logger.warning(
                                "raw upstream response is not safe to retry "
                                "attempt=%d observed_model_event=%s",
                                attempt + 1,
                                exc.observed_model_event,
                            )
                            raise
                        logger.warning(
                            "raw upstream ended before any model event; retrying once"
                        )
                        retry_options = dict(options or {})
                    finally:
                        _bind_usage_turn_from_metadata(upstream_metadata)
                        current.close()

                    try:
                        current = await raw_client.send_raw_chat_request(
                            messages, model, retry_options
                        )
                        _capture_chat_session_auth(
                            str((options or {}).get("session_id") or ""),
                            str(getattr(current, "auth_token", "") or ""),
                        )
                    except Exception as exc:
                        logger.warning("raw empty-response retry failed: %s", exc)
                        stream_status = "empty_retry_failed"
                        raise
            except asyncio.CancelledError:
                stream_status = "client_cancelled"
                raise
            except GeneratorExit:
                stream_status = "client_closed" if not saw_done else "completed"
                raise
            except Exception:
                stream_status = "error"
                raise
            finally:
                logger.info(
                    "raw stream closed id=%s status=%s chunks=%d tool_chunks=%d done=%s elapsed_ms=%d",
                    request_id,
                    stream_status,
                    chunk_count,
                    tool_chunk_count,
                    saw_done,
                    int((time.monotonic() - started_at) * 1000),
                )
        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )

    current = raw_resp
    retry_options = dict(options or {})
    for attempt in range(2):
        try:
            result = await collect_nonstream_ide(
                current.response,
                model,
                fail_on_empty=True,
                require_terminal=False,
                upstream_metadata=upstream_metadata,
                **translation_options,
            )
            _bind_usage_turn_from_metadata(upstream_metadata)
            _track_usage_from_result(result, model)
            return JSONResponse(content=result)
        except RepeatedCompletedToolResponse as exc:
            _bind_usage_turn_from_metadata(upstream_metadata)
            if exc.usage is not None:
                _track_usage_from_result({"usage": exc.usage}, model)
            logger.warning(
                "raw upstream repeated an already completed tool call; "
                "automatic replay is disabled to avoid a second billed turn"
            )
            raise RuntimeError(str(exc)) from exc
        except EmptyUpstreamResponse as exc:
            _bind_usage_turn_from_metadata(upstream_metadata)
            if exc.usage is not None:
                _track_usage_from_result({"usage": exc.usage}, model)
            if attempt or not exc.retryable:
                logger.warning(
                    "raw upstream response is not safe to retry "
                    "attempt=%d observed_model_event=%s",
                    attempt + 1,
                    exc.observed_model_event,
                )
                raise
            logger.warning(
                "raw upstream ended before any model event; retrying once"
            )
            retry_options = dict(options or {})
        finally:
            _bind_usage_turn_from_metadata(upstream_metadata)
            current.close()
        try:
            current = await raw_client.send_raw_chat_request(
                messages, model, retry_options
            )
            _capture_chat_session_auth(
                str((options or {}).get("session_id") or ""),
                str(getattr(current, "auth_token", "") or ""),
            )
        except Exception as exc:
            logger.warning("raw empty-response retry failed: %s", exc)
            raise

    raise RuntimeError("raw empty-response retry ended unexpectedly")


def _openai_error(status: int, message: str, error_type: str, param: Optional[str] = None) -> JSONResponse:
    body = {"error": {"message": message, "type": error_type}}
    if param:
        body["error"]["param"] = param
    return JSONResponse(body, status_code=status)


def _retry_account_key(options: Optional[Mapping[str, Any]], fallback_index: int) -> str:
    options = options or {}
    token = str(options.get("_auth_token") or "")
    token_identity = _account_id_from_token(token)
    if token_identity:
        # The JWT owner is the account Trae actually bills. Two stale account
        # rows that reference the same JWT must not receive this request twice.
        return token_identity
    if token:
        return "token:" + hashlib.sha256(token.encode("utf-8")).hexdigest()
    account_id = str(
        options.get("_account_id")
        or options.get("_billing_id")
        or auth.get_user_id()
        or ""
    )
    if account_id:
        return account_id
    return f"attempt-{fallback_index}"


def _polling_retry_limit(options: Optional[Mapping[str, Any]]) -> int:
    """Count usable polling accounts without granting an extra retry."""

    account_ids: set[str] = set()
    anonymous_accounts = 0
    for account in auth.list_accounts():
        if isinstance(account, Mapping):
            if account.get("is_valid") is False:
                continue
            account_id = str(account.get("id") or "")
            if account_id:
                account_ids.add(account_id)
            else:
                anonymous_accounts += 1
        else:
            anonymous_accounts += 1
    bound_account = str((options or {}).get("_account_id") or "")
    if bound_account:
        account_ids.add(bound_account)
    return max(1, len(account_ids) + anonymous_accounts)


def _next_retry_account_snapshot(
    attempted_accounts: set[str], max_rotations: int
) -> tuple[str, dict] | None:
    """Pick an available account that has not already received this request."""

    excluded_ids = set(trae_solo.cooling_account_ids())
    for rotation_index in range(max(1, max_rotations)):
        account_id, record = auth.select_account(exclude_ids=excluded_ids)
        safe_record = dict(record) if isinstance(record, Mapping) else {}
        if not account_id and not safe_record:
            return None
        candidate_options = {
            "_account_id": str(account_id or ""),
            "_auth_token": str(safe_record.get("token") or ""),
        }
        account_key = _retry_account_key(candidate_options, rotation_index)
        if account_key not in attempted_accounts:
            return str(account_id or ""), safe_record
        if account_id:
            excluded_ids.add(str(account_id))
        else:
            break
    return None


async def _run_web_with_retry(
    messages,
    model,
    stream: bool,
    options: Optional[dict] = None,
    *,
    tracker: Optional[_UsageTracker] = None,
):
    """web 上游 429 并发限制时轮询切换账号重试。"""
    tracker = tracker or _USAGE_TRACKER.get()
    if auth.get_polling_status().get("enabled"):
        attempts = _polling_retry_limit(options)
        attempted_accounts: set[str] = set()
        for attempt_index in range(attempts):
            account_key = _retry_account_key(options, attempt_index)
            if account_key in attempted_accounts:
                break
            attempted_accounts.add(account_key)
            try:
                return await run_web_session(messages, model, stream, options)
            except RuntimeError as e:
                err = str(e)
                if "solo_agent_parallel_limit" in err or "429" in err:
                    if attempt_index + 1 >= attempts:
                        break
                    logger.warning("web 429 parallel limit, rotating account: %s", err)
                    next_snapshot = _next_retry_account_snapshot(
                        attempted_accounts, attempts
                    )
                    if next_snapshot is None:
                        break
                    # Rebind options from the newly rotated account so the
                    # retry uses the correct token and billing identity.
                    account_id, record = next_snapshot
                    token = str(record.get("token") or "")
                    billing_id = _account_id_from_token(token) or account_id
                    provider_specific = (
                        record.get("provider_specific")
                        or record.get("providerSpecificData")
                        or {}
                    )
                    options = dict(options or {})
                    options["_account_id"] = account_id
                    options["_billing_id"] = billing_id
                    options["_auth_token"] = token
                    options["_auth_user_id"] = billing_id
                    if isinstance(provider_specific, Mapping):
                        options["provider_specific"] = dict(provider_specific)
                    if tracker is not None:
                        await tracker.rebind(options)
                    _rebind_chat_session_account(
                        str(options.get("session_id") or options.get("sessionId") or ""),
                        account_id,
                        billing_id,
                        token,
                        provider_specific,
                    )
                    continue
                raise
        raise RuntimeError("All web accounts busy: Trae parallel limit reached")
    return await run_web_session(messages, model, stream, options)


def _attach_solo_credit_estimate(usage: Any, model: str) -> None:
    """Attach an estimated credit cost to a SOLO usage snapshot.

    The SOLO chat stream reports tokens only, so the cost is derived from the
    catalog rate (credits per 1K total tokens) and explicitly labelled as
    estimated; the usage table shows it with a tilde.
    """
    if not isinstance(usage, dict) or usage.get("credits_consumed") is not None:
        return
    rate = trae_solo.model_credit_rate(model)
    if rate is None:
        return
    total = usage.get("total_tokens") or 0
    usage["credits_consumed"] = round(rate * float(total) / 1000.0, 4)
    usage["credits_source"] = "estimated"


# Direct-to-gateway captures (bypassing this relay) show the real failure mode
# for long answers: the model stops mid-sentence while the stream still closes
# with a clean ``finish_reason=stop``, and the billed completion_tokens match
# the delivered text (1.69 visible chars/token on Chinese, i.e. nothing is
# withheld server-side). The signature is therefore the *ending*, not a
# token/character mismatch: a finished answer ends on sentence punctuation or a
# closing delimiter, a cut-off one ends on a word.
_SOLO_TAIL_MIN_TEXT_CHARS = 200
# Acceptable final characters: sentence punctuation, closing brackets/quotes,
# and code-ish closers. A tail inside a fenced code block normally ends on one
# of these, so code answers do not trip the check.
_ANSWER_END_CHARS = set("。！？!?…；;」』）)】”\"'`]}》>|")
# A markdown list item or heading is a legitimate punctuation-free ending.
_ANSWER_STRUCTURAL_LINE_RE = re.compile(r"^(?:[-*+]\s|\d+[.)]\s|#{1,6}\s)")
# A line consisting only of dashes is an unterminated em-dash opener: Chinese
# prose continues after ``——``. Observed on a live cut that stopped right after
# the closing line had started.
_ANSWER_DASH_ONLY_RE = re.compile(r"^[—–]+$")
_ANSWER_WORD_TAIL_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]$")


def _solo_answer_looks_cut(tail: str) -> bool:
    """True when a long answer ends mid-word instead of on punctuation.

    Every observed cut-off ends on a word character (``…扮演愈发关键``,
    ``…持续校准中向前``) or on a bare dash run where the closing line was
    abandoned; complete answers end on a terminator.
    """
    stripped = tail.rstrip()
    if not stripped:
        return False
    last = stripped[-1]
    if last in _ANSWER_END_CHARS:
        return False
    last_line = stripped.rsplit("\n", 1)[-1].strip()
    if _ANSWER_STRUCTURAL_LINE_RE.match(last_line):
        return False
    if _ANSWER_DASH_ONLY_RE.match(last_line):
        return True
    return bool(_ANSWER_WORD_TAIL_RE.search(last))


def _flag_solo_truncation(
    request_id: str,
    model: str,
    usage: Any,
    text_chars: int,
    reasoning_chars: int,
    *,
    tail: str = "",
    has_tool_calls: bool = False,
    finish_reason: str = "",
    stream: bool = True,
) -> None:
    """Record visible output size and mark a mid-sentence ending.

    Tool-calling turns legitimately carry almost no prose (the answer is the
    call itself), so they are never candidates; a natural ``stop`` is required
    so an explicit ``length`` stop is not double-reported.
    """
    tracker = _USAGE_TRACKER.get()
    if tracker is not None:
        tracker.out_chars = text_chars
    if has_tool_calls or text_chars < _SOLO_TAIL_MIN_TEXT_CHARS:
        return
    if finish_reason and finish_reason != "stop":
        return
    if not _solo_answer_looks_cut(tail):
        return
    logger.warning(
        "solo stream ends mid-sentence id=%s model=%s stream=%s "
        "completion_tokens=%s text_chars=%d reasoning_chars=%d tail=%r",
        request_id,
        model,
        stream,
        (usage or {}).get("completion_tokens"),
        text_chars,
        reasoning_chars,
        tail[-60:],
    )
    if tracker is not None:
        tracker.truncated_suspect = True


def _solo_access_rejected(exc: BaseException) -> bool:
    """True when an agent-v3 upstream failure is a gateway access refusal."""
    return "access_rejected" in str(exc) or "[U002]" in str(exc)


def _solo_legacy_chat() -> bool:
    """True when the operator explicitly opts back into llm_utils_chat."""
    return os.environ.get("TRAE_SOLO_LEGACY_CHAT", "").strip().lower() in ("1", "true", "yes", "on")


async def _solo_event_stream(
    client,
    token: str,
    user_id: str,
    body: Mapping[str, Any],
    body_v3: Mapping[str, Any],
    account_id: str,
    request_id: str,
    model: str,
):
    """Yield SOLO events from agent-v3, falling back to llm_utils_chat on demand.

    ``llm_utils_chat`` answers HTTP 403 ``{"code":4011,"message":
    "access_rejected [U002]"}`` at the gateway for every turn since
    2026-12-26; the desktop client uses ``create_agent_task`` (agent-v3)
    instead.  agent-v3 is therefore the default; ``TRAE_SOLO_LEGACY_CHAT=1``
    restores the old endpoint first, and an access_rejected refusal there
    still switches to agent-v3.
    """
    if _solo_legacy_chat():
        first = True
        try:
            async for item in trae_solo.stream_events(client, token, user_id, body, account_id):
                first = False
                yield item
        except trae_solo.SoloUpstreamError as exc:
            if not first or not _solo_access_rejected(exc):
                raise
            if account_id:
                fresh = str((auth.get_account_record(account_id) or {}).get("token") or "").strip()
                if fresh:
                    token = fresh
            logger.warning(
                "solo llm_utils_chat rejected (%s); switching to agent-v3 id=%s model=%s",
                str(exc)[:120],
                request_id,
                model,
            )
            async for item in trae_agent_v3.stream_events(client, token, user_id, body_v3, account_id):
                yield item
        return
    async for item in _agent_v3_events(client, token, user_id, body_v3, account_id, request_id, model):
        yield item


async def _agent_v3_events(
    client,
    token: str,
    user_id: str,
    body_v3: Mapping[str, Any],
    account_id: str,
    request_id: str,
    model: str,
):
    """Yield agent-v3 events, refreshing an expired token once on 401/1001."""
    try:
        async for item in trae_agent_v3.stream_events(client, token, user_id, body_v3, account_id):
            yield item
        return
    except trae_agent_v3.AgentV3UpstreamError as exc:
        if exc.http_status != 401 or not account_id:
            raise
        if not await auth.refresh_account(account_id):
            raise
        fresh = str((auth.get_account_record(account_id) or {}).get("token") or "").strip()
        if not fresh:
            raise
        logger.warning(
            "solo agent-v3 401 for %s; token refreshed, retrying once id=%s",
            account_id,
            request_id,
        )
    async for item in trae_agent_v3.stream_events(client, fresh, user_id, body_v3, account_id):
        yield item


def _solo_max_profile(
    model: str, descriptor: Optional[Mapping[str, Any]], options: Optional[Mapping[str, Any]]
) -> dict[str, Any]:
    """Return the live 1M Max profile when Max mode is requested/allowed."""
    if not isinstance(descriptor, Mapping):
        return {}
    options = options or {}
    requested: Optional[bool] = None
    for key in ("trae_max_mode", "max_mode"):
        if key in options:
            requested = _truthy(options.get(key))
            break
    settings = auth.get_max_mode_settings()
    if requested is None:
        requested = bool(settings.get("enabled"))
    if not requested:
        return {}
    allowed = str(settings.get("models") or "").strip()
    if allowed:
        names = {item.strip().lower() for item in allowed.split(",") if item.strip()}
        if str(model or "").strip().lower() not in names:
            return {}
    return descriptor_max_profile(descriptor)


async def _solo_next_risk_options(
    options: Optional[Mapping[str, Any]], account_id: str
) -> Optional[dict[str, Any]]:
    """Pick one alternate non-cooling account after a risk-control rejection."""
    next_options = dict(options or {})
    excluded = set(trae_solo.cooling_account_ids()) | {str(account_id or "")}
    try:
        new_account_id, record = auth.select_account(exclude_ids=excluded)
    except Exception:
        return None
    record = dict(record or {})
    if not new_account_id or new_account_id == account_id:
        return None
    if new_account_id in trae_solo.cooling_account_ids():
        return None
    token = str(record.get("token") or "").strip()
    if not token:
        return None
    billing_id = _account_id_from_token(token) or new_account_id
    provider_specific = (
        record.get("provider_specific") or record.get("providerSpecificData") or {}
    )
    next_options.update(
        {
            "_account_id": new_account_id,
            "_billing_id": billing_id,
            "_auth_user_id": billing_id,
            "_auth_token": token,
            "provider_specific": (
                dict(provider_specific)
                if isinstance(provider_specific, Mapping)
                else {}
            ),
            "_solo_risk_retried": True,
        }
    )
    tracker = _USAGE_TRACKER.get()
    if tracker is not None:
        try:
            await tracker.rebind(next_options)
        except Exception:
            pass
    _rebind_chat_session_account(
        str(next_options.get("session_id") or next_options.get("sessionId") or ""),
        new_account_id,
        billing_id,
        token,
        next_options.get("provider_specific") or {},
    )
    return next_options


async def run_solo_chat(messages, model, stream: bool, options: Optional[dict] = None):
    """SOLO ``llm_utils_chat`` channel: native tools and structured tool_calls.

    The upstream accepts OpenAI tool schemas directly and streams tool calls as
    structured ``event:output.tool_calls`` fragments, so this path never uses the
    text prompt bridge.  One account is bounded by a concurrency gate and a
    failed turn is never replayed automatically (replays would double-bill).
    """
    options = dict(options or {})
    request_id = str(options.get("_relay_request_id") or "")
    account_id = str(options.get("_account_id") or "").strip()
    token = str(options.get("_auth_token") or "").strip()
    if not token and account_id:
        token = str((auth.get_account_record(account_id) or {}).get("token") or "").strip()
    if not token and not account_id:
        token = str(auth.get_token() or "").strip()
    token_identity = _account_id_from_token(token)
    if token_identity:
        account_id = token_identity
    if not account_id:
        account_id = str(auth.get_user_id() or token[:16] or "default")
    record = auth.get_account_record(account_id) if account_id else {}
    if not token:
        token = str(record.get("token") or "").strip()
    if account_id and record and not auth._record_model_enabled(record):
        excluded = set(trae_solo.cooling_account_ids()) | {str(account_id)}
        try:
            alt_id, alt_record = auth.select_account(exclude_ids=excluded)
            alt_record = dict(alt_record or {})
            if (
                alt_id
                and alt_record.get("token")
                and auth._record_model_enabled(alt_record)
            ):
                account_id = str(alt_id)
                record = alt_record
                token = str(alt_record.get("token") or "").strip()
                alt_billing = _account_id_from_token(token) or account_id
                _rebind_chat_session_account(
                    str(options.get("session_id") or options.get("sessionId") or ""),
                    account_id,
                    alt_billing,
                    token,
                    alt_record.get("provider_specific") or {},
                )
                options["_account_id"] = account_id
                options["_billing_id"] = alt_billing
                options["_auth_user_id"] = alt_billing
                options["_auth_token"] = token
                alt_psd = (
                    alt_record.get("provider_specific")
                    or alt_record.get("providerSpecificData")
                    or {}
                )
                if isinstance(alt_psd, Mapping):
                    options["provider_specific"] = dict(alt_psd)
                tracker = _USAGE_TRACKER.get()
                if tracker is not None:
                    try:
                        await tracker.rebind(options)
                    except Exception:
                        pass
            else:
                raise RuntimeError(
                    f"account {account_id} is disabled for model requests"
                )
        except RuntimeError:
            raise
        except Exception:
            raise RuntimeError(
                f"account {account_id} is disabled for model requests"
            )
    if not token:
        raise RuntimeError("No Cloud-IDE-JWT token available")
    user_id = str(record.get("user_id") or account_id or "")
    # The gateway is case-sensitive about model ids; map whatever the caller
    # sent onto the catalog's exact spelling.
    model = trae_solo.canonical_model(model)
    descriptor = trae_solo.descriptor_for_model(model)
    _effort_model, effort_level = reasoning_effort.apply_reasoning_effort(
        descriptor, options
    )
    requested_effort = reasoning_effort.requested_level(options)
    if requested_effort:
        if effort_level:
            logger.info(
                "reasoning effort id=%s model=%s requested=%s applied=%s",
                request_id,
                model,
                requested_effort,
                effort_level,
            )
        else:
            logger.info(
                "reasoning effort ignored id=%s model=%s requested=%s "
                "(model does not advertise support_thinking)",
                request_id,
                model,
                requested_effort,
            )
    max_profile = _solo_max_profile(model, descriptor, options)
    raw_model_name = ""
    if max_profile:
        raw_model_name = str(max_profile.get("model_name") or f"{model}__max")
        logger.info(
            "solo max mode applied id=%s model=%s raw_model=%s context=%s",
            request_id,
            model,
            raw_model_name,
            max_profile.get("context"),
        )
    tracker = _USAGE_TRACKER.get()
    if tracker is not None:
        tracker.requested_model = tracker.requested_model or model
        tracker.reasoning_effort_requested = requested_effort or ""
        tracker.reasoning_effort_applied = effort_level or ""
        tracker.max_mode_applied = bool(max_profile)
        tracker.max_context_tokens = (
            int(max_profile.get("context") or 0) if max_profile else None
        )
        tracker.tools_requested = _tool_protocol_requested(options, messages)
    body = trae_solo.build_solo_body(
        messages,
        model,
        tools=options.get("tools"),
        tool_choice=options.get("tool_choice"),
        max_tokens=options.get("max_tokens") or options.get("max_completion_tokens"),
        session_id=str(options.get("session_id") or options.get("sessionId") or ""),
        reasoning_effort_level=effort_level,
        raw_model_name=raw_model_name,
    )
    logger.info(
        "solo chat start id=%s account=%s model=%s messages=%d tools=%d history_tool_msgs=%d",
        request_id,
        account_id,
        model,
        len(messages or []),
        len(body.get("tools") or []),
        sum(1 for m in (messages or []) if isinstance(m, Mapping) and m.get("role") == "tool"),
    )
    # Two guards, one per purpose:
    #  - a per-account semaphore caps how many calls run at once (bursts look
    #    like automation otherwise); it is released through an idempotent
    #    closure called from every exit path, including the stream generator.
    #  - a cooldown table keeps an account on the bench after an upstream-side
    #    failure (see trae_solo._COOLDOWN_SECONDS).
    cooling, left, reason = await trae_solo.account_cooling(account_id)
    if cooling:
        raise RuntimeError(
            f"account {account_id} cooling down {int(left)}s ({reason})"
        )
    gate = await trae_solo.account_gate(account_id)
    await gate.acquire()
    client = httpx.AsyncClient(timeout=None)
    released = False

    async def release() -> None:
        # Idempotent: the streaming response outlives this function, so both
        # the generator's finally and the outer except may call it.  The HTTP
        # client must stay alive until the generator finishes consuming.
        nonlocal released
        if released:
            return
        released = True
        await client.aclose()
        gate.release()

    try:
        body_v3 = trae_agent_v3.build_task_body(
            messages,
            model,
            tools=options.get("tools"),
            max_tokens=options.get("max_tokens") or options.get("max_completion_tokens"),
            user_id=user_id,
            reasoning_effort_level=effort_level,
            raw_model_name=raw_model_name,
        )
        if stream:
            async def gen():
                prefix_id = make_id()
                accumulator = ToolCallAccumulator()
                usage = None
                final_reason = "stop"
                chunk_count = 0
                tool_chunk_count = 0
                text_chars = 0
                reasoning_chars = 0
                tail_buffer: list[str] = []
                tail_chars = 0
                started_at = time.monotonic()
                stream_status = "running"
                try:
                    yield openai_chunk(prefix_id, model, {"role": "assistant"})
                    async for event, data in _solo_event_stream(
                        client, token, user_id, body, body_v3, account_id, request_id, model
                    ):
                        evt = str(event or "").lower()
                        if evt == "output":
                            response = data.get("response")
                            if isinstance(response, str) and response:
                                chunk_count += 1
                                text_chars += len(response)
                                tail_buffer.append(response)
                                tail_chars += len(response)
                                while tail_chars > 240 and len(tail_buffer) > 1:
                                    tail_chars -= len(tail_buffer.pop(0))
                                yield openai_chunk(prefix_id, model, {"content": response})
                            reasoning = data.get("reasoning_content")
                            if isinstance(reasoning, str) and reasoning:
                                chunk_count += 1
                                reasoning_chars += len(reasoning)
                                yield openai_chunk(
                                    prefix_id, model, {"reasoning_content": reasoning}
                                )
                            raw_calls = data.get("tool_calls")
                            if isinstance(raw_calls, list) and raw_calls:
                                if tracker is not None:
                                    tracker.tool_calls_returned = True
                                    tracker.tool_used = True
                                for delta in accumulator.add(raw_calls):
                                    tool_chunk_count += 1
                                    yield openai_chunk(
                                        prefix_id, model, {"tool_calls": [delta]}
                                    )
                        elif evt == "token_usage":
                            usage = _map_usage(data.get("usage") or data)
                            _attach_solo_credit_estimate(usage, model)
                        elif evt == "done":
                            final_reason = (
                                _finish_reason(
                                    _payload_finish_reason(data),
                                    accumulator.has_calls,
                                )
                                or final_reason
                            )
                            break
                        elif evt == "error":
                            raise trae_solo.classify_payload_error(data) or (
                                trae_solo.SoloUpstreamError(
                                    f"SOLO stream error: {str(data)[:200]}"
                                )
                            )
                    if accumulator.has_calls:
                        final_reason = "tool_calls"
                    if not (chunk_count or tool_chunk_count or reasoning_chars or usage):
                        # Never disguise an empty upstream turn as success: the
                        # client would build history on it and replay the turn.
                        yield openai_chunk(
                            prefix_id,
                            model,
                            {},
                            finish_reason=final_reason,
                            error={
                                "message": "trae upstream returned an empty response",
                                "type": "api_error",
                            },
                        )
                        yield "data: [DONE]\n\n"
                        stream_status = "empty"
                        await release()
                        return
                    _flag_solo_truncation(
                        request_id,
                        model,
                        usage,
                        text_chars,
                        reasoning_chars,
                        tail="".join(tail_buffer),
                        has_tool_calls=accumulator.has_calls,
                        finish_reason=final_reason,
                    )
                    if FORWARD_USAGE and usage:
                        usage_chunk = openai_chunk(prefix_id, model, {}, usage=usage)
                        _track_usage_from_chunk(usage_chunk, model)
                        yield usage_chunk
                    yield openai_chunk(prefix_id, model, {}, finish_reason=final_reason)
                    yield "data: [DONE]\n\n"
                    stream_status = "completed"
                    await trae_solo.clear_cooldown(account_id)
                except asyncio.CancelledError:
                    stream_status = "client_cancelled"
                    raise
                except GeneratorExit:
                    stream_status = "client_closed"
                    raise
                except trae_solo.SoloUpstreamError as exc:
                    stream_status = "upstream_error"
                    kind = trae_solo.cooldown_kind_for(exc)
                    if kind:
                        await trae_solo.cool_account(account_id, kind, str(exc)[:200])
                    else:
                        logger.warning(
                            "solo transient failure not cooling account id=%s error=%s",
                            request_id,
                            str(exc)[:200],
                        )
                    if (
                        kind == "risk"
                        and not options.get("_solo_risk_retried")
                        and not (chunk_count or tool_chunk_count or reasoning_chars)
                    ):
                        retry_options = await _solo_next_risk_options(
                            options, account_id
                        )
                        if retry_options:
                            logger.warning(
                                "solo risk control, retrying stream once on account=%s",
                                retry_options.get("_account_id"),
                            )
                            try:
                                retry_response = await run_solo_chat(
                                    messages, model, True, retry_options
                                )
                                retry_iter = getattr(
                                    retry_response, "body_iterator", None
                                )
                                if retry_iter is not None:
                                    async for retry_chunk in retry_iter:
                                        yield retry_chunk
                                    stream_status = "completed"
                                    return
                            except Exception as retry_exc:
                                logger.warning(
                                    "solo risk retry failed: %s", retry_exc
                                )
                    raise
                except Exception:
                    stream_status = "error"
                    raise
                finally:
                    logger.info(
                        "solo stream closed id=%s status=%s chunks=%d tool_chunks=%d "
                        "elapsed_ms=%d",
                        request_id,
                        stream_status,
                        chunk_count,
                        tool_chunk_count,
                        int((time.monotonic() - started_at) * 1000),
                    )
                    await release()

            return StreamingResponse(
                gen(), media_type="text/event-stream", headers=_sse_headers()
            )

        # Non-streaming: aggregate one chat.completion from the same events.
        accumulator = ToolCallAccumulator()
        text_parts: list[str] = []
        reasoning_chars = 0
        usage = None
        final_reason = "stop"
        async for event, data in _solo_event_stream(
            client, token, user_id, body, body_v3, account_id, request_id, model
        ):
            evt = str(event or "").lower()
            if evt == "output":
                response = data.get("response")
                if isinstance(response, str) and response:
                    text_parts.append(response)
                reasoning = data.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    reasoning_chars += len(reasoning)
                raw_calls = data.get("tool_calls")
                if isinstance(raw_calls, list) and raw_calls:
                    accumulator.add(raw_calls)
            elif evt == "token_usage":
                usage = _map_usage(data.get("usage") or data)
                _attach_solo_credit_estimate(usage, model)
            elif evt == "done":
                final_reason = (
                    _finish_reason(
                        _payload_finish_reason(data), accumulator.has_calls
                    )
                    or final_reason
                )
                break
            elif evt == "error":
                raise trae_solo.classify_payload_error(data) or (
                    trae_solo.SoloUpstreamError(f"SOLO stream error: {str(data)[:200]}")
                )
        if accumulator.has_calls:
            final_reason = "tool_calls"
            if tracker is not None:
                tracker.tool_calls_returned = True
                tracker.tool_used = True
        _flag_solo_truncation(
            request_id,
            model,
            usage,
            sum(len(part) for part in text_parts),
            reasoning_chars,
            tail="".join(text_parts),
            has_tool_calls=accumulator.has_calls,
            finish_reason=final_reason,
            stream=False,
        )
        result = openai_completion(
            make_id(),
            model,
            "".join(text_parts) or None,
            finish_reason=final_reason,
            usage=usage,
            tool_calls=accumulator.calls() or None,
        )
        _track_usage_from_result(result, model)
        await release()
        return JSONResponse(content=result)
    except trae_solo.SoloUpstreamError as exc:
        kind = trae_solo.cooldown_kind_for(exc)
        if kind:
            await trae_solo.cool_account(account_id, kind, str(exc)[:200])
        else:
            logger.warning(
                "solo transient failure not cooling account id=%s error=%s",
                request_id,
                str(exc)[:200],
            )
        await release()
        raise
    except BaseException:
        await release()
        raise


def _normalize_usage_record(record: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(record)
    values = _usage_values(record)
    prompt = values["prompt_tokens"]
    completion = values["completion_tokens"]
    total = values["total_tokens"] or prompt + completion
    credits = values.get("credits_consumed")
    normalized.update(
        {
            "account_id": str(record.get("account_id") or "default"),
            "model": str(record.get("model") or "auto"),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "input_tokens": prompt,
            "output_tokens": completion,
            "total_tokens": total,
            "tokens_source": str(
                record.get("tokens_source")
                or (
                    "upstream"
                    if any(
                        key in record
                        for key in (
                            "prompt_tokens",
                            "completion_tokens",
                            "input_tokens",
                            "output_tokens",
                            "total_tokens",
                        )
                    )
                    else "unknown"
                )
            ),
            "credits_consumed": _credit_round(credits),
            "credits_source": str(
                record.get("credits_source")
                or ("upstream" if credits is not None else "unknown")
            ),
            "request_id": str(record.get("request_id") or ""),
            "endpoint": record.get("endpoint") or None,
            "stream": record.get("stream") if "stream" in record else None,
            "status": str(record.get("status") or "completed"),
            "duration_ms": _number_value(record.get("duration_ms")),
            "ttfb_ms": _number_value(record.get("ttfb_ms")),
            "truncated_suspect": bool(record.get("truncated_suspect")),
            "out_chars": (
                int(record["out_chars"])
                if isinstance(record.get("out_chars"), (int, float))
                else None
            ),
            "cached_tokens": int(values.get("cached_tokens") or record.get("cached_tokens") or 0),
            "cache_write_tokens": int(
                values.get("cache_write_tokens")
                or record.get("cache_write_tokens")
                or 0
            ),
            "requested_model": str(record.get("requested_model") or record.get("model") or "auto"),
            "reasoning_effort": (
                str(
                    record.get("requested_reasoning_effort")
                    or record.get("reasoning_effort_requested")
                    or record.get("reasoning_effort")
                ).strip()
                if (
                    record.get("requested_reasoning_effort")
                    or record.get("reasoning_effort_requested")
                    or record.get("reasoning_effort")
                ) not in (None, "")
                else None
            ),
            "reasoning_effort_applied": (
                str(record.get("reasoning_effort_applied")).strip()
                if record.get("reasoning_effort_applied") not in (None, "")
                else None
            ),
            "thinking": record.get("thinking"),
            "max_mode_requested": (
                bool(record.get("max_mode_requested"))
                if "max_mode_requested" in record and record.get("max_mode_requested") is not None
                else None
            ),
            "max_mode_applied": (
                bool(record.get("max_mode_applied"))
                if "max_mode_applied" in record and record.get("max_mode_applied") is not None
                else None
            ),
            "max_mode_enabled": (
                bool(record.get("max_mode_enabled"))
                if "max_mode_enabled" in record and record.get("max_mode_enabled") is not None
                else None
            ),
            "max_context_tokens": _number_value(record.get("max_context_tokens")),
            "context_mode_requested": (
                "max_1m" if record.get("max_mode_requested") else "standard"
                if "max_mode_requested" in record
                else None
            ),
            "context_mode_actual": (
                "max_1m" if record.get("max_mode_applied") else "standard"
                if "max_mode_applied" in record
                else None
            ),
            "tools_requested": (
                bool(record.get("tools_requested"))
                if "tools_requested" in record and record.get("tools_requested") is not None
                else None
            ),
            "tool_used": (
                bool(record.get("tool_used"))
                if "tool_used" in record and record.get("tool_used") is not None
                else None
            ),
            "tool_calls_returned": (
                bool(record.get("tool_calls_returned"))
                if "tool_calls_returned" in record and record.get("tool_calls_returned") is not None
                else None
            ),
            "tool_called": bool(
                record.get("tool_used") or record.get("tool_calls_returned")
            ),
            "multimodal_switch": record.get("multimodal_switch"),
            "timestamp": _number_value(record.get("timestamp")) or 0,
        }
    )
    return normalized


def _save_usage_history_locked() -> None:
    try:
        _USAGE_RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "records": _USAGE_HISTORY[:_USAGE_MAX_HISTORY],
        }
        temporary = _USAGE_RECORDS_PATH.with_name(
            _USAGE_RECORDS_PATH.name + ".tmp"
        )
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            "utf-8",
        )
        os.replace(temporary, _USAGE_RECORDS_PATH)
    except Exception as exc:
        logger.warning("usage records could not be saved: %s", exc)


def _load_usage_history() -> None:
    global _USAGE_HISTORY
    try:
        if not _USAGE_RECORDS_PATH.exists():
            return
        payload = json.loads(_USAGE_RECORDS_PATH.read_text("utf-8"))
        records = payload.get("records", []) if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError("usage records must be a list")
        normalized = [
            _normalize_usage_record(record)
            for record in records
            if isinstance(record, Mapping)
        ][:_USAGE_MAX_HISTORY]
        with _USAGE_LOCK:
            _USAGE_HISTORY = normalized
    except Exception as exc:
        logger.warning("usage records could not be loaded: %s", exc)


def _record_usage(
    account_id: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    credits_consumed: int | float | None = None,
    credits_source: str = "unknown",
    request_id: str = "",
    endpoint: str | None = None,
    stream: bool | None = None,
    status: str = "completed",
    duration_ms: int | float | None = None,
    ttfb_ms: int | float | None = None,
    tokens_source: str = "upstream",
    truncated_suspect: bool = False,
    out_chars: int | None = None,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    requested_model: str = "",
    reasoning_effort_requested: str = "",
    reasoning_effort_applied: str = "",
    thinking: Any = None,
    max_mode_requested: bool | None = None,
    max_mode_applied: bool | None = None,
    max_context_tokens: int | None = None,
    tools_requested: bool | None = None,
    tool_used: bool | None = None,
    tool_calls_returned: bool | None = None,
    multimodal_switch: Any = None,
) -> dict[str, Any]:
    """Record one API request (newest first) and persist it independently."""
    global _USAGE_HISTORY
    record = _normalize_usage_record(
        {
            "account_id": account_id,
            "model": model,
            "requested_model": requested_model or model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
            "tokens_source": tokens_source,
            "credits_consumed": credits_consumed,
            "credits_source": credits_source,
            "request_id": request_id,
            "endpoint": endpoint,
            "stream": stream,
            "status": status,
            "duration_ms": duration_ms,
            "ttfb_ms": ttfb_ms,
            "truncated_suspect": truncated_suspect,
            "out_chars": out_chars,
            "reasoning_effort": reasoning_effort_requested or None,
            "requested_reasoning_effort": reasoning_effort_requested or None,
            "reasoning_effort_applied": reasoning_effort_applied or None,
            "thinking": thinking,
            "max_mode_requested": max_mode_requested,
            "max_mode_applied": max_mode_applied,
            "max_mode_enabled": max_mode_applied,
            "max_context_tokens": max_context_tokens,
            "tools_requested": tools_requested,
            "tool_used": tool_used,
            "tool_calls_returned": tool_calls_returned,
            "multimodal_switch": multimodal_switch,
            "timestamp": time.time(),
        }
    )
    with _USAGE_LOCK:
        if request_id:
            for index, existing in enumerate(_USAGE_HISTORY):
                if existing.get("request_id") == request_id:
                    _USAGE_HISTORY[index] = record
                    break
            else:
                _USAGE_HISTORY.insert(0, record)
        else:
            _USAGE_HISTORY.insert(0, record)
        if len(_USAGE_HISTORY) > _USAGE_MAX_HISTORY:
            _USAGE_HISTORY = _USAGE_HISTORY[:_USAGE_MAX_HISTORY]
        _save_usage_history_locked()
    # The capped raw log cannot back lifetime totals or a 7-day trend; feed the
    # permanent daily rollup as well (workbuddy2api's console works this way).
    stats_agg.record(
        model=record.get("model") or "",
        in_tok=int(record.get("prompt_tokens") or 0),
        out_tok=int(record.get("completion_tokens") or 0),
        credit=record.get("credits_consumed"),
        ok=str(record.get("status") or "").lower() in ("completed", "ok", ""),
        ttfb_ms=record.get("ttfb_ms"),
        ts=record.get("timestamp"),
    )
    return record


def _update_usage_record(request_id: str, **updates: Any) -> None:
    if not request_id:
        return
    with _USAGE_LOCK:
        for index, existing in enumerate(_USAGE_HISTORY):
            if existing.get("request_id") != request_id:
                continue
            merged = dict(existing)
            merged.update(updates)
            # Round credit fields before normalizing
            for key in ("credits_consumed", "credits_before", "credits_after"):
                if key in merged:
                    merged[key] = _credit_round(merged[key])
            _USAGE_HISTORY[index] = _normalize_usage_record(merged)
            _save_usage_history_locked()
            return


def _task_model_routing_enabled() -> bool:
    """Whether ``model=auto`` should be assigned from task complexity."""
    value = str(os.environ.get("TRAE_TASK_MODEL_ROUTING", "1") or "").strip().lower()
    return value not in {"", "0", "false", "no", "off", "disabled"}


def _task_model_is_automatic(model: Any) -> bool:
    return str(model or "").strip().lower() in {"", "auto"}


def _task_message_text(message: Any) -> str:
    if not isinstance(message, Mapping):
        return str(message or "")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, Mapping):
        return " ".join(
            _task_message_text({"content": value}) for value in content.values()
        )
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                value = (
                    item.get("text")
                    or item.get("content")
                    or item.get("value")
                    or item.get("input")
                    or ""
                )
                if isinstance(value, (Mapping, list)):
                    parts.append(_task_message_text({"content": value}))
                else:
                    parts.append(str(value or ""))
            elif item not in (None, ""):
                parts.append(str(item))
        return " ".join(parts)
    return str(content)


_TASK_COMPLEXITY_MARKERS = re.compile(
    r"""
    \b(?:implement|implementation|modify|change|create|write|edit|patch|refactor|
       debug|diagnose|fix|test|review|analy[sz]e|research|deploy|download|install|
       command|shell|script|file|files|project|repository|repo|code|coding|
       multi[- ]?step|step[- ]?by[- ]?step|batch|automate|automation)\b
    |(?:实现|修改|创建|编写|编辑|补丁|重构|调试|排查|修复|测试|审查|分析|研究|
       部署|下载|安装|命令|脚本|文件|项目|仓库|代码|多步|批量|自动化|完整链路)
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _task_is_complex(
    messages: Optional[list[dict[str, Any]]], options: Optional[Mapping[str, Any]]
) -> tuple[bool, str]:
    messages = messages or []
    options = options or {}
    if _tool_protocol_requested(dict(options), messages):
        return True, "tools"
    if images.messages_have_images(messages):
        return True, "image"
    if any(
        isinstance(message, Mapping)
        and str(message.get("role") or "").strip().lower() in {"tool", "function"}
        for message in messages
    ):
        return True, "tool_history"
    text = "\n".join(_task_message_text(message) for message in messages)
    if len(messages) >= 12 or len(text) >= 16_000:
        return True, "long_context"
    if _TASK_COMPLEXITY_MARKERS.search(text):
        return True, "action_or_code"
    return False, "simple"


def _task_model_available(model: str) -> bool:
    candidate = str(model or "").strip().lower()
    if not candidate:
        return False
    names = {
        str(entry.get("id") or "").strip().lower()
        for entry in trae_solo.cached_models()
        if isinstance(entry, Mapping) and entry.get("id")
    }
    if candidate in names:
        return True
    return trae_solo.descriptor_for_model(candidate) is not None


def _apply_task_model_routing(
    messages: Optional[list[dict[str, Any]]],
    model: Any,
    options: Optional[dict],
) -> tuple[str, dict]:
    """Assign configured simple/complex models only for automatic requests."""
    options = dict(options or {})
    requested = str(model or "").strip()
    if not _task_model_routing_enabled() or not _task_model_is_automatic(model):
        return requested or "auto", options
    existing = str(options.get("_task_model_effective") or "").strip()
    if options.get("_task_model_routed") and existing:
        return existing, options
    complex_task, reason = _task_is_complex(messages, options)
    simple_model = str(
        os.environ.get("TRAE_SIMPLE_MODEL", "deepseek-v4.1-flash") or ""
    ).strip() or "deepseek-v4.1-flash"
    complex_model = str(
        os.environ.get("TRAE_COMPLEX_MODEL", "6.1sol") or ""
    ).strip() or "6.1sol"
    candidate = complex_model if complex_task else simple_model
    effective = candidate if _task_model_available(candidate) else "auto"
    if effective == "auto":
        logger.info(
            "task model route requested=%s class=%s candidate=%s unavailable; keeping auto reason=%s",
            requested or "auto",
            "complex" if complex_task else "simple",
            candidate,
            reason,
        )
        return requested or "auto", options
    options.update(
        {
            "_task_model_routed": True,
            "_task_model_requested": requested or "auto",
            "_task_model_class": "complex" if complex_task else "simple",
            "_task_model_reason": reason,
            "_task_model_candidate": candidate,
            "_task_model_effective": effective,
        }
    )
    if reasoning_effort.requested_level(options) == "":
        options["reasoning_effort"] = "ultra"
        options["_task_model_reasoning_effort"] = "ultra"
    logger.info(
        "task model route requested=%s class=%s candidate=%s effective=%s reason=%s",
        requested or "auto",
        options["_task_model_class"],
        candidate,
        effective,
        reason,
    )
    return effective, options


def _catalog_multimodal_state(model: str) -> Optional[bool]:
    """Live image capability for one model (None when unknown)."""
    descriptor = trae_solo.descriptor_for_model(model)
    if isinstance(descriptor, Mapping):
        state = descriptor_multimodal(descriptor)
        if state is not None:
            return state
    key = str(model or "").strip().lower()
    for entry in trae_solo.cached_models():
        if not isinstance(entry, Mapping):
            continue
        if str(entry.get("id") or "").strip().lower() != key:
            continue
        value = entry.get("multimodal")
        if isinstance(value, bool):
            return value
    return None


async def _ensure_multimodal_catalog(options: Mapping[str, Any]) -> None:
    if trae_solo.cached_models():
        return
    token = str(
        options.get("_auth_token") or ""
    ).strip() or str(auth.get_token() or "").strip()
    if not token:
        return
    user_id = str(
        options.get("_auth_user_id")
        or options.get("_billing_id")
        or options.get("_account_id")
        or ""
    ).strip()
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await trae_solo.get_models(client, token, user_id, force=False)
    except Exception as exc:  # noqa: BLE001 - best-effort capability lookup
        logger.info("multimodal catalog lookup failed: %s", exc)


def _multimodal_fallback_model(model: str) -> str:
    """Pick a vision-capable model from the live catalog."""
    available: dict[str, str] = {}
    for entry in trae_solo.cached_models():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("multimodal") is not True:
            continue
        name = str(entry.get("id") or "").strip()
        if name:
            available[name.casefold()] = name
    candidates: list[str] = []
    override = configured_multimodal_model()
    if override:
        if override.casefold() in available:
            candidates.append(available[override.casefold()])
        elif _catalog_multimodal_state(override) is True:
            candidates.append(override)
    for name in MULTIMODAL_FALLBACK_ORDER:
        key = str(name).strip().casefold()
        if key in available and available[key] not in candidates:
            candidates.append(available[key])
    for name in sorted(available.values()):
        if name not in candidates:
            candidates.append(name)
    for candidate in candidates:
        if candidate and candidate.casefold() != str(model or "").strip().casefold():
            return candidate
    return ""


def _apply_multimodal_switch(
    messages: Any,
    model: str,
    options: dict,
    *,
    explicit_request: bool,
) -> str:
    """Re-point an automatic image request to a vision-capable model."""
    if not images.messages_have_images(messages):
        return model
    if _catalog_multimodal_state(model) is True:
        return model
    if explicit_request:
        explicit_switch = str(
            os.environ.get("TRAE_MULTIMODAL_AUTO_SWITCH_EXPLICIT", "")
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not explicit_switch:
            logger.info("image request keeps explicitly selected model=%s", model)
            return model
    if str(os.environ.get("TRAE_MULTIMODAL_AUTO_SWITCH", "1")).strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return model
    fallback = _multimodal_fallback_model(model)
    if not fallback:
        logger.warning(
            "image request kept on non-multimodal model=%s (no multimodal model available)",
            model,
        )
        return model
    logger.info("image request re-pointed model=%s -> %s", model, fallback)
    options["_multimodal_switch"] = {"from": model, "to": fallback}
    return fallback


async def _dispatch_chat(messages, model, stream: bool, options: Optional[dict] = None):
    requested_model = str(model or "").strip()
    automatic_request = _task_model_is_automatic(requested_model)
    options = dict(options or {})
    model, options = _apply_task_model_routing(messages, model, options)
    if images.messages_have_images(messages):
        await _ensure_multimodal_catalog(options)
        model = _apply_multimodal_switch(
            messages,
            model,
            options,
            explicit_request=(
                bool(requested_model)
                and not automatic_request
                and not options.get("_task_model_routed")
            ),
        )
        if options.get("_multimodal_switch"):
            tracker = _USAGE_TRACKER.get()
            if tracker is not None:
                tracker.model = model
                tracker.multimodal_switch = dict(options["_multimodal_switch"])
    logger.info(
        "dispatch start model=%s stream=%s messages=%d last_role=%s last_chars=%d "
        "tools=%s session=%s",
        model,
        stream,
        len(messages or []),
        (messages[-1].get("role") if messages and isinstance(messages[-1], Mapping) else ""),
        (len(str(messages[-1].get("content") or "")) if messages and isinstance(messages[-1], Mapping) else 0),
        _tool_protocol_requested(options, messages),
        str(options.get("session_id") or options.get("sessionId") or "")[:16],
    )
    if not str(model or "").strip():
        return _openai_error(
            400,
            "model is required and cannot be blank",
            "invalid_request_error",
            "model",
        )
    if not trae_client.is_model_supported(model):
        return _openai_error(400, f"Unsupported model: {model}", "invalid_request_error", "model")
    if MODEL_ALLOWLIST and model.strip().lower() not in {
        entry.lower() for entry in MODEL_ALLOWLIST
    }:
        return _openai_error(
            403,
            f"model not allowed by TRAE_MODEL_ALLOWLIST: {model}",
            "invalid_request_error",
            "model",
        )

    # External tools always execute on the API caller.  A text prompt bridge is
    # opt-in: the upstream receives only a tool catalog in text, never executable
    # tool fields or cloud-workspace permissions.
    tool_protocol_requested = _tool_protocol_requested(options, messages)
    prompt_tools_enabled = os.environ.get(
        "TRAE_REMOTE_PROMPT_TOOLS_ENABLED", "false"
    ).strip().lower() in {"1", "true", "yes", "on"}
    if tool_protocol_requested and prompt_tools_enabled:
        options = dict(options)
        options["_prompt_tool_bridge"] = True
        logger.info("remote prompt-tool bridge enabled id=%s model=%s", str(options.get("_relay_request_id") or ""), model)
    if tool_protocol_requested:
        logger.info(
            "dispatch tool protocol id=%s mode=%s model=%s",
            str(options.get("_relay_request_id") or ""),
            UPSTREAM_MODE,
            model,
        )

    # ``auto`` is the direct-proxy mode: every model request reaches Trae's
    # native llm_utils_chat endpoint. Legacy modes remain explicit opt-ins for
    # diagnostics, but they are never silent fallbacks for API traffic.
    errors = []
    modes = []
    if UPSTREAM_MODE in ("solo", "solo-lite", "llm_utils_chat"):
        modes = ["solo"]
    elif UPSTREAM_MODE == "cli":
        modes = ["cli"]
    elif UPSTREAM_MODE in ("raw", "direct", "auto"):
        modes = ["raw"]
    elif UPSTREAM_MODE == "web":
        modes = ["web"]
    elif UPSTREAM_MODE == "ide":
        modes = ["ide"]
    elif UPSTREAM_MODE in ("traework-native", "native", "traework"):
        modes = ["traework-native"]
    else:
        modes = ["solo"]

    logger.info(
        "dispatch route id=%s mode=%s candidates=%s tool_protocol=%s",
        str(options.get("_relay_request_id") or ""),
        UPSTREAM_MODE,
        ",".join(modes),
        tool_protocol_requested,
    )

    for mode in modes:
        try:
            if mode == "raw":
                return await run_raw_chat(messages, model, stream, options)
            # Every upstream mode keeps the lease-bound credential; there is
            # no mutable global active account to fall back to.
            mode_options = dict(options)
            if mode == "solo":
                try:
                    return await run_solo_chat(messages, model, stream, mode_options)
                except trae_solo.SoloUpstreamError as exc:
                    if (
                        stream
                        or mode_options.get("_solo_risk_retried")
                        or trae_solo.cooldown_kind_for(exc) != "risk"
                    ):
                        raise
                    retry_options = await _solo_next_risk_options(
                        mode_options, str(mode_options.get("_account_id") or "")
                    )
                    if not retry_options:
                        raise
                    logger.warning(
                        "solo risk control, retrying once on account=%s model=%s",
                        retry_options.get("_account_id"),
                        model,
                    )
                    return await run_solo_chat(
                        messages, model, stream, retry_options
                    )
            if mode == "cli":
                return await run_cli_chat(messages, model, stream, mode_options)
            if mode == "web":
                return await _run_web_with_retry(messages, model, stream, mode_options)
            if mode == "traework-native":
                return await run_traework_native_chat(
                    messages, model, stream, mode_options
                )
            return await run_ide_chat(messages, model, stream, mode_options)
        except Exception as e:
            logger.warning("upstream %s failed: %s", mode, e)
            errors.append(f"{mode}: {e}")

    return _openai_error(502, "All upstream paths failed: " + "; ".join(errors), "api_error")


async def handle_chat(req: Request):
    request_id = "req-" + uuid_mod.uuid4().hex
    try:
        body, _body_bytes = await _read_json_body(
            req,
            endpoint="chat",
            trace_id=request_id,
        )
    except _RequestBodyError as exc:
        logger.warning(
            "request body rejected id=%s endpoint=chat bytes=%d error=%s",
            request_id,
            exc.raw_bytes,
            exc,
        )
        return _openai_error(400, str(exc), "invalid_request_error")

    messages = _normalize_chat_messages(body.get("messages"))
    if not isinstance(messages, list) or not messages:
        # Accept the lightweight aliases emitted by a few terminal adapters.
        # This keeps a valid user prompt from being mistaken for an empty
        # request when the adapter does not use the Chat Completions field name.
        for alias in ("prompt", "query", "input_text", "content"):
            candidate = body.get(alias)
            if candidate not in (None, "", [], {}):
                messages = [{"role": "user", "content": candidate}]
                break
        if messages:
            options_from_response = {}
        else:
            # Some OpenAI-compatible clients accidentally send a Responses-shaped
            # payload to /chat/completions. Normalize it instead of dropping the
            # user prompt before the request can reach Trae.
            if "input" in body:
                try:
                    messages, response_options, _response_context = responses_api.normalize_request(body)
                    options_from_response = dict(response_options)
                except responses_api.ResponsesRequestError as exc:
                    return _openai_error(400, str(exc), "invalid_request_error", exc.param)
            else:
                return _openai_error(400, "messages is required", "invalid_request_error")
    else:
        options_from_response = {}

    messages = cli_client.sanitize_assistant_history_messages(messages)

    model = body.get("model") or "auto"
    stream = bool(body.get("stream", False))
    options = {
        key: body[key]
        for key in CHAT_OPTION_FIELDS
        if key in body
    }
    options.update(options_from_response)
    options = _apply_tool_header_hints(req, options)
    options = reasoning_effort.normalize_options(options)
    requested_session_id = _request_session_hint(req, body)
    if requested_session_id and not options.get("session_id") and not options.get("sessionId"):
        options["session_id"] = requested_session_id

    option_error = _validate_chat_options(options)
    if option_error is not None:
        return option_error
    for key in ("max_tokens", "maxTokens", "max_completion_tokens"):
        if key in options:
            options[key] = clamp_max_completion_tokens(options[key], model)
    options = _with_auto_client_context(req, body, messages, options)
    options = _bind_chat_session(
        messages,
        options,
        requested_session_id=requested_session_id,
    )
    tracker = _UsageTracker(model, req.url.path, stream, options)
    tracker.request_id = request_id
    options["_relay_request_id"] = request_id
    logger.info(
        "request received id=%s path=%s keys=%s messages=%d input_chars=%d stream=%s",
        tracker.request_id,
        req.url.path,
        ",".join(sorted(str(key) for key in body.keys())),
        len(messages),
        sum(len(str(item.get("content") or "")) for item in messages if isinstance(item, Mapping)),
        stream,
    )
    logger.info(
        "request binding id=%s account=%s billing=%s session=%s",
        tracker.request_id,
        str(options.get("_account_id") or "default"),
        str(options.get("_billing_id") or options.get("_account_id") or "default"),
        str(options.get("session_id") or options.get("sessionId") or "")[:32],
    )
    if stream:
        session_id = str(options.get("session_id") or options.get("sessionId") or "")
        return StreamingResponse(
            _tracked_stream(
                _lease_stream(
                    _deferred_dispatch_stream(messages, model, options), session_id
                ),
                tracker,
            ),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )
    return await _tracked_dispatch(messages, model, options, tracker)


async def handle_responses(req: Request):
    request_id = "req-" + uuid_mod.uuid4().hex
    try:
        body, _body_bytes = await _read_json_body(
            req,
            endpoint="responses",
            trace_id=request_id,
        )
    except _RequestBodyError as exc:
        logger.warning(
            "request body rejected id=%s endpoint=responses bytes=%d error=%s",
            request_id,
            exc.raw_bytes,
            exc,
        )
        return _openai_error(400, str(exc), "invalid_request_error")

    try:
        messages, options, context = responses_api.normalize_request(body)
    except responses_api.ResponsesRequestError as exc:
        return _openai_error(
            400, str(exc), "invalid_request_error", exc.param
        )

    messages = cli_client.sanitize_assistant_history_messages(messages)

    options = _apply_tool_header_hints(req, options)
    options = reasoning_effort.normalize_options(options)
    option_error = _validate_chat_options(options)
    if option_error is not None:
        return option_error
    if "max_tokens" in options:
        options["max_tokens"] = clamp_max_completion_tokens(
            options["max_tokens"], context.model
        )
    options = _with_auto_client_context(req, body, messages, options)
    # Responses response ids change on every turn.  The context retains the
    # first raw session id so multi-tool continuations stay in one upstream
    # Trae conversation even when the caller sends only function_call_output.
    if not options.get("session_id") and not options.get("sessionId"):
        options["session_id"] = context.upstream_session_id or context.response_id
    options = _bind_chat_session(
        messages,
        options,
        requested_session_id=str(options.get("session_id") or options.get("sessionId") or ""),
    )
    stream = bool(body.get("stream", False))
    tracker = _UsageTracker(context.model, req.url.path, stream, options)
    tracker.request_id = request_id
    options["_relay_request_id"] = request_id
    logger.info(
        "request received id=%s path=%s keys=%s messages=%d input_chars=%d stream=%s",
        tracker.request_id,
        req.url.path,
        ",".join(sorted(str(key) for key in body.keys())),
        len(messages),
        sum(len(str(item.get("content") or "")) for item in messages if isinstance(item, Mapping)),
        stream,
    )
    logger.info(
        "request binding id=%s account=%s billing=%s session=%s",
        tracker.request_id,
        str(options.get("_account_id") or "default"),
        str(options.get("_billing_id") or options.get("_account_id") or "default"),
        str(options.get("session_id") or options.get("sessionId") or "")[:32],
    )
    if stream:
        session_id = str(options.get("session_id") or options.get("sessionId") or "")
        return StreamingResponse(
            _tracked_stream(
                _lease_stream(
                    responses_api.translate_chat_stream(
                        _deferred_dispatch_stream(messages, context.model, options),
                        context,
                    ),
                    session_id,
                ),
                tracker,
            ),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )
    chat_response = await _tracked_dispatch(
        messages, context.model, options, tracker
    )
    if getattr(chat_response, "status_code", 200) >= 400:
        return chat_response
    try:
        completion = json.loads(chat_response.body)
    except Exception:
        return _openai_error(
            502, "Invalid Chat Completions response", "api_error"
        )
    return JSONResponse(
        content=responses_api.completion_to_response(completion, context)
    )


async def init_app():
    _load_usage_history()
    auth.init_auth()
    logger.info(
        "Trae CN relay initialized (auth source=%s edition=%s cli=%s)",
        auth.get_auth().source,
        auth.get_auth().edition,
        cli_client.resolve_cli_command() or "not-found",
    )


async def _web_reaper_loop():
    interval = float(os.environ.get("TRAE_WEB_REAP_INTERVAL", "10"))
    while True:
        await asyncio.sleep(interval)
        try:
            await trae_client.reap_idle_web_sessions()
        except Exception as e:
            logger.warning("web reaper error: %s", e)


async def _terminal_session_reaper_loop():
    try:
        interval = float(os.environ.get("TRAE_SESSION_REAP_INTERVAL_SECONDS", "5"))
    except (TypeError, ValueError):
        interval = 5.0
    interval = max(1.0, min(interval, 60.0))
    while True:
        await asyncio.sleep(interval)
        try:
            reaped = await _reap_idle_chat_sessions()
            if reaped:
                logger.info("reaped %d idle terminal session lease(s)", reaped)
        except Exception as e:
            logger.warning("terminal session reaper error: %s", e)


async def _checkin_auto_retry_cycle() -> None:
    """Retry accounts whose persisted 9074 backoff has expired."""
    try:
        for account_id, record in auth.get_accounts_raw():
            checkin = record.get("checkin") or {}
            if checkin.get("checked_in") is True and _checkin_cache_is_today(record):
                if float(checkin.get("retry_backoff") or 0) > 0:
                    _checkin_clear_retry_state(account_id)
                continue
            if not (record.get("token") or ""):
                continue
            # Only accounts that actually hit 9074 belong here; this loop must
            # not turn into a general claim poller. ``device_generation``
            # survives a retry-state reset, so an account stays visible after
            # its backoff is cleared but before it has claimed.
            pending_9074 = (
                float(checkin.get("retry_backoff") or 0) > 0
                or int(checkin.get("retry_9074_count") or 0) > 0
                or int(checkin.get("device_generation") or 0) > 0
            )
            if not pending_9074:
                continue
            cooldown = _checkin_cooldown_remaining(account_id)
            if cooldown:
                continue
            try:
                result = await _claim_checkin_account(account_id)
            except Exception as exc:
                logger.warning(
                    "checkin auto retry account=%s error: %s",
                    account_id,
                    exc,
                )
                continue
            if result.get("success"):
                logger.info(
                    "checkin auto retry ok account=%s skipped=%s",
                    account_id,
                    result.get("skipped"),
                )
            else:
                logger.info(
                    "checkin auto retry pending account=%s retry_after=%s",
                    account_id,
                    result.get("retry_after_seconds"),
                )
    except Exception as exc:
        logger.warning("checkin auto retry cycle error: %s", exc)


async def _checkin_auto_retry_loop():
    """Periodically retry accounts stuck in an upstream 9074 window."""
    interval = max(15.0, float(CHECKIN_AUTO_RETRY_INTERVAL))
    while True:
        await asyncio.sleep(interval)
        await _checkin_auto_retry_cycle()


# Scheduled daily check-in.  The loop wakes every few seconds, re-reads the
# console settings and fires once per business day (UTC+8) after the chosen
# time.  A relay that starts late still claims that same day.
AUTO_CHECKIN_POLL_SECONDS = 30.0
_AUTO_CHECKIN_STATE: dict = {
    "running": False,
    "last_run_at": 0.0,
    "last_run_date": "",
    "last_trigger": "",
    "summary": None,
}
_AUTO_CHECKIN_LOCK = asyncio.Lock()


def _auto_checkin_target(now: Optional[datetime] = None, time_text: str = "08:30") -> datetime:
    current = now or datetime.now(_CHECKIN_TIMEZONE)
    hour, minute = (int(part) for part in time_text.split(":", 1))
    return current.replace(hour=hour, minute=minute, second=0, microsecond=0)


def _auto_checkin_next_run(settings: dict, now: Optional[datetime] = None) -> Optional[datetime]:
    if not settings.get("enabled"):
        return None
    current = now or datetime.now(_CHECKIN_TIMEZONE)
    target = _auto_checkin_target(current, settings.get("time") or "08:30")
    if _AUTO_CHECKIN_STATE.get("last_run_date") == current.date().isoformat():
        return target + timedelta(days=1)
    return max(target, current)


def _auto_checkin_due(settings: dict, now: Optional[datetime] = None) -> bool:
    if not settings.get("enabled"):
        return False
    current = now or datetime.now(_CHECKIN_TIMEZONE)
    if _AUTO_CHECKIN_STATE.get("last_run_date") == current.date().isoformat():
        return False
    return current >= _auto_checkin_target(current, settings.get("time") or "08:30")


async def _auto_checkin_cycle(trigger: str = "schedule") -> dict:
    """Claim check-in for every account with a token, strictly in order."""
    summary = {"total": 0, "ok": 0, "skipped": 0, "failed": 0, "no_token": 0}
    if _AUTO_CHECKIN_LOCK.locked():
        return {**summary, "busy": True}
    async with _AUTO_CHECKIN_LOCK:
        _AUTO_CHECKIN_STATE["running"] = True
        now = datetime.now(_CHECKIN_TIMEZONE)
        try:
            for account_id, record in list(auth.get_accounts_raw()):
                summary["total"] += 1
                if not (record.get("token") or ""):
                    summary["no_token"] += 1
                    continue
                checkin = record.get("checkin") or {}
                if checkin.get("checked_in") is True and _checkin_cache_is_today(record):
                    summary["skipped"] += 1
                    continue
                try:
                    result = await _claim_checkin_account(account_id)
                except Exception as exc:
                    logger.warning("auto checkin account=%s error: %s", account_id, exc)
                    summary["failed"] += 1
                    continue
                if result.get("success"):
                    summary["skipped" if result.get("skipped") else "ok"] += 1
                else:
                    summary["failed"] += 1
        finally:
            _AUTO_CHECKIN_STATE.update(
                running=False,
                last_run_at=time.time(),
                last_trigger=trigger,
                summary=dict(summary),
            )
            if trigger == "schedule":
                _AUTO_CHECKIN_STATE["last_run_date"] = now.date().isoformat()
        logger.info(
            "auto checkin done trigger=%s total=%d ok=%d skipped=%d failed=%d no_token=%d",
            trigger,
            summary["total"],
            summary["ok"],
            summary["skipped"],
            summary["failed"],
            summary["no_token"],
        )
        return summary


async def _auto_checkin_loop():
    while True:
        await asyncio.sleep(AUTO_CHECKIN_POLL_SECONDS)
        try:
            if _auto_checkin_due(auth.get_auto_checkin_settings()):
                await _auto_checkin_cycle("schedule")
        except Exception as exc:
            logger.warning("auto checkin loop error: %s", exc)


def _auto_checkin_payload() -> dict:
    settings = auth.get_auto_checkin_settings()
    next_run = _auto_checkin_next_run(settings)
    last_at = float(_AUTO_CHECKIN_STATE.get("last_run_at") or 0)
    return {
        "success": True,
        **settings,
        "timezone": "Asia/Shanghai",
        "next_run": next_run.isoformat(timespec="minutes") if next_run else None,
        "running": bool(_AUTO_CHECKIN_STATE.get("running")),
        "last_run_at": (
            datetime.fromtimestamp(last_at, _CHECKIN_TIMEZONE).isoformat(timespec="seconds")
            if last_at > 0
            else None
        ),
        "last_trigger": _AUTO_CHECKIN_STATE.get("last_trigger") or None,
        "summary": _AUTO_CHECKIN_STATE.get("summary"),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_app()
    log_rotate.start_log_rotation()
    web_reaper = asyncio.create_task(_web_reaper_loop())
    terminal_reaper = asyncio.create_task(_terminal_session_reaper_loop())
    checkin_retry = asyncio.create_task(_checkin_auto_retry_loop())
    auto_checkin = asyncio.create_task(_auto_checkin_loop())
    try:
        yield
    finally:
        for reaper in (web_reaper, terminal_reaper, checkin_retry, auto_checkin):
            reaper.cancel()
        await asyncio.gather(web_reaper, terminal_reaper, return_exceptions=True)
        await asyncio.gather(checkin_retry, auto_checkin, return_exceptions=True)
        await _cancel_usage_tasks()


app = FastAPI(title="Trae CN Relay", version="1.2.0", lifespan=lifespan)


@app.get("/api/stats")
async def api_stats():
    """Aggregated console payload: totals, today, 7-day series, model split."""
    return JSONResponse(stats_agg.snapshot())


@app.get("/api/usage/summary")
async def usage_summary():
    """Aggregates for the overview page: tokens/credits totals and 7-day trend."""
    midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    total_tokens = today_tokens = 0
    total_credits = today_credits = 0.0
    credits_known = False
    by_day: dict[str, int] = {}
    with _USAGE_LOCK:
        records = list(_USAGE_HISTORY)
    for r in records:
        if not isinstance(r, Mapping):
            continue
        tokens = int(_number_value(r.get("total_tokens")) or 0)
        ts = _number_value(r.get("timestamp")) or 0
        credits = _number_value(r.get("credits_consumed"))
        total_tokens += tokens
        if credits is not None:
            credits_known = True
            total_credits += float(credits)
        if ts >= midnight:
            today_tokens += tokens
            if credits is not None:
                today_credits += float(credits)
        day = datetime.fromtimestamp(ts).strftime("%m-%d") if ts else "unknown"
        by_day[day] = by_day.get(day, 0) + tokens
    trend = [{"day": day, "tokens": by_day[day]} for day in sorted(by_day)[-7:]]
    return {
        "success": True,
        "total_tokens": total_tokens,
        "today_tokens": today_tokens,
        "total_credits": round(total_credits, 2) if credits_known else None,
        "today_credits": round(today_credits, 2) if credits_known else None,
        "credits_estimated": any(
            (r.get("credits_source") == "estimated") for r in records if isinstance(r, Mapping)
        ),
        "trend": trend,
    }


@app.get("/api/checkin/history")
async def checkin_history():
    try:
        payload = json.loads(_CHECKIN_HISTORY_PATH.read_text("utf-8"))
        records = payload.get("records", []) if isinstance(payload, dict) else []
    except Exception:
        records = []
    return JSONResponse({"success": True, "records": records[-50:][::-1]})


@app.get("/api/usage/records")
async def get_usage_records():
    """Return the usage history list (newest first)."""
    with _USAGE_LOCK:
        records = [_normalize_usage_record(record) for record in _USAGE_HISTORY]
    return JSONResponse(records, headers={"Cache-Control": "no-store"})

@app.get("/api/usage/last")
async def api_usage_last():
    """Backward-compatible: return only the latest record."""
    with _USAGE_LOCK:
        records = [_normalize_usage_record(record) for record in _USAGE_HISTORY[:1]]
    return JSONResponse(records, headers={"Cache-Control": "no-store"})


@app.get("/api/checkin/work-credits/{account_id}")
async def api_checkin_work_credits(account_id: str):
    """Fetch work-specific account credits for one account.

    Work credits = total (all packs) - general (req_source=1).
    """
    rec = auth.get_account_record(account_id)
    token = rec.get("token") or ""
    if not token:
        return JSONResponse({"success": False, "error": "account not found or token missing"}, status_code=404)
    try:
        # Fetch general and total
        raw_ac = await trae_client.fetch_account_credits(token)
        general = trae_client.parse_account_credits(raw_ac)
        raw_total = await trae_client.fetch_account_total_credits(token)
        total = trae_client.parse_account_credits(raw_total)
        work = _sub_credits(total, general)
        auth.merge_account_credits(
            account_id,
            {
                "work_credits": work,
                "total_credits": total,
                "account_credits": general,
            },
        )
        return JSONResponse({"success": True, "id": account_id, "credits": work, "raw_total": raw_total, "raw_general": raw_ac})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=502)

@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    if not API_KEYS:
        return await call_next(request)
    if request.url.path in PUBLIC_PATHS or request.url.path.startswith(PUBLIC_PATH_PREFIXES):
        return await call_next(request)
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        token = header[7:].strip()
    else:
        token = header.strip()
    if token not in API_KEYS:
        return _openai_error(401, "Invalid API key", "authentication_error")
    return await call_next(request)


@app.get("/")
async def root():
    return {"service": "trae-cn-relay", "status": "ok"}


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


def _select_catalog_account() -> tuple[str, dict]:
    """Peek one usable pool account for catalog/status lookups.

    Catalog queries must not consume a rotation slot meant for new sessions,
    so this always uses ``advance=False`` and prefers non-cooling accounts.
    """
    account_id, record = auth.select_account(
        exclude_ids=trae_solo.cooling_account_ids(), advance=False
    )
    if not account_id:
        account_id, record = auth.select_account(advance=False)
    return str(account_id or ""), dict(record or {})


@app.get("/v1/status")
async def status():
    state = auth.get_auth()
    status_source = state.source
    status_edition = state.edition
    status_host = state.host
    has_token = bool(state.token)
    token_ok = state.is_valid()
    if not state.token:
        account_id, record = _select_catalog_account()
        if account_id and record:
            status_source = str(record.get("source") or state.source)
            status_edition = str(record.get("edition") or state.edition)
            status_host = str(record.get("host") or state.host)
            has_token = bool(record.get("token"))
            token_ok = auth._record_valid(record)
    return {
        "status": "ok",
        "edition": status_edition,
        "source": status_source,
        "base_url": status_host,
        "web_base": WEB_BASE,
        "upstream_mode": UPSTREAM_MODE,
        "build_revision": os.environ.get("RELAY_BUILD_REVISION", "local"),
        "traework_native": {
            "enabled": traework_native_bridge.NativeBridgeConfig.from_env().enabled,
            "platform_supported": traework_native_bridge.NativeBridgeConfig.from_env().enabled_for_platform,
            "install_dir_configured": bool(
                traework_native_bridge.NativeBridgeConfig.from_env().install_dir
            ),
            "helper_url": traework_native_bridge.NativeBridgeConfig.from_env().bridge_url,
        },
        "tool_execution": "client",
        "capabilities": {
            "openai_tool_calls": True,
            "openai_responses": True,
            "responses_custom_tools": True,
            "responses_namespaces": True,
            "client_context": True,
            "tool_result_continuation": True,
            "parallel_tool_calls": True,
            "server_executes_caller_tools": False,
            "tool_upstreams": (
                ["raw"]
                if UPSTREAM_MODE in ("raw", "direct", "auto")
                else ["cli"]
                if UPSTREAM_MODE == "cli"
                else ["traework-native"]
                if UPSTREAM_MODE in ("traework-native", "native", "traework")
                else []
            ),
            "terminal_session_leases": True,
        },
        "has_token": has_token,
        "token_ok": token_ok,
        "session_idle_timeout_seconds": _CHAT_SESSION_TTL,
        "port": PORT,
        "cli": cli_client.get_cli_status(),
    }


@app.get("/api/allowlist")
async def api_allowlist_get():
    all_ids = []
    try:
        if UPSTREAM_MODE in ("solo", "solo-lite", "llm_utils_chat"):
            # The picker must offer what the upstream actually serves; the
            # legacy trae_client table lists models SOLO does not have.
            account_id, record = _select_catalog_account()
            token = str(record.get("token") or "").strip()
            user_id = str(record.get("user_id") or account_id or "")
            if token:
                async with httpx.AsyncClient(timeout=None) as client:
                    items = await trae_solo.get_models(client, token, user_id, force=False)
                all_ids = sorted({str(e.get("id", "")).strip() for e in items if e.get("id")})
        else:
            items = await trae_client.get_models(force=False)
            all_ids = sorted({str(e.get("id", "")).strip() for e in items if e.get("id")})
    except Exception as exc:
        logger.warning("allowlist fetch all ids failed: %s", exc)
    return {
        "success": True,
        "all": all_ids,
        "allowed": sorted(MODEL_ALLOWLIST),
    }


@app.post("/api/allowlist")
async def api_allowlist_post(req: Request):
    try:
        body = await req.json()
    except Exception:
        return JSONResponse({"success": False, "error": "invalid JSON body"}, status_code=400)
    ids = body.get("ids") if isinstance(body, dict) else None
    if not isinstance(ids, list):
        return JSONResponse({"success": False, "error": "ids array required"}, status_code=400)
    cleaned = sorted({trae_solo.canonical_model(str(m).strip()) for m in ids if str(m).strip()})
    MODEL_ALLOWLIST.clear()
    MODEL_ALLOWLIST.update(cleaned)
    _save_allowlist_file()
    return {"success": True, "count": len(cleaned), "ids": cleaned}


@app.get("/v1/models")
async def models(request: Request):
    force = request.query_params.get("refresh", "").lower() in {"1", "true", "yes"}
    # The console needs the full catalog to populate its picker; the allowlist
    # only narrows what external API clients see.  Without this, a small
    # allowlist would hide every other model from the console too, making the
    # list impossible to grow back.
    show_all = request.query_params.get("all", "").lower() in {"1", "true", "yes"}
    try:
        if UPSTREAM_MODE in ("solo", "solo-lite", "llm_utils_chat"):
            account_id, record = _select_catalog_account()
            token = str(record.get("token") or "").strip()
            if not token:
                raise RuntimeError("No Cloud-IDE-JWT token available")
            user_id = str(record.get("user_id") or account_id or "")
            async with httpx.AsyncClient(timeout=None) as client:
                items = await trae_solo.get_models(
                    client, token, user_id, force=force
                )
        else:
            items = await trae_client.get_models(force=force)
    except Exception as e:
        return _openai_error(502, str(e), "api_error")
    if MODEL_ALLOWLIST and not show_all:
        seen = {}
        for entry in items:
            mid = str(entry.get("id", "")).strip()
            key = mid.lower()
            if key not in {m.lower() for m in MODEL_ALLOWLIST}:
                continue
            if key not in seen or mid == key:
                # one entry per allowlist id; prefer the exact lowercase form
                seen[key] = entry
        items = list(seen.values())
    return {"object": "list", "data": items}


@app.post("/v1")
async def chat_v1(req: Request):
    return await handle_chat(req)


@app.post("/v1/chat")
async def chat_v1_chat(req: Request):
    return await handle_chat(req)


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    return await handle_chat(req)


@app.post("/v1/responses")
async def responses(req: Request):
    return await handle_responses(req)


@app.post("/api/model-test")
async def api_model_test(req: Request):
    """Probe one model end to end through the real dispatch path.

    Runs the same routing a client request would, so the result reflects actual
    connectivity rather than a config lookup. ``mode`` selects a plain text
    probe or a tool-call probe.
    """

    try:
        body = await req.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    model = str(body.get("model") or "").strip()
    if not model:
        return JSONResponse(
            {"success": False, "error": "model is required"}, status_code=400
        )
    mode = str(body.get("mode") or "text").strip().lower()
    if mode not in {"text", "tool"}:
        return JSONResponse(
            {"success": False, "error": "mode must be text or tool"}, status_code=400
        )
    try:
        timeout = float(body.get("timeout") or 120)
    except (TypeError, ValueError):
        timeout = 120.0
    timeout = max(10.0, min(timeout, 600.0))

    probe_tools = [
        {
            "type": "function",
            "function": {
                "name": "relay_probe",
                "description": "Echo a probe token back to the relay",
                "parameters": {
                    "type": "object",
                    "properties": {"token": {"type": "string"}},
                    "required": ["token"],
                },
            },
        }
    ]
    if mode == "tool":
        messages = [
            {
                "role": "user",
                "content": (
                    "Call relay_probe with token=\"pong\". Tool call only, "
                    "no explanation."
                ),
            }
        ]
        options: dict[str, Any] = {
            "tools": probe_tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
        }
    else:
        messages = [{"role": "user", "content": "Reply with exactly: pong"}]
        options = {}
    options["max_tokens"] = 64
    options = _bind_chat_session(
        messages,
        options,
        requested_session_id="probe-" + uuid_mod.uuid4().hex,
    )

    started = time.monotonic()
    try:
        result = await asyncio.wait_for(
            _dispatch_chat(messages, model, False, options),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        return JSONResponse(
            {
                "success": False,
                "model": model,
                "mode": mode,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "error": f"timed out after {int(timeout)}s",
            }
        )
    except Exception as exc:
        return JSONResponse(
            {
                "success": False,
                "model": model,
                "mode": mode,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "error": str(exc)[:400],
            }
        )

    elapsed_ms = int((time.monotonic() - started) * 1000)
    payload: dict[str, Any] = {}
    http_status = 200
    if isinstance(result, JSONResponse):
        http_status = result.status_code
        try:
            payload = json.loads(bytes(result.body).decode("utf-8"))
        except Exception:
            payload = {}
    elif isinstance(result, Mapping):
        payload = dict(result)
    if not isinstance(payload, dict):
        payload = {}
    upstream_error = payload.get("error")
    if http_status >= 400 or isinstance(upstream_error, Mapping):
        message = ""
        if isinstance(upstream_error, Mapping):
            message = str(upstream_error.get("message") or "")
        return JSONResponse(
            {
                "success": False,
                "model": model,
                "mode": mode,
                "elapsed_ms": elapsed_ms,
                "error": (message or f"upstream returned HTTP {http_status}")[:400],
            }
        )
    result = payload
    choice = ((result or {}).get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = str(message.get("content") or "")
    tool_calls = message.get("tool_calls") or []
    usage = (result or {}).get("usage") or {}
    empty_marker = "trae upstream returned an empty response" in content
    if mode == "tool":
        ok = bool(tool_calls)
    else:
        ok = bool(content.strip()) and not empty_marker
    return JSONResponse(
        {
            "success": ok,
            "model": model,
            "mode": mode,
            "elapsed_ms": elapsed_ms,
            "finish_reason": choice.get("finish_reason"),
            "provider_model_name": (result or {}).get("provider_model_name") or "",
            "reply": content[:200],
            "tool_calls": [
                {
                    "name": (call.get("function") or {}).get("name"),
                    "arguments": ((call.get("function") or {}).get("arguments") or "")[
                        :120
                    ],
                }
                for call in tool_calls
                if isinstance(call, dict)
            ],
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            },
            "error": None if ok else (
                "upstream returned an empty response"
                if empty_marker or not content.strip()
                else "no tool call was returned"
            ),
        }
    )


@app.get("/v1")
async def v1_index(request: Request):
    return await models(request)


# ---- Web login endpoints ----

@app.get("/web/login", response_class=HTMLResponse)
async def web_login():
    return _web_login_html()


START_AUTH_BAT = Path(__file__).resolve().parent.parent / "start_auth.bat"

def _helper_generated_at() -> str:
    return datetime.now(_CHECKIN_TIMEZONE).strftime("%Y-%m-%d %H:%M:%S")


def _helper_relay_url(request: Request, relay_param: str = "") -> str:
    """Resolve the deployment address to bake into a downloaded helper."""
    try:
        scheme = str(request.url.scheme or "http").lower()
    except (AttributeError, ValueError):
        scheme = "http"
    host_header = str(request.headers.get("host") or "").strip()
    trust_proxy = str(
        os.environ.get("TRAE_TRUST_PROXY_HEADERS", "1")
    ).strip().lower() not in ("0", "false", "no", "off")
    forwarded_proto = str(request.headers.get("x-forwarded-proto") or "") if trust_proxy else ""
    forwarded_host = str(request.headers.get("x-forwarded-host") or "") if trust_proxy else ""
    if forwarded_proto.split(",")[0].strip().lower() in ("http", "https"):
        scheme = forwarded_proto.split(",")[0].strip().lower()
    public_base = str(os.environ.get("TRAE_PUBLIC_BASE_URL") or "").strip()
    if public_base:
        return _normalize_relay_url(public_base)
    prefix = str(request.scope.get("root_path") or "").rstrip("/")
    candidates = _helper_candidate_hosts(
        public_base=public_base,
        forwarded_proto=forwarded_proto,
        forwarded_host=forwarded_host + prefix if forwarded_host else "",
        scheme=scheme,
        host=host_header + prefix if host_header else "",
    )
    browser_origin = str(relay_param or "").strip()
    if browser_origin:
        try:
            browser_base = _normalize_relay_url(browser_origin)
        except RelayURLError:
            browser_base = ""
        if browser_base:
            def origin(base: str) -> tuple[str, str, int]:
                parsed = urlsplit(_normalize_relay_url(base))
                return (
                    parsed.scheme,
                    parsed.hostname or "",
                    parsed.port or (443 if parsed.scheme == "https" else 80),
                )

            allowed_origins = set()
            for candidate in candidates[:-1]:
                try:
                    allowed_origins.add(origin(candidate))
                except RelayURLError:
                    continue
            if origin(browser_base) not in allowed_origins:
                raise RelayURLError("relay URL must match the deployment host or trusted proxy")
            candidates.insert(0, browser_base)
    return _pick_relay_url(candidates)


def _helper_payload(
    request: Request, kind: str, relay_param: str = ""
) -> tuple[str, str, str, str]:
    kind = (kind or "py").strip().lower()
    if kind not in HELPER_KINDS:
        raise RelayURLError(f"unsupported helper kind: {kind}")
    relay_url = _helper_relay_url(request, relay_param)
    listener_port = _normalize_listener_port(
        os.environ.get("WEB_LOGIN_LISTENER_PORT") or LOCAL_LISTENER_PORT
    )
    template = ""
    if not WEB_LOGIN_SCRIPT.exists():
        raise FileNotFoundError("web_login.py 未随镜像打包")
    if kind == "py":
        template = WEB_LOGIN_SCRIPT.read_text(encoding="utf-8")
    text = _render_auth_helper(
        kind,
        template=template,
        relay_url=relay_url,
        listener_port=listener_port,
        client_id=TRAE_CLIENT_ID,
        auth_url=TRAE_AUTH_URL,
        generated_at=_helper_generated_at(),
    )
    filename = _helper_file_name(kind)
    return text, filename, _helper_media_type(kind), relay_url


@app.get("/web/login/download")
async def web_login_download(
    request: Request,
    as_param: str = Query("py", alias="as"),
    relay_param: str = Query("", alias="relay"),
):
    """Serve the local authorization helper with this deployment's address baked in."""
    try:
        payload, filename, media, relay_url = _helper_payload(request, as_param, relay_param)
    except FileNotFoundError as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=404)
    except RelayURLError as exc:
        return JSONResponse({"success": False, "error": f"授权助手生成参数无效: {exc}"}, status_code=400)
    except OSError as exc:
        return JSONResponse({"success": False, "error": f"读取模板失败: {exc}"}, status_code=500)
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "no-store",
        "X-Relay-Base-Url": relay_url,
    }
    return Response(content=payload.encode("utf-8"), media_type=media, headers=headers)


@app.get("/web/login/helper-info")
async def web_login_helper_info(request: Request, relay_param: str = Query("", alias="relay")):
    """Report the address that generated downloads will embed."""
    try:
        relay_url = _helper_relay_url(request, relay_param)
        listener_port = _normalize_listener_port(
            os.environ.get("WEB_LOGIN_LISTENER_PORT") or LOCAL_LISTENER_PORT
        )
    except RelayURLError as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)
    return JSONResponse(
        {
            "success": True,
            "relay_url": relay_url,
            "listener_port": listener_port,
            "generated_py": "/web/login/download?as=py",
            "generated_bat": "/web/login/download?as=bat",
            "generated_sh": "/web/login/download?as=sh",
            "relay_version": app.version,
            "revision": str(os.environ.get("RELAY_BUILD_REVISION") or "local"),
        }
    )


# Static app assets for the console (favicon and the like). A fixed allowlist
# instead of a directory mount: nothing outside this list is ever served.
_ASSETS_DIR = Path(__file__).resolve().parent / "web" / "assets"
_ASSET_TYPES = {
    ".ico": "image/x-icon",
    ".png": "image/png",
}

@app.get("/web/assets/{name}")
async def web_asset(name: str):
    safe = Path(name).name  # block traversal; files live flat in assets/
    path = _ASSETS_DIR / safe
    if path.suffix.lower() not in _ASSET_TYPES or not path.is_file():
        return JSONResponse({"error": "asset not found"}, status_code=404)
    return FileResponse(
        path,
        media_type=_ASSET_TYPES[path.suffix.lower()],
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/authorize", response_class=HTMLResponse)
async def oauth_callback(request: Request):
    parsed = await _parse_oauth_params(dict(request.query_params))
    trace_id = request.query_params.get("loginTraceID") or request.query_params.get("login_trace_id") or ""
    if not parsed.get("token"):
        return HTMLResponse(
            _oauth_result_html(False, "未收到有效的 userJwt，请确认已登录 trae.cn", trace_id),
            status_code=400,
        )
    try:
        auth.add_account(parsed)
    except ValueError as e:
        return HTMLResponse(_oauth_result_html(False, str(e), trace_id), status_code=400)
    return HTMLResponse(_oauth_result_html(True, "登录成功，凭证已写入服务器", trace_id))


@app.post("/api/web-auth")
async def web_auth(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)

    token = body.get("token") or body.get("accessToken") or ""
    if not token:
        return JSONResponse({"success": False, "error": "token is required"}, status_code=400)

    parsed = {
        "token": token,
        "refresh_token": body.get("refreshToken") or body.get("refresh_token") or "",
        "user_id": body.get("userId") or body.get("user_id") or "",
        "tenant_id": body.get("tenantId") or body.get("tenant_id") or "",
        "region": body.get("region") or "",
        "ai_region": body.get("aiRegion") or body.get("ai_region") or "",
        "host": body.get("host") or "",
        "expired_at": body.get("expiredAt") or body.get("expired_at") or body.get("tokenExpires") or "",
        "refresh_expired_at": body.get("refreshExpiredAt") or body.get("refresh_expired_at") or body.get("refreshExpires") or "",
        "client_id": body.get("clientId") or body.get("client_id") or body.get("clientID") or "",
        "web_id": body.get("webId") or body.get("web_id") or "",
        "biz_user_id": body.get("bizUserId") or body.get("biz_user_id") or "",
        "user_unique_id": body.get("userUniqueId") or body.get("user_unique_id") or "",
        "scope": body.get("scope") or "",
        "tenant": body.get("tenant") or "",
        "app_language": body.get("appLanguage") or body.get("app_language") or "",
        "user_region": body.get("userRegion") or body.get("user_region") or "",
        "user_identity": body.get("userIdentity") or body.get("user_identity") or "",
        "screen_name": body.get("screenName") or body.get("screen_name") or "",
    }
    label = body.get("label") or ""
    try:
        account_id = auth.add_account(parsed, label=label)
    except ValueError as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=400)

    record = auth.get_account_record(account_id)
    return JSONResponse({
        "success": True,
        "account_id": account_id,
        "has_token": bool(record.get("token")),
        "user_id": record.get("user_id") or "",
    })


@app.get("/api/checkin/status")
async def api_checkin_status():
    try:
        account_id, record = _select_catalog_account()
        token = str(record.get("token") or "").strip()
        if not token:
            raise RuntimeError("No available account for checkin status")
        data = await trae_client.fetch_checkin_credits_status(token, account_id)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=502)
    return JSONResponse({"success": True, "data": data})

@app.get("/api/checkin/accounts")
async def api_checkin_accounts(request: Request):
    """Refresh daily checkin state only for every stored account.

    Entitlement credits use a different upstream API and are intentionally
    refreshed through ``/api/checkin/credits/accounts``. Keeping these probes
    apart stops an ordinary dashboard refresh from creating extra checkin
    traffic while a user is recovering from code 9074.

    The console polls this endpoint while it is open, so a probe newer than
    ``CONSOLE_ACCOUNT_TTL`` is served from cache.  ``fresh=1`` (the manual
    refresh button) always probes.
    """
    force = request.query_params.get("fresh", "").lower() in {"1", "true", "yes"}
    raw_accounts = auth.get_accounts_raw()

    async def _query_one(aid: str, rec: dict) -> dict:
        row = _cached_checkin_account_snapshot(aid, rec)
        if not (rec.get("token") or ""):
            row["error"] = "No token"
            return row
        if not force and _console_probe_is_fresh(aid):
            row["cached"] = True
            return row
        try:
            async with _checkin_account_lock(aid):
                row.update(
                    await _fetch_checkin_status_snapshot(
                        aid, rec, use_cached_on_cooldown=True
                    )
                )
            _CONSOLE_PROBE_AT[aid] = time.time()
        except Exception as e:
            # Remember the failure too: a broken account must not be re-probed
            # on every console poll.
            _CONSOLE_PROBE_AT[aid] = time.time()
            row["error"] = str(e)
        return row

    results = await asyncio.gather(
        *[_query_one(aid, rec) for aid, rec in raw_accounts],
        return_exceptions=True,
    )
    for idx, item in enumerate(results):
        if isinstance(item, BaseException):
            aid, rec = raw_accounts[idx]
            results[idx] = {
                **_cached_checkin_account_snapshot(aid, rec),
                "error": str(item),
            }
    return JSONResponse({"success": True, "accounts": results})


@app.get("/api/checkin/credits/accounts")
async def api_checkin_credits_accounts():
    """Refresh entitlement credits only for every stored account.

    This endpoint never calls the daily-checkin status API. It is deliberately
    separate from ``/api/checkin/accounts`` so credits refreshes cannot create
    extra checkin probes or interfere with claim cooldown handling.
    """
    raw_accounts = auth.get_accounts_raw()

    async def _query_one(aid: str, rec: dict) -> dict:
        row = _cached_checkin_account_snapshot(aid, rec)
        if not (rec.get("token") or ""):
            row["error"] = "No token"
            return row
        try:
            async with _checkin_account_lock(aid):
                row.update(await _fetch_credit_account_snapshot(aid, rec))
        except Exception as e:
            row["error"] = str(e)
        return row

    results = await asyncio.gather(
        *[_query_one(aid, rec) for aid, rec in raw_accounts],
        return_exceptions=True,
    )
    for idx, item in enumerate(results):
        if isinstance(item, BaseException):
            aid, rec = raw_accounts[idx]
            results[idx] = {
                **_cached_checkin_account_snapshot(aid, rec),
                "error": str(item),
            }
    return JSONResponse({"success": True, "accounts": results})


@app.get("/api/checkin/credits/{account_id}")
async def api_checkin_credits(account_id: str):
    """Fetch general account credits for one account without querying checkin.

    Keep this dynamic route after ``/api/checkin/credits/accounts``. Starlette
    resolves routes in declaration order, so placing it first makes the bulk
    path look like an account whose id is literally ``accounts``.
    """
    rec = auth.get_account_record(account_id)
    token = rec.get("token") or ""
    if not token:
        return JSONResponse(
            {"success": False, "error": "account not found or token missing"},
            status_code=404,
        )
    try:
        raw = await trae_client.fetch_account_credits(token)
        parsed = trae_client.parse_account_credits(raw)
        auth.merge_account_credits(account_id, {"account_credits": parsed})
        return JSONResponse(
            {
                "success": True,
                "id": account_id,
                "credits": parsed,
                "raw": raw,
            }
        )
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=502)

def _sub_credits(total: dict | None, general: dict | None) -> dict | None:
    """Calculate work-specific credits = total - general."""
    if not total or not general:
        return None
    if total.get("unlimited") or general.get("unlimited"):
        return {"total_limit": -1, "used": 0, "remaining": None, "unlimited": True}
    t_limit = total.get("total_limit") or 0
    g_limit = general.get("total_limit") or 0
    t_used = total.get("used") or 0
    g_used = general.get("used") or 0
    wt = max(t_limit - g_limit, 0)
    wu = max(t_used - g_used, 0)
    return {
        "total_limit": wt,
        "used": wu,
        "remaining": max(wt - wu, 0),
        "unlimited": False,
    }

async def _fetch_full_credits(token: str) -> dict:
    """Fetch general credits and the combined (all-packs) credits for one token.

    Upstream semantics:
      - req_source=1 returns only general IDE packs (account_credits).
      - req_source=0/2 returns all packs, i.e. the actual TOTAL credits.
    So total_credits = req_source=0 result, and work_credits = total - general.
    """
    raw_ac, raw_total = await asyncio.gather(
        trae_client.fetch_account_credits(token),
        trae_client.fetch_account_total_credits(token),
        return_exceptions=True,
    )
    if isinstance(raw_ac, BaseException) and isinstance(raw_total, BaseException):
        raise RuntimeError(
            "Trae credits query failed: general and total credits are unavailable"
        ) from raw_ac
    account_credits = (
        None
        if isinstance(raw_ac, BaseException)
        else trae_client.parse_account_credits(raw_ac)
    )
    total_credits = (
        None
        if isinstance(raw_total, BaseException)
        else trae_client.parse_account_credits(raw_total)
    )
    work_credits = _sub_credits(total_credits, account_credits)
    return {
        "account_credits": account_credits,
        "work_credits": work_credits,
        "total_credits": total_credits,
    }


def _cached_checkin_account_snapshot(
    account_id: str, rec: dict | None = None
) -> dict:
    """Build one dashboard row from the persisted cache without an upstream call."""
    record = rec if rec is not None else auth.get_account_record(account_id)
    cached = dict(record.get("checkin") or {})
    return {
        "success": True,
        "id": account_id,
        "user_id": record.get("user_id", account_id),
        "label": record.get("label") or record.get("user_id") or account_id,
        "source": record.get("source", ""),
        "has_token": bool(record.get("token")),
        "is_valid": bool(record.get("token")),
        "model_enabled": auth._record_model_enabled(record),
        "expires": record.get("expired_at", ""),
        "checked_in": cached.get("checked_in"),
        "credits": cached.get("credits"),
        "checkin_enable": cached.get("enable"),
        "account_credits": cached.get("account_credits"),
        "work_credits": cached.get("work_credits"),
        "total_credits": cached.get("total_credits"),
        "checkin_updated_at": record.get(
            "checkin_status_updated_at", record.get("checkin_updated_at", 0)
        ),
        "credits_updated_at": record.get("credits_updated_at", 0),
        "checkin": cached,
    }


def _checkin_cache_is_today(record: dict) -> bool:
    """Only trust a cached checked-in flag for today's Trae CN business day."""
    try:
        updated_at = float(record.get("checkin_status_updated_at") or 0)
    except (TypeError, ValueError):
        return False
    if updated_at <= 0:
        return False
    updated_date = datetime.fromtimestamp(updated_at, _CHECKIN_TIMEZONE).date()
    current_date = datetime.fromtimestamp(time.time(), _CHECKIN_TIMEZONE).date()
    return updated_date == current_date


def _checkin_response_is_rate_limited(data: dict) -> bool:
    return isinstance(data, dict) and (
        data.get("code") == 9074 or data.get("_error_code") == 9074
    )


def _checkin_auth_failed(data: dict) -> bool:
    """Detect a server-side token invalidation inside a business-code response."""
    if not isinstance(data, dict):
        return False
    if data.get("code") == 1001:
        return True
    text = str(data.get("message") or data.get("error") or "")
    return "not able to authenticate" in text


def _credits_auth_failed(exc: BaseException) -> bool:
    """Detect a server-side token invalidation inside a credits fetch error."""
    text = str(exc)
    return "[401]" in text or "not able to authenticate" in text


async def _fetch_credit_account_snapshot(
    account_id: str, rec: dict | None = None
) -> dict:
    """Refresh entitlement credits only, preserving cached daily-checkin state."""
    record = rec if rec is not None else auth.get_account_record(account_id)
    token = record.get("token") or ""
    if not token:
        raise KeyError("account not found or token missing")

    try:
        full = await _fetch_full_credits(token)
    except Exception as exc:
        if _credits_auth_failed(exc) and await auth.refresh_account(account_id):
            fresh = auth.get_account_record(account_id)
            full = await _fetch_full_credits(fresh.get("token") or "")
        else:
            raise
    patch = {key: value for key, value in full.items() if value is not None}
    merged = (
        auth.merge_account_credits(account_id, patch)
        if patch
        else dict(record.get("checkin") or {})
    )
    row = _cached_checkin_account_snapshot(account_id, record)
    row.update(
        {
            "account_credits": merged.get("account_credits"),
            "work_credits": merged.get("work_credits"),
            "total_credits": merged.get("total_credits"),
            "checkin": merged,
        }
    )
    return row


async def _fetch_checkin_status_snapshot(
    account_id: str,
    rec: dict | None = None,
    *,
    respect_pending: bool = True,
    use_cached_on_cooldown: bool = False,
) -> dict:
    """Refresh daily-checkin state only, never entitlement credits."""
    record = rec if rec is not None else auth.get_account_record(account_id)
    token = record.get("token") or ""
    if not token:
        raise KeyError("account not found or token missing")

    cached_row = _cached_checkin_account_snapshot(account_id, record)
    # The 9074 cooldown belongs to the *claim* endpoint only. Probing showed the
    # status endpoint keeps answering code=0 during that window, so skipping it
    # here only pinned the dashboard to a stale checked_in=false.
    cooldown_remaining = (
        _checkin_cooldown_remaining(account_id) if use_cached_on_cooldown else 0
    )
    if use_cached_on_cooldown:
        status_cooldown = _checkin_status_cooldown_remaining(account_id)
        if status_cooldown:
            # The status endpoint itself answered 9074 recently; probing again
            # only extends that window.
            return {
                **cached_row,
                "success": False,
                "stale": True,
                "rate_limited": True,
                "retryable": True,
                "retry_after_seconds": status_cooldown,
                "error": (
                    "Trae checkin status skipped [9074]: local cooldown active; "
                    f"retry after at least {status_cooldown}s"
                ),
            }

    status = await trae_client.fetch_checkin_credits_status(token, account_id)
    if _checkin_auth_failed(status):
        if await auth.refresh_account(account_id):
            fresh = auth.get_account_record(account_id)
            status = await trae_client.fetch_checkin_credits_status(
                fresh.get("token") or "", account_id
            )
    if _checkin_response_is_rate_limited(status):
        retry_after = _checkin_start_cooldown(account_id)
        _CHECKIN_STATUS_COOLDOWN_UNTIL[account_id] = time.monotonic() + retry_after
        return {
            **cached_row,
            "success": False,
            "rate_limited": True,
            "data": status,
            "retryable": True,
            "retry_after_seconds": retry_after,
            "error": _checkin_claim_error(status),
        }

    # A successful claim can be visible at the status endpoint a little later.
    # Keep accepted state monotonic during the grace window without issuing
    # extra automatic verification probes.
    now = time.monotonic()
    accepted_until = _CHECKIN_ACCEPTED_UNTIL.get(account_id, 0.0)
    if status.get("checked_in") is True:
        _CHECKIN_ACCEPTED_UNTIL.pop(account_id, None)
        status = {**status, "verification_pending": False}
        # The account is done for today, so a leftover 9074 backoff would only
        # block tomorrow's first claim. Retire it together with the cooldown.
        _CHECKIN_COOLDOWN_UNTIL.pop(account_id, None)
        _CHECKIN_STATUS_COOLDOWN_UNTIL.pop(account_id, None)
        if _checkin_retry_state(account_id)[0]:
            _checkin_clear_retry_state(account_id)
    elif respect_pending and accepted_until > now:
        status = {
            **status,
            "checked_in": True,
            "verification_pending": True,
        }
    elif accepted_until:
        _CHECKIN_ACCEPTED_UNTIL.pop(account_id, None)

    merged = auth.merge_account_checkin(account_id, status)
    row = {
        **cached_row,
        "checked_in": status.get("checked_in"),
        "credits": status.get("credits"),
        "checkin_enable": status.get("enable"),
        "checkin": status,
        "account_credits": merged.get("account_credits"),
        "work_credits": merged.get("work_credits"),
        "total_credits": merged.get("total_credits"),
        "checkin_updated_at": auth.get_account_record(account_id).get(
            "checkin_status_updated_at",
            auth.get_account_record(account_id).get(
                "checkin_updated_at", cached_row.get("checkin_updated_at", 0)
            ),
        ),
    }
    if cooldown_remaining and status.get("checked_in") is not True:
        # Report the live status and keep the claim window visible so the UI
        # does not invite a claim the upstream will reject with 9074.
        row.update(
            {
                "claim_rate_limited": True,
                "retryable": True,
                "retry_after_seconds": cooldown_remaining,
            }
        )
    return row


async def _fetch_checkin_account_snapshot(
    account_id: str,
    rec: dict | None = None,
    *,
    respect_pending: bool = True,
) -> dict:
    """Backward-compatible name for a checkin-only account refresh."""
    return await _fetch_checkin_status_snapshot(
        account_id,
        rec,
        respect_pending=respect_pending,
        use_cached_on_cooldown=True,
    )

def _checkin_claim_error(data: dict) -> str:
    """Format an upstream business-code failure without hiding its cause."""
    data = data if isinstance(data, dict) else {}
    code = data.get("code")
    message = data.get("message") or data.get("error") or "unknown upstream error"
    if code == 9074:
        retry_after = max(1, int(CHECKIN_RETRY_AFTER))
        message = f"{message}; upstream rate limit, retry after at least {retry_after}s"
    return f"Trae checkin failed [{code}]: {message}"


def _checkin_claim_ok(data: dict) -> bool:
    """Only code=0 is a successful claim; HTTP 200 alone is insufficient."""
    return isinstance(data, dict) and data.get("code") == 0


def _checkin_account_lock(account_id: str) -> asyncio.Lock:
    """Return an account lock that is safe across test event loops/reloads."""
    lock = _CHECKIN_ACCOUNT_LOCKS.get(account_id)
    current_loop = asyncio.get_running_loop()
    bound_loop = getattr(lock, "_loop", None) if lock is not None else None
    if lock is None or (bound_loop is not None and bound_loop is not current_loop):
        lock = asyncio.Lock()
        _CHECKIN_ACCOUNT_LOCKS[account_id] = lock
    return lock


def _checkin_claim_gate() -> asyncio.Lock:
    """Serialize actual upstream claims and enforce the configured interval."""
    global _CHECKIN_CLAIM_GATE, _CHECKIN_CLAIM_GATE_LOOP
    current_loop = asyncio.get_running_loop()
    if _CHECKIN_CLAIM_GATE is None or _CHECKIN_CLAIM_GATE_LOOP is not current_loop:
        _CHECKIN_CLAIM_GATE = asyncio.Lock()
        _CHECKIN_CLAIM_GATE_LOOP = current_loop
    return _CHECKIN_CLAIM_GATE


def _checkin_status_cooldown_remaining(account_id: str) -> int:
    """Return the remaining window after the *status* endpoint returned 9074.

    This is deliberately in-memory only: a claim-side 9074 is common and
    persisted, while a status-side 9074 is rare and must not survive a restart
    as a permanent read block.
    """

    until = _CHECKIN_STATUS_COOLDOWN_UNTIL.get(account_id, 0.0)
    remaining = until - time.monotonic()
    if remaining <= 0:
        _CHECKIN_STATUS_COOLDOWN_UNTIL.pop(account_id, None)
        return 0
    return max(1, int(remaining))


def _console_probe_is_fresh(account_id: str) -> bool:
    """True when the console may reuse the last probe instead of hitting Trae."""
    last = _CONSOLE_PROBE_AT.get(account_id, 0.0)
    return last > 0 and (time.time() - last) < CONSOLE_ACCOUNT_TTL


def _checkin_cooldown_remaining(account_id: str) -> int:
    until = _CHECKIN_COOLDOWN_UNTIL.get(account_id, 0.0)
    remaining = until - time.monotonic()
    if remaining <= 0:
        _CHECKIN_COOLDOWN_UNTIL.pop(account_id, None)
        # Fall back to persisted wall-clock retry deadline so a container
        # restart does not immediately re-hammer a still-limited upstream.
        rec = auth.get_account_record(account_id)
        checkin = rec.get("checkin") or {}
        backoff = float(checkin.get("retry_backoff") or 0)
        updated = float(checkin.get("retry_updated_at") or 0)
        if backoff > 0 and updated > 0:
            persisted_remaining = (updated + backoff) - time.time()
            if persisted_remaining > 0:
                remaining = persisted_remaining
    if remaining <= 0:
        return 0
    return max(1, int(remaining + 0.999))


def _checkin_retry_state(account_id: str) -> tuple[float, int]:
    """Return persisted (retry_after_backoff, consecutive_9074_count)."""
    rec = auth.get_account_record(account_id)
    checkin = rec.get("checkin") or {}
    backoff = float(checkin.get("retry_backoff") or 0)
    count = int(checkin.get("retry_9074_count") or 0)
    return backoff, count


def _checkin_persist_retry_state(
    account_id: str, backoff: float, count: int
) -> None:
    auth.merge_account_retry(
        account_id,
        {
            "retry_backoff": backoff,
            "retry_9074_count": count,
            "retry_updated_at": time.time(),
        },
    )


def _checkin_clear_retry_state(account_id: str) -> None:
    auth.merge_account_retry(
        account_id,
        {
            "retry_backoff": 0,
            "retry_9074_count": 0,
        },
    )


def _checkin_next_backoff(account_id: str) -> float:
    """Exponential backoff for one account's 9074 streak."""
    _, count = _checkin_retry_state(account_id)
    base = max(1.0, float(CHECKIN_RETRY_AFTER))
    # 9074 is an upstream capacity signal ("too many users"), not a penalty for
    # this account, and each retry now also rotates the device id. Escalate
    # gently so a still-unclaimed account keeps getting attempts within the
    # day instead of parking on the hour-long ceiling.
    backoff = base * (2 ** min(count, CHECKIN_9074_BACKOFF_EXPONENT_CAP))
    max_backoff = max(base, float(CHECKIN_9074_MAX_BACKOFF))
    return max(base, min(backoff, max_backoff))


def _checkin_start_cooldown(account_id: str, retry_after: float | None = None) -> int:
    """Start one account's local cooldown after an upstream 9074 response."""
    if retry_after is None:
        retry_after = _checkin_next_backoff(account_id)
    retry_after = max(1, int(retry_after))
    _CHECKIN_COOLDOWN_UNTIL[account_id] = time.monotonic() + retry_after
    _, count = _checkin_retry_state(account_id)
    _checkin_persist_retry_state(account_id, float(retry_after), count + 1)
    return retry_after


def _checkin_mark_accepted(account_id: str, snapshot: dict, *, pending: bool) -> None:
    """Persist a successful claim without allowing missing fields to erase cache."""
    cached = auth.get_account_record(account_id).get("checkin") or {}
    checkin = dict(cached)
    checkin.update(snapshot.get("checkin") or {})
    checkin["checked_in"] = True
    if pending:
        checkin["verification_pending"] = True
    else:
        checkin.pop("verification_pending", None)
    for key in ("account_credits", "work_credits", "total_credits"):
        value = snapshot.get(key)
        if value is not None:
            checkin[key] = value
    auth.merge_account_checkin(account_id, checkin)


def _checkin_cooldown_payload(snapshot: dict, retry_after: int) -> dict:
    data = {
        "code": 9074,
        "message": "local cooldown active; upstream claim was not sent",
    }
    return {
        **snapshot,
        "success": False,
        "skipped": True,
        "claim_sent": False,
        "data": data,
        "retryable": True,
        "retry_after_seconds": retry_after,
        "error": f"Trae checkin skipped [9074]: local cooldown active; retry after at least {retry_after}s",
    }


def _checkin_device_rotation_enabled() -> bool:
    """Whether a 9074 claim may rotate to a fresh device id.

    Set ``TRAE_CHECKIN_NO_DEVICE_ROTATION=1`` to keep one fixed id per account.
    """

    return str(
        os.environ.get("TRAE_CHECKIN_NO_DEVICE_ROTATION", "")
    ).strip().lower() not in {"1", "true", "yes", "on"}


async def _claim_checkin_throttled(account_id: str, token: str) -> tuple[dict | None, int]:
    """Send at most one claim after account cooldown and global spacing checks."""
    remaining = _checkin_cooldown_remaining(account_id)
    if remaining:
        return None, remaining

    global _CHECKIN_NEXT_CLAIM_AT
    async with _checkin_claim_gate():
        remaining = _checkin_cooldown_remaining(account_id)
        if remaining:
            return None, remaining
        wait_for = max(0.0, _CHECKIN_NEXT_CLAIM_AT - time.monotonic())
        if wait_for:
            await asyncio.sleep(wait_for)
        try:
            data = await trae_client.claim_checkin_credits(token, account_id)
        finally:
            _CHECKIN_NEXT_CLAIM_AT = time.monotonic() + max(0.0, CHECKIN_INTERVAL)

        if data.get("code") == 9074:
            # 9074 is scoped to the device id, not the account: the same token
            # claims successfully on a freshly derived id. Rotate once and retry
            # before falling back to a timed cooldown.
            if _checkin_device_rotation_enabled() and trae_client.rotate_checkin_device_id(
                token, account_id
            ):
                logger.info(
                    "checkin 9074 account=%s: rotated device id, retrying once",
                    account_id,
                )
                try:
                    data = await trae_client.claim_checkin_credits(token, account_id)
                finally:
                    _CHECKIN_NEXT_CLAIM_AT = time.monotonic() + max(
                        0.0, CHECKIN_INTERVAL
                    )
        if data.get("code") == 9074:
            retry_after = _checkin_start_cooldown(account_id)
            until = time.monotonic() + retry_after
            _CHECKIN_NEXT_CLAIM_AT = max(_CHECKIN_NEXT_CLAIM_AT, until)
            return data, retry_after
        if _checkin_claim_ok(data):
            _CHECKIN_COOLDOWN_UNTIL.pop(account_id, None)
            _checkin_clear_retry_state(account_id)
        return data, 0


_CHECKIN_HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "checkin_history.json"


def _extract_checkin_credits(payload: Any, depth: int = 0) -> Any:
    """Find today's credited amount anywhere in a checkin status payload."""
    if depth > 4 or not isinstance(payload, Mapping):
        return None
    for key in ("credits", "extra_credits", "credit_amount", "credits_float"):
        value = _number_value(payload.get(key))
        if value is not None:
            return value
    for value in payload.values():
        found = _extract_checkin_credits(value, depth + 1)
        if found is not None:
            return found
    return None


def _append_checkin_history(account_id: str, credits: Any) -> None:
    """Persist one accepted check-in (time + credits) for the console."""
    try:
        payload = {"version": 1, "records": []}
        if _CHECKIN_HISTORY_PATH.exists():
            try:
                loaded = json.loads(_CHECKIN_HISTORY_PATH.read_text("utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("records"), list):
                    payload = loaded
            except Exception:
                pass
        record = auth.get_account_record(account_id) or {}
        payload["records"].append({
            "account_id": account_id,
            "label": record.get("label") or account_id,
            "credits": _number_value(credits),
            "timestamp": time.time(),
        })
        payload["records"] = payload["records"][-50:]
        _CHECKIN_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = _CHECKIN_HISTORY_PATH.with_name(_CHECKIN_HISTORY_PATH.name + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8")
        os.replace(temporary, _CHECKIN_HISTORY_PATH)
    except Exception as exc:
        logger.warning("checkin history could not be saved: %s", exc)


async def _claim_checkin_account(account_id: str) -> dict:
    """Lock, use today's cache when available, and send at most one claim."""
    lock = _checkin_account_lock(account_id)
    async with lock:
        record = auth.get_account_record(account_id)
        token = record.get("token") or ""
        if not token:
            return {
                "success": False,
                "id": account_id,
                "error": "account not found or token missing",
            }

        before = _cached_checkin_account_snapshot(account_id, record)
        accepted_recently = _CHECKIN_ACCEPTED_UNTIL.get(account_id, 0.0) > time.monotonic()
        if accepted_recently:
            before["checked_in"] = True
            before["verification_pending"] = True
        if before.get("checked_in") is True and (
            accepted_recently or _checkin_cache_is_today(record)
        ):
            _CHECKIN_COOLDOWN_UNTIL.pop(account_id, None)
            _checkin_clear_retry_state(account_id)
            return {
                **before,
                "success": True,
                "skipped": True,
                "claim_sent": False,
                "data": {"code": 0, "message": "already checked in, skipped"},
            }

        cooldown = _checkin_cooldown_remaining(account_id)
        if cooldown:
            return _checkin_cooldown_payload(before, cooldown)

        try:
            data, retry_after = await _claim_checkin_throttled(account_id, token)
        except Exception as exc:
            return {**before, "success": False, "claim_sent": False, "error": str(exc)}

        if data is None:
            return _checkin_cooldown_payload(before, retry_after)

        if _checkin_auth_failed(data) and await auth.refresh_account(account_id):
            # Server-side token invalidation: rotate this account and retry the
            # claim once instead of surfacing a transient auth error.
            fresh = auth.get_account_record(account_id)
            data, retry_after = await _claim_checkin_throttled(
                account_id, fresh.get("token") or ""
            )
            if data is None:
                return _checkin_cooldown_payload(before, retry_after)

        if data.get("code") == 9074:
            # A 9074 response is already a rate-limit signal.  Querying status
            # immediately after it only compounds the upstream frequency limit.
            payload = _checkin_cooldown_payload(before, retry_after)
            payload["skipped"] = False
            payload["claim_sent"] = True
            payload["data"] = data
            payload["error"] = _checkin_claim_error(data)
            return payload

        if not _checkin_claim_ok(data):
            return {
                **before,
                "success": False,
                "skipped": False,
                "claim_sent": True,
                "data": data,
                "error": _checkin_claim_error(data),
            }

        # Code 0 is an accepted claim.  Persist it immediately; the explicit
        # status button can verify later without making the claim path noisy.
        _CHECKIN_ACCEPTED_UNTIL[account_id] = time.monotonic() + max(
            10.0, float(CHECKIN_RETRY_AFTER)
        )
        _CHECKIN_COOLDOWN_UNTIL.pop(account_id, None)
        _checkin_clear_retry_state(account_id)
        latest = {**before, "checked_in": True, "verification_pending": True}
        _checkin_mark_accepted(account_id, latest, pending=True)
        # The claim response itself carries no amount; query today's status
        # once to learn what was actually credited.
        claimed_credits = None
        try:
            status_payload = await trae_client.fetch_checkin_credits_status(
                record.get("token") or "", account_id
            )
            claimed_credits = _extract_checkin_credits(status_payload)
        except Exception as exc:
            logger.warning("checkin status after claim failed: %s", exc)
        _append_checkin_history(account_id, claimed_credits)

        payload = {
            **latest,
            "success": True,
            "claimed_credits": claimed_credits,
            "skipped": False,
            "claim_sent": True,
            "data": data,
            "checked_in": True,
        }
        payload["verification_pending"] = True
        return payload


@app.post("/api/checkin/claim-all")
async def api_checkin_claim_all():
    """One-click polling checkin for every stored account.

    Claims are strictly ordered, and this endpoint does not perform a status or
    credit refresh.  The separate dashboard query buttons own those reads;
    keeping them out of this path prevents a claim burst from becoming a 9074
    burst as well.
    """
    raw_accounts = list(auth.get_accounts_raw())
    results = []
    for aid, rec in raw_accounts:
        token = rec.get("token") or ""
        row = _cached_checkin_account_snapshot(aid, rec)
        if not token:
            row["success"] = False
            row["skipped"] = False
            row["error"] = "No token"
            results.append(row)
            continue
        claimed = await _claim_checkin_account(row["id"])
        results.append({**row, **claimed})
    return JSONResponse({"success": True, "accounts": results, "interval": CHECKIN_INTERVAL})

@app.post("/api/checkin/claim-credits")
async def api_checkin_claim_credits():
    """Credit-ordered polling checkin.

    First fetches total entitlement credits for every account, sorts
    accounts by remaining credits descending (higher credits first),
    then processes them one by one with the standard interval.
    """
    results = []
    raw_accounts = list(auth.get_accounts_raw())
    records_by_id = {account_id: record for account_id, record in raw_accounts}
    enriched = []

    for aid, rec in raw_accounts:
        token = rec.get("token") or ""
        label = rec.get("label") or rec.get("user_id") or aid
        row = {
            "id": aid,
            "label": label,
            "user_id": rec.get("user_id", ""),
        }
        if not token:
            row["success"] = False
            row["error"] = "No token"
            row["credits_sort"] = -1
            enriched.append(row)
            continue

        cached = rec.get("checkin") or {}
        row["checked_in"] = cached.get("checked_in")
        row["checkin"] = cached

        credits_sort = 0
        try:
            full = await _fetch_full_credits(token)
            row.update(full)
            parsed = full.get("account_credits") or {}
            # Prefer total credits for the "credit-priority" sort key so work
            # and general entitlements both count toward account priority.
            total_parsed = full.get("total_credits") or {}
            credits_sort = total_parsed.get("remaining") or total_parsed.get("total_limit") or parsed.get("remaining") or parsed.get("total_limit") or 0
            if total_parsed.get("unlimited") or parsed.get("unlimited"):
                credits_sort = 999999999
            fresh_checkin = dict(rec.get("checkin") or {})
            fresh_checkin.update({key: value for key, value in full.items() if value is not None})
            row["checkin"] = auth.merge_account_credits(aid, fresh_checkin)
        except Exception:
            row["account_credits"] = None
            credits_sort = 0

        row["credits_sort"] = credits_sort
        enriched.append(row)

    # Sort by credits descending (richer accounts first)
    enriched.sort(key=lambda x: x.get("credits_sort", 0), reverse=True)

    for row in enriched:
        if row.get("error"):
            results.append(row)
            continue
        if row.get("checked_in") is True and _checkin_cache_is_today(
            records_by_id.get(row["id"], {})
        ):
            row["success"] = True
            row["skipped"] = True
            row["data"] = {"code": 0, "message": "already checked in, skipped"}
            results.append(row)
            continue
        claimed = await _claim_checkin_account(row["id"])
        results.append({**row, **claimed})

    for r in results:
        if "credits_sort" in r:
            del r["credits_sort"]

    return JSONResponse({"success": True, "accounts": results, "interval": CHECKIN_INTERVAL})

@app.get("/api/checkin/account/{account_id}")
async def api_checkin_account_status(account_id: str):
    """Refresh only the requested account without sending a claim."""
    try:
        return JSONResponse(await _fetch_checkin_account_snapshot(account_id))
    except KeyError as exc:
        return JSONResponse({"success": False, "error": str(exc.args[0])}, status_code=404)
    except Exception as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=502)


@app.post("/api/checkin/account/{account_id}")
async def api_checkin_account(account_id: str):
    """Check in one account, avoiding duplicate or parallel claim requests."""
    if not (auth.get_account_record(account_id).get("token") or ""):
        return JSONResponse(
            {"success": False, "error": "account not found or token missing"},
            status_code=404,
        )
    return JSONResponse(await _claim_checkin_account(account_id))

@app.post("/api/checkin/claim")
async def api_checkin_claim(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    account_id = str(body.get("account_id") or body.get("id") or "").strip()
    if not account_id:
        return JSONResponse(
            {"success": False, "error": "account_id is required"}, status_code=400
        )
    if not (auth.get_account_record(account_id).get("token") or ""):
        return JSONResponse(
            {"success": False, "error": "account not found or token missing"},
            status_code=404,
        )
    return JSONResponse(await _claim_checkin_account(account_id))

# ---- Account management & settings endpoints ----

@app.post("/api/logout")
async def api_logout():
    return JSONResponse(
        {
            "success": False,
            "error": "active account selection was removed; use /api/accounts/remove",
        },
        status_code=410,
    )


@app.post("/api/restart")
async def api_restart(background: BackgroundTasks):
    """Respawn the relay: a detached helper (src/respawn.py) waits for this
    process to free the port, then starts a fresh one; this process exits
    once the response has been delivered."""
    base = Path(__file__).resolve().parent.parent
    py = str(base / ".venv" / "Scripts" / "python.exe")
    helper = str(Path(__file__).resolve().parent / "respawn.py")
    if not Path(py).is_file():
        py = sys.executable
    flags = 0
    if hasattr(subprocess, "DETACHED_PROCESS"):
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        # Break away from any job object (e.g. a parent terminal) so the
        # fresh relay survives when the caller's process tree is torn down.
        if hasattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB"):
            flags |= subprocess.CREATE_BREAKAWAY_FROM_JOB
    try:
        subprocess.Popen([py, helper], cwd=str(base), creationflags=flags, close_fds=True)
    except OSError:
        subprocess.Popen([py, helper], cwd=str(base), close_fds=True)

    def _delayed_exit():
        time.sleep(1.2)
        os._exit(0)

    background.add_task(_delayed_exit)
    return JSONResponse({"ok": True, "msg": "restarting (a fresh process will take over)"})


@app.get("/api/cooldown")
async def api_cooldown_status():
    """Report every account's SOLO cooldown state (read-only)."""
    ids = [str(aid) for aid, _ in auth.get_accounts_raw()]
    return JSONResponse({"success": True, "accounts": [trae_solo.cooldown_status(aid) for aid in ids]})


@app.post("/api/cooldown")
async def api_cooldown_clear(req: Request):
    """Manually unfreeze one or all accounts after an upstream outage."""
    try:
        body = await req.json()
    except Exception:
        body = {}
    target = str((body or {}).get("account_id") or "").strip()
    if target:
        ids = [target]
    else:
        ids = [str(aid) for aid, _ in auth.get_accounts_raw()]
    for aid in ids:
        await trae_solo.clear_cooldown(aid)
    return JSONResponse({"success": True, "cleared": ids})


@app.post("/api/stop")
async def api_stop():
    """调用本机停止脚本（杀 relay 与 OAuth login helper），本进程随之退出。

    脚本路径默认相对 cwd 的 stop-trae2api-helper.ps1，可用 TRAE_STOP_SCRIPT 覆盖。
    延迟执行以保证响应先返回浏览器；服务停止后需手动运行 start-trae2api.cmd。
    """
    script = os.environ.get("TRAE_STOP_SCRIPT", "stop-trae2api-helper.ps1")
    if not os.path.isfile(script):
        return JSONResponse(
            {"ok": False, "error": f"stop script not found: {script}"},
            status_code=500,
        )

    async def _run_stop():
        await asyncio.sleep(0.5)
        try:
            # CREATE_NO_WINDOW: the relay runs windowless (pythonw), so a bare
            # powershell child would allocate a visible console mid-shutdown.
            flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
            proc = await asyncio.create_subprocess_exec(
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                script,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                creationflags=flags,
            )
            await proc.wait()
        except Exception as exc:  # best-effort shutdown
            logger.warning("stop script failed: %s", exc)

    asyncio.create_task(_run_stop())
    return JSONResponse(
        {"ok": True, "msg": f"正在停止服务（{script}），如未停止请手动运行 stop-trae2api.cmd"}
    )


@app.get("/api/accounts")
async def api_accounts():
    accounts = auth.list_accounts()
    polling = auth.get_polling_status()
    return JSONResponse({"success": True, "accounts": accounts, "polling": polling})


@app.get("/api/accounts/active")
async def api_accounts_active():
    """Return pool account ids that currently have an in-flight chat turn."""
    return JSONResponse(
        {
            "success": True,
            "active_account_ids": sorted(_active_chat_account_ids()),
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/accounts/remove")
async def api_accounts_remove(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)
    account_id = body.get("account_id") or body.get("id") or ""
    if not account_id:
        return JSONResponse({"success": False, "error": "account_id is required"}, status_code=400)
    ok = auth.remove_account(account_id)
    if not ok:
        return JSONResponse({"success": False, "error": "account not found"}, status_code=404)
    return JSONResponse({"success": True})


@app.post("/api/settings")
async def api_settings(request: Request):
    global WEB_BASE, CHECKIN_INTERVAL
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"success": False, "error": "JSON body must be an object"}, status_code=400)
    web_base_url = str(body.get("web_base_url") or body.get("base_url") or "").strip()
    relay_port = body.get("relay_port") or body.get("port") or 0
    try:
        relay_port = int(relay_port)
    except (TypeError, ValueError):
        relay_port = 0
    changed = False
    if web_base_url or relay_port:
        auth.set_relay_settings(web_base_url=web_base_url, port=relay_port)
        if web_base_url:
            WEB_BASE = web_base_url.rstrip("/")
        changed = True
    if body.get("checkin_interval") not in (None, ""):
        try:
            interval = float(body.get("checkin_interval"))
        except (TypeError, ValueError):
            interval = 0.0
        if interval <= 0:
            return JSONResponse(
                {"success": False, "error": "checkin_interval must be a positive number"},
                status_code=400,
            )
        CHECKIN_INTERVAL = interval
        try:
            auth._write_env_values(
                {
                    "TRAE_CHECKIN_INTERVAL_SECONDS": (
                        str(int(interval)) if interval.is_integer() else str(interval)
                    )
                }
            )
        except Exception as exc:
            logger.warning("could not persist checkin interval: %s", exc)
        changed = True
    if not changed:
        return JSONResponse({"success": False, "error": "nothing to update"}, status_code=400)
    return JSONResponse({"success": True, "note": "端口变更需重启容器生效"})


@app.get("/api/polling")
async def api_get_polling():
    polling = auth.get_polling_status()
    return JSONResponse({"success": True, "enabled": polling.get("enabled", False), "mode": polling.get("mode", "round-robin")})


@app.post("/api/polling-mode")
async def api_polling_mode(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)
    mode = (body.get("mode") or "").strip()
    if not mode:
        return JSONResponse({"success": False, "error": "mode is required"}, status_code=400)
    if mode not in ("round-robin", "credit-priority"):
        return JSONResponse({"success": False, "error": "mode must be round-robin or credit-priority"}, status_code=400)
    auth.set_polling_mode(mode)
    return JSONResponse({"success": True, "mode": mode})
@app.post("/api/polling")
async def api_polling(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)
    enabled = bool(body.get("enabled", False))
    auth.set_polling(enabled)
    mode = (body.get("mode") or "").strip()
    if mode in ("round-robin", "credit-priority"):
        auth.set_polling_mode(mode)
    polling = auth.get_polling_status()
    return JSONResponse({"success": True, "enabled": enabled, "mode": polling.get("mode", "round-robin")})


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


@app.post("/api/accounts/model-enabled")
async def api_accounts_model_enabled(request: Request):
    """Toggle whether one account receives new model requests.

    Disabled accounts remain visible and continue to participate in daily
    check-in/status/credits operations.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"success": False, "error": "JSON body must be an object"}, status_code=400)
    account_id = body.get("account_id") or body.get("id") or ""
    if not isinstance(account_id, str) or not account_id.strip():
        return JSONResponse({"success": False, "error": "account_id is required"}, status_code=400)
    if "enabled" not in body and "model_enabled" not in body:
        return JSONResponse({"success": False, "error": "enabled is required"}, status_code=400)
    value = body.get("enabled", body.get("model_enabled"))
    if isinstance(value, bool):
        enabled = value
    elif isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        enabled = value.strip().lower() == "true"
    else:
        return JSONResponse({"success": False, "error": "enabled must be a boolean"}, status_code=400)
    account_id = account_id.strip()
    if not auth.set_account_model_enabled(account_id, enabled):
        return JSONResponse({"success": False, "error": "account not found"}, status_code=404)
    account = next((item for item in auth.list_accounts() if item.get("id") == account_id), None)
    return JSONResponse(
        {
            "success": True,
            "account": account,
            "account_id": account_id,
            "model_enabled": bool(account and account.get("model_enabled", enabled)),
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/reasoning-output")
async def api_get_reasoning_output():
    return JSONResponse(
        {"success": True, **auth.get_reasoning_output_settings()},
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/reasoning-output")
async def api_set_reasoning_output(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
        return JSONResponse({"success": False, "error": "enabled must be a boolean"}, status_code=400)
    settings = auth.set_reasoning_output_settings(body["enabled"])
    return JSONResponse({"success": True, **settings}, headers={"Cache-Control": "no-store"})


@app.get("/api/auto-route")
async def api_get_auto_route():
    return JSONResponse(
        {
            "success": True,
            **auth.get_auto_route_settings(),
            "tool_endpoint": "solo",
            "chat_endpoint": "solo",
        }
    )


@app.post("/api/auto-route")
async def api_set_auto_route(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict) or "enabled" not in body:
        return JSONResponse({"success": False, "error": "enabled is required"}, status_code=400)
    settings = auth.set_auto_route_settings(_truthy(body.get("enabled")))
    return JSONResponse({"success": True, **settings})


@app.get("/api/auto-checkin")
async def api_get_auto_checkin():
    return JSONResponse(_auto_checkin_payload(), headers={"Cache-Control": "no-store"})


@app.post("/api/auto-checkin")
async def api_set_auto_checkin(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict) or "enabled" not in body:
        return JSONResponse({"success": False, "error": "enabled is required"}, status_code=400)
    try:
        auth.set_auto_checkin_settings(_truthy(body.get("enabled")), body.get("time"))
    except ValueError as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)
    return JSONResponse(_auto_checkin_payload())


@app.post("/api/auto-checkin/run")
async def api_run_auto_checkin():
    if _AUTO_CHECKIN_LOCK.locked():
        return JSONResponse({**_auto_checkin_payload(), "started": False, "error": "already running"})
    asyncio.create_task(_auto_checkin_cycle("manual"))
    await asyncio.sleep(0)
    return JSONResponse({**_auto_checkin_payload(), "started": True})


@app.get("/api/max-mode")
async def api_get_max_mode():
    return JSONResponse({"success": True, **auth.get_max_mode_settings()})


@app.post("/api/max-mode")
async def api_set_max_mode(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict) or "enabled" not in body:
        return JSONResponse({"success": False, "error": "enabled is required"}, status_code=400)
    models = body.get("models", "")
    if models is None:
        models = ""
    if not isinstance(models, (str, list)):
        return JSONResponse({"success": False, "error": "models must be a string or list"}, status_code=400)
    settings = auth.set_max_mode_settings(_truthy(body.get("enabled")), models)
    return JSONResponse({"success": True, **settings})


@app.get("/api/max-mode/models")
async def api_max_mode_models():
    """List models whose live descriptor advertises a 1M Max profile."""
    try:
        if not trae_solo.cached_models():
            account_id, record = _select_catalog_account()
            token = str(record.get("token") or "").strip()
            if token:
                user_id = str(record.get("user_id") or account_id or "")
                async with httpx.AsyncClient(timeout=None) as client:
                    await trae_solo.get_models(client, token, user_id, force=False)
        models = []
        for cfg in trae_solo.cached_descriptors():
            if descriptor_supports_max_mode(cfg):
                display = cfg.get("display_config") or {}
                name = str(cfg.get("config_name") or "")
                models.append(
                    {
                        "name": name,
                        "display_name": str(display.get("display_name") or name),
                        "max_context": descriptor_max_context(cfg) or 0,
                    }
                )
        return JSONResponse({"success": True, "models": models})
    except Exception as exc:
        logger.warning("max-mode models failed: %s", exc)
        return JSONResponse({"success": False, "error": "上游模型列表获取失败"}, status_code=502)
