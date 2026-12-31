import asyncio
import unittest
from unittest.mock import patch

from src import auth
from src.auth import AuthState, _merge_state_record


class AuthStateMergeTests(unittest.TestCase):
    def test_merge_state_record_preserves_cached_account_metadata(self):
        previous = {
            "user_id": "account-1",
            "label": "Custom label",
            "token": "old-token",
            "checkin": {"credits": 1234, "checked_in": True},
            "checkin_updated_at": 1786723200.0,
            "future_cache_field": {"value": "keep"},
        }
        state = AuthState(
            edition="cn",
            source="web-login",
            token="new-token",
            refresh_token="new-refresh-token",
            user_id="account-1",
            host="https://example.invalid",
            client_id="client-1",
            provider_specific={"screenName": "Upstream label"},
        )

        merged = _merge_state_record(state, previous)

        self.assertEqual(merged["token"], "new-token")
        self.assertEqual(merged["refresh_token"], "new-refresh-token")
        self.assertEqual(merged["label"], "Custom label")
        self.assertEqual(merged["checkin"], previous["checkin"])
        self.assertEqual(merged["checkin_updated_at"], previous["checkin_updated_at"])
        self.assertEqual(merged["future_cache_field"], previous["future_cache_field"])

    def test_credit_merge_does_not_refresh_daily_checkin_timestamp(self):
        record = {
            "checkin": {"checked_in": True},
            "checkin_status_updated_at": 100.0,
            "checkin_updated_at": 100.0,
        }
        with (
            patch.object(auth, "_accounts", {"account-1": record}),
            patch.object(auth, "_save_accounts"),
            patch("src.auth.time.time", return_value=200.0),
        ):
            merged = auth.merge_account_credits(
                "account-1", {"account_credits": {"remaining": 10}}
            )

        self.assertTrue(merged["checked_in"])
        self.assertEqual(record["checkin_status_updated_at"], 100.0)
        self.assertEqual(record["checkin_updated_at"], 100.0)
        self.assertEqual(record["credits_updated_at"], 200.0)


class RefreshTokenRaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_refresh_updates_selected_account_without_global_active_state(self):
        request_started = asyncio.Event()
        release_response = asyncio.Event()
        posted = {}

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "Result": {
                        "Token": "new-token-a",
                        "RefreshToken": "new-refresh-a",
                        "TokenExpireAt": "1900000000000",
                    }
                }

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json):
                posted.update({"url": url, "json": json})
                request_started.set()
                await release_response.wait()
                return FakeResponse()

        account_a = {
            "user_id": "account-a",
            "token": "old-token-a",
            "refresh_token": "refresh-a",
            "expired_at": "2026-01-01T00:00:00Z",
            "host": "https://account-a.example",
            "client_id": "client-a",
            "source": "web-login",
            "edition": "cn",
            "provider_specific": {},
        }
        account_b = {
            "user_id": "account-b",
            "token": "token-b",
            "refresh_token": "refresh-b",
            "expired_at": "2026-01-01T00:00:00Z",
            "host": "https://account-b.example",
            "client_id": "client-b",
            "source": "web-login",
            "edition": "cn",
            "provider_specific": {},
        }
        accounts = {"account-a": account_a, "account-b": account_b}

        with (
            patch.object(auth, "_accounts", accounts),
            patch.object(auth, "_poll_enabled", False),
            patch.object(auth, "_auth", auth._record_to_state(account_a)),
            patch.object(auth, "_save_accounts"),
            patch.object(auth, "_save_env_snapshot"),
            patch("src.auth.httpx.AsyncClient", FakeClient),
        ):
            refresh_task = asyncio.create_task(auth.refresh_token())
            await request_started.wait()

            # Another pool account changing while the request is in flight
            # must not be touched by a refresh targeting account-a.
            accounts["account-b"]["token"] = "token-b-mutated"
            release_response.set()

            self.assertTrue(await refresh_task)
            self.assertEqual(accounts["account-a"]["token"], "new-token-a")
            self.assertEqual(
                accounts["account-a"]["refresh_token"], "new-refresh-a"
            )
            self.assertEqual(accounts["account-b"]["token"], "token-b-mutated")
            self.assertEqual(accounts["account-b"]["refresh_token"], "refresh-b")
            self.assertFalse(hasattr(auth, "_active_account"))
            self.assertFalse(hasattr(auth, "switch_account"))

        self.assertEqual(posted["url"], "https://account-a.example/cloudide/api/v3/trae/oauth/ExchangeToken")
        self.assertEqual(posted["json"]["RefreshToken"], "refresh-a")
        self.assertEqual(posted["json"]["UserID"], "account-a")


class AccountStorePersistenceTests(unittest.TestCase):
    def test_bootstrap_ignores_legacy_active_and_save_omits_it(self):
        import json
        import tempfile
        from pathlib import Path

        old_accounts = auth._accounts
        old_auth = auth._auth
        old_cursor = auth._rotation_cursor
        old_poll = auth._poll_enabled
        old_mode = auth._polling_mode
        old_settings = auth._settings
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "accounts.json"
                path.write_text(
                    json.dumps(
                        {
                            "accounts": {
                                "a": {"token": "tok-a", "user_id": "a"},
                                "b": {"token": "tok-b", "user_id": "b"},
                            },
                            "active": "b",
                            "poll_enabled": True,
                            "polling_mode": "credit-priority",
                            "rotation_cursor": 1,
                            "settings": {"max_mode": {"enabled": True}},
                        }
                    ),
                    encoding="utf-8",
                )
                with (
                    patch.object(auth, "ACCOUNTS_PATH", path),
                    patch.object(auth, "_auth", AuthState(source="web-login")),
                ):
                    auth._bootstrap_account_store()
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertNotIn("active", saved)
                self.assertEqual(set(saved["accounts"]), {"a", "b"})
                self.assertTrue(saved["poll_enabled"])
                self.assertEqual(saved["polling_mode"], "credit-priority")
                self.assertEqual(saved["rotation_cursor"], 1)
                self.assertFalse(hasattr(auth, "_active_account"))
        finally:
            auth._accounts = old_accounts
            auth._auth = old_auth
            auth._rotation_cursor = old_cursor
            auth._poll_enabled = old_poll
            auth._polling_mode = old_mode
            auth._settings = old_settings


if __name__ == "__main__":
    unittest.main()


class StaleEnvTokenTests(unittest.TestCase):
    def test_bootstrap_prefers_newer_stored_token_over_env(self):
        import base64
        import json
        import unittest.mock

        from src import auth as A

        def jwt(iat):
            def seg(obj):
                raw = json.dumps(obj).encode()
                return base64.urlsafe_b64encode(raw).decode().rstrip("=")

            return seg({"alg": "RS256"}) + "." + seg({"iat": iat}) + ".sig"

        fresh = jwt(2000)
        stale = jwt(1000)
        record = {"user_id": "u1", "token": fresh, "refresh_token": "r1", "expired_at": "2099-01-01T00:00:00Z"}
        old_auth = A._auth
        old_accounts = dict(A._accounts)
        try:
            A._accounts = {"u1": dict(record)}
            A._auth = A.AuthState(source="web-login", token=stale, user_id="u1")
            with unittest.mock.patch.object(A, "_save_accounts"):
                A._bootstrap_account_store()
            self.assertEqual(A._accounts["u1"]["token"], fresh)
            self.assertEqual(A._auth.token, fresh)
        finally:
            A._auth = old_auth
            A._accounts = old_accounts
