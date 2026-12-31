import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import device_identity, trae_solo


class DeviceIdentityTests(unittest.TestCase):
    def setUp(self):
        device_identity.reset_device_cache()

    def tearDown(self):
        device_identity.reset_device_cache()

    def test_explicit_device_override_is_stable_and_accepted(self):
        with patch.dict(
            os.environ,
            {
                "TRAE_DEVICE_ID": "1234567890123456",
                "TRAE_MACHINE_ID": "machine-override",
                "TRAE_DEVICE_BRAND": "83DG",
            },
            clear=False,
        ):
            first = device_identity.get_current_device(user_id="u1")
            second = device_identity.get_current_device(user_id="u1")
        self.assertEqual(first.device_id, "1234567890123456")
        self.assertEqual(first.machine_id, "machine-override")
        self.assertIs(first, second)

    def test_numeric_uid_is_used_when_valid(self):
        with patch.dict(
            os.environ,
            {"TRAE_DEVICE_ID": "", "TRAE_MACHINE_ID": "", "TRAE_DEVICE_BRAND": ""},
            clear=False,
        ):
            device = device_identity.get_current_device(user_id="3577179568873530")
        self.assertEqual(device.device_id, "3577179568873530")

    def test_too_long_numeric_override_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "device.json"
            with patch.dict(
                os.environ,
                {
                    "TRAE_DEVICE_ID": "12345678901234567",
                    "TRAE_DEVICE_STATE_FILE": str(state),
                    "TRAE_CHECKIN_DEVICE_ID": "",
                    "TRAE_CHECKIN_DEVICE_IDS_JSON": "",
                    "APPDATA": tmp,
                },
                clear=False,
            ):
                device = device_identity.get_current_device(user_id="acct-long")
            self.assertLessEqual(len(device.device_id), 16)
            self.assertNotEqual(device.device_id, "12345678901234567")

    def test_configured_mapping_wins_for_matching_account(self):
        mapping = {"3577179568873530": "9999888877776666"}
        with patch.dict(
            os.environ,
            {
                "TRAE_DEVICE_ID": "",
                "TRAE_CHECKIN_DEVICE_ID": "",
                "TRAE_CHECKIN_DEVICE_IDS_JSON": json.dumps(mapping),
            },
            clear=False,
        ):
            device = device_identity.get_current_device(user_id="3577179568873530")
        self.assertEqual(device.device_id, "9999888877776666")


class RiskControlTests(unittest.TestCase):
    def test_risk_control_codes_are_classified(self):
        for code in (4011, 4015, 4017, 4019, 403):
            self.assertEqual(
                trae_solo.cooldown_kind_for(
                    trae_solo.SoloUpstreamError("x", code=code, http_status=200)
                ),
                "risk",
                code,
            )
            self.assertIn(code, trae_solo.RISK_CONTROL_CODES)

    def test_payload_error_4011_is_not_retryable(self):
        err = trae_solo.classify_payload_error({"code": 4011, "message": "ABNORMAL_ACCOUNT_LIMIT"})
        self.assertIsNotNone(err)
        self.assertFalse(err.retryable)


class AccountModelToggleSnapshotTests(unittest.TestCase):
    def test_checkin_snapshot_exposes_model_enabled(self):
        from src import main as m

        row = m._cached_checkin_account_snapshot(
            "acct-1", {"token": "tok", "user_id": "acct-1", "model_enabled": False}
        )
        self.assertIs(row["model_enabled"], False)
        row_default = m._cached_checkin_account_snapshot(
            "acct-2", {"token": "tok", "user_id": "acct-2"}
        )
        self.assertIs(row_default["model_enabled"], True)


class PollingExcludeTests(unittest.TestCase):
    def test_next_polling_account_skips_excluded_cooling_accounts(self):
        from unittest.mock import patch
        from src import auth

        accounts = {
            "a": {"token": "tok-a", "user_id": "a"},
            "b": {"token": "tok-b", "user_id": "b"},
            "c": {"token": "tok-c", "user_id": "c"},
        }
        old_accounts = dict(auth._accounts)
        old_active = auth._active_account
        old_poll = auth._poll_enabled
        old_cursor = auth._rotation_cursor
        old_mode = auth._polling_mode
        old_auth = auth._auth
        try:
            auth._accounts = {k: dict(v) for k, v in accounts.items()}
            auth._active_account = "a"
            auth._poll_enabled = True
            auth._polling_mode = "round-robin"
            auth._rotation_cursor = 0
            with patch.object(auth, "_save_accounts"):
                auth.next_polling_account(exclude_ids={"b"})
            self.assertEqual(auth._active_account, "c")
        finally:
            auth._accounts = old_accounts
            auth._active_account = old_active
            auth._poll_enabled = old_poll
            auth._rotation_cursor = old_cursor
            auth._polling_mode = old_mode
            auth._auth = old_auth


if __name__ == "__main__":
    unittest.main()
