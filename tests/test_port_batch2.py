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


class PollingSelectionTests(unittest.TestCase):
    def setUp(self):
        from src import auth

        self.auth = auth
        self._old_accounts = auth._accounts
        self._old_poll = auth._poll_enabled
        self._old_cursor = auth._rotation_cursor
        self._old_mode = auth._polling_mode

    def tearDown(self):
        auth = self.auth
        auth._accounts = self._old_accounts
        auth._poll_enabled = self._old_poll
        auth._rotation_cursor = self._old_cursor
        auth._polling_mode = self._old_mode

    def _set_accounts(self, accounts):
        self.auth._accounts = {k: dict(v) for k, v in accounts.items()}
        self.auth._rotation_cursor = 0

    def test_select_account_skips_excluded_cooling_accounts_and_rotates(self):
        auth = self.auth
        self._set_accounts(
            {
                "a": {"token": "tok-a", "user_id": "a"},
                "b": {"token": "tok-b", "user_id": "b"},
                "c": {"token": "tok-c", "user_id": "c"},
            }
        )
        auth._poll_enabled = True
        auth._polling_mode = "round-robin"

        first_id, _ = auth.select_account(exclude_ids={"b"})
        second_id, _ = auth.select_account(exclude_ids={"b"})

        self.assertEqual((first_id, second_id), ("a", "c"))
        self.assertFalse(hasattr(auth, "_active_account"))
        self.assertFalse(hasattr(auth, "switch_account"))
        self.assertNotIn("active_account", auth.get_polling_status())

    def test_select_account_skips_model_disabled_accounts(self):
        auth = self.auth
        self._set_accounts(
            {
                "a": {"token": "tok-a", "user_id": "a", "model_enabled": False},
                "b": {"token": "tok-b", "user_id": "b", "model_enabled": True},
                "c": {"token": "tok-c", "user_id": "c", "model_enabled": True},
            }
        )
        auth._poll_enabled = True
        auth._polling_mode = "round-robin"

        first_id, _ = auth.select_account()
        second_id, _ = auth.select_account()

        self.assertEqual((first_id, second_id), ("b", "c"))

    def test_disabled_rotation_still_selects_richest_without_moving_cursor(self):
        auth = self.auth
        self._set_accounts(
            {
                "a": {
                    "token": "tok-a",
                    "user_id": "a",
                    "checkin": {"account_credits": {"remaining": 10}},
                },
                "b": {
                    "token": "tok-b",
                    "user_id": "b",
                    "checkin": {"account_credits": {"remaining": 50}},
                },
            }
        )
        auth._poll_enabled = False
        auth._polling_mode = "credit-priority"
        auth._rotation_cursor = 0

        first_id, _ = auth.select_account()
        second_id, _ = auth.select_account()

        self.assertEqual((first_id, second_id), ("b", "b"))
        self.assertEqual(auth._rotation_cursor, 0)

    def test_peek_does_not_advance_rotation_cursor(self):
        auth = self.auth
        self._set_accounts(
            {
                "a": {"token": "tok-a", "user_id": "a"},
                "b": {"token": "tok-b", "user_id": "b"},
            }
        )
        auth._poll_enabled = True
        auth._polling_mode = "round-robin"
        auth._rotation_cursor = 0

        peek_id, _ = auth.select_account(advance=False)
        next_id, _ = auth.select_account()

        self.assertEqual(peek_id, "a")
        self.assertEqual(next_id, "a")
        self.assertEqual(auth._rotation_cursor, 1)


if __name__ == "__main__":
    unittest.main()
