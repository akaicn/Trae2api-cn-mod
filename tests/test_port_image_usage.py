import base64
import unittest
from unittest.mock import patch

from src import main as m
from src import trae_agent_v3


class ImageTransportTests(unittest.TestCase):
    def test_build_task_body_puts_text_and_image_in_user_input(self):
        raw = base64.b64encode(b"abc").decode()
        body = trae_agent_v3.build_task_body(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "图片是什么颜色？"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{raw}"},
                        },
                    ],
                }
            ],
            "deepseek-v4.1-flash",
            user_id="u1",
        )
        parts = body["user_input"]["messages"]
        self.assertEqual(parts[0], {"type": "text", "text_content": "图片是什么颜色？"})
        self.assertEqual(parts[1]["type"], "image")
        self.assertEqual(
            parts[1]["image_id"], f"data:image/png;base64,{raw}"
        )

    def test_build_task_body_converts_anthropic_image_block(self):
        raw = base64.b64encode(b"abc").decode()
        body = trae_agent_v3.build_task_body(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": raw,
                            },
                        },
                    ],
                }
            ],
            "deepseek-v4.1-flash",
            user_id="u1",
        )
        parts = body["user_input"]["messages"]
        self.assertEqual(
            parts[1]["image_id"], f"data:image/jpeg;base64,{raw}"
        )


    def test_multimodal_auto_switch_for_automatic_request(self):
        from unittest.mock import MagicMock, patch

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AAAA"},
                    }
                ],
            }
        ]
        descriptors = {
            "vision-model": {"display_config": {"multimodal": True}},
            "text-model": {"display_config": {"multimodal": False}},
        }
        catalog = [
            {"id": "vision-model", "multimodal": True},
            {"id": "text-model", "multimodal": False},
        ]
        with (
            patch.object(m.trae_solo, "descriptor_for_model", side_effect=lambda name: descriptors.get(name)),
            patch.object(m.trae_solo, "cached_models", return_value=catalog),
            patch.dict("os.environ", {"TRAE_MULTIMODAL_MODEL": ""}, clear=False),
        ):
            options = {}
            switched = m._apply_multimodal_switch(
                messages, "text-model", options, explicit_request=False
            )
            self.assertEqual(switched, "vision-model")
            self.assertEqual(options["_multimodal_switch"]["to"], "vision-model")
            pinned_options = {}
            pinned = m._apply_multimodal_switch(
                messages, "text-model", pinned_options, explicit_request=True
            )
            self.assertEqual(pinned, "text-model")
            self.assertNotIn("_multimodal_switch", pinned_options)


class UsageFieldTests(unittest.TestCase):
    def test_usage_values_keep_cache_tokens(self):
        values = m._usage_values(
            {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "prompt_tokens_details": {
                    "cached_tokens": 7,
                    "cache_write_tokens": 3,
                },
            }
        )
        self.assertEqual(values["cached_tokens"], 7)
        self.assertEqual(values["cache_write_tokens"], 3)

    def test_normalize_usage_record_keeps_effort_max_tools(self):
        rec = m._normalize_usage_record(
            {
                "model": "deepseek-v4.1-flash",
                "requested_model": "auto",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "reasoning_effort": "low",
                "reasoning_effort_applied": "light",
                "thinking": {"type": "enabled", "effort": "low"},
                "max_mode_requested": True,
                "max_mode_applied": True,
                "max_context_tokens": 1000000,
                "tools_requested": True,
                "tool_used": True,
                "tool_calls_returned": False,
                "cached_tokens": 5,
                "multimodal_switch": {"from": "text-model", "to": "vision-model"},
            }
        )
        self.assertEqual(rec["reasoning_effort"], "low")
        self.assertEqual(rec["reasoning_effort_applied"], "light")
        self.assertTrue(rec["max_mode_applied"])
        self.assertEqual(rec["max_context_tokens"], 1000000)
        self.assertEqual(rec["context_mode_actual"], "max_1m")
        self.assertTrue(rec["tools_requested"])
        self.assertTrue(rec["tool_used"])
        self.assertTrue(rec["tool_called"])
        self.assertEqual(rec["cached_tokens"], 5)
        self.assertEqual(rec["requested_model"], "auto")
        self.assertEqual(rec["multimodal_switch"]["to"], "vision-model")


if __name__ == "__main__":
    unittest.main()
