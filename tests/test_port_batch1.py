import base64
import tempfile
import unittest
from pathlib import Path

from src import continuation, images, log_rotate, reasoning_effort, trae_agent_v3, trae_solo


class ReasoningCatalogTests(unittest.TestCase):
    def test_catalog_entry_exposes_reasoning_config_and_levels(self):
        entry = trae_solo.catalog_model_entry(
            {
                "config_name": "minimax-m4",
                "display_config": {"display_name": "MiniMax-M4", "multimodal": True},
                "model_detail_list": [{"prompt_max_tokens": 168000, "max_tokens": 32000}],
                "reasoning_effort_config": '{"support_thinking":true,"options":["light","high","extra_high"],"default_level":"extra_high"}',
            }
        )
        self.assertEqual(entry["capabilities"]["reasoning"], True)
        self.assertEqual(
            entry["capabilities"]["reasoning_effort"],
            ["light", "high", "extra_high"],
        )
        self.assertEqual(
            entry["reasoning_effort_config"]["default_level"], "extra_high"
        )

    def test_catalog_entry_marks_unsupported_models(self):
        entry = trae_solo.catalog_model_entry(
            {
                "config_name": "deepseek-v4.1-flash",
                "display_config": {"display_name": "DeepSeek-V4.1-Flash"},
                "reasoning_effort_config": {"support_thinking": False},
            }
        )
        self.assertEqual(entry["capabilities"]["reasoning"], False)
        self.assertNotIn("reasoning_effort", entry["capabilities"])

    def test_descriptor_lookup_and_clamp(self):
        cfg = {
            "config_name": "minimax-m4",
            "reasoning_effort_config": {
                "support_thinking": True,
                "options": ["light", "high"],
            },
        }
        old = dict(trae_solo._model_descriptors)
        try:
            trae_solo._model_descriptors.clear()
            trae_solo._model_descriptors["minimax-m4"] = cfg
            descriptor = trae_solo.descriptor_for_model("minimax-m4")
            _, level = reasoning_effort.apply_reasoning_effort(
                descriptor, {"reasoning_effort": "max"}
            )
            self.assertEqual(level, "high")
            _, unsupported = reasoning_effort.apply_reasoning_effort(
                {"reasoning_effort_config": {"support_thinking": False}},
                {"reasoning_effort": "max"},
            )
            self.assertEqual(unsupported, "")
        finally:
            trae_solo._model_descriptors.clear()
            trae_solo._model_descriptors.update(old)

    def test_bodies_only_include_supported_effort(self):
        solo = trae_solo.build_solo_body(
            [{"role": "user", "content": "hi"}], "minimax-m4", reasoning_effort_level="high"
        )
        self.assertEqual(solo["reasoning_effort"], "high")
        v3 = trae_agent_v3.build_task_body(
            [{"role": "user", "content": "hi"}],
            "minimax-m4",
            user_id="u",
            reasoning_effort_level="light",
        )
        self.assertEqual(v3["reasoning_effort"], "light")
        plain = trae_agent_v3.build_task_body(
            [{"role": "user", "content": "hi"}], "deepseek-v4.1-flash", user_id="u"
        )
        self.assertNotIn("reasoning_effort", plain)


class ImagePortTests(unittest.TestCase):
    def test_solo_wire_messages_converts_anthropic_image_and_keeps_openai_image(self):
        raw = base64.b64encode(b"abc").decode()
        messages = trae_solo._wire_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": raw}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + raw}}
                    ],
                },
            ]
        )
        parts = messages[0]["content"]
        self.assertEqual(parts[0]["text"], "look")
        self.assertEqual(parts[1]["type"], "image_url")
        self.assertEqual(parts[1]["value"]["data"], raw)
        self.assertEqual(messages[1]["content"][0]["type"], "image_url")

    def test_agent_v3_flatten_describes_images(self):
        raw = base64.b64encode(b"abc").decode()
        prompt, _ = trae_agent_v3._flatten_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + raw}},
                    ],
                }
            ]
        )
        self.assertIn("look", prompt)
        self.assertIn("[image: image/png, 3 bytes]", prompt)


class LogRotateTests(unittest.TestCase):
    def test_rotate_now_archives_and_truncates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "relay.log"
            path.write_text("hello", encoding="utf-8")
            self.assertTrue(log_rotate.rotate_now(path, 2))
            self.assertEqual(path.stat().st_size, 0)
            self.assertEqual((Path(tmp) / "relay.log.1").read_text(encoding="utf-8"), "hello")
            path.write_text("second", encoding="utf-8")
            self.assertTrue(log_rotate.rotate_now(path, 2))
            self.assertEqual((Path(tmp) / "relay.log.2").read_text(encoding="utf-8"), "hello")
            self.assertEqual((Path(tmp) / "relay.log.1").read_text(encoding="utf-8"), "second")


class ContinuationPortTests(unittest.TestCase):
    def test_detects_truncated_answer_and_builds_continuation(self):
        self.assertTrue(continuation.looks_truncated("half ```python", "stop"))
        self.assertTrue(
            continuation.looks_reasoning_only("", reasoning="think " * 100)
        )
        msgs = continuation.continued_messages(
            [{"role": "user", "content": "q"}], "partial"
        )
        self.assertEqual(msgs[-2]["role"], "assistant")
        self.assertEqual(msgs[-1]["role"], "user")


class MaxModeCatalogTests(unittest.TestCase):
    def test_catalog_entry_exposes_1m_max_profile_and_agent_reasoning(self):
        entry = trae_solo.catalog_model_entry(
            {
                "config_name": "deepseek-v4.1-flash",
                "display_config": {"display_name": "DeepSeek-V4.1-Flash", "multimodal": True},
                "context_window_tokens": {"dev": 200000, "max": 1000000},
                "model_detail_list": [
                    {"model_name": "deepseek-v4.1-flash__dev", "max_tokens": 32000, "prompt_max_tokens": 168000},
                    {"model_name": "deepseek-v4.1-flash__max", "max_tokens": 64000, "prompt_max_tokens": 936000},
                ],
                "reasoning_effort_config": {
                    "support_thinking": True,
                    "options": ["light", "high", "extra_high"],
                    "default_level": "high",
                },
            }
        )
        self.assertEqual(entry["context_window"], 168000)
        self.assertEqual(entry["max_output_tokens"], 32000)
        self.assertTrue(entry["max_mode"])
        self.assertEqual(entry["max_context_window"], 1000000)
        self.assertEqual(entry["max_prompt_tokens"], 936000)
        self.assertEqual(entry["max_output_tokens_max"], 64000)
        self.assertTrue(entry["capabilities"]["max_mode"])
        self.assertEqual(entry["capabilities"]["max_context"], 1000000)
        self.assertEqual(
            entry["capabilities"]["reasoning_effort"],
            ["light", "high", "extra_high"],
        )

    def test_build_bodies_use_base_config_name_and_raw_max_model_name(self):
        solo = trae_solo.build_solo_body(
            [{"role": "user", "content": "hi"}],
            "deepseek-v4.1-flash",
            raw_model_name="deepseek-v4.1-flash__max",
        )
        self.assertEqual(solo["config_name"], "deepseek-v4.1-flash")
        self.assertEqual(solo["model_name"], "deepseek-v4.1-flash__max")
        v3 = trae_agent_v3.build_task_body(
            [{"role": "user", "content": "hi"}],
            "deepseek-v4.1-flash",
            user_id="u",
            raw_model_name="deepseek-v4.1-flash__max",
            max_tokens=100000,
        )
        self.assertEqual(v3["config_name"], "deepseek-v4.1-flash")
        self.assertEqual(v3["model_name"], "deepseek-v4.1-flash__max")
        self.assertEqual(v3["max_tokens"], 64000)
        base_v3 = trae_agent_v3.build_task_body(
            [{"role": "user", "content": "hi"}],
            "deepseek-v4.1-flash",
            user_id="u",
            max_tokens=100000,
        )
        self.assertEqual(base_v3["max_tokens"], 32768)


if __name__ == "__main__":
    unittest.main()
