import unittest

from skillweaver.rl.grpo import group_advantages
from skillweaver.rl.local_policy import parse_tool_calls, text_messages, PolicyOutputError


class TrainingProtocolTests(unittest.TestCase):
    def test_advantages_are_per_task_and_constant_group_is_zero(self):
        self.assertEqual(group_advantages([0, 0, 0]), [0, 0, 0])
        values = group_advantages([0, 0.5, 1])
        self.assertAlmostEqual(sum(values), 0)
        self.assertLess(values[0], 0)
        self.assertGreater(values[2], 0)
        with self.assertRaises(ValueError):
            group_advantages([float("nan"), 1])

    def test_qwen_calls_parse_nested_batch_arguments(self):
        result = parse_tool_calls('<tool_call>{"name":"run_skill_sequence","arguments":{"steps":[{"name":"prim_press_option","arguments":{"value":"Blue"}}]}}</tool_call><|im_end|>')
        self.assertEqual(result["tool_calls"][0]["arguments"]["steps"][0]["arguments"]["value"], "Blue")
        for text in ('no calls', '<tool_call>{"name":"x","arguments":"bad"}</tool_call>', '<tool_call>{bad}</tool_call>'):
            with self.assertRaises(PolicyOutputError):
                parse_tool_calls(text)

    def test_plain_qwen_json_action(self):
        output = '```json\n{"name":"prim_search_products","arguments":{"query":"shoe"}}\n```<|im_end|>'
        self.assertEqual(parse_tool_calls(output)["tool_calls"][0]["name"], "prim_search_products")

        # Reasoning prefix before fenced JSON or raw JSON object, plus stringified arguments
        prefixed_fence = 'Let me search first.\n```json\n{"name":"prim_search_products","arguments":{"query":"hat"}}\n```<|im_end|>'
        parsed = parse_tool_calls(prefixed_fence)
        self.assertEqual(parsed["tool_calls"][0]["arguments"]["query"], "hat")
        self.assertEqual(parsed["content"], "")

        prefixed_raw = 'Thinking... {"name":"prim_click_buy_now","arguments":"{}"}<|im_end|>'
        parsed_raw = parse_tool_calls(prefixed_raw)
        self.assertEqual(parsed_raw["tool_calls"][0]["name"], "prim_click_buy_now")
        self.assertEqual(parsed_raw["tool_calls"][0]["arguments"], {})
        self.assertEqual(parsed_raw["content"], "")

    def test_text_only_preserves_tool_history(self):
        original = [{"role":"user", "content":[{"type":"text","text":"tree"},{"type":"image_url","image_url":{"url":"private"}}]},
                    {"role":"tool","content":"selected Blue","tool_call_id":"abc"}]
        cleaned = text_messages(original)
        self.assertEqual(cleaned[0]["content"], "tree")
        self.assertEqual(cleaned[1], original[1])
        self.assertIsInstance(original[0]["content"], list)
