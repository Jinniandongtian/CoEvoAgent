import unittest
from skillweaver.rl.local_policy import ContextBudgetError, fit_prompt
from skillweaver.rl.train_webshop import partition_rollouts


class Template:
    def apply_chat_template(self, messages, tools, **kwargs):
        return list(map(ord, tools + ''.join(m["content"] for m in messages)))


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.messages = [dict(role=r, content=c) for r, c in [
            ("system", "system"), ("user", "task"), ("assistant", "old"),
            ("tool", "x"*100), ("tool", "y"*100), ("assistant", "new"),
            ("tool", "ok"), ("user", "Current URL: shop")]]

    def test_budget(self):
        full, ids, n = fit_prompt(Template(), self.messages, "schema", 500)
        self.assertEqual(full, self.messages)
        self.assertEqual(fit_prompt(Template(), full, "schema", n)[1], ids)
        kept, prompt, original = fit_prompt(Template(), full, "schema", n-1)
        self.assertEqual(original, n)
        self.assertEqual(kept, self.messages[:2]+self.messages[5:])
        self.assertEqual(prompt, Template().apply_chat_template(kept, "schema"))
        self.assertLessEqual(len(prompt), n-1)

    def test_page_and_irreducible(self):
        self.messages[-1]["content"] += "A"*3000 + "memory"
        kept, ids, _ = fit_prompt(Template(), self.messages, "schema", 400)
        self.assertLessEqual(len(ids), 400)
        self.assertTrue(kept[-1]["content"].endswith("memory"))
        self.assertIn("omitted", kept[-1]["content"])
        self.assertNotIn("omitted", self.messages[-1]["content"])
        with self.assertRaises(ContextBudgetError):
            fit_prompt(Template(), self.messages, "schema"*100, 400)

    def test_group_isolation(self):
        jobs = [('a', 0), ('a', 1), ('b', 0), ('b', 1)]
        results = [(t, i, {}) for t, i in jobs]
        results[0] = ContextBudgetError()
        _, skipped, errors = partition_rollouts(jobs, results)
        self.assertEqual((skipped, errors), (['a'], []))
        results[-1] = OSError()
        self.assertEqual(partition_rollouts(jobs, results)[2], [results[-1]])
        results[-1] = ContextBudgetError()
        self.assertIsInstance(partition_rollouts(jobs, results)[2][0], ContextBudgetError)
