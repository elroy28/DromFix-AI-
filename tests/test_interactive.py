import unittest

from src.agent import Agent
from src.interactive import run_interactive


class InteractiveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.agent = Agent()
        self.output = []

    async def asyncTearDown(self):
        self.agent.runner.store.close()

    async def run_inputs(self, values):
        answers = iter(values)
        def read(prompt):
            self.output.append(prompt)
            try:
                return next(answers)
            except StopIteration:
                raise EOFError from None
        await run_interactive(self.agent, read, self.output.append)

    async def test_user_input_and_explicit_approval_create_exact_report(self):
        await self.run_inputs(["יש נזילה בכיור", "2", "102", "2", "כן", "לא"])
        reports = self.agent.runner.store.all()
        self.assertEqual(len(reports), 2)
        self.assertEqual(reports[-1]["description"], "יש נזילה בכיור")
        self.assertEqual(reports[-1]["location"], {"building": 2, "apartment": 102, "room": 2})
        draft = next(i for i, text in enumerate(self.output) if text.startswith("טיוטה:"))
        confirmation = self.output.index("אישור לפתיחת הקריאה (כן/לא): ")
        self.assertLess(draft, confirmation)

    async def test_user_declines_and_no_report_is_created(self):
        await self.run_inputs(["יש נזילה", "2", "102", "2", "לא", "לא"])
        self.assertEqual(len(self.agent.runner.store.all()), 1)
        self.assertIn("המשתמש סירב. לא נפתחה קריאה.", self.output)

    async def test_ambiguous_confirmation_does_not_grant_permission(self):
        await self.run_inputs(["יש נזילה", "2", "102", "2", "אולי", "לא", "לא"])
        self.assertEqual(len(self.agent.runner.store.all()), 1)
        self.assertEqual(self.output.count("אישור לפתיחת הקריאה (כן/לא): "), 2)

    async def test_duplicate_returns_existing_report_without_confirmation(self):
        await self.run_inputs(["מזגן לא מקרר", "1", "101", "1", "לא"])
        self.assertEqual(len(self.agent.runner.store.all()), 1)
        self.assertTrue(any("כבר קיימת קריאה" in text for text in self.output))
        self.assertNotIn("אישור לפתיחת הקריאה (כן/לא): ", self.output)

    async def test_interrupted_input_at_confirmation_does_not_create(self):
        await self.run_inputs(["יש נזילה", "2", "102", "2"])
        self.assertEqual(len(self.agent.runner.store.all()), 1)
        self.assertNotIn("createReport", self.agent.runner.calls)

    async def test_escaped_hebrew_utf8_input_is_recovered_without_changing_text(self):
        original = "יש נזילה בכיור"
        escaped = original.encode("utf-8").decode("ascii", errors="surrogateescape")
        await self.run_inputs([escaped, "2", "102", "2", "כן", "לא"])
        self.assertEqual(self.agent.runner.store.all()[-1]["description"], original)

    async def test_incomplete_utf8_line_is_rejected_then_valid_input_works(self):
        await self.run_inputs(["\udcd7", "יש נזילה", "2", "102", "2", "כן", "לא"])
        self.assertTrue(any("בקידוד לא תקין" in text for text in self.output))
        self.assertEqual(len(self.agent.runner.store.all()), 2)
        self.assertEqual(self.agent.runner.store.all()[-1]["description"], "יש נזילה")

    async def test_escaped_confirmation_is_recovered_as_explicit_yes(self):
        escaped_yes = "כן".encode("utf-8").decode("ascii", errors="surrogateescape")
        await self.run_inputs(["יש נזילה", "2", "102", "2", escaped_yes, "לא"])
        self.assertEqual(len(self.agent.runner.store.all()), 2)

    async def test_new_report_is_displayed_alongside_existing_report(self):
        await self.run_inputs(["יש נזילה בכיור", "2", "102", "2", "כן", "לא"])
        index = self.output.index("רשימת הקריאות — סה״כ: 2")
        shown = "\n".join(self.output[index:])
        self.assertIn("קריאה #1:", shown)
        self.assertIn("קריאה #2: יש נזילה בכיור", shown)
        self.assertIn("סטטוס: open", shown)

    async def test_list_command_only_displays_reports_without_creating_one(self):
        await self.run_inputs(["list", "q"])
        self.assertEqual(len(self.agent.runner.store.all()), 1)
        self.assertEqual(self.agent.runner.calls, {})
        self.assertEqual(self.output.count("רשימת הקריאות — סה״כ: 1"), 2)
