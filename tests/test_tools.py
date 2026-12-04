import asyncio
from copy import deepcopy
import tempfile
import time
import unittest
from pathlib import Path

from src.state import AgentState, apply_event
from src.tools import CONTRACTS, ReportStore, Session, ToolRunner, classify, validate


LOCATION = {"building": 2, "apartment": 102, "room": 2}
DRAFT = {"location": LOCATION, "description": "יש נזילה מהברז"}
ARGS = {
    "validateLocation": {"location": LOCATION},
    "searchReports": DRAFT,
    "classifyIssue": {"description": DRAFT["description"]},
    "createReport": dict(DRAFT, **classify(DRAFT["description"])),
}


async def prepared(runner):
    state = apply_event(AgentState("test-thread", "test-user"), "draft", DRAFT)
    session = Session("test-user")
    for name in ("validateLocation", "searchReports", "classifyIssue"):
        result = await runner.execute(name, deepcopy(ARGS[name]), session, state)
        state = apply_event(state, "observation", {"name": name, "result": result})
    return apply_event(state, "confirm", True)


class ToolContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_unicode_is_rejected_before_backend_execution(self):
        result = await self.runner.execute("classifyIssue", {"description": "fault \udcd7"}, self.session, self.state)
        self.assertEqual(result["error"]["type"], "invalid_input")
        self.assertEqual(self.runner.calls, {})

    async def asyncSetUp(self):
        self.runner = ToolRunner(ReportStore(seed=False), backoff=0)
        self.session = Session("test-user")
        self.state = await prepared(self.runner)
        self.runner.audit.clear()
        self.runner.calls.clear()

    async def asyncTearDown(self):
        self.runner.store.close()

    async def test_rejects_unknown_tool(self):
        result = await self.runner.execute("deleteAll", {}, self.session, self.state)
        self.assertEqual(result["error"]["type"], "permission_denied")
        self.assertEqual(self.runner.calls, {})

    async def test_model_cannot_supply_approval_or_identity(self):
        for extra in ({"approved": True}, {"user_id": "someone-else"}):
            result = await self.runner.execute("createReport", dict(ARGS["createReport"], **extra), self.session, self.state)
            self.assertEqual(result["error"]["type"], "invalid_input")
        self.assertEqual(self.runner.store.all(), [])

    async def test_no_write_without_confirmation(self):
        state = apply_event(self.state, "confirm", False)
        result = await self.runner.execute("createReport", ARGS["createReport"], self.session, state)
        self.assertEqual(result["error"]["type"], "permission_denied")
        self.assertEqual(self.runner.store.all(), [])

    async def test_changed_draft_invalidates_confirmation(self):
        changed = apply_event(self.state, "draft", dict(DRAFT, description="נזילה חדשה לגמרי"))
        args = dict(changed.draft, **classify(changed.draft["description"]))
        result = await self.runner.execute("createReport", args, self.session, changed)
        self.assertEqual(result["status"], "error")
        self.assertEqual(self.runner.store.all(), [])

    async def test_session_identity_is_checked(self):
        result = await self.runner.execute("validateLocation", ARGS["validateLocation"], Session("other-user"), self.state)
        self.assertEqual(result["error"]["type"], "permission_denied")

    async def test_permission_is_checked_for_reads_too(self):
        result = await self.runner.execute("searchReports", DRAFT, Session("test-user", "visitor"), self.state)
        self.assertEqual(result["error"]["type"], "permission_denied")

    async def test_timeout_cancels_before_write(self):
        self.runner.timeout = 0.005
        self.runner.faults = {"createReport": ["timeout", "timeout"]}
        started = time.monotonic()
        result = await self.runner.execute("createReport", ARGS["createReport"], self.session, self.state)
        self.assertEqual(result["status"], "error")
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertEqual(self.runner.store.all(), [])
        self.assertEqual(self.runner.calls["createReport"], 2)

    async def test_retry_after_commit_does_not_duplicate(self):
        self.runner.faults = {"createReport": ["after_commit"]}
        result = await self.runner.execute("createReport", ARGS["createReport"], self.session, self.state)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(self.runner.store.all()), 1)
        self.assertEqual(self.runner.calls["createReport"], 2)

    async def test_exhausted_retry_is_not_success(self):
        self.runner.faults = {"searchReports": ["transient", "transient"]}
        result = await self.runner.execute("searchReports", DRAFT, self.session, self.state)
        self.assertTrue(result["error"]["retryable"])
        self.assertEqual(self.runner.calls["searchReports"], 2)

    async def test_permanent_failure_is_not_retried(self):
        self.runner.faults = {"searchReports": ["permanent"]}
        result = await self.runner.execute("searchReports", DRAFT, self.session, self.state)
        self.assertFalse(result["error"]["retryable"])
        self.assertEqual(self.runner.calls["searchReports"], 1)

    async def test_malformed_backend_output_is_rejected(self):
        self.runner.faults = {"classifyIssue": ["bad_output"]}
        result = await self.runner.execute("classifyIssue", ARGS["classifyIssue"], self.session, self.state)
        self.assertEqual(result["error"]["type"], "permanent_failure")
        self.assertEqual(self.runner.calls["classifyIssue"], 1)

    async def test_boolean_is_not_an_integer_location(self):
        result = await self.runner.execute("validateLocation", {"location": dict(LOCATION, room=True)}, self.session, self.state)
        self.assertEqual(result["error"]["type"], "invalid_input")

    async def test_apartment_range_accepts_boundaries_and_924(self):
        for apartment in (1, 924, 999):
            with self.subTest(apartment=apartment):
                result = await self.runner.execute("validateLocation", {"location": dict(LOCATION, apartment=apartment)}, self.session, self.state)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["data"]["location"]["apartment"], apartment)

    async def test_apartment_range_rejects_out_of_bounds_before_execution(self):
        for apartment in (0, 1000):
            with self.subTest(apartment=apartment):
                result = await self.runner.execute("validateLocation", {"location": dict(LOCATION, apartment=apartment)}, self.session, self.state)
                self.assertEqual(result["error"]["type"], "invalid_input")
        self.assertEqual(self.runner.calls, {})

    async def test_empty_search_is_a_success(self):
        result = await self.runner.execute("searchReports", DRAFT, self.session, self.state)
        self.assertEqual(result, {"status": "ok", "data": {"reports": []}})


# Three individually collected tests for EACH approved tool (12 tests, not a single example).
def tool_case(name, scenario):
    async def check(self):
        args = deepcopy(ARGS[name])
        if scenario == "invalid":
            args["unexpected"] = "not allowed"
        elif scenario == "transient":
            self.runner.faults[name] = ["transient"]
        result = await self.runner.execute(name, args, self.session, self.state)
        validate(result, CONTRACTS[name]["output_schema"])
        if scenario == "invalid":
            self.assertEqual(result["error"]["type"], "invalid_input")
            self.assertEqual(self.runner.calls.get(name, 0), 0)
        else:
            self.assertEqual(result["status"], "ok")
            self.assertEqual(self.runner.calls[name], 2 if scenario == "transient" else 1)
            if name == "createReport":
                self.assertEqual(len(self.runner.store.all()), 1)
    return check


for tool_name in CONTRACTS:
    for scenario_name in ("valid", "invalid", "transient"):
        setattr(ToolContractTests, f"test_{tool_name}_{scenario_name}", tool_case(tool_name, scenario_name))


class PersistenceTests(unittest.TestCase):
    def test_only_synthetic_reports_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.sqlite"
            store = ReportStore(path, seed=False)
            created = store.create(dict(ARGS["createReport"], status="open"), "synthetic-token")
            store.close()
            reopened = ReportStore(path, seed=False)
            self.assertEqual(reopened.all(), [created])
            reopened.close()
