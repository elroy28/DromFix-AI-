"""Collect compact, actual execution evidence for the repository/Colab notebook."""
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from xml.etree import ElementTree


def compact_state(state):
    result = {k: deepcopy(v) for k, v in state.items() if k not in {"messages", "events"}}
    result["message_count"] = len(state.get("messages", []))
    result["event_count"] = len(state.get("events", []))
    return result


def compact_scenario(scenario):
    """Keep every node and state delta; omit duplicated message/audit copies."""
    result = deepcopy(scenario)
    result["format"] = "compact stream evidence; full traces can be regenerated with src.graph_demo"
    for run in result["runs"]:
        run["state"] = compact_state(run["state"])
        for update in run["updates"]:
            for node, delta in update.items():
                if node == "__interrupt__":
                    continue
                if "messages" in delta:
                    delta["messages_added"] = len(delta.pop("messages"))
                if "events" in delta:
                    events = delta.pop("events")
                    # Model action, decisions and tool attempts already appear
                    # in state deltas and the separate tool_audit, respectively.
                    delta["event_summary"] = [{k: v for k, v in item.items() if k != "execution"} for item in events]
    for key in ("thread_a", "thread_b"):
        if key in result:
            result[key] = compact_state(result[key])
    return result


def collect_evidence(project_dir, scenarios, pytest_output, pytest_returncode):
    root = Path(project_dir)
    xml_path = root / "docs" / "pytest_milestone2.xml"
    suites = list(ElementTree.parse(xml_path).getroot().iter("testsuite"))
    count = sum(int(s.attrib["tests"]) for s in suites)
    failures = sum(int(s.attrib["failures"]) + int(s.attrib["errors"]) for s in suites)
    if pytest_returncode != 0 or failures:
        raise RuntimeError("cannot record successful verification after failing tests")
    verification = {
        "date": "2026-12-15", "environment": "Google Colab",
        "python": platform.python_version(),
        "tested_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "versions": {name: version(name) for name in ("langgraph", "langgraph-checkpoint", "langchain-core", "typing_extensions", "pytest")},
        "pytest_returncode": pytest_returncode, "tests_passed": count, "failures": failures,
        "mock_scenarios_completed": list(scenarios),
        "course_slides_reviewed": [4, 5], "course_version_supplied": False,
        "live_model": "not run in this mock verification; optional adapter retained",
        "secret_values_exported": False,
    }
    files = {f"docs/traces/milestone2/{name}.json": json.dumps(compact_scenario(value), ensure_ascii=False, indent=2) + "\n"
             for name, value in scenarios.items()}
    files.update({"docs/verification_milestone2.json": json.dumps(verification, indent=2) + "\n",
                  "docs/test_run_milestone2.txt": pytest_output,
                  "docs/pytest_milestone2.xml": xml_path.read_text(encoding="utf-8"),
                  "docs/graph.mmd": (root / "docs" / "graph.mmd").read_text(encoding="utf-8")})
    return {"verification": verification, "files": files}
