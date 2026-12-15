"""Reproducible mock scenarios and actual LangGraph stream evidence."""
import asyncio
import json
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from .graph import GraphAgent
from .models import MockModel
from .tools import Session, ToolRunner


LOCATION = {"building": 2, "apartment": 102, "room": 2}
SESSION = Session("synthetic-user-a")


class LoopModel:
    """Deliberately repeats a successful read-only call to prove loop detection."""
    name = "deliberately-looping-mock (not an LLM)"

    async def decide(self, context):
        draft = json.loads(context[1]["content"])["draft"]
        return {"kind": "tool", "name": "validateLocation", "args": {"location": draft["location"]}}


async def complete_approval(agent, thread_id, session=SESSION, approved=True):
    snapshot = agent.snapshot(session, thread_id)
    pending = [item for task in snapshot.tasks for item in task.interrupts]
    if pending and pending[0].value["kind"] == "approval":
        # Synthetic scripted response only; the interactive app asks the user.
        return await agent.resume(session, thread_id, {"approved": approved})
    return None


async def run_scenarios(output_dir=None):
    destination = Path(output_dir or Path(__file__).resolve().parents[1] / "docs" / "traces" / "milestone2")
    destination.mkdir(parents=True, exist_ok=True)
    scenarios = {}

    async def standard(name, description="יש נזילה מהברז", location=LOCATION, faults=None, model=None,
                       max_tool_steps=8):
        runner = ToolRunner(faults=faults, backoff=0)
        agent = GraphAgent(model=model, runner=runner, max_tool_steps=max_tool_steps)
        try:
            await agent.start(SESSION, name, description, location)
            await complete_approval(agent, name)
            scenarios[name] = {"synthetic": True, "scripted_human_responses": True,
                               "runs": agent.traces, "reports": runner.store.all(),
                               "tool_audit": runner.audit}
        finally:
            runner.store.close()

    await standard("success")
    await standard("existing_report", description="המזגן לא מקרר",
                   location={"building": 1, "apartment": 101, "room": 1})
    await standard("transient_failure", faults={"searchReports": ["transient"]})
    await standard("controlled_failure", faults={"searchReports": ["transient", "transient"]})
    await standard("budget_exhausted", faults={"searchReports": ["transient"]}, max_tool_steps=2)
    await standard("loop_detected", model=LoopModel())

    runner, saver = ToolRunner(backoff=0), InMemorySaver()
    agent = GraphAgent(runner=runner, checkpointer=saver)
    try:
        await agent.start(SESSION, "missing_information", "יש נזילה מהברז")
        first_runs = list(agent.traces)
        # Recompile with the SAME checkpointer: resume from saved state.
        resumed_agent = GraphAgent(runner=runner, checkpointer=saver)
        await resumed_agent.resume(SESSION, "missing_information", {"location": LOCATION})
        await complete_approval(resumed_agent, "missing_information")
        scenarios["missing_information"] = {"synthetic": True, "scripted_human_responses": True,
                                             "recompiled_with_same_checkpointer": True,
                                             "runs": first_runs + resumed_agent.traces,
                                             "reports": runner.store.all(), "tool_audit": runner.audit}
    finally:
        runner.store.close()

    runner = ToolRunner(backoff=0)
    agent = GraphAgent(runner=runner)
    try:
        await agent.start(SESSION, "thread-a", "יש נזילה מהברז")
        await agent.start(SESSION, "thread-b", "יש שקע חשמל שבור")
        await agent.resume(SESSION, "thread-b", {"location": {"building": 3, "apartment": 201, "room": 1}})
        await complete_approval(agent, "thread-b", approved=False)
        await agent.resume(SESSION, "thread-a", {"location": LOCATION})
        await complete_approval(agent, "thread-a")
        scenarios["separate_threads"] = {"synthetic": True, "scripted_human_responses": True,
                                          "runs": agent.traces, "reports": runner.store.all(),
                                          "thread_a": agent.snapshot(SESSION, "thread-a").values,
                                          "thread_b": agent.snapshot(SESSION, "thread-b").values}
    finally:
        runner.store.close()

    for name, evidence in scenarios.items():
        (destination / f"{name}.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    diagram_runner = ToolRunner()
    try:
        diagram = GraphAgent(runner=diagram_runner).graph.get_graph().draw_mermaid()
        (destination.parent.parent / "graph.mmd").write_text(diagram.rstrip() + "\n", encoding="utf-8")
    finally:
        diagram_runner.store.close()
    return scenarios


def summarize(scenarios):
    for name, evidence in scenarios.items():
        print(f"\n=== {name} ===")
        for run in evidence["runs"]:
            nodes = [node for update in run["updates"] for node in update]
            print(f"thread={run['thread_id']}: " + " -> ".join(nodes))
            print(json.dumps(run["state"].get("result") or {"interrupts": run["interrupts"]}, ensure_ascii=False))
    print("\nAll traces were generated by actual graph execution with synthetic data.")


async def selected_model_demo(model):
    runner = ToolRunner()
    agent = GraphAgent(model=model, runner=runner)
    try:
        await agent.start(SESSION, "selected-model-demo", "יש נזילה מהברז", LOCATION)
        await complete_approval(agent, "selected-model-demo")
        return {"synthetic_scripted_confirmation": True, "model": model.name, "runs": agent.traces}
    finally:
        runner.store.close()


if __name__ == "__main__":
    summarize(asyncio.run(run_scenarios()))
