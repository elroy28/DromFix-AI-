"""Milestone 2: a bounded LangGraph agent reusing the four milestone-1 tools.

The public application methods supply identity and human input. Model output
never grants confirmation. All dorm data and tool services are synthetic.
"""
import asyncio
from copy import deepcopy
import json
import operator
import uuid
from typing import Annotated

from typing_extensions import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agent import check_action, verified_final
from .models import MockModel, ModelError
from .state import AgentState, Message, build_context, digest
from .tools import CONTRACTS, LOCATION, TEXT, InvalidInput, Session, ToolRunner, validate


def merge_observations(previous, update):
    """Merge independent tool observations; an explicit None clears stale facts."""
    return {} if update is None else {**previous, **update}


def merge_done_calls(previous, update):
    return [] if update is None else previous + update


def maintenance_plan():
    """An inspectable plan: ordered tools, data dependencies and approval gate."""
    return [
        {"tool": "validateLocation", "inputs": ["draft.location"], "depends_on": [], "needs_approval": False},
        {"tool": "searchReports", "inputs": ["draft"], "depends_on": ["validateLocation"], "needs_approval": False},
        {"tool": "classifyIssue", "inputs": ["draft.description"], "depends_on": ["searchReports"], "needs_approval": False},
        {"tool": "createReport", "inputs": ["draft", "observations.classifyIssue.data"],
         "depends_on": ["validateLocation", "searchReports", "classifyIssue"], "needs_approval": True},
    ]


class GraphState(TypedDict):
    thread_id: str
    user_id: str
    draft: dict
    observations: Annotated[dict, merge_observations]
    messages: Annotated[list[dict], operator.add]
    events: Annotated[list[dict], operator.add]
    done_calls: Annotated[list[str], merge_done_calls]
    plan: list[dict]
    cursor: int
    step: int
    max_steps: int
    tool_step: int
    max_tool_steps: int
    budget_reason: str
    approved_digest: str | None
    request_token: str
    status: str
    action: dict
    result: dict


def legacy_state(state):
    """Adapter keeps the existing context builder and tool permission checks."""
    return AgentState(
        thread_id=state["thread_id"], user_id=state["user_id"],
        step=state["step"], draft=deepcopy(state["draft"]),
        observations=deepcopy(state["observations"]),
        messages=[Message(**item) for item in state["messages"]],
        approved_digest=state["approved_digest"],
        request_token=state["request_token"], status=state["status"],
    )


def event(node, **data):
    return {"events": [{"node": node, **data}]}


def plain(value):
    """Serialize LangGraph interrupt objects without leaking model credentials."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if hasattr(value, "value") and hasattr(value, "id"):
        return {"id": value.id, "value": plain(value.value)}
    return value


def build_graph(model=None, runner=None, checkpointer=None, model_timeout=15):
    model = model if model is not None else MockModel()
    runner = runner if runner is not None else ToolRunner()

    def budget(state):
        exhausted = state["step"] >= state["max_steps"]
        return dict(event("budget", step=state["step"], exhausted=exhausted),
                    status="budget_exhausted" if exhausted else "running",
                    budget_reason="model_decisions" if exhausted else "")

    async def decide(state):
        step = state["step"] + 1
        try:
            action = check_action(await asyncio.wait_for(
                model.decide(build_context(legacy_state(state))), model_timeout))
        except (ModelError, asyncio.TimeoutError, ValueError, TypeError, KeyError):
            return dict(event("model", step=step, error="model_error"),
                        step=step, status="model_error", action={})
        return dict(event("model", step=step, action=deepcopy(action)),
                    step=step, action=action,
                    messages=[{"role": "assistant", "content": json.dumps(action, ensure_ascii=False)}])

    def model_route(state):
        if state["status"] == "model_error":
            return "finish"
        return {"tool": "tools", "clarify": "clarification",
                "confirmation": "approval", "final": "finish"}[state["action"]["kind"]]

    async def execute_tool(state):
        action, draft = state["action"], state["draft"]
        # Course order: budget first, repeated successful call second,
        # prerequisites/approval next, and only then tool execution.
        if state["tool_step"] >= state["max_tool_steps"]:
            return dict(event("tools", rejected="budget_exhausted"),
                        status="budget_exhausted", budget_reason="tool_attempts")
        signature = digest({"tool": action["name"], "args": action["args"]})
        if signature in state["done_calls"]:
            return dict(event("tools", rejected="loop_detected", tool=action["name"]), status="loop_detected")
        expected = {
            "validateLocation": {"location": draft.get("location")},
            "searchReports": draft,
            "classifyIssue": {"description": draft.get("description")},
            "createReport": dict(draft, **state["observations"].get("classifyIssue", {}).get("data", {})),
        }
        name = action["name"]
        cursor = state["cursor"]
        if (name not in CONTRACTS or action["args"] != expected.get(name)
                or cursor >= len(state["plan"]) or name != state["plan"][cursor]["tool"]):
            return dict(event("tools", rejected=True, tool=name), status="policy_error")
        used = state["tool_step"]

        def reserve_attempt():
            nonlocal used
            if used >= state["max_tool_steps"]:
                return False
            used += 1
            return True

        observation = await runner.execute(name, action["args"],
                                           Session(state["user_id"]), legacy_state(state),
                                           before_attempt=reserve_attempt)
        successful = observation["status"] == "ok"
        exhausted = observation.get("error", {}).get("type") == "budget_exhausted"
        return dict(event("tools", tool=name, execution=deepcopy(runner.audit[-1])),
                    tool_step=used, cursor=cursor + int(successful),
                    done_calls=[signature] if successful else [],
                    status="budget_exhausted" if exhausted else "running",
                    budget_reason="tool_attempts" if exhausted else "",
                    observations={name: observation}, messages=[{
                        "role": "tool", "content": json.dumps({"name": name, "result": observation}, ensure_ascii=False)}])

    def clarify(state):
        # No side effects precede interrupt: this node restarts on resume.
        response = interrupt({"kind": "clarification", "question": state["action"]["text"],
                              "draft": state["draft"], "allowed_fields": ["description", "location"]})
        try:
            if not isinstance(response, dict) or not response or set(response) - {"description", "location"}:
                raise InvalidInput("provide description and/or location only")
            for key, value in response.items():
                validate(value, LOCATION if key == "location" else TEXT)
        except InvalidInput:
            return dict(event("clarification", accepted=False), messages=[{
                "role": "user", "content": "ההשלמה אינה תקינה; יש להזין תיאור או מיקום מלא בטווחים המותרים."}])
        draft = {**state["draft"], **deepcopy(response)}
        return dict(event("clarification", accepted=True, fields=list(response)),
                    draft=draft, observations=None, approved_digest=None,
                    done_calls=None, plan=maintenance_plan(), cursor=0,
                    request_token=uuid.uuid4().hex,
                    messages=[{"role": "user", "content": json.dumps(response, ensure_ascii=False)}])

    def approval(state):
        observations = state["observations"]
        ready = all(observations.get(name, {}).get("status") == "ok"
                    for name in ("validateLocation", "searchReports", "classifyIssue"))
        if not ready or observations["searchReports"]["data"]["reports"]:
            return dict(event("approval", rejected="missing_prerequisites"), status="policy_error")
        response = interrupt({"kind": "approval", "question": state["action"]["text"],
                              "draft": state["draft"], "classification": observations["classifyIssue"]["data"],
                              "instruction": "Return exactly {approved: true} or {approved: false}."})
        if not isinstance(response, dict) or set(response) != {"approved"} or type(response["approved"]) is not bool:
            return dict(event("approval", rejected="invalid_confirmation"), status="policy_error")
        approved = response["approved"]
        return dict(event("approval", approved=approved),
                    approved_digest=digest(state["draft"]) if approved else None,
                    status="running" if approved else "declined",
                    messages=[{"role": "user", "content": json.dumps(response)}])

    def continue_route(state):
        return "budget" if state["status"] == "running" else "finish"

    def finish(state):
        status = state["status"]
        texts = {
            "budget_exhausted": (
                f"תקציב {state['max_tool_steps']} ניסיונות הכלים מוצה; הריצה נעצרה באופן מבוקר."
                if state["budget_reason"] == "tool_attempts" else
                f"תקציב {state['max_steps']} החלטות המודל מוצה; הריצה נעצרה באופן מבוקר."),
            "loop_detected": "זוהתה חזרה על קריאת כלי שכבר הצליחה; הריצה נעצרה לפני ביצוע נוסף.",
            "model_error": "רכיב ההחלטה נכשל; תוצאת האחסון נבדקת בנפרד.",
            "policy_error": "הפעולה נעצרה עקב קלט או הרשאה שאינם תקינים.",
        }
        created = state["observations"].get("createReport", {})
        verified = created.get("data", {}).get("report") if created.get("status") == "ok" else None
        kind = status if status in texts or status == "declined" else "final"
        text = texts.get(status, verified_final(legacy_state(state)))
        if status in texts and verified:
            text += " " + verified_final(legacy_state(state))
        result = {"kind": kind, "text": text, "verified_report": verified,
                  "steps": state["step"], "tool_steps": state["tool_step"]}
        return dict(event("finish", result=result), status=kind, result=result)

    graph = StateGraph(GraphState)
    for name, function in (("budget", budget), ("model", decide), ("tools", execute_tool),
                           ("clarification", clarify), ("approval", approval), ("finish", finish)):
        graph.add_node(name, function)
    graph.add_edge(START, "budget")
    graph.add_conditional_edges("budget", lambda s: "finish" if s["status"] == "budget_exhausted" else "model",
                                {"finish": "finish", "model": "model"})
    graph.add_conditional_edges("model", model_route,
                                {name: name for name in ("tools", "clarification", "approval", "finish")})
    graph.add_conditional_edges("tools", continue_route, {"budget": "budget", "finish": "finish"})
    graph.add_edge("clarification", "budget")
    graph.add_conditional_edges("approval", continue_route, {"budget": "budget", "finish": "finish"})
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


class GraphAgent:
    """Trusted application boundary around checkpoint ownership and human input."""
    def __init__(self, model=None, runner=None, checkpointer=None, max_steps=8, model_timeout=15,
                 max_tool_steps=8):
        if type(max_steps) is not int or not 1 <= max_steps <= 100:
            raise ValueError("max_steps must be an integer in 1..100")
        if type(max_tool_steps) is not int or not 1 <= max_tool_steps <= 100:
            raise ValueError("max_tool_steps must be an integer in 1..100")
        self.runner = runner if runner is not None else ToolRunner()
        self.model = model if model is not None else MockModel()
        self.max_steps = max_steps
        self.max_tool_steps = max_tool_steps
        self.graph = build_graph(self.model, self.runner, checkpointer, model_timeout)
        self.traces = []

    def config(self, thread_id):
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 4 * self.max_steps + 10}

    def snapshot(self, session, thread_id):
        snapshot = self.graph.get_state(self.config(thread_id))
        if snapshot.values and snapshot.values["user_id"] != session.user_id:
            raise PermissionError("conversation belongs to a different session")
        return snapshot

    async def _stream(self, graph_input, thread_id):
        trace = {"thread_id": thread_id, "model": self.model.name, "updates": []}
        async for chunk in self.graph.astream(graph_input, self.config(thread_id), stream_mode="updates"):
            trace["updates"].append(plain(deepcopy(chunk)))
        snapshot = self.graph.get_state(self.config(thread_id))
        trace["state"] = plain(deepcopy(snapshot.values))
        trace["next"] = list(snapshot.next)
        trace["interrupts"] = [plain(item) for task in snapshot.tasks for item in task.interrupts]
        self.traces.append(trace)
        return trace

    async def start(self, session, thread_id, description, location=None):
        if session.role != "tenant":
            raise PermissionError("tenant session is required")
        if self.snapshot(session, thread_id).values:
            raise ValueError("use a new thread_id for a new report")
        draft = {"description": description}
        if location is not None:
            draft["location"] = deepcopy(location)
        initial = {"thread_id": thread_id, "user_id": session.user_id, "draft": draft,
                   "observations": {}, "messages": [{"role": "user", "content": json.dumps(draft, ensure_ascii=False)}],
                   "events": [], "done_calls": [], "plan": maintenance_plan(), "cursor": 0,
                   "step": 0, "max_steps": self.max_steps, "tool_step": 0,
                   "max_tool_steps": self.max_tool_steps, "budget_reason": "",
                   "approved_digest": None, "request_token": uuid.uuid4().hex,
                   "status": "running", "action": {}, "result": {}}
        return await self._stream(initial, thread_id)

    async def resume(self, session, thread_id, response):
        if session.role != "tenant":
            raise PermissionError("tenant session is required")
        snapshot = self.snapshot(session, thread_id)
        if not any(task.interrupts for task in snapshot.tasks):
            raise ValueError("conversation is not waiting for human input")
        return await self._stream(Command(resume=deepcopy(response)), thread_id)
