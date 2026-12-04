"""Bounded decision -> tool -> observation loop with explicit stop conditions."""
import asyncio
import json

from .models import ModelError, MockModel
from .state import StateStore, apply_event, build_context
from .tools import Session, ToolRunner


def check_action(action):
    if not isinstance(action, dict) or action.get("kind") not in {"tool", "final", "clarify", "confirmation"}:
        raise ValueError("unsupported decision")
    if action["kind"] == "tool":
        if set(action) != {"kind", "name", "args"} or not isinstance(action["name"], str):
            raise ValueError("invalid tool decision")
    elif set(action) != {"kind", "text"} or not isinstance(action["text"], str) or not action["text"].strip():
        raise ValueError("invalid stop decision")
    return action


def verified_final(state):
    """The application, not free model text, decides what happened to storage."""
    observations = state.observations
    created = observations.get("createReport", {})
    if created.get("status") == "ok":
        number = created["data"]["report"]["id"]
        return f"נפתחה קריאה סינתטית מספר {number}, בסטטוס open."
    if state.status == "declined":
        return "המשתמש סירב. לא נפתחה קריאה."
    duplicates = observations.get("searchReports", {}).get("data", {}).get("reports", [])
    if duplicates:
        return f"כבר קיימת קריאה סינתטית מספר {duplicates[0]['id']}; לא נוצרה כפילות."
    if any(result["status"] == "error" for result in observations.values()):
        return "לא ניתן להשלים את הפעולה; אין אישור שנפתחה קריאה."
    return "הריצה הסתיימה ללא פתיחת קריאה. פעולות שאינן ברשימת הכלים אינן מותרות."


class Agent:
    def __init__(self, model=None, runner=None, states=None, max_steps=8, model_timeout=15):
        self.model = model if model is not None else MockModel()
        self.runner = runner if runner is not None else ToolRunner()
        self.states = states if states is not None else StateStore()
        self.max_steps = max_steps
        self.model_timeout = model_timeout
        self.traces = []

    def start(self, session, thread_id, description, location=None):
        state = self.states.get(thread_id, session.user_id)
        draft = {"description": description}
        if location is not None:
            draft["location"] = location
        state = apply_event(state, "draft", draft)
        state = apply_event(state, "message", {"role": "user", "content": json.dumps(draft, ensure_ascii=False)})
        self.states.put(state, session.user_id)

    def confirm(self, session, thread_id, approved):
        """Trusted UI/API action, deliberately unavailable as a model tool."""
        state = self.states.get(thread_id, session.user_id)
        if state.status != "confirmation":
            raise ValueError("the exact draft must be presented before confirmation")
        state = apply_event(state, "confirm", approved)
        self.states.put(state, session.user_id)

    async def run(self, session, thread_id, strategy="compact"):
        state = self.states.get(thread_id, session.user_id)
        trace = {"thread_id": thread_id, "model": self.model.name, "strategy": strategy, "steps": []}
        result = None
        while state.step < self.max_steps:
            context = build_context(state, strategy)
            try:
                action = check_action(await asyncio.wait_for(self.model.decide(context), self.model_timeout))
            except ModelError as exc:
                result = {"kind": "model_error", "text": "רכיב ההחלטה נכשל; לא נטען שנפתחה קריאה.",
                          "error": {"type": "model_service_error", "message": str(exc),
                                    "http_status": exc.status_code}}
                break
            except (asyncio.TimeoutError, ValueError, TypeError):
                result = {"kind": "model_error", "text": "רכיב ההחלטה נכשל; לא נטען שנפתחה קריאה."}
                break
            state = apply_event(state, "decision", action)
            record = {"step": state.step, "action": action,
                      "context_characters": len(json.dumps(context, ensure_ascii=False))}
            if action["kind"] != "tool":
                # Code checks terminal claims when a model might have fabricated a write.
                if action["kind"] == "confirmation":
                    ready = all(state.observations.get(name, {}).get("status") == "ok"
                                for name in ("validateLocation", "searchReports", "classifyIssue"))
                    ready = ready and not state.observations["searchReports"]["data"]["reports"]
                    if not ready:
                        result = {"kind": "policy_error", "text": "אי אפשר לבקש אישור לפני בדיקות תקינות."}
                        trace["steps"].append(record)
                        break
                if action["kind"] == "final":
                    action = dict(action, text=verified_final(state))
                result = action
                trace["steps"].append(record)
                break
            observation = await self.runner.execute(action["name"], action["args"], session, state)
            record["execution"] = self.runner.audit[-1]
            state = apply_event(state, "observation", {"name": action["name"], "result": observation})
            trace["steps"].append(record)
        if result is None:
            result = {"kind": "budget_exhausted", "text": "תקציב שמונת צעדי העבודה מוצה."}
        created = state.observations.get("createReport", {})
        result["verified_report"] = created.get("data", {}).get("report") if created.get("status") == "ok" else None
        state = apply_event(state, "status", result["kind"])
        self.states.put(state, session.user_id)
        trace["result"] = result
        self.traces.append(trace)
        return result


async def demo(model=None, fault=False):
    runner = ToolRunner(faults={"searchReports": ["transient"]} if fault else {})
    agent = Agent(model=model, runner=runner)
    session = Session("synthetic-user-a")
    agent.start(session, "synthetic-thread-a", "יש נזילה מהברז", {"building": 2, "apartment": 102, "room": 2})
    first = await agent.run(session, "synthetic-thread-a")
    results = [first]
    if first["kind"] == "confirmation":
        # This fixed True belongs only to this clearly labeled synthetic scripted demo.
        agent.confirm(session, "synthetic-thread-a", True)
        results.append(await agent.run(session, "synthetic-thread-a"))
    runner.store.close()
    return {"synthetic_scripted_confirmation": True, "results": results, "traces": agent.traces}


if __name__ == "__main__":
    from .models import choose_model
    print(json.dumps(asyncio.run(demo(choose_model())), ensure_ascii=False, indent=2))
