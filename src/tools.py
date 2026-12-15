"""Four explicitly simulated tools, strict contracts, permissions, timeout and one retry."""
import asyncio
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import time

from .state import digest


class InvalidInput(ValueError):
    pass


class PermanentError(Exception):
    pass


class TransientError(Exception):
    pass


def obj(properties, required=None):
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": False}


TEXT = {"type": "string", "minLength": 3, "maxLength": 500}
LOCATION = obj({"building": {"type": "integer", "minimum": 1, "maximum": 9},
                "apartment": {"type": "integer", "minimum": 1, "maximum": 999},
                "room": {"type": "integer", "minimum": 1, "maximum": 4}})
CLASSIFICATION = obj({"category": {"type": "string", "enum": ["water", "electricity", "air_conditioning", "other"]},
                      "severity": {"type": "string", "enum": ["normal", "urgent", "critical"]}})
REPORT = obj({"id": {"type": "integer", "minimum": 1}, "location": LOCATION,
              "description": TEXT, "category": CLASSIFICATION["properties"]["category"],
              "severity": CLASSIFICATION["properties"]["severity"],
              "status": {"type": "string", "enum": ["open"]}})
ERROR = obj({"type": {"type": "string"}, "message": {"type": "string"},
             "retryable": {"type": "boolean"}})


def result_schema(data):
    return {"oneOf": [obj({"status": {"type": "string", "enum": ["ok"]}, "data": data}),
                      obj({"status": {"type": "string", "enum": ["error"]}, "error": ERROR})]}


CONTRACTS = {
    "validateLocation": {
        "description": "Check a synthetic dorm location before searching or creating a report. Read only.",
        "input_schema": obj({"location": LOCATION}),
        "output_schema": result_schema(obj({"valid": {"type": "boolean"}, "location": LOCATION})),
    },
    "searchReports": {
        "description": "Find open synthetic reports of the same issue category at this exact location. No resident data.",
        "input_schema": obj({"location": LOCATION, "description": TEXT}),
        "output_schema": result_schema(obj({"reports": {"type": "array", "items": REPORT}})),
    },
    "classifyIssue": {
        "description": "Simulated local classification of a maintenance description, not a trained model or safety diagnosis.",
        "input_schema": obj({"description": TEXT}),
        "output_schema": result_schema(CLASSIFICATION),
    },
    "createReport": {
        "description": "Create one synthetic report only after application-verified location, duplicate search, classification and explicit user confirmation. Identity and approval are never model arguments.",
        "input_schema": obj({"location": LOCATION, "description": TEXT,
                             "category": CLASSIFICATION["properties"]["category"],
                             "severity": CLASSIFICATION["properties"]["severity"]}),
        "output_schema": result_schema(obj({"report": REPORT})),
    },
}
for _name, _contract in CONTRACTS.items():
    _contract.update(name=_name, simulated=True, max_attempts=2, timeout_seconds=2)


def validate(value, schema, path="input"):
    """Validate exactly the documented subset of JSON Schema used by these contracts."""
    if "oneOf" in schema:
        count = 0
        for option in schema["oneOf"]:
            try:
                validate(value, option, path)
                count += 1
            except InvalidInput:
                pass
        if count != 1:
            raise InvalidInput(f"{path}: invalid result envelope")
        return
    kind = schema["type"]
    types = {"object": dict, "array": list, "integer": int, "string": str, "boolean": bool}
    if type(value) is not types[kind]:
        raise InvalidInput(f"{path}: expected {kind}")
    if kind == "object":
        properties = schema["properties"]
        if set(value) - set(properties) or set(schema["required"]) - set(value):
            raise InvalidInput(f"{path}: unexpected or missing fields")
        for key, item in value.items():
            validate(item, properties[key], f"{path}.{key}")
    elif kind == "array":
        for item in value:
            validate(item, schema["items"], path + "[]")
    elif kind == "string":
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise InvalidInput(f"{path}: valid Unicode text is required") from None
        if not schema.get("minLength", 0) <= len(value.strip()) <= schema.get("maxLength", 10**9):
            raise InvalidInput(f"{path}: invalid text length")
    elif kind == "integer":
        if not schema.get("minimum", -10**9) <= value <= schema.get("maximum", 10**9):
            raise InvalidInput(f"{path}: outside permitted range")
    if "enum" in schema and value not in schema["enum"]:
        raise InvalidInput(f"{path}: unsupported value")


def classify(description):
    text = description.lower()
    if any(word in text for word in ("שרוף", "עשן", "ניצוצ", "burn", "smoke", "spark")):
        return {"category": "electricity", "severity": "critical"}
    if any(word in text for word in ("נזיל", "הצפ", "מים", "leak", "water", "flood")):
        return {"category": "water", "severity": "urgent"}
    if any(word in text for word in ("מזגן", "מיזוג", "air conditioner", "cooling")):
        return {"category": "air_conditioning", "severity": "normal"}
    if any(word in text for word in ("חשמל", "שקע", "electric", "socket")):
        return {"category": "electricity", "severity": "urgent"}
    return {"category": "other", "severity": "normal"}


class ReportStore:
    """SQLite is local synthetic storage, not a connection to the actual dorms."""
    def __init__(self, path=":memory:", seed=True):
        self.connection = sqlite3.connect(str(path))
        self.connection.execute("CREATE TABLE IF NOT EXISTS reports (id INTEGER PRIMARY KEY, token TEXT UNIQUE, payload TEXT NOT NULL)")
        self.connection.commit()
        if seed and not self.all():
            source = Path(__file__).resolve().parents[1] / "data" / "reports.json"
            for index, report in enumerate(json.loads(source.read_text(encoding="utf-8"))):
                self.create(report, f"seed-{index}")

    def all(self):
        rows = self.connection.execute("SELECT id,payload FROM reports ORDER BY id").fetchall()
        return [dict(json.loads(text), id=identifier) for identifier, text in rows]

    def create(self, report, token):
        payload = json.dumps(report, ensure_ascii=False, sort_keys=True)
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO reports(token,payload) VALUES (?,?)", (token, payload))
            identifier, existing = self.connection.execute("SELECT id,payload FROM reports WHERE token=?", (token,)).fetchone()
            if existing != payload:
                raise PermanentError("idempotency key conflicts with different content")
        return dict(json.loads(existing), id=identifier)

    def close(self):
        self.connection.close()


@dataclass(frozen=True)
class Session:
    user_id: str
    role: str = "tenant"


def ok(data):
    return {"status": "ok", "data": data}


def error(kind, message, retryable=False):
    return {"status": "error", "error": {"type": kind, "message": message, "retryable": retryable}}


def authorize(name, args, session, state):
    if session.role != "tenant" or state.user_id != session.user_id:
        raise PermissionError("operation is not permitted for this session")
    if name == "createReport":
        expected = dict(state.draft, **classify(state.draft.get("description", "")))
        if args != expected or state.approved_digest != digest(state.draft):
            raise PermissionError("explicit confirmation for this exact draft is required")
        observations = state.observations
        for required in ("validateLocation", "searchReports", "classifyIssue"):
            if observations.get(required, {}).get("status") != "ok":
                raise PermissionError("verified prerequisite observations are missing")
        if not observations["validateLocation"]["data"]["valid"]:
            raise PermissionError("location has not been verified")
        if observations["searchReports"]["data"]["reports"]:
            raise PermissionError("a duplicate report already exists")
        if observations["classifyIssue"]["data"] != classify(args["description"]):
            raise PermissionError("classification does not match verified data")


class ToolRunner:
    def __init__(self, store=None, faults=None, timeout=2.0, backoff=0.05):
        self.store = store if store is not None else ReportStore()
        self.faults = deepcopy(faults or {})
        self.timeout = timeout
        self.backoff = backoff
        self.audit = []
        self.calls = {}

    async def _perform(self, name, args, state, fault=None):
        # Cooperative delays permit wait_for to cancel before any write occurs.
        if fault == "timeout":
            await asyncio.sleep(self.timeout * 5)
        if fault == "transient":
            raise TransientError("simulated temporary outage")
        if fault == "permanent":
            raise PermanentError("simulated permanent failure")
        if name == "validateLocation":
            data = {"valid": True, "location": args["location"]}
        elif name == "classifyIssue":
            data = classify(args["description"])
        elif name == "searchReports":
            category = classify(args["description"])["category"]
            data = {"reports": [r for r in self.store.all()
                                if r["location"] == args["location"] and r["category"] == category]}
        else:
            # Atomic code below has no await between the final check and commit.
            duplicate = [r for r in self.store.all() if r["location"] == args["location"]
                         and r["category"] == args["category"]]
            existing = self.store.connection.execute("SELECT id FROM reports WHERE token=?", (state.request_token,)).fetchone()
            if duplicate and existing is None:
                raise PermanentError("duplicate report appeared before creation")
            data = {"report": self.store.create(dict(args, status="open"), state.request_token)}
            if fault == "after_commit":
                raise TransientError("simulated response lost after commit")
        if fault == "bad_output":
            data = {"unexpected": True}
        return ok(data)

    async def execute(self, name, args, session, state, before_attempt=None):
        started = time.monotonic()
        entry = {"tool": name, "args": deepcopy(args), "decision": "rejected", "attempts": 0,
                 "events": [], "simulated": True}
        try:
            if name not in CONTRACTS:
                raise PermissionError("tool is not on the allowlist")
            validate(args, CONTRACTS[name]["input_schema"])
            authorize(name, args, session, state)
        except (InvalidInput, PermissionError) as exc:
            result = error("invalid_input" if isinstance(exc, InvalidInput) else "permission_denied", str(exc))
        else:
            entry["decision"] = "executed"
            for attempt in range(1, 3):  # original proposal: at most one retry
                # The graph may reserve a budget unit before EVERY attempt,
                # including a retry. Legacy callers keep the original behavior.
                if before_attempt is not None and not before_attempt():
                    result = error("budget_exhausted", "tool-attempt budget exhausted")
                    entry["events"].append({"attempt": attempt, "status": "budget_exhausted"})
                    break
                entry["attempts"] = attempt
                self.calls[name] = self.calls.get(name, 0) + 1
                faults = self.faults.get(name, [])
                fault = faults.pop(0) if faults else None
                try:
                    result = await asyncio.wait_for(self._perform(name, args, state, fault), timeout=self.timeout)
                    validate(result, CONTRACTS[name]["output_schema"], "output")
                    entry["events"].append({"attempt": attempt, "status": "ok"})
                    break
                except (TransientError, asyncio.TimeoutError):
                    entry["events"].append({"attempt": attempt, "status": "transient_error",
                                             "cause": "timeout" if fault == "timeout" else "service_unavailable"})
                    result = error("service_unavailable", "temporary failure; retry budget exhausted", True)
                    if attempt < 2:
                        await asyncio.sleep(self.backoff * 2 ** (attempt - 1))
                except (PermanentError, InvalidInput):
                    result = error("permanent_failure", "tool could not complete or returned an invalid output")
                    entry["events"].append({"attempt": attempt, "status": "permanent_error"})
                    break
                except sqlite3.OperationalError:
                    # SQLite errors are not all transient; avoid retrying arbitrary write failures.
                    result = error("storage_failure", "local synthetic storage failed")
                    break
        entry.update(status=result["status"], result=deepcopy(result),
                     latency_ms=round((time.monotonic() - started) * 1000, 3))
        self.audit.append(entry)
        return result
