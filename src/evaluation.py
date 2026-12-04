"""Reproducible context experiment and traces. Does not call an external model."""
import asyncio
import json
from pathlib import Path

from .agent import demo
from .models import MockModel
from .state import AgentState, apply_event, build_context
from .tools import CONTRACTS

ROOT = Path(__file__).resolve().parents[1]


async def compare_context():
    state = apply_event(AgentState("context-thread", "context-user"), "draft", {
        "description": "יש נזילה מהברז", "location": {"building": 2, "apartment": 102, "room": 2}})
    state = apply_event(state, "message", {"role": "user", "content": "הנזילה התחילה אתמול בבוקר"})
    for index in range(20):
        state = apply_event(state, "message", {"role": "user" if index % 2 == 0 else "assistant",
            "content": f"הודעת רקע סינתטית מספר {index}: פרטי השיחה החשובים שמורים במצב המובנה."})
    question = "באיזה בניין, דירה וחדר דיווחתי על התקלה?"
    state = apply_event(state, "message", {"role": "user", "content": question})
    expected = "בניין 2, דירה 102, חדר 2"
    results = []
    model = MockModel()
    for strategy in ("full", "compact"):
        context = build_context(state, strategy)
        answer = await model.answer(context, question)
        results.append({"strategy": strategy, "messages": len(context),
                        "characters": len(json.dumps(context, ensure_ascii=False)),
                        "answer": answer, "correct": answer == expected,
                        "lost": "אין" if strategy == "full" else "מועד תחילת הנזילה (אתמול בבוקר) ונוסח ההודעות הישנות"})
    return {"model": model.name, "question": question, "expected": expected, "results": results,
            "limitation": "מודל מדומה דטרמיניסטי ענה בפועל על אותה שאלה בשני ההקשרים; אין כאן מדידת איכות LLM או טוקנים."}


async def generate():
    traces = ROOT / "docs" / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    for name, failed in (("success.json", False), ("transient_failure.json", True)):
        output = await demo(fault=failed)
        (traces / name).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    comparison = await compare_context()
    (ROOT / "docs" / "context_comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / "docs" / "tool_contracts.json").write_text(json.dumps(CONTRACTS, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    authors = next(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
                   if line.startswith(("מגישים:", "מגיש:")))
    lines = [authors, "",
             "| אסטרטגיה | הודעות | תווים | תשובה נכונה | מה אובד |", "|---|---:|---:|---|---|"]
    for row in comparison["results"]:
        lines.append(f"| {row['strategy']} | {row['messages']} | {row['characters']} | {row['correct']} | {row['lost']} |")
    (ROOT / "docs" / "context_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(generate())
