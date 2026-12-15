"""Optional real human input for LangGraph interrupts, using synthetic storage."""
import asyncio

from .graph import GraphAgent
from .models import choose_model
from .tools import Session


async def run_interactive(input_fn=input, output_fn=print):
    agent, session = GraphAgent(model=choose_model()), Session("synthetic-interactive-user")
    try:
        description = input_fn("תאר את התקלה (נתוני הדגמה בלבד): ")
        trace = await agent.start(session, "interactive-report", description)
        while trace["interrupts"]:
            request = trace["interrupts"][0]["value"]
            output_fn(request["question"])
            if request["kind"] == "approval":
                output_fn(str({"draft": request["draft"], "classification": request["classification"]}))
                answer = input_fn("לאשר? כן/לא: ").strip()
                if answer not in {"כן", "לא"}:
                    output_fn("יש להקליד כן או לא.")
                    continue
                response = {"approved": answer == "כן"}
            else:
                response = {}
                if not request["draft"].get("location"):
                    try:
                        response["location"] = {key: int(input_fn(label)) for key, label in (
                            ("building", "בניין 1–9: "), ("apartment", "דירה 1–999: "), ("room", "חדר 1–4: "))}
                    except ValueError:
                        output_fn("יש להזין מספרים שלמים.")
                        continue
                else:
                    response["description"] = input_fn("תיאור מפורט של התקלה: ")
            trace = await agent.resume(session, "interactive-report", response)
        output_fn(trace["state"]["result"]["text"])
        return trace["state"]["result"]
    except (EOFError, KeyboardInterrupt):
        output_fn("ההפעלה הופסקה.")
    finally:
        agent.runner.store.close()


if __name__ == "__main__":
    asyncio.run(run_interactive())
