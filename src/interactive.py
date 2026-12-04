"""Terminal input for the existing agent; no separate tool or approval bypass."""
import asyncio
import sys
import uuid

from .agent import Agent
from .models import choose_model
from .tools import Session


def read_text(read, write, prompt):
    """Recover escaped UTF-8 bytes losslessly, or request a fresh line."""
    while True:
        try:
            text = read(prompt)
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                text = text.encode("utf-8", errors="surrogateescape").decode("utf-8")
            return text.strip()
        except UnicodeError:
            write("הטקסט התקבל בקידוד לא תקין. נא להקליד או להדביק שוב; הקלט לא נשמר.")


def ask_number(read, write, prompt):
    while True:
        value = read_text(read, write, prompt)
        try:
            return int(value)
        except ValueError:
            write("יש להזין מספר שלם. בדיקת טווח המיקום תבוצע על ידי הכלי.")


def ask_yes_no(read, write, prompt):
    while True:
        answer = read_text(read, write, prompt).lower()
        if answer in {"כן", "yes", "y"}:
            return True
        if answer in {"לא", "no", "n"}:
            return False
        write("נא להקליד כן או לא. עדיין לא ניתן אישור לפתיחת קריאה.")


def show_reports(store, write=print):
    reports = store.all()
    write(f"רשימת הקריאות — סה״כ: {len(reports)}")
    for report in reports:
        location = report["location"]
        write(f"קריאה #{report['id']}: {report['description']}")
        write(f"  בניין {location['building']}, דירה {location['apartment']}, חדר {location['room']}; "
              f"סוג: {report['category']}; חומרה: {report['severity']}; סטטוס: {report['status']}")
    if not reports:
        write("אין קריאות במאגר ההדגמה.")


async def run_interactive(agent=None, read=input, write=print):
    owned = agent is None
    agent = agent if agent is not None else Agent(model=choose_model())
    session = Session("synthetic-terminal-user")
    write("DormFix AI — דיווח תקלות בהדגמה סינתטית")
    write("הקריאות נשמרות למשך הפעלה זו בלבד. אין חיבור למעונות אמיתיים.")
    write("מודל: " + agent.model.name)
    write("מיקומי הדגמה: בניין 1–9, דירה 1–999, חדר 1–4. ליציאה כתבו q בתיאור; לרשימת הקריאות כתבו list או רשימה.")
    show_reports(agent.runner.store, write)
    try:
        while True:
            description = read_text(read, write, "תארו את התקלה: ")
            if description.lower() in {"q", "quit", "exit", "יציאה"}:
                return
            if description.lower() in {"list", "רשימה"}:
                show_reports(agent.runner.store, write)
                continue
            if not description:
                write("תיאור התקלה חסר.")
                continue
            location = {
                "building": ask_number(read, write, "מספר בניין: "),
                "apartment": ask_number(read, write, "מספר דירה: "),
                "room": ask_number(read, write, "מספר חדר: "),
            }
            thread_id = "terminal-" + uuid.uuid4().hex
            agent.start(session, thread_id, description, location)
            result = await agent.run(session, thread_id)
            if result["kind"] == "confirmation":
                state = agent.states.get(thread_id, session.user_id)
                classification = state.observations["classifyIssue"]["data"]
                write(f"טיוטה: {description}")
                write(f"מיקום: בניין {location['building']}, דירה {location['apartment']}, חדר {location['room']}")
                write(f"סיווג: {classification['category']}; חומרה: {classification['severity']}")
                write(result["text"])
                approved = ask_yes_no(read, write, "אישור לפתיחת הקריאה (כן/לא): ")
                agent.confirm(session, thread_id, approved)
                result = await agent.run(session, thread_id)
            write(result["text"])
            state = agent.states.get(thread_id, session.user_id)
            for name, observation in state.observations.items():
                if observation["status"] == "error":
                    problem = observation["error"]
                    write(f"{name}: {problem['type']} — {problem['message']}")
            show_reports(agent.runner.store, write)
            if not ask_yes_no(read, write, "לדווח על תקלה נוספת (כן/לא): "):
                return
    except (EOFError, KeyboardInterrupt):
        write("הקלט הסתיים. כל קריאה שנפתחה קודם מופיעה בתוצאות; אישור שלא הוזן לא ניתן.")
    finally:
        if owned:
            agent.runner.store.close()


if __name__ == "__main__":
    # macOS terminals use UTF-8, including when launched from an Anaconda environment.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="strict")
    asyncio.run(run_interactive())
