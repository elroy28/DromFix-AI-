# DormFix AI — אבן דרך 2

מגיש: אלרואי דוד. תאריך: 15.12.2026. הגשה יחידנית, כמו באבן דרך 1.

סוכן לתקלות במעונות עם גרף LangGraph: מודל → כלי → תצפית, קשתות מותנות, תקציב החלטות, interrupt להשלמת מידע ולאישור, ו־checkpointer לפי thread_id. כל כלי המעונות מדומים והנתונים סינתטיים.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elroy28/DromFix-AI-/blob/milestone-2/notebooks/milestone2.ipynb)

## התקנה והרצה

Python 3.10 ומעלה; אין צורך ב־GPU. מתוך המאגר:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.graph_demo
```

ההדגמה מציגה רצף צמתים, עצירות ותוצאות ומייצרת עקבות JSON ב־docs/traces/milestone2/ ואת docs/graph.mmd. הבדיקות והמסלולים פועלים ללא מפתח API. אישורי True בהדגמות הם קלט סינתטי מתוסרט ומסומנים כך.

להזנה ידנית ולקבלת אישור מהמשתמש:

```bash
python -m src.graph_interactive
```

טווחים: בניין 1–9, דירה 1–999, חדר 1–4. קיים דיווח סינתטי על מזגן בבניין 1, דירה 101, חדר 1. SQLite ו־checkpoints נשמרים בזיכרון התהליך בלבד ואובדים בסגירתו. דיווח חדש מקבל thread_id חדש.

## המסלולים

| מסלול | ראיה |
|---|---|
| הצלחה | אימות, חיפוש, סיווג, אישור ויצירה אחת; success.json |
| מידע חסר | interrupt, בנייה מחדש עם אותו checkpointer, השלמת מיקום ואישור נפרד; missing_information.json |
| כשל זמני | ניסיון ראשון נכשל, ניסיון חוזר יחיד מצליח; transient_failure.json |
| מיצוי תקציב | התקציב נגמר לפני ניסיון חוזר; הכלי אינו מופעל מעבר למכסה; budget_exhausted.json |

נוספו גם כפילות קיימת, כשל מתמשך, זיהוי קריאה מוצלחת שחוזרת ושתי שיחות נפרדות. לכל מסלול בדיקה אוטומטית ב־tests/test_graph.py.

## הגרף

```mermaid
flowchart TD
    start([Start]) --> budget[Budget]
    budget -->|available| model[Model]
    budget -->|exhausted| finish[Finish]
    model -->|tool call| tools[Tools]
    tools -->|observation| budget
    model -->|missing data| clarification[Clarification interrupt]
    clarification -->|human input| budget
    model -->|confirmation needed| approval[Approval interrupt]
    approval -->|approved| budget
    approval -->|declined or invalid| finish
    tools -->|policy rejection| finish
    model -->|final or error| finish
    finish --> stop([End])
```

התרשים המיוצר מהגרף עצמו נשמר ב־docs/graph.mmd. תיאור State ו־Reducers: [docs/milestone2.md](docs/milestone2.md).

## Colab ומודל אמיתי

פתחו את המחברת ובחרו **זמן ריצה → הפעל הכול** בסביבה נקייה. זו המחברת היחידה בענף. היא משכפלת את המאגר מחדש, מתקינה תלויות, מריצה את כל הבדיקות והמסלולים ומציגה את העקבות. מודפס מזהה ה־commit שנטען. לשחזור מדויק מחליפים את COMMIT_REF במזהה שהוגש.

תא נפרד קורא GEMINI_API_KEY ו־GEMINI_MODEL מ־Colab Secrets אם הם נגישים ומדגים את אותו גרף עם מודל אמיתי. ללא מפתח משתמשים ב־mock. אין להדביק מפתח בקוד; הוא אינו נרשם במצב או בעקבה. המודל אינו יכול לאשר כתיבה במקום המשתמש.

גרסאות ישירות מקובעות: langgraph==1.0.5, typing_extensions==4.15.0, pytest==8.3.5. **גרסת LangGraph שנקבעה בקורס לא נמסרה**; אין טענה שהגרסה שנבחרה זהה למחברת הכיתה. יש להשוות אם המרצה דורש גרסה אחרת.

## אימות בפועל

ב־15.12.2026 הושוו שקפי שיעורים 4–5 למימוש ונוספו תוכנית מפורשת עם תלויות, זיהוי חזרה ותקציב לפני כל ניסיון כלי, כולל retry. לאחר העדכון עברו ב־Google Colab כל **100 הבדיקות**: 65 מקוריות ו־35 לגרף. שמונת תרחישי ההדגמה הושלמו. סביבה: Python 3.13.18 ו־LangGraph 1.0.5. מקור הקוד שנבדק מופיע ב־docs/verification_milestone2.json.

הבדיקות וההרצה בוצעו עם mock. למחברת לא ניתנה גישה למפתח Gemini, ולכן לא נטען שמודל אמיתי נבדק באבן זו. המחברת השמורה כוללת את הפלט, וקובצי העקבות מכילים עדכוני מצב תמציתיים מההרצה בפועל. src.graph_demo מייצר מחדש עקבות מלאות.

תקציב הכלים הוא שמונה ניסיונות לכל דיווח, כולל ניסיונות חוזרים. נשמרת גם מגבלת שמונה החלטות מודל. תוכנית הפעולות והתלויות נשמרת ב־State ונאכפת בקוד.

## קובצי ההגשה

| רכיב | קובץ |
|---|---|
| גרף ו־TypedDict State | src/graph.py |
| ארבעה כלים וחוזים | src/tools.py, docs/tool_contracts.json |
| בדיקות | tests/ |
| הדגמות ועקבות | src/graph_demo.py, docs/traces/milestone2/ |
| תיעוד והשוואה | docs/milestone2.md |
| דוח התקדמות, טבלת כלים ותרומה | [דוח PDF בן עמוד אחד](docs/progress_report.pdf), docs/progress_report.md |
| נספח AI | docs/ai_usage_milestone2.md |
| מחברת | notebooks/milestone2.ipynb |
| פרטי הגשה | docs/SUBMISSION_HE.md |
| תוצאות אימות בפועל | docs/verification_milestone2.json |

אבן דרך 1 נשמרה בענף milestone-1, commit 1dd01c6617cfd70a871ae648a0f4b875f86559d7. המימוש המקורי ב־src/agent.py נשמר להשוואה. לפי דיווח המגיש מ־15.12, אבן דרך 1 קיבלה 100 ולא נמסרו הערות מפורטות.

## מקורות

הצעת DormFix מ־18.11.2026 והנחיות אבן דרך 2 שסופקו בקורס; [interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts), [persistence](https://docs.langchain.com/oss/python/langgraph/persistence), [LangGraph 1.0.5](https://pypi.org/project/langgraph/1.0.5/).
