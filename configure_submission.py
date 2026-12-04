"""Set the actual repository and optional partner; never performs network writes."""
import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="https://github.com/owner/repository")
    parser.add_argument("--partner", help="Actual partner name; omit for an individual submission")
    args = parser.parse_args()
    match = re.fullmatch(r"https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?", args.repo)
    if not match or (args.partner is not None and (not args.partner.strip() or any(c in args.partner for c in "\n\r|"))):
        parser.error("supply a GitHub repository URL without credentials and, optionally, a single-line partner name")
    owner, repo = match.groups()
    if owner in {"YOUR_USER", "REPLACE_OWNER"} or repo in {"YOUR_REPO", "REPLACE_REPO"}:
        parser.error("replace the example with your actual repository")
    root = Path(__file__).resolve().parent
    files = [root / "README.md", *sorted((root / "docs").glob("*.md"))]
    for file in files:
        text = file.read_text(encoding="utf-8")
        text = text.replace(" + שותף/ה (להשלמה)", " + " + args.partner.strip() if args.partner else "")
        if file.name == "README.md":
            text = text.replace("REPLACE_OWNER/REPLACE_REPO", f"{owner}/{repo}")
        file.write_text(text, encoding="utf-8")
    file = root / "notebooks" / "milestone1.ipynb"
    notebook = json.loads(file.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        cell["source"] = [line.replace("REPLACE_OWNER/REPLACE_REPO", f"{owner}/{repo}")
                          .replace(" + שותף/ה (להשלמה)", " + " + args.partner.strip() if args.partner else "") for line in cell["source"]]
    file.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Updated repository links. Complete the contribution table and verify in Colab before submission.")


if __name__ == "__main__":
    main()
