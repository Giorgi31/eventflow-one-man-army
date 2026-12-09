"""Flag numerals in project prose that cannot be found in the recorded numbers.

The checker reports potential mismatches for human review; matching a number is
not proof that its surrounding claim or source attribution is correct.
"""
from pathlib import Path
import json
import re
import sys

root = Path(__file__).resolve().parents[1]
record = (root / "results" / "numbers.json").read_text()
numeric = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?(?![A-Za-z_])")
known = [float(match.group()) for match in numeric.finditer(record)]
documents = [root / "README.md", root / "report" / "report.md", root / "deck" / "slide_source.md"]
oral = Path("/Users/giorgi.kekenadze/Desktop/DeepLearning - One man army/prep/ORAL_GUIDE.md")
if oral.exists():
    documents.append(oral)

problems = []
for document in documents:
    if not document.exists():
        continue
    for line_number, line in enumerate(document.read_text().splitlines(), 1):
        if line.lstrip().startswith(("#", "|---", "```")):
            continue
        # Paths, run ids and source references are identifiers, not claims.
        prose = re.sub(r"`[^`]*`|\]\([^)]*\)|https?://\S+", "", line)
        prose = re.sub(r"\bSHA-256\b", "", prose)
        prose = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", prose)
        prose = re.sub(r"\b\d{1,2}:\d{2}\b", "", prose)  # speaker timing, not a measured claim
        for match in numeric.finditer(prose):
            token = match.group()
            value = float(token)
            decimals = len(token.split(".")[1]) if "." in token else 0
            tolerance = 0.5 * 10 ** (-decimals) if decimals else 0.0
            percentage = match.end() < len(prose) and prose[match.end()] == "%"
            candidates = (value, value / 100.0) if percentage else (value,)
            if not any(abs(candidate - target) <= (tolerance / 100.0 if percentage and target != value else tolerance) + 1e-10 for candidate in known for target in candidates):
                problems.append(f"{document}:{line_number}: {token}")

if problems:
    print("Potential numbers missing from results/numbers.json (review each):")
    print("\n".join(problems))
    sys.exit(1)
print("No unsupported numerical tokens found; review semantic accuracy separately.")
