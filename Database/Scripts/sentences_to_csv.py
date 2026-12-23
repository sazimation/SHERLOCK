import csv
import re
from pathlib import Path

# Change this filename to use another book in the same folder.
input_file = Path(__file__).parent / "Book_1.txt"
output_file = input_file.with_suffix(".csv")

text = input_file.read_text(encoding="utf-8-sig")
text = " ".join(text.split())  # Remove extra spaces and line breaks.

# Each sentence ends with a full stop, question mark, or exclamation mark.
sentences = re.findall(r"[^.!?]+[.!?]+[\"'”’]*", text)
sentences = [s.strip() for s in sentences if re.search(r"\w", s)]

if not sentences:
    raise SystemExit("No sentences found. Add text and save the input file first.")

with output_file.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["Number", "Sentence"])
    for number, sentence in enumerate(sentences, start=1):
        writer.writerow([number, sentence])

print(f"Saved {len(sentences)} sentences to {output_file}")
