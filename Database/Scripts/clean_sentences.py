import csv
from pathlib import Path

# Change this filename to clean another CSV in the same folder.
input_file = Path(__file__).parent / "Book_1.csv"
output_file = input_file.with_name(input_file.stem + "_cleaned.csv")

kept = 0
removed = 0

with input_file.open(encoding="utf-8-sig", newline="") as source:
    reader = csv.DictReader(source)
    with output_file.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["Number", "Sentence"])
        writer.writeheader()

        for row in reader:
            sentence = row["Sentence"]
            # Reject numbers and non-printable characters, including zero-width
            # spaces, tabs, line breaks, and nonstandard Unicode spaces.
            if any(c.isnumeric() or not c.isprintable() for c in sentence):
                removed += 1
                continue

            writer.writerow(row)  # Keep the original sentence number.
            kept += 1

print(f"Kept {kept} sentences; removed {removed}.")
print(f"Saved to {output_file}")
