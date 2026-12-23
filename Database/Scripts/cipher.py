import csv
import random
import re
import string
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent
default_book = "Book_1.txt"  # Change this to use another book by default.


def encrypt(plaintext, keyword):
    alphabet = string.ascii_uppercase
    cipher_alphabet = "".join(dict.fromkeys(keyword.upper() + alphabet))
    return plaintext.translate(str.maketrans(alphabet, cipher_alphabet))


def main():
    # Accept a book path, or use the default book beside this script.
    book = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else folder / default_book
    if not book.is_absolute() and not book.exists():
        book = folder / book

    with (folder / "isograms.csv").open(encoding="utf-8-sig", newline="") as file:
        keyword_rows = list(csv.DictReader(file))
    keywords = {int(row["Number"]): row["Word"].upper() for row in keyword_rows}

    if len(keyword_rows) != 3630 or set(keywords) != set(range(1, 3631)):
        raise SystemExit("isograms.csv must have one word for every number from 1 to 3630.")
    if any(len(word) < 3 or not re.fullmatch("[A-Z]+", word)
           or len(word) != len(set(word)) for word in keywords.values()):
        raise SystemExit("Each keyword must have at least 3 English letters, with no repeats.")

    text = book.read_text(encoding="utf-8-sig")
    text = " ".join(text.split())  # Join lines and remove extra whitespace.
    sentences = re.findall(r"[^.!?]+[.!?]+[\"'”’]*", text)

    plaintexts = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not re.search(r"[A-Za-z]", sentence):
            continue
        if any(char.isnumeric() or not char.isprintable() for char in sentence):
            continue
        plaintexts.append(sentence.upper())

    if not plaintexts:
        raise SystemExit("No usable sentences found. Check the text and save the book file.")

    csv_path = folder / (book.stem + "_encrypted.csv")
    txt_path = folder / "encrypted_text.txt"
    if book.resolve() in (csv_path.resolve(), txt_path.resolve()):
        raise SystemExit("The input book must be different from the output files.")

    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        with txt_path.open("w", encoding="utf-8") as txt_file:
            writer = csv.writer(csv_file)
            writer.writerow(["SERIAL NUMBER", "KEYWORD", "PLAINTEXT", "CIPHERTEXT"])

            for serial, plaintext in enumerate(plaintexts, start=1):
                keyword = keywords[random.randint(1, 3630)]
                ciphertext = encrypt(plaintext, keyword)
                writer.writerow([serial, keyword, plaintext, ciphertext])
                txt_file.write(ciphertext + "\n")

    print(f"Encrypted {len(plaintexts)} sentences.")
    print(f"Dataset CSV: {csv_path}")
    print(f"Ciphertext file: {txt_path}")


if __name__ == "__main__":
    main()
