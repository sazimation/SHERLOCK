# Book-to-encrypted-dataset instructions

This workflow converts a saved English plaintext book into sentence pairs for SHERLOCK. Use `keyword_cipher.py` to run the full process. It now reads keywords from **`isograms.csv`**, with a fresh random selection between **1 and 3630** for each usable sentence.

## Files

| File | Purpose |
| --- | --- |
| Any UTF-8 plaintext book, such as `Book_1.txt` or `Gatsby.txt` | Input text to encrypt |
| `isograms.csv` | Keyword source, with `Number` and `Word` columns |
| `keyword_cipher.py` | Reads the book, extracts and cleans sentences, and encrypts them |
| `<book_name>_encrypted.csv` | Numbered records containing the keyword, plaintext and ciphertext |
| `encrypted_text.txt` | Ciphertext only, with one encrypted sentence per line |

The script reads `isograms.csv` from its own folder and writes both outputs there. It leaves the book and keyword source unchanged. Running it again replaces the generated outputs and makes new random keyword selections.

## Steps

### 1. Save the plaintext book

Save the book as a UTF-8 text file. The default input is `Book_1.txt` beside the script. You can also supply another filename or a full path when running it.

Remove book headers, copyright notices, contents pages or other unwanted material yourself if they should not become examples. The script cannot distinguish narrative text from book metadata.

### 2. Read and normalize the text

Read the entire file. Replace line breaks, tabs and repeated whitespace with a single space so sentences split across book lines can be processed together.

This normalization happens before the hidden-character check. Formatting whitespace is therefore normalized, while remaining non-printable characters, such as zero-width spaces and embedded BOMs, cause sentence rejection.

### 3. Extract sentences

Treat a sequence ending in a full stop (`.`), question mark (`?`) or exclamation mark (`!`) as a sentence. Keep the ending punctuation and any immediately following closing quotation marks.

This is simple punctuation-based splitting. Abbreviations such as `Mr.` and initials can create short fragments. Final text without ending punctuation is skipped. Entries with no English letters are also skipped.

### 4. Clean the sentences

Reject the entire sentence if it contains:

- A numeric character, including digits or numeric Unicode symbols.
- A non-printable character remaining after whitespace normalization.

Keep visible punctuation. This check does not remove every non-English character: printable accented letters and quotation marks can remain.

### 5. Uppercase the plaintext

Convert each retained sentence to uppercase before encryption. Keywords and CSV headers are uppercase too. This avoids a separate uppercase-conversion step after export.

Python's uppercase conversion also applies to non-English letters and can expand some characters. The substitution itself operates only on English A–Z. If the final research protocol requires a strict ASCII alphabet, add that filter explicitly before preparing the training split.

### 6. Load the 3,630 keywords

Read the numbered words from `isograms.csv`:

```csv
Number,Word
1,regulations
2,switzerland
3,personality
```

Match the `Number` value to its `Word`; do not rely on a physical spreadsheet row, because the header also occupies a row. Validate that every number from 1 through 3630 occurs exactly once and that each word contains at least three English letters without repeated letters.

Recognizable brands, personal names and places remain valid keywords in this list.

### 7. Pick a random keyword for each sentence

For each retained sentence, generate:

```python
random_number = random.randint(1, 3630)
keyword = keywords[random_number]
```

Both endpoints are included. Each sentence gets a fresh random draw. A keyword may appear again, including in consecutive records. This script does not enforce unique keyword use or fix a random seed.

### 8. Build the substitution alphabet

Start with the selected keyword's unique letters, then append the remaining English alphabet letters in their normal order.

For the teaching keyword `SHERLOCK`:

```text
Plain:  A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
Cipher: S H E R L O C K A B D F G I J M N P Q T U V W X Y Z
```

This example explains the method; actual keywords come from the numbered CSV.

### 9. Encrypt the plaintext

Replace each English uppercase letter with the corresponding cipher-alphabet letter. Leave spaces, punctuation and all other characters unchanged by the substitution.

For the example above:

```text
PLAINTEXT:  MEET AT NOON!
CIPHERTEXT: GLLT ST IJJI!
```

The same letter always receives the same substitution within a sentence. The next sentence may use a different keyword and mapping.

### 10. Write the numbered dataset CSV

Write one record per retained sentence, with these columns:

```csv
SERIAL NUMBER,KEYWORD,PLAINTEXT,CIPHERTEXT
1,SHERLOCK,MEET AT NOON!,GLLT ST IJJI!
```

The serial numbers start at 1 and increase without gaps. Python's CSV writer handles commas and quotation marks inside sentences. The sample record above is illustrative, not a claim about a randomly generated output row.

For `Book_1.txt`, the output is `Book_1_encrypted.csv`. For `Gatsby.txt`, it is `Gatsby_encrypted.csv`.

### 11. Write the ciphertext text file

At the same time, write the ciphertext from each CSV record to **`encrypted_text.txt`**, one sentence per line, in the same order.

This text file has no header, keyword, serial number or plaintext. Use the CSV when you need the paired reference and the keyword for inspection. Use the text file when you need ciphertext-only inputs. At inference, the model should receive ciphertext without the keyword or reference plaintext.

## Run the code

From the `CSE299` project folder, use the default book:

```bash
python3 SherlockLM/keyword_cipher.py
```

Use another book in `SherlockLM`:

```bash
python3 SherlockLM/keyword_cipher.py Gatsby.txt
```

Or provide a path, quoting it if it contains spaces:

```bash
python3 SherlockLM/keyword_cipher.py "/path/to/My Book.txt"
```

Without a command-line argument, change `default_book = "Book_1.txt"` near the top of the script to choose a different default. Input files must be plain text, not CSV, PDF or Word documents.

## How this relates to the earlier scripts

The original preparation used separate steps:

1. `sentences_to_csv.py` extracted sentences into `Book_1.csv`.
2. `clean_sentences.py` filtered rows into `Book_1_cleaned.csv`. The cleaned file was later used under the name `Book_1_lines.csv`.
3. The earlier `keyword_cipher.py` read that CSV, chose from 500 keywords, and exported the encrypted CSV.
4. Uppercase conversion happened separately after export.

The updated `keyword_cipher.py` runs directly from the book, combines extraction and cleaning, uses all 3,630 numbered keywords, uppercases before encryption, and produces both final files. Intermediate sentence CSVs are no longer required to run this workflow.

## Research preparation still to do

These outputs are preparation artifacts, not an automatically validated training set. The script does not remove duplicate sentences, enforce the proposed 32–300 character range, select exactly 20,000 rows, assign train/validation/test splits, or separate their key pools. Those checks remain separate steps before research training and evaluation.

For reproducible experiments, record the input source, processing rules, keyword file version and random seed. Split by source/book and keep evaluation text and keys separate as required by the final protocol. Keyword-generated substitutions cover a narrower mapping family than uniformly random full-alphabet permutations.
