# SHERLOCK: 800,000 additional Wikipedia plaintext lines

Four UTF-8 text files contain exactly 200,000 candidate sentences each:

- `sherlock_wikipedia_part_1.txt`
- `sherlock_wikipedia_part_2.txt`
- `sherlock_wikipedia_part_3.txt`
- `sherlock_wikipedia_part_4.txt`

These are additional plaintext inputs for the user's subsequent filtering, not
encrypted CSV records. Numbers, quotations, Unicode, uncommon words, long and
short sentences, complex language, and potentially imperfect grammar remain.
Further filtering will reduce the usable line count.
The existing CSVs and previous collection code are never modified.

## Source separation and duplicates

Source: Hugging Face `wikimedia/wikipedia`, `20231101.en`, revision
`b04c8d1ceb2f5cd4588862100d08de323dccfbaa`.

This collection starts at **Parquet shard 10** (the eleventh shard), well beyond
the earlier collections in the first shard. The same Wikipedia snapshot remains
the underlying corpus; the source articles and shard are new. All 82,000 article
IDs in both previous checkpoints are independently banned, even if an article
previously contributed no text. Changing snapshots alone would not prevent reuse
of the same Wikipedia articles.

The exclusion index reads every project-root CSV with a plaintext/sentence
column, including `dataset1.csv`, `dataset2.csv`, and `dataset3.csv`; the existing
Wikipedia plaintext copies and `dataset3.txt`; and all accepted sentences in the
two earlier checkpoints. Missing exported text remains covered by its checkpoint.
All source files and previous checkpoints are fingerprinted and checked again at
completion. Exact input paths, hashes, and sizes are in `metadata.json`.

Sentence comparison ignores capitalization, punctuation, and whitespace.
Sentences sharing any normalized sequence of twelve words with the prior corpus
or an earlier new sentence are also rejected. This prevents literal reuse but
does not guarantee removal of paraphrases or repeated facts with different wording.

## Basic extraction

The pipeline streams only needed portions of Parquet files using Hugging Face
Datasets. It uses spaCy's English tokenizer and sentencizer, without the expensive
grammar model or vocabulary/readability scoring from the earlier collection.

Only structural extraction is performed: skip headings, list lines, and detected
reference/back-matter sections, then split body paragraphs into sentence spans.
No grammar, vocabulary, length, numeric-character, quotation, or symbol filter is
applied. The only text normalization is whitespace; sentences are never
paraphrased or edited to remove words. Tokenization can leave fragments or
abbreviation boundary issues for the user's filtering to handle.

This is a deterministic sequential sample, not a topic-balanced sample. It is
intentionally less restrictive than the previous fully filtered corpus, as
requested. It does not claim every candidate is grammatically complete or modern.

## Run, resume, verify

From this folder, reuse the previously installed project virtual environment:

```sh
../wikipedia_plaintext/.venv/bin/python collect.py run
../wikipedia_plaintext/.venv/bin/python verify.py
../wikipedia_plaintext/.venv/bin/python audit.py
```

`verify.py` checks the existing four exports in one stable database read
transaction. It regenerates passages from every source-matched output line and
compares their count and a 256-bit SHA-256 multiset fingerprint against the unique
passage index, including sentence ownership. This avoids millions of random
lookups while retaining bounded memory. It writes metadata and verification
reports and needs no network. `collect.py verify` can regenerate missing exports.

The dependency lock is `../wikipedia_plaintext/requirements.lock.txt`; exact
runtime library versions are also recorded in metadata. `collect.py` is modular
and self-contained. A file lock prevents simultaneous runs. SQLite commits source
articles, compressed text, accepted sentences, rejection counts, duplicate
indexes, and the streaming cursor together every 25 articles. An interrupted
transaction rolls back; rerunning resumes from the last committed cursor.
Network exceptions receive up to eight retries with bounded exponential backoff.
If retries are exhausted, rerun the same command. Input/code fingerprint changes
cause a clear refusal instead of silently mixing runs. Do not edit the collector
or exclusion inputs while a run is active.

The collector stops at exactly 800,000 lines, even in the middle of the last
article. Candidate/rejection counts refer to sentences inspected before this
stop, not all sentences in the last downloaded article. Text exports are atomic
per file and can be regenerated from the checkpoint without downloading again.

## Attribution and verification

- `metadata.json`: dataset revision, exclusion manifest, package versions,
  licensing references, code hash, and output statistics/hashes.
- `articles.jsonl`: article IDs, titles, URLs, history links, original source
  hashes, and accepted global line ranges. Articles with no accepted lines have
  null ranges. Global line 200,001 is line 1 of part 2, and so on.
- `statistics.json`: extracted/rejected/final counts, words, bytes, and reasons.
- `verification.json`: source matching and absence of prior article/sentence or
  twelve-word-passage overlap; input preservation and SQLite integrity.
- `independent_audit.json`: independent full-file duplicate, count, and fingerprint
  validation, plus a deterministic sample of 48 lines.
- `checkpoint.sqlite3`: compressed provenance and resumable state; not required
  by the user's later plaintext filtering script.

Every accepted sentence is checked against its original article text. The
independent audit reads the final files and original exclusions afresh instead of
trusting collection counters. Retain attribution metadata with derived corpora.
The pinned dataset card lists CC-BY-SA-3.0 and GFDL; article licensing histories and
terms can differ, so the metadata preserves those labels rather than asserting a
single updated license for every article.
