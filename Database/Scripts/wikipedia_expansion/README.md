# Additional Wikipedia plaintext for SHERLOCK

This run continues the earlier Hugging Face `wikimedia/wikipedia` collection using
the same `20231101.en` snapshot and immutable dataset revision
`b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. It starts from the saved stream position
**after the first 10,000 articles**, rather than collecting those articles again.
It produces plaintext only and leaves the existing CSVs and earlier corpus intact.

The target is at least **130,000 new, distinct sentences**, enough to bring the
combined unique plaintext count from `dataset1.csv`, `dataset2.csv`, and this file
above 200,000. The last processed article is completed, so the final count can
slightly exceed the requested target. These are additional plaintext lines, not
rows already appended to the existing CSV files.

## Run or resume

Run from this directory, using the virtual environment prepared for the previous
collection:

```sh
../wikipedia_plaintext/.venv/bin/python expand.py run --target-new-sentences 130000 --workers 4
../wikipedia_plaintext/.venv/bin/python apply_review.py
python3 audit.py
```

The identical command resumes collection and preprocessing at their committed
checkpoints. Downloaded but not yet cleaned articles are processed first. The
stream stays open across article batches to avoid repeatedly reading the same
shard. Network failures retry with bounded exponential delays; after retry
exhaustion, the same command resumes safely.

For a fresh reproduction in a separate directory:

```sh
../wikipedia_plaintext/.venv/bin/python expand.py run --output-dir reproduction --target-new-sentences 130000
../wikipedia_plaintext/.venv/bin/python apply_review.py --output-dir reproduction
```

Use the same prior checkpoint, exclusion files, cleaner, and locked dependencies
from `../wikipedia_plaintext/requirements.lock.txt`. Their SHA-256 fingerprints
are recorded and checked at startup. Changed inputs or implementation cause a
clear failure instead of silently mixing different runs. `--workers 1` reduces
memory use. `--article-batch` controls bounded download batches, defaulting to
2,000 articles. At most twice the worker count is queued for parsing.

To validate the completed corpus or run the regression tests:

```sh
../wikipedia_plaintext/.venv/bin/python expand.py verify
../wikipedia_plaintext/.venv/bin/python -m unittest -v test_expand
python3 audit.py
```

## Excluding previously used material

The exclusion index includes all project-root CSV files with a `PLAINTEXT` column,
including `dataset1.csv` and `dataset2.csv`, and both copies of the previous
Wikipedia plaintext file. Source paths, hashes, and line counts are retained in
the new metadata.

- All 10,000 previously collected article IDs are banned, including articles that
  previously contributed no accepted sentences.
- Whole-sentence comparison ignores capitalization, whitespace and punctuation.
- A new sentence is also rejected if any normalized run of twelve words already
  occurs in the prior material or in an earlier accepted new sentence.
- No wording is rewritten to bypass duplicate checks. Semantic paraphrases
  without a shared twelve-word passage are not guaranteed to be detected.

SQLite indexes keep duplicate and passage checks on disk. Articles, iterator
state, source text, sentence provenance, and rejection counters are checkpointed
transactionally. Accepted sentences remain linked to their exact source text.

## Cleaning and compatibility

The pipeline reuses the earlier version 1.3.0 cleaner, including its 50–250
character bounds, grammatical-structure checks, vocabulary/readability rules,
quotation rejection, and removal of headings, lists, references and artifacts.
The original cleaner file is not modified.

Two additional selection rules match the existing `cipher.py` workflow:

1. Reject sentences containing any numeric characters.
2. Require exactly one period, at the end, so the existing punctuation splitter
   cannot turn an accepted line into abbreviation fragments.

These gates run before the expensive grammar parser. The source sentence is
preserved apart from the same whitespace and apostrophe normalization used
previously. This run does not uppercase or encrypt the plaintext.

Selection remains in dataset order and is not a balanced or random topic sample.
Quality checks are conservative heuristics, not a guarantee of grammatical
perfection or contemporary vocabulary in every sentence.

The qualitative review found several clearly malformed source sentences. Their exact
text and rejection reasons are pinned in `review_exclusions.json`. The separate,
idempotent `apply_review.py` step rejects those complete sentences, updates counts
and line mappings, and rebuilds verified outputs. Run it after collection/export
when reproducing the final reviewed corpus. No sentence is repaired or paraphrased.
If these exclusions bring the new corpus below its target, that step processes
additional unused articles and repeats the exclusions before exporting.

## Outputs

- `sherlock_wikipedia_plaintext.txt`: **new text only**, one sentence per line.
- `sherlock_wikipedia_metadata.json`: article attribution, source hashes, dataset
  positions, output line ranges, exclusions, licensing references, and statistics.
- `statistics.json`: new sentence counts and combined totals with the two existing CSVs.
- `verification.json`: source matching, duplicate/overlap checks, input preservation,
  and compatibility with the current sentence splitter.
- `independent_audit.json`: separate standard-library duplicate and cipher-splitter
  validation, plus a deterministic sample of sixty output lines for qualitative review.
- `checkpoint.sqlite3`: compressed selected source articles and resumable state.

The metadata preserves the earlier dataset-card license labels and the separate
Wikimedia licensing reference check, including the date that check was made.
Keep attribution metadata with the corpus when using or sharing it.

Verification checks every retained line against its source article, validates
all output lengths and characters, confirms zero prior-article/sentence/passage
overlap, checks internal duplicates, verifies source/input hashes, and reconciles
the new and combined row counts. Existing duplicate CSV rows are counted and
reported but are not deleted or rewritten.
