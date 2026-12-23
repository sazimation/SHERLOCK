# SHERLOCK Wikipedia plaintext

This isolated Python pipeline selects 10,000 articles from Hugging Face
`wikimedia/wikipedia`, configuration `20231101.en`, using `streaming=True`.
It produces `sherlock_wikipedia_plaintext.txt`, one selected sentence per line.
It does not generate ciphertext or edit the existing project datasets.

## Reproduce or resume

Run commands in this directory with Python 3.12:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python pipeline.py run --articles 10000
```

The same command resumes an interrupted run. The implementation defaults to the
verified immutable dataset commit `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, also
recorded in the checkpoint and metadata. For an identical fresh run, use that revision
and the locked dependencies. Keep this directory's source files unchanged:

```sh
.venv/bin/python pipeline.py run --articles 10000 --output-dir fresh_run --revision b04c8d1ceb2f5cd4588862100d08de323dccfbaa
```

Separate stages are available:

```sh
.venv/bin/python pipeline.py collect --articles 10000
.venv/bin/python pipeline.py clean --articles 10000
.venv/bin/python pipeline.py export --articles 10000
.venv/bin/python pipeline.py verify --articles 10000
.venv/bin/python -m unittest -v test_pipeline
```

`reprocess` explicitly rebuilds cleaned sentences from the cached selected articles
after changing filters. It needs no network. The cleaner hash guards against mixing
different filtering rules in one corpus. Use `--output-dir` for an independent run;
an existing checkpoint cannot silently change its article target.

## Selection and cleaning

Selection follows the pinned dataset order, stopping at 10,000 unique articles.
This yields varied subjects but is **not a random or topic-balanced sample**. No
categories are invented: the source exposes ID, title, URL, and text, not topic labels.
An article may contribute zero sentences if none pass the filters.

Only the `text` field supplies corpus content. Titles, IDs and URLs are confined to
metadata. The pipeline conservatively rejects:

- Reference sections and all subsequent back matter; headings, list lines and fragments.
- Whole paragraphs containing quotation marks, so multi-sentence quotations cannot leak
  into the corpus. Apostrophes within words are retained for contractions and possessives.
- Sections introduced by explicit quotation cues such as `wrote:` or `as follows:`,
  continuing until the next short heading. This catches some block quotations whose
  formatting was lost upstream; it also deliberately discards potentially valid prose.
- Irregular capitalization of common nouns, verbs or adverbs within a sentence, as
  detected by the English parser. This helps reject older capitalization conventions.
- Sentences containing URLs, citation markers, markup, parentheses, unsupported symbols,
  non-ASCII letters, malformed punctuation, or all-capital acronyms.
- Extraction holes such as `in ,`, incomplete grammatical endings, and uncertain
  short terminal names/abbreviations (a conservative check that can reject valid names).
- Sentences outside 50–250 characters or 8–42 words, non-declarative sentences,
  context-dependent pronoun openings, and a documented list of archaic/formal terms.
- Sentences with an approximate Flesch–Kincaid grade above 14, using a simple vowel-group
  syllable estimate. This is a conservative complexity filter, not a measured reading grade.
- Sentences without a parser-detected subject, predicate and finite verb; uncertain
  sentence boundaries; high clause, proper-name, rare-word or long-word density.

The spaCy English model checks grammatical structure. `wordfreq` supplies contemporary
usage-frequency heuristics: non-proper-name words/lemmas below Zipf 2.5 are rejected,
and the proportion below Zipf 3.5 is limited. Proper names are not treated as obsolete
vocabulary. These are suitability heuristics, **not proof of grammatical correctness,
English language, modernity, factual accuracy, or absence of rare vocabulary**. They
can reject good sentences, especially technical language; quality is preferred to yield.
The source describes Wikipedia as of November 2023, not current events.

No lexical items are deleted or replaced. Only whitespace and typographic apostrophes
are normalized. Unsupported symbols cause rejection of the entire sentence, rather
than stripping characters that might change its meaning. Deduplication is global,
case-insensitive and punctuation-insensitive; the first occurrence is retained.
Semantic near-duplicates with different wording are not guaranteed to be detected.

## Checkpoints and memory

`checkpoint.sqlite3` stores compressed original text for the 10,000 selected articles,
their hashes, iterator state, filtering counters, and accepted sentences. Each collection
batch commits articles and its stream checkpoint together. Each cleaned article commits
its results and completion flag together. The sentence table has a unique deduplication
key; a restart cannot append duplicate results. Processing holds one article and a bounded
parser batch per worker in memory rather than the entire corpus. Four workers run by
default, with at most eight queued articles; results commit in source order. Set
`--workers 1` to minimize memory. No full Wikipedia dump is downloaded.

Network failures use bounded exponential retries. After retry exhaustion, rerun the
command. Hugging Face resumes at the current shard and may re-read earlier rows of that
shard; it does not need to download the entire dataset. The script does not shuffle, which
avoids shuffle-buffer loss during iterator restoration. Cache files stay inside this folder.
Final output files are built as temporary files and atomically replaced. Keep the SQLite
checkpoint for source verification, offline reprocessing, and resumability.

## Outputs and attribution

- `sherlock_wikipedia_plaintext.txt`: UTF-8, one complete selected sentence per line.
- `sherlock_wikipedia_metadata.json`: dataset/configuration/revision, licensing source,
  package versions, code hashes, statistics, and every article's ID, title, URL,
  contributor-history URL, source hash, output line range and rejection counts.
- `statistics.json`: requested counts, bytes, checksum and rejection breakdown.
- `verification.json`: validation results and corpus checksum.

The [dataset card](https://huggingface.co/datasets/wikimedia/wikipedia) reports
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and
[GFDL](https://www.gnu.org/licenses/fdl-1.3.html), noting that some text may be available
only under Creative Commons. Attribution is to Wikipedia contributors via the per-article
URLs/history links. Preserve this metadata alongside the corpus and consult the linked
terms when reusing or redistributing it. The dataset does not supply page revision IDs;
the pinned dataset commit and exact source-text hashes identify the collected source.

The [current Wikimedia dump guidance](https://dumps.wikimedia.org/legal.html), checked
November 1, 2026, reports CC BY-SA 4.0/GFDL rather than the card's 3.0/GFDL labels.
Metadata records both sources separately; it does not silently replace the pinned card's
licensing statement or assume uniform licensing history for all articles.

Counts are reconciled as `extracted = rejected + final`. “Extracted” counts all nonempty
sentence candidates, including headings/fragments and back matter subsequently rejected.
“Rejected” includes duplicates. Word count uses letter/digit tokens with internal
apostrophes. File size counts actual UTF-8 bytes including newlines.

Verification checks every exported line against its original source substring before the
two permitted normalizations, confirms source hashes and metadata line ranges, enforces
length/character filters, checks global uniqueness, and reconciles statistics/checksums.
Automated checks are supplemented with a deterministic manual sample review for the
initial corpus; they do not certify every sentence's grammar.
