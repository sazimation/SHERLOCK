"""Independent, standard-library checks of the exported additional plaintext."""
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def key(text):
    return re.sub('[^a-z0-9]+', ' ', text.lower()).strip()


def main():
    stats = json.loads((ROOT / 'statistics.json').read_text())
    old = set()
    source_files = []
    for path in sorted(PROJECT.glob('*.csv')):
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if 'PLAINTEXT' in (reader.fieldnames or []):
                source_files.append(str(path))
                old.update(key(row['PLAINTEXT']) for row in reader if row['PLAINTEXT'].strip())
    for path in [PROJECT / 'sherlock_wikipedia_plaintext.txt',
                 PROJECT / 'wikipedia_plaintext' / 'sherlock_wikipedia_plaintext.txt']:
        with path.open(encoding='utf-8-sig') as f:
            old.update(key(line) for line in f if line.strip())
        source_files.append(str(path))
    seen = set()
    fingerprint = hashlib.sha256()
    n = words = size = 0
    with (ROOT / 'sherlock_wikipedia_plaintext.txt').open('rb') as f:
        for raw in f:
            fingerprint.update(raw)
            size += len(raw)
            text = raw.decode('utf-8').removesuffix('\n')
            assert len(text) in range(50, 251) and text.strip() == text
            assert not any(c.isnumeric() or not c.isprintable() for c in text)
            # Exact extraction expression from the current project cipher.py.
            parts = re.findall(r'''[^.!?]+[.!?]+["'”’]*''', text)
            assert parts == [text], f'Existing cipher splitter changes line {n + 1}'
            normalized = key(text)
            assert normalized not in old, f'Already used plaintext on line {n + 1}'
            assert normalized not in seen, f'Repeated new plaintext on line {n + 1}'
            seen.add(normalized)
            words += len(re.findall(r"\b[A-Za-z0-9]+(?:'[A-Za-z]+)?\b", text))
            n += 1
    assert n == stats['final_sentence_count'] >= 130000
    assert words == stats['total_word_count']
    assert size == stats['final_file_size_bytes']
    assert fingerprint.hexdigest() == stats['plaintext_sha256']
    assert stats['combined_unique_plaintexts'] >= 200000
    db_path = ROOT / 'checkpoint.sqlite3'
    wal = Path(str(db_path) + '-wal')
    assert not wal.exists() or wal.stat().st_size == 0, 'Run audit after collection finishes'
    db = sqlite3.connect(db_path.as_uri() + '?mode=ro&immutable=1', uri=True)
    db.row_factory = sqlite3.Row
    assert db.execute('SELECT max(sequence) FROM sentences').fetchone()[0] == n
    ids = sorted(random.Random(20261114).sample(range(1, n + 1), 60))
    sample = [dict(db.execute('''SELECT s.sequence AS line,a.title,s.text
                 FROM sentences s JOIN articles a ON a.position=s.article_position
                 WHERE s.sequence=?''', (i,)).fetchone()) for i in ids]
    report = {'verified_sentences': n, 'prior_sentence_overlap': 0, 'internal_duplicate_sentences': 0,
              'cipher_splitter_compatible_lines': n, 'plaintext_sha256': fingerprint.hexdigest(),
              'exclusion_files': source_files, 'sample_seed': 20261114, 'sample': sample}
    (ROOT / 'independent_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in {'sample', 'exclusion_files'}}, indent=2))
    for row in sample:
        print(f"{row['line']} | {row['title']} | {row['text']}")
    db.close()


if __name__ == '__main__':
    main()
