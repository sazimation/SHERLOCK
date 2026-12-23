"""Continue the previous Wikipedia stream until enough unused plaintext is collected."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import logging
import multiprocessing
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
PREVIOUS = PROJECT / 'wikipedia_plaintext'
os.environ.setdefault('HF_HOME', str(ROOT / '.cache' / 'huggingface'))
sys.path.insert(0, str(PREVIOUS))
import cleaning
import pipeline as base
from filelock import FileLock

LOG = logging.getLogger('expansion')
ORIGINAL_BASIC_REASON = cleaning.basic_reason
PASSAGE_WORDS = 12
VERSION = '1.0.0'
_cleaner = None


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def passages(text):
    words = cleaning.duplicate_key(text).split()
    return sorted({hashlib.blake2b(' '.join(words[i:i + PASSAGE_WORDS]).encode(), digest_size=16).digest()
                   for i in range(len(words) - PASSAGE_WORDS + 1)})


def expansion_basic_reason(text):
    reason = ORIGINAL_BASIC_REASON(text)
    if reason:
        return reason
    if any(c.isnumeric() for c in text):
        return 'digits_excluded_for_existing_cipher'
    if text.count('.') != 1:
        return 'internal_period_excluded_for_existing_cipher'
    return None


def initialize_worker():
    global _cleaner
    # Process-local additional gates; the original cleaner file stays unchanged.
    cleaning.basic_reason = expansion_basic_reason
    _cleaner = cleaning.Cleaner()


def process_article(payload):
    raw, title = payload
    return _cleaner.clean(zlib.decompress(raw).decode('utf-8'), title)


def schema(db):
    db.executescript('''
        CREATE TABLE IF NOT EXISTS excluded_keys (key TEXT PRIMARY KEY) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS previous_articles (article_id TEXT PRIMARY KEY) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS used_passages (hash BLOB PRIMARY KEY, owner INTEGER NOT NULL) WITHOUT ROWID;
        PRAGMA cache_size=-65536;
    ''')


def exclusion_files():
    files = []
    for path in sorted(PROJECT.glob('*.csv')):
        with path.open(encoding='utf-8-sig', newline='') as f:
            header = next(csv.reader(f), [])
        if 'PLAINTEXT' in header:
            files.append(path)
    files.extend([PREVIOUS / 'sherlock_wikipedia_plaintext.txt',
                  PROJECT / 'sherlock_wikipedia_plaintext.txt'])
    return [p for p in files if p.exists()]


def input_manifest():
    paths = exclusion_files() + [PREVIOUS / 'checkpoint.sqlite3',
                                PREVIOUS / 'cleaning.py', PREVIOUS / 'pipeline.py',
                                PREVIOUS / 'requirements.lock.txt']
    return [{'path': str(p), 'size_bytes': p.stat().st_size, 'sha256': file_hash(p)} for p in paths]


def source_sentences(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        if path.suffix == '.csv':
            for row in csv.DictReader(f):
                text = row['PLAINTEXT'].strip()
                if text:
                    yield text
        else:
            for line in f:
                if line.strip():
                    yield line.strip()


def initialize(db):
    schema(db)
    inputs = input_manifest()
    stored = base.get_setting(db, 'input_manifest')
    if stored:
        if inputs != stored:
            raise RuntimeError('An exclusion/source file changed; use a new output directory to refresh exclusions safely.')
        if base.get_setting(db, 'expansion_sha256') != file_hash(Path(__file__)):
            raise RuntimeError('Expansion implementation changed; use a new checkpoint to avoid mixing filtering rules.')
        return
    old_path = PREVIOUS / 'checkpoint.sqlite3'
    if Path(str(old_path) + '-wal').exists() and Path(str(old_path) + '-wal').stat().st_size:
        raise RuntimeError('Previous checkpoint has pending WAL data. Finish/checkpoint that run first.')
    old = sqlite3.connect(old_path.as_uri() + '?mode=ro&immutable=1', uri=True)
    previous_count = old.execute('SELECT count(*) FROM articles').fetchone()[0]
    manifest = base.get_setting(old, 'manifest')
    manifest.update({
        'collection_started_utc': base.utcnow(),
        'selection': f'Continue the pinned dataset after the {previous_count} previously collected articles. '
                     'Stop once the requested number of new accepted sentences is reached.',
        'previous_article_count': previous_count,
        'additional_filters': ['No numeric characters', 'Exactly one period, at sentence end',
                               'Exclude normalized previous sentences and repeated twelve-word passages'],
        'expansion_version': VERSION,
    })
    baseline_keys = set()
    baseline_counts = {}
    with db:
        db.executemany('INSERT INTO previous_articles VALUES (?)', old.execute('SELECT article_id FROM articles'))
        base.set_setting(db, 'stream_state', base.get_setting(old, 'stream_state'))
        base.set_setting(db, 'manifest', manifest)
        for path in exclusion_files():
            count = 0
            for sentence in source_sentences(path):
                key = cleaning.duplicate_key(sentence)
                if not key:
                    continue
                count += 1
                if path.name in {'dataset1.csv', 'dataset2.csv'}:
                    baseline_keys.add(key)
                inserted = db.execute('INSERT OR IGNORE INTO excluded_keys VALUES (?)', (key,)).rowcount
                if inserted:
                    db.executemany('INSERT OR IGNORE INTO used_passages VALUES (?,0)',
                                   ((p,) for p in passages(sentence)))
            baseline_counts[path.name if path.parent == PROJECT else str(path.relative_to(PROJECT))] = count
            LOG.info('Indexed exclusions from %s: %s lines', path.name, count)
        base.set_setting(db, 'input_manifest', inputs)
        base.set_setting(db, 'baseline', {
            'dataset1_rows': baseline_counts['dataset1.csv'],
            'dataset2_rows': baseline_counts['dataset2.csv'],
            'existing_unique_plaintexts': len(baseline_keys),
            'excluded_file_line_counts': baseline_counts,
            'unique_excluded_sentences': db.execute('SELECT count(*) FROM excluded_keys').fetchone()[0],
        })
        base.set_setting(db, 'cleaner_sha256', file_hash(PREVIOUS / 'cleaning.py'))
        base.set_setting(db, 'expansion_sha256', file_hash(Path(__file__)))
    old.close()


class StreamCollector:
    def __init__(self, db):
        self.db = db
        self.stream = self.iterator = None

    def fill_to(self, limit):
        from datasets import load_dataset
        import httpx
        import aiohttp
        import requests
        db = self.db
        count = db.execute('SELECT count(*) FROM articles').fetchone()[0]
        failures = 0
        while count < limit:
            try:
                if self.iterator is None:
                    manifest = base.get_setting(db, 'manifest')
                    self.stream = load_dataset(base.DATASET, base.CONFIG, split='train', streaming=True,
                                               revision=manifest['revision'])
                    self.stream.load_state_dict(base.get_setting(db, 'stream_state'))
                    self.iterator = iter(self.stream)
                with db:
                    for _ in range(min(25, limit - count)):
                        row = next(self.iterator)
                        if db.execute('SELECT 1 FROM previous_articles WHERE article_id=?', (row['id'],)).fetchone():
                            raise RuntimeError('Stream unexpectedly returned a previously collected article')
                        raw = row['text'].encode('utf-8')
                        db.execute('''INSERT INTO articles
                            (position,article_id,title,url,raw,source_sha256) VALUES (?,?,?,?,?,?)''',
                            (count + 1, row['id'], row['title'], row['url'], zlib.compress(raw), base.digest(raw)))
                        count += 1
                    base.set_setting(db, 'stream_state', self.stream.state_dict())
                failures = 0
                if count % 1000 == 0 or count == limit:
                    LOG.info('New articles streamed: %s', count)
            except StopIteration as exc:
                raise RuntimeError('Wikipedia stream exhausted before target was reached') from exc
            except (OSError, ConnectionError, TimeoutError, httpx.HTTPError,
                    aiohttp.ClientError, requests.RequestException) as exc:
                self.stream = self.iterator = None
                count = db.execute('SELECT count(*) FROM articles').fetchone()[0]
                failures += 1
                if failures >= 8:
                    raise RuntimeError('Network retries exhausted; rerun this command to resume') from exc
                delay = min(2 ** failures, 45)
                LOG.warning('Stream interrupted at %s: %s; retrying in %ss', count, exc, delay)
                time.sleep(delay)


def overlap_reason(db, sentence):
    key = cleaning.duplicate_key(sentence)
    if db.execute('SELECT 1 FROM excluded_keys WHERE key=?', (key,)).fetchone():
        return 'previously_taken_sentence'
    if db.execute('SELECT 1 FROM sentences WHERE dedup_key=?', (key,)).fetchone():
        return 'duplicate_new_sentence'
    hashes = passages(sentence)
    if hashes:
        marks = ','.join('?' for _ in hashes)
        found = db.execute(f'SELECT min(owner) FROM used_passages WHERE hash IN ({marks})', hashes).fetchone()[0]
        if found is not None:
            return 'previously_taken_passage' if found == 0 else 'repeated_new_passage'
    return None


def save_article(db, article, result):
    extracted, reasons, accepted = result
    kept = 0
    with db:
        for sentence, original in accepted:
            reason = overlap_reason(db, sentence)
            if reason:
                reasons[reason] += 1
                continue
            seq = db.execute('INSERT INTO sentences(article_position,text,original,dedup_key) VALUES (?,?,?,?)',
                             (article['position'], sentence, original, cleaning.duplicate_key(sentence))).lastrowid
            db.executemany('INSERT INTO used_passages VALUES (?,?)', ((p, seq) for p in passages(sentence)))
            kept += 1
        assert extracted == sum(reasons.values()) + kept
        db.execute('''UPDATE articles SET processed=1,extracted=?,rejected=?,accepted=?,reasons=? WHERE position=?''',
                   (extracted, sum(reasons.values()), kept, json.dumps(dict(reasons)), article['position']))
    return kept


def clean_pending(db, pool, workers, target):
    count = db.execute('SELECT count(*) FROM sentences').fetchone()[0]
    cursor = iter(db.execute('SELECT * FROM articles WHERE processed=0 ORDER BY position'))
    pending = deque()
    exhausted = False
    while count < target:
        while not exhausted and len(pending) < workers * 2:
            article = next(cursor, None)
            if article is None:
                exhausted = True
                break
            pending.append((article, pool.submit(process_article, (article['raw'], article['title']))))
        if not pending:
            break
        article, future = pending.popleft()
        count += save_article(db, article, future.result())
        if article['position'] % 500 == 0 or count >= target:
            LOG.info('New articles cleaned: %s; unused sentences: %s/%s', article['position'], count, target)
    for _, future in pending:
        future.cancel()
    return count


def export_and_verify(db, directory, target):
    processed = db.execute('SELECT count(*) FROM articles WHERE processed=1').fetchone()[0]
    stats = base.export(db, directory, processed)
    baseline = base.get_setting(db, 'baseline')
    stats.update({
        'target_new_sentences': target,
        'existing_dataset_rows': baseline['dataset1_rows'] + baseline['dataset2_rows'],
        'existing_unique_plaintexts': baseline['existing_unique_plaintexts'],
        'combined_unique_plaintexts': baseline['existing_unique_plaintexts'] + stats['final_sentence_count'],
        'combined_rows_after_conversion': baseline['dataset1_rows'] + baseline['dataset2_rows'] + stats['final_sentence_count'],
        'new_articles_downloaded': db.execute('SELECT count(*) FROM articles').fetchone()[0],
        'previous_articles_reused': 0,
    })
    assert stats['final_sentence_count'] >= target
    assert stats['combined_unique_plaintexts'] >= 200000
    metadata_path = directory / 'sherlock_wikipedia_metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata.update({'statistics': stats, 'baseline': baseline,
                     'exclusion_inputs': base.get_setting(db, 'input_manifest'),
                     'expansion_sha256': file_hash(Path(__file__)),
                     'passage_overlap_rule': f'Reject any shared normalized run of {PASSAGE_WORDS} words, both against prior data and within this new corpus.',
                     'plaintext_only': True})
    for article in metadata['articles']:
        article['dataset_position'] = metadata['previous_article_count'] + article['position']
    base.atomic_json(metadata_path, metadata)
    base.atomic_json(directory / 'statistics.json', stats)
    base.verify(db, directory, processed)
    assert db.execute('SELECT count(*) FROM sentences s JOIN excluded_keys e ON s.dedup_key=e.key').fetchone()[0] == 0
    assert db.execute('SELECT count(*) FROM articles a JOIN previous_articles p ON a.article_id=p.article_id').fetchone()[0] == 0
    for row in db.execute('SELECT sequence,text FROM sentences'):
        assert expansion_basic_reason(row['text']) is None
        for passage in passages(row['text']):
            owner = db.execute('SELECT owner FROM used_passages WHERE hash=?', (passage,)).fetchone()
            assert owner and owner[0] == row['sequence']
    assert input_manifest() == base.get_setting(db, 'input_manifest'), 'Original input files changed'
    assert db.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
    verification_path = directory / 'verification.json'
    verification = json.loads(verification_path.read_text())
    verification.update({'previous_article_overlap': 0, 'previous_sentence_overlap': 0,
                         'shared_twelve_word_passages': 0, 'existing_inputs_unchanged': True,
                         'compatible_with_existing_cipher_sentence_split': True,
                         'combined_unique_plaintexts': stats['combined_unique_plaintexts']})
    base.atomic_json(verification_path, verification)
    LOG.info('Verified new corpus: %s sentences; combined unique plaintexts: %s',
             stats['final_sentence_count'], stats['combined_unique_plaintexts'])
    print(json.dumps(stats, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'verify', 'collect'], nargs='?', default='run')
    parser.add_argument('--target-new-sentences', type=int, default=130000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--article-batch', type=int, default=2000)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.target_new_sentences < 1 or not 1 <= args.workers <= 8 or args.article_batch < 25:
        parser.error('Invalid target, worker count or article batch')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    for name in ['httpx', 'httpx2']:
        logging.getLogger(name).setLevel(logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output_dir / '.expansion.lock', timeout=0):
        db = base.connect(args.output_dir)
        try:
            initialize(db)
            with db:
                base.set_setting(db, 'target_new_sentences', args.target_new_sentences)
            collector = StreamCollector(db)
            if args.command == 'collect':
                n = db.execute('SELECT count(*) FROM articles').fetchone()[0]
                collector.fill_to(n + args.article_batch)
                return
            if args.command == 'run':
                with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                                         mp_context=multiprocessing.get_context('spawn')) as pool:
                    while db.execute('SELECT count(*) FROM sentences').fetchone()[0] < args.target_new_sentences:
                        pending = db.execute('SELECT count(*) FROM articles WHERE processed=0').fetchone()[0]
                        if not pending:
                            n = db.execute('SELECT count(*) FROM articles').fetchone()[0]
                            collector.fill_to(n + args.article_batch)
                        clean_pending(db, pool, args.workers, args.target_new_sentences)
                with db:
                    base.set_setting(db, 'collection_completed_utc', base.utcnow())
            export_and_verify(db, args.output_dir, args.target_new_sentences)
        finally:
            db.close()


if __name__ == '__main__':
    main()
