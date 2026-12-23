"""Stream a pinned Wikipedia snapshot, checkpoint, clean, attribute, and verify."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT / '.cache' / 'huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '60')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

from cleaning import Cleaner, VERSION, basic_reason, duplicate_key, normalize

DATASET = 'wikimedia/wikipedia'
CONFIG = '20231101.en'
PINNED_REVISION = 'b04c8d1ceb2f5cd4588862100d08de323dccfbaa'
LOG = logging.getLogger('sherlock')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def connect(directory):
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / 'checkpoint.sqlite3')
    db.row_factory = sqlite3.Row
    db.executescript('''
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS articles (
            position INTEGER PRIMARY KEY, article_id TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL, url TEXT NOT NULL, raw BLOB NOT NULL,
            source_sha256 TEXT NOT NULL, processed INTEGER NOT NULL DEFAULT 0,
            extracted INTEGER NOT NULL DEFAULT 0, rejected INTEGER NOT NULL DEFAULT 0,
            accepted INTEGER NOT NULL DEFAULT 0, reasons TEXT NOT NULL DEFAULT '{}');
        CREATE TABLE IF NOT EXISTS sentences (
            sequence INTEGER PRIMARY KEY, article_position INTEGER NOT NULL
            REFERENCES articles(position), text TEXT NOT NULL,
            original TEXT NOT NULL, dedup_key TEXT UNIQUE NOT NULL);
        CREATE INDEX IF NOT EXISTS sentence_article ON sentences(article_position);
    ''')
    return db


def get_setting(db, key):
    row = db.execute('SELECT value FROM settings WHERE key=?', (key,)).fetchone()
    return json.loads(row[0]) if row else None


def set_setting(db, key, value):
    db.execute('INSERT OR REPLACE INTO settings VALUES (?,?)', (key, json.dumps(value)))


def retry(operation, attempts=8):
    import httpx
    for attempt in range(attempts):
        try:
            return operation()
        except (OSError, ConnectionError, TimeoutError, httpx.HTTPError) as exc:
            if attempt == attempts - 1:
                raise
            delay = min(2 ** (attempt + 1), 45)
            LOG.warning('Network failure: %s; retry in %ss', exc, delay)
            time.sleep(delay)


def collect(db, limit, revision=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    import httpx
    import requests
    import aiohttp

    existing = db.execute('SELECT count(*) FROM articles').fetchone()[0]
    if existing >= limit:
        return
    manifest = get_setting(db, 'manifest')
    if manifest is None:
        info = retry(lambda: HfApi().dataset_info(DATASET, revision=revision, timeout=30))
        manifest = {
            'dataset': DATASET, 'configuration': CONFIG, 'split': 'train',
            'revision': info.sha, 'snapshot_date': '2023-11-01',
            'collection_started_utc': utcnow(),
            'selection': 'First N articles in pinned dataset order; no topic quotas. '
                         'Broad-topic coverage is inspected, not a representative sample.',
            'streaming': True,
            'licenses_reported_by_dataset': ['CC-BY-SA-3.0', 'GFDL'],
            'license_urls': ['https://creativecommons.org/licenses/by-sa/3.0/',
                             'https://www.gnu.org/licenses/fdl-1.3.html'],
            'license_note': 'Dataset card reports CC-BY-SA-3.0 and GFDL; some text '
                            'may be available only under Creative Commons. '
                            'Consult linked article histories and terms for details.',
            'dataset_card': f'https://huggingface.co/datasets/{DATASET}/blob/{info.sha}/README.md',
            'wikimedia_terms': 'https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use',
            'attribution': 'Wikipedia contributors; per-article URLs and history URLs in metadata.',
        }
        with db:
            set_setting(db, 'manifest', manifest)
    failures = 0
    while existing < limit:
        try:
            stream = load_dataset(DATASET, CONFIG, split='train', streaming=True,
                                  revision=manifest['revision'])
            state = get_setting(db, 'stream_state')
            if state:
                stream.load_state_dict(state)
            iterator = iter(stream)
            while existing < limit:
                # Articles and their matching iterator checkpoint commit atomically.
                with db:
                    for _ in range(min(25, limit - existing)):
                        row = next(iterator)
                        raw = row['text'].encode('utf-8')
                        db.execute('''INSERT INTO articles
                            (position,article_id,title,url,raw,source_sha256)
                            VALUES (?,?,?,?,?,?)''',
                            (existing + 1, row['id'], row['title'], row['url'],
                             zlib.compress(raw), digest(raw)))
                        existing += 1
                    set_setting(db, 'stream_state', stream.state_dict())
                failures = 0
                if existing % 250 == 0 or existing == limit:
                    LOG.info('Articles streamed: %s/%s', existing, limit)
        except StopIteration as exc:
            raise RuntimeError(f'Dataset exhausted at {existing} articles') from exc
        except (OSError, ConnectionError, TimeoutError, httpx.HTTPError,
                requests.RequestException, aiohttp.ClientError) as exc:
            existing = db.execute('SELECT count(*) FROM articles').fetchone()[0]
            failures += 1
            if failures >= 8:
                raise RuntimeError('Network retries exhausted; rerun to resume') from exc
            delay = min(2 ** failures, 45)
            LOG.warning('Stream interrupted at %s: %s. Resuming in %ss', existing, exc, delay)
            time.sleep(delay)
    with db:
        set_setting(db, 'collection_completed_utc', utcnow())


_worker_cleaner = None


def initialize_worker():
    global _worker_cleaner
    _worker_cleaner = Cleaner()


def process_article(payload):
    raw, title = payload
    return _worker_cleaner.clean(zlib.decompress(raw).decode('utf-8'), title)


def cleaned_articles(cursor, workers):
    if workers == 1:
        cleaner = Cleaner()
        for article in cursor:
            yield article, cleaner.clean(zlib.decompress(article['raw']).decode('utf-8'), article['title'])
        return
    import multiprocessing
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = deque()
        # Bound outstanding work; emit in source order for deterministic deduplication.
        for article in cursor:
            pending.append((article, pool.submit(process_article, (article['raw'], article['title']))))
            if len(pending) >= workers * 2:
                row, future = pending.popleft()
                yield row, future.result()
        while pending:
            row, future = pending.popleft()
            yield row, future.result()


def clean(db, limit, workers=1):
    code_hash = digest((ROOT / 'cleaning.py').read_bytes())
    old_hash = get_setting(db, 'cleaner_sha256')
    if old_hash and old_hash != code_hash:
        raise RuntimeError('Cleaner changed. Run reprocess to explicitly rebuild from cached articles.')
    with db:
        set_setting(db, 'cleaner_sha256', code_hash)
    if not db.execute('SELECT 1 FROM articles WHERE processed=0 AND position<=?',
                      (limit,)).fetchone():
        return
    cursor = db.execute('SELECT * FROM articles WHERE processed=0 AND position<=? ORDER BY position',
                        (limit,))
    for article, (extracted, reasons, accepted) in cleaned_articles(cursor, workers):
        kept = 0
        with db:
            for sentence, original in accepted:
                inserted = db.execute('''INSERT OR IGNORE INTO sentences
                    (article_position,text,original,dedup_key) VALUES (?,?,?,?)''',
                    (article['position'], sentence, original, duplicate_key(sentence))).rowcount
                if inserted:
                    kept += 1
                else:
                    reasons['duplicate'] += 1
            db.execute('''UPDATE articles SET processed=1,extracted=?,rejected=?,
                accepted=?,reasons=? WHERE position=?''',
                (extracted, sum(reasons.values()), kept, json.dumps(dict(reasons)), article['position']))
        if article['position'] % 100 == 0 or article['position'] == limit:
            count = db.execute('SELECT count(*) FROM sentences').fetchone()[0]
            LOG.info('Articles cleaned: %s/%s; retained sentences: %s', article['position'], limit, count)


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def export(db, directory, limit):
    counts = db.execute('''SELECT count(*),sum(processed),sum(extracted),sum(rejected),sum(accepted)
                          FROM articles WHERE position<=?''', (limit,)).fetchone()
    if counts[0] != limit or counts[1] != limit:
        raise RuntimeError('Collection/cleaning incomplete; resume before export')
    output = directory / 'sherlock_wikipedia_plaintext.txt'
    temp = output.with_suffix('.txt.tmp')
    words = lines = 0
    hasher = hashlib.sha256()
    with temp.open('wb') as handle:
        for row in db.execute('SELECT text FROM sentences WHERE article_position<=? ORDER BY sequence',
                              (limit,)):
            encoded = (row[0] + '\n').encode('utf-8')
            handle.write(encoded)
            hasher.update(encoded)
            words += len(re.findall(r"\b[A-Za-z0-9]+(?:'[A-Za-z]+)?\b", row[0]))
            lines += 1
        handle.flush()
        os.fsync(handle.fileno())
    if lines == 0:
        raise RuntimeError('Refusing to publish an empty plaintext file')
    temp.replace(output)
    reasons = Counter()
    articles = []
    line = 1
    for row in db.execute('SELECT * FROM articles WHERE position<=? ORDER BY position', (limit,)):
        reasons.update(json.loads(row['reasons']))
        articles.append({
            'position': row['position'], 'article_id': row['article_id'], 'title': row['title'],
            'url': row['url'],
            'history_url': f"https://en.wikipedia.org/w/index.php?curid={row['article_id']}&action=history",
            'source_text_sha256': row['source_sha256'],
            'sentences_extracted': row['extracted'], 'sentences_rejected': row['rejected'],
            'sentences_retained': row['accepted'],
            'output_line_start': line if row['accepted'] else None,
            'output_line_end': line + row['accepted'] - 1 if row['accepted'] else None,
            'rejection_reasons': json.loads(row['reasons']),
        })
        line += row['accepted']
    stats = {
        'articles_processed': limit, 'articles_contributing_sentences': sum(a['sentences_retained'] > 0 for a in articles),
        'sentences_extracted': counts[2], 'sentences_rejected': counts[3],
        'final_sentence_count': lines, 'total_word_count': words,
        'final_file_size_bytes': output.stat().st_size, 'plaintext_sha256': hasher.hexdigest(),
        'rejection_reasons': dict(reasons),
        'counting_note': 'Extracted counts all nonempty sentence candidates, including '
                         'headings/fragments and back matter that are then rejected. '
                         'Rejected includes structural, linguistic and duplicate exclusions.',
    }
    assert stats['sentences_extracted'] == stats['sentences_rejected'] + lines
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    metadata = {
        **get_setting(db, 'manifest'), 'exported_utc': utcnow(),
        'licensing_reference_check': {
            'checked_date': '2026-11-01',
            'source': 'https://dumps.wikimedia.org/legal.html',
            'current_wikimedia_dump_guidance': ['CC-BY-SA-4.0', 'GFDL'],
            'cc_by_sa_4_url': 'https://creativecommons.org/licenses/by-sa/4.0/',
            'note': 'The pinned Hugging Face card reports CC-BY-SA-3.0/GFDL, whereas '
                    'Wikimedia dump guidance currently reports CC-BY-SA-4.0/GFDL. '
                    'Both statements are recorded separately, without assuming that '
                    'every article has identical license history. Per-article histories '
                    'and Wikimedia terms remain linked for attribution and provenance.',
        },
        'collection_completed_utc': get_setting(db, 'collection_completed_utc'),
        'cleaner_version': VERSION, 'cleaner_sha256': get_setting(db, 'cleaner_sha256'),
        'pipeline_sha256': digest((ROOT / 'pipeline.py').read_bytes()),
        'python_version': sys.version, 'packages': packages,
        'modifications': 'Sentence selection, paragraph whitespace normalization, '
                         'typographic apostrophe normalization, global punctuation-insensitive deduplication. '
                         'No paraphrasing, synonym substitution, or removal of lexical items.',
        'quality_limitations': 'Conservative automated heuristics, not a guarantee of grammar, '
                               'factual truth or contemporary vocabulary. Rare-word thresholds '
                               'can reject valid technical sentences. This is the 2023 snapshot.',
        'statistics': stats, 'articles': articles,
    }
    atomic_json(directory / 'sherlock_wikipedia_metadata.json', metadata)
    atomic_json(directory / 'statistics.json', stats)
    return stats


def verify(db, directory, limit):
    metadata = json.loads((directory / 'sherlock_wikipedia_metadata.json').read_text(encoding='utf-8'))
    stats = metadata['statistics']
    actual_hash = hashlib.sha256()
    count = words = 0
    cursor = iter(db.execute('SELECT * FROM sentences WHERE article_position<=? ORDER BY sequence', (limit,)))
    current_article = None
    source = None
    with (directory / 'sherlock_wikipedia_plaintext.txt').open('rb') as handle:
        for raw in handle:
            actual_hash.update(raw)
            text = raw.decode('utf-8').removesuffix('\n')
            row = next(cursor)
            assert text == row['text'] and basic_reason(text) is None
            assert normalize(row['original']) == text
            if row['article_position'] != current_article:
                current_article = row['article_position']
                article = db.execute('SELECT raw,source_sha256 FROM articles WHERE position=?',
                                     (current_article,)).fetchone()
                blob = zlib.decompress(article['raw'])
                assert digest(blob) == article['source_sha256']
                source = blob.decode('utf-8')
            assert row['original'] in source, 'Output sentence must occur in actual source text'
            words += len(re.findall(r"\b[A-Za-z0-9]+(?:'[A-Za-z]+)?\b", text))
            count += 1
    assert next(cursor, None) is None
    assert count == stats['final_sentence_count'] > 0
    assert words == stats['total_word_count']
    assert actual_hash.hexdigest() == stats['plaintext_sha256']
    assert len(metadata['articles']) == limit
    assert db.execute('SELECT count(*) FROM sentences').fetchone()[0] == db.execute(
        'SELECT count(DISTINCT dedup_key) FROM sentences').fetchone()[0]
    assert stats['sentences_extracted'] == stats['sentences_rejected'] + count
    line = 1
    for article in metadata['articles']:
        n = article['sentences_retained']
        assert article['output_line_start'] == (line if n else None)
        assert article['output_line_end'] == (line + n - 1 if n else None)
        line += n
    assert line == count + 1
    LOG.info('Verified %s nonempty, unique, source-matched sentences and attribution line ranges', count)
    atomic_json(directory / 'verification.json', {
        'verified_utc': utcnow(), 'sentences_verified': count,
        'plaintext_sha256': actual_hash.hexdigest(),
        'checks': ['UTF-8', '50-250 characters', 'basic quality filters', 'global deduplication',
                   'exact source substring before whitespace/apostrophe normalization',
                   'source article hashes', 'metadata line mapping', 'statistics reconciliation'],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'collect', 'clean', 'export', 'verify', 'reprocess'])
    parser.add_argument('--articles', type=int, default=10000)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--revision', default=PINNED_REVISION,
                        help='Exact Hugging Face commit; defaults to the verified initial run')
    parser.add_argument('--workers', type=int, default=4, help='Bounded parallel cleaning workers')
    args = parser.parse_args()
    if args.articles < 1:
        parser.error('--articles must be positive')
    if not 1 <= args.workers <= 8:
        parser.error('--workers must be between 1 and 8')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpx2').setLevel(logging.WARNING)
    from filelock import FileLock
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(args.output_dir / '.pipeline.lock', timeout=0)
    lock.acquire()
    db = connect(args.output_dir)
    manifest = get_setting(db, 'manifest')
    if args.revision and manifest and manifest['revision'] != args.revision:
        parser.error('Requested revision differs from the existing checkpoint')
    previous_target = get_setting(db, 'target_articles')
    if previous_target and previous_target != args.articles:
        parser.error('This checkpoint has a different article target; use a separate output directory.')
    with db:
        set_setting(db, 'target_articles', args.articles)
    try:
        if args.command in {'run', 'collect'}:
            collect(db, args.articles, args.revision)
        if args.command == 'reprocess':
            with db:
                db.execute('DELETE FROM sentences')
                db.execute("UPDATE articles SET processed=0,extracted=0,rejected=0,accepted=0,reasons='{}'")
                db.execute("DELETE FROM settings WHERE key='cleaner_sha256'")
        if args.command in {'run', 'clean', 'reprocess'}:
            clean(db, args.articles, args.workers)
        if args.command in {'run', 'export', 'reprocess'}:
            print(json.dumps(export(db, args.output_dir, args.articles), indent=2), flush=True)
        if args.command in {'run', 'verify', 'reprocess'}:
            verify(db, args.output_dir, args.articles)
    finally:
        db.close()
        lock.release()


if __name__ == '__main__':
    main()
