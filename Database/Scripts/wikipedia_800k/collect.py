"""Stream unused Wikipedia shards into four deduplicated candidate text files."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import time
import zlib

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
REVISION = 'b04c8d1ceb2f5cd4588862100d08de323dccfbaa'
DATASET = 'wikimedia/wikipedia'
CONFIG = '20231101.en'
TARGET = 800_000
PART_SIZE = 200_000
os.environ.setdefault('HF_HOME', str(ROOT / '.cache'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '60')
from filelock import FileLock
import spacy

STOP = {'references', 'notes', 'footnotes', 'sources', 'bibliography',
        'further reading', 'external links', 'see also', 'citations',
        'notes and references', 'references and notes', 'works cited'}
LOG = logging.getLogger('collect')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def key(text):
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


def passages(text):
    words = key(text).split()
    return {hashlib.blake2b(' '.join(words[i:i+12]).encode(), digest_size=16).digest()
            for i in range(len(words)-11)}


def normalize(text):
    return ' '.join(text.split())


def basic_reason(text):
    # User will perform all sentence-quality filtering later.
    return None if text else 'empty'


def candidates(text, title, splitter):
    footer = False
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.strip(' =#:').lower() in STOP:
            footer = True
        reason = None
        if footer:
            reason = 'back_matter'
        elif line == title or not re.search(r'[.!?]["”\x27’]?$', line) or re.match(r'^(?:[*#;:|•\-]|\d+[.)]\s)', line):
            reason = 'heading_list_or_fragment'
        for span in splitter(line).sents:
            original = span.text.strip()
            sentence = normalize(original)
            yield sentence, original, reason or basic_reason(sentence)


def readonly(path):
    wal = Path(str(path) + '-wal')
    if wal.exists() and wal.stat().st_size:
        raise RuntimeError(f'Prior checkpoint has pending writes: {path}')
    return sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)


def sources():
    result = []
    for p in sorted(PROJECT.glob('*.csv')):
        with p.open(encoding='utf-8-sig', newline='') as f:
            header = next(csv.reader(f), [])
        column = next((c for c in header if c.upper() in {'PLAINTEXT', 'SENTENCE'}), None)
        if column:
            result.append((p, column))
    for p in [PROJECT/'sherlock_wikipedia_plaintext.txt', PROJECT/'dataset3.txt',
              PROJECT/'wikipedia_plaintext/sherlock_wikipedia_plaintext.txt',
              PROJECT/'wikipedia_expansion/sherlock_wikipedia_plaintext.txt']:
        if p.exists():
            result.append((p, None))
    return result


def source_lines(path, column):
    with path.open(encoding='utf-8-sig', newline='') as f:
        if column:
            for row in csv.DictReader(f):
                yield row[column].strip()
        else:
            for line in f:
                yield line.strip()


def get(db, name, default=None):
    r = db.execute('SELECT value FROM settings WHERE key=?', (name,)).fetchone()
    return json.loads(r[0]) if r else default


def put(db, name, value):
    db.execute('INSERT OR REPLACE INTO settings VALUES (?,?)', (name, json.dumps(value)))


def connect():
    db = sqlite3.connect(ROOT/'checkpoint.sqlite3')
    db.executescript('''
      PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA cache_size=-65536;
      CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE IF NOT EXISTS old_articles(id TEXT PRIMARY KEY) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS old_keys(key TEXT PRIMARY KEY) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS passages(hash BLOB PRIMARY KEY,owner INTEGER) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS articles(position INTEGER PRIMARY KEY,id TEXT UNIQUE,title TEXT,url TEXT,raw BLOB,sha256 TEXT);
      CREATE TABLE IF NOT EXISTS sentences(sequence INTEGER PRIMARY KEY,article INTEGER,text TEXT,original TEXT,key TEXT UNIQUE);
      CREATE INDEX IF NOT EXISTS by_article ON sentences(article);
    ''')
    return db


def initialize(db):
    checkpoints = [PROJECT/n/'checkpoint.sqlite3' for n in ('wikipedia_plaintext','wikipedia_expansion')]
    manifest = [{'path': str(p), 'sha256': sha(p), 'size_bytes': p.stat().st_size}
                for p in [*(p for p,_ in sources()), *checkpoints]]
    if get(db, 'inputs'):
        if manifest != get(db, 'inputs') or sha(__file__) != get(db, 'code_sha256'):
            raise RuntimeError('Inputs or collector changed; use a fresh output folder.')
        return
    with db:
        def exclude(text):
            k = key(text)
            if k and db.execute('INSERT OR IGNORE INTO old_keys VALUES (?)', (k,)).rowcount:
                db.executemany('INSERT OR IGNORE INTO passages VALUES (?,0)', ((h,) for h in passages(text)))
        for path, column in sources():
            count = 0
            for text in source_lines(path, column):
                exclude(text)
                count += 1
            LOG.info('Indexed %s: %s lines', path.name, count)
        for path in checkpoints:
            old = readonly(path)
            db.executemany('INSERT OR IGNORE INTO old_articles VALUES (?)', old.execute('SELECT article_id FROM articles'))
            for (text,) in old.execute('SELECT text FROM sentences'):
                exclude(text)
            old.close()
        put(db, 'inputs', manifest)
        put(db, 'code_sha256', sha(__file__))
        put(db, 'rejections', {})
        put(db, 'candidates', 0)
    LOG.info('Excluded %s articles and %s distinct prior sentences',
             db.execute('SELECT count(*) FROM old_articles').fetchone()[0],
             db.execute('SELECT count(*) FROM old_keys').fetchone()[0])


def collect(db):
    from datasets import load_dataset
    import httpx
    import requests
    import aiohttp
    splitter = spacy.blank('en')
    splitter.add_pipe('sentencizer')
    count = db.execute('SELECT count(*) FROM sentences').fetchone()[0]
    position = get(db, 'processed_articles', 0)
    buffered = db.execute('SELECT count(*) FROM articles').fetchone()[0]
    failures = 0
    stream = iterator = None
    # Prior runs consumed only the first shard. Start at a separate shard, ten.
    files = [f'hf://datasets/{DATASET}@{REVISION}/{CONFIG}/train-{i:05d}-of-00041.parquet'
             for i in range(10, 41)]
    while count < TARGET:
        try:
            with db:
                reasons = Counter(get(db, 'rejections', {}))
                extracted = get(db, 'candidates', 0)
                for _ in range(25):
                    if count >= TARGET:
                        break
                    cached = position < buffered
                    if cached:
                        aid,title,url,raw = db.execute('SELECT id,title,url,raw FROM articles WHERE position=?',(position+1,)).fetchone()
                        row = dict(id=aid,title=title,url=url,text=zlib.decompress(raw).decode('utf-8'))
                    else:
                        if iterator is None:
                            stream = load_dataset('parquet', data_files={'train': files}, split='train', streaming=True)
                            state = get(db, 'stream_state')
                            if state:
                                stream.load_state_dict(state)
                            iterator = iter(stream)
                        row = next(iterator)
                    if db.execute('SELECT 1 FROM old_articles WHERE id=?',(row['id'],)).fetchone():
                        raise RuntimeError('Refusing a previously downloaded source article')
                    position += 1
                    if not cached:
                        raw = row['text'].encode()
                        db.execute('INSERT INTO articles VALUES (?,?,?,?,?,?)',
                                   (position,row['id'],row['title'],row['url'],zlib.compress(raw),hashlib.sha256(raw).hexdigest()))
                    for sentence, original, reason in candidates(row['text'],row['title'],splitter):
                        if count == TARGET:
                            break
                        extracted += 1
                        k = key(sentence)
                        hashes = []
                        if not reason and db.execute('SELECT 1 FROM old_keys WHERE key=?',(k,)).fetchone():
                            reason = 'prior_sentence'
                        if not reason and db.execute('SELECT 1 FROM sentences WHERE key=?',(k,)).fetchone():
                            reason = 'new_duplicate'
                        if not reason:
                            hashes = passages(sentence)
                            if hashes:
                                q = ','.join('?' for _ in hashes)
                                owner = db.execute(f'SELECT min(owner) FROM passages WHERE hash IN ({q})',tuple(hashes)).fetchone()[0]
                                if owner is not None:
                                    reason = 'prior_12_word_passage' if owner == 0 else 'new_12_word_passage'
                        if reason:
                            reasons[reason] += 1
                            continue
                        count += 1
                        db.execute('INSERT INTO sentences VALUES (?,?,?,?,?)',(count,position,sentence,original,k))
                        db.executemany('INSERT INTO passages VALUES (?,?)',((h,count) for h in hashes))
                if stream is not None:
                    put(db, 'stream_state', stream.state_dict())
                put(db, 'processed_articles', position)
                put(db, 'candidates', extracted)
                put(db, 'rejections', dict(reasons))
            failures = 0
            if position % 1000 == 0 or count == TARGET:
                LOG.info('Articles %s; new lines %s / %s', position,count,TARGET)
        except (OSError,ConnectionError,TimeoutError,httpx.HTTPError,requests.RequestException,aiohttp.ClientError) as exc:
            iterator = stream = None
            count = db.execute('SELECT count(*) FROM sentences').fetchone()[0]
            position = get(db, 'processed_articles', 0)
            failures += 1
            if failures >= 8:
                raise RuntimeError('Network retries exhausted; rerun to resume') from exc
            delay = min(2**failures,45)
            LOG.warning('Network interruption: %s; retry in %ss',exc,delay)
            time.sleep(delay)


def write_json(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    temp.replace(path)


def export_verify(db):
    assert db.execute('SELECT count(*) FROM sentences').fetchone()[0] == TARGET
    assert db.execute('SELECT count(*) FROM articles JOIN old_articles USING(id)').fetchone()[0] == 0
    assert db.execute('SELECT count(*) FROM sentences JOIN old_keys USING(key)').fetchone()[0] == 0
    outputs = []
    for part in range(4):
        path = ROOT/f'sherlock_wikipedia_part_{part+1}.txt'
        temp = path.with_suffix('.tmp')
        count = words = digits = 0
        with temp.open('w',encoding='utf-8',newline='\n') as f:
            for (text,) in db.execute('SELECT text FROM sentences WHERE sequence>? AND sequence<=? ORDER BY sequence',
                                     (part*PART_SIZE,(part+1)*PART_SIZE)):
                assert basic_reason(text) is None
                f.write(text+'\n')
                count += 1
                words += len(text.split())
                digits += any(c.isnumeric() for c in text)
        assert count == PART_SIZE
        temp.replace(path)
        outputs.append(dict(file=path.name,lines=count,words=words,lines_with_numbers=digits,
                            size_bytes=path.stat().st_size,sha256=sha(path)))
    verified = 0
    with (ROOT/'articles.jsonl.tmp').open('w',encoding='utf-8') as f:
        for position,aid,title,url,raw,source_hash in db.execute('SELECT * FROM articles ORDER BY position'):
            source = zlib.decompress(raw)
            assert hashlib.sha256(source).hexdigest() == source_hash
            source = source.decode('utf-8')
            first = last = None
            for sequence,text,original in db.execute('SELECT sequence,text,original FROM sentences WHERE article=? ORDER BY sequence',(position,)):
                assert original in source and normalize(original) == text
                for h in passages(text):
                    assert db.execute('SELECT owner FROM passages WHERE hash=?',(h,)).fetchone()[0] == sequence
                first = first or sequence
                last = sequence
                verified += 1
            f.write(json.dumps(dict(article_id=aid,title=title,url=url,
                history_url=url+'?action=history',source_sha256=source_hash,
                first_global_line=first,last_global_line=last),ensure_ascii=False)+'\n')
    (ROOT/'articles.jsonl.tmp').replace(ROOT/'articles.jsonl')
    assert verified == TARGET
    for item in get(db,'inputs'):
        assert sha(item['path']) == item['sha256'], item['path']
    stats = dict(articles_processed=db.execute('SELECT count(*) FROM articles').fetchone()[0],
                 candidates_extracted=get(db,'candidates'),sentences_rejected=sum(get(db,'rejections').values()),
                 final_lines=TARGET,total_words=sum(x['words'] for x in outputs),
                 total_bytes=sum(x['size_bytes'] for x in outputs),outputs=outputs,rejections=get(db,'rejections'))
    assert stats['candidates_extracted'] == stats['sentences_rejected']+TARGET
    write_json(ROOT/'statistics.json',stats)
    metadata = dict(dataset=DATASET,configuration=CONFIG,revision=REVISION,streaming=True,
        selection='Dataset shards 10 onward, separate from previous collections; also exclude every prior article ID.',
        intended_use='Unfiltered sentence candidates for user filtering. No grammar, vocabulary, length, number, quotation, or character restrictions. Only structural heading/list/back-matter extraction and duplicate exclusions.',
        prior_articles_excluded=db.execute('SELECT count(*) FROM old_articles').fetchone()[0],
        prior_sentences_excluded=db.execute('SELECT count(*) FROM old_keys').fetchone()[0],
        attribution='Wikipedia contributors; per-article attribution and global line ranges in articles.jsonl.',
        licenses_reported_by_dataset=['CC-BY-SA-3.0','GFDL'],
        license_note='Dataset card labels; article terms/history may differ. Retain attribution with derived material.',
        license_urls=['https://creativecommons.org/licenses/by-sa/3.0/','https://www.gnu.org/licenses/fdl-1.3.html'],
        dataset_card=f'https://huggingface.co/datasets/{DATASET}/blob/{REVISION}/README.md',
        inputs=get(db,'inputs'),code_sha256=get(db,'code_sha256'),
        versions={p:importlib.metadata.version(p) for p in ('datasets','spacy','huggingface-hub','pyarrow')},
        articles_file_sha256=sha(ROOT/'articles.jsonl'),statistics=stats)
    write_json(ROOT/'metadata.json',metadata)
    write_json(ROOT/'verification.json',dict(verified_source_lines=verified,prior_article_overlap=0,
        prior_sentence_overlap=0,internal_sentence_duplicates=0,shared_12_word_passages=0,
        all_input_hashes_unchanged=True,sqlite_integrity=db.execute('PRAGMA quick_check').fetchone()[0]))
    LOG.info('Exported and verified %s',json.dumps(stats))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['run','verify'],default='run',nargs='?')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    with FileLock(ROOT/'.collection.lock',timeout=0):
        db = connect()
        initialize(db)
        if args.command == 'run':
            collect(db)
        export_verify(db)
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.close()


if __name__ == '__main__':
    main()
