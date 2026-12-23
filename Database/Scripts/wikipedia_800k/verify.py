"""Verify/export data with bounded-memory, streaming passage-index checks."""
import hashlib
import importlib.metadata
import json
import logging
import zlib
import collect
from filelock import FileLock


def verify(db):
    assert db.execute('SELECT count(*) FROM sentences').fetchone()[0] == collect.TARGET
    assert db.execute('SELECT count(*) FROM articles JOIN old_articles USING(id)').fetchone()[0] == 0
    assert db.execute('SELECT count(*) FROM sentences JOIN old_keys USING(key)').fetchone()[0] == 0
    outputs = []
    for part in range(4):
        path = collect.ROOT/f'sherlock_wikipedia_part_{part+1}.txt'
        count = words = digits = 0
        with path.open(encoding='utf-8') as f:
            for (expected,) in db.execute('SELECT text FROM sentences WHERE sequence>? AND sequence<=? ORDER BY sequence',
                                         (part*collect.PART_SIZE,(part+1)*collect.PART_SIZE)):
                assert next(f) == expected+'\n'
                count += 1; words += len(expected.split())
                digits += any(c.isnumeric() for c in expected)
            assert f.read() == ''
        assert count == collect.PART_SIZE
        outputs.append(dict(file=path.name,lines=count,words=words,lines_with_numbers=digits,
                            size_bytes=path.stat().st_size,sha256=collect.sha(path)))
    verified = expected_count = expected_sum = 0
    modulus = 1 << 256
    def entry_digest(h, owner):
        return int.from_bytes(hashlib.sha256(owner.to_bytes(8,'big')+h).digest(),'big')
    with (collect.ROOT/'articles.jsonl.tmp').open('w',encoding='utf-8') as f:
        for position,aid,title,url,raw,source_hash in db.execute('SELECT * FROM articles ORDER BY position'):
            source = zlib.decompress(raw)
            assert hashlib.sha256(source).hexdigest() == source_hash
            source = source.decode('utf-8')
            first = last = None
            for sequence,text,original,k in db.execute('SELECT sequence,text,original,key FROM sentences WHERE article=? ORDER BY sequence',(position,)):
                assert original in source and collect.normalize(original) == text
                assert collect.key(text) == k
                for h in collect.passages(text):
                    expected_count += 1
                    expected_sum = (expected_sum+entry_digest(h,sequence)) % modulus
                first = first or sequence; last = sequence; verified += 1
            f.write(json.dumps(dict(article_id=aid,title=title,url=url,
                history_url=url+'?action=history',source_sha256=source_hash,
                first_global_line=first,last_global_line=last),ensure_ascii=False)+'\n')
            if position % 5000 == 0:
                logging.info('Verified source articles %s; lines %s',position,verified)
    assert verified == collect.TARGET
    actual_count = actual_sum = 0
    # Each passage hash is a PRIMARY KEY, including prior owner=0 entries.
    # Compare count and a cryptographic multiset fingerprint of (hash,owner)
    # against freshly regenerated source-line passages. This validates ownership
    # and absence of reuse without millions of random index lookups.
    for h,owner in db.execute('SELECT hash,owner FROM passages WHERE owner>0'):
        actual_count += 1
        actual_sum = (actual_sum+entry_digest(h,owner)) % modulus
    assert (expected_count,expected_sum) == (actual_count,actual_sum)
    (collect.ROOT/'articles.jsonl.tmp').replace(collect.ROOT/'articles.jsonl')
    for item in collect.get(db,'inputs'):
        assert collect.sha(item['path']) == item['sha256'], item['path']
    stats = dict(articles_processed=db.execute('SELECT count(*) FROM articles').fetchone()[0],
                 candidates_extracted=collect.get(db,'candidates'),
                 sentences_rejected=sum(collect.get(db,'rejections').values()),final_lines=collect.TARGET,
                 total_words=sum(x['words'] for x in outputs),total_bytes=sum(x['size_bytes'] for x in outputs),
                 outputs=outputs,rejections=collect.get(db,'rejections'))
    assert stats['candidates_extracted'] == stats['sentences_rejected']+collect.TARGET
    collect.write_json(collect.ROOT/'statistics.json',stats)
    metadata = dict(dataset=collect.DATASET,configuration=collect.CONFIG,revision=collect.REVISION,streaming=True,
        selection='Shard 10 onward; exclude every article ID from both previous downloads.',
        intended_use='Unfiltered sentence candidates: no grammar, vocabulary, length, number, quotation, or symbol restrictions. Structural extraction and duplicate exclusion only.',
        prior_articles_excluded=db.execute('SELECT count(*) FROM old_articles').fetchone()[0],
        prior_sentences_excluded=db.execute('SELECT count(*) FROM old_keys').fetchone()[0],
        attribution='Wikipedia contributors; article IDs, titles, URLs, histories and global line ranges in articles.jsonl.',
        licenses_reported_by_dataset=['CC-BY-SA-3.0','GFDL'],
        license_note='Pinned dataset card labels; consult article terms/history. Retain attribution with derived material.',
        license_urls=['https://creativecommons.org/licenses/by-sa/3.0/','https://www.gnu.org/licenses/fdl-1.3.html'],
        dataset_card=f'https://huggingface.co/datasets/{collect.DATASET}/blob/{collect.REVISION}/README.md',
        inputs=collect.get(db,'inputs'),code_sha256=collect.get(db,'code_sha256'),
        verifier_sha256=collect.sha(__file__),
        versions={p:importlib.metadata.version(p) for p in ('datasets','spacy','huggingface-hub','pyarrow')},
        articles_file_sha256=collect.sha(collect.ROOT/'articles.jsonl'),statistics=stats)
    collect.write_json(collect.ROOT/'metadata.json',metadata)
    collect.write_json(collect.ROOT/'verification.json',dict(verified_source_lines=verified,
        prior_article_overlap=0,prior_sentence_overlap=0,internal_sentence_duplicates=0,shared_12_word_passages=0,
        passage_entries_verified=actual_count,passage_multiset_sha256_sum=f'{actual_sum:064x}',
        passage_verification='Unique passage primary keys plus regenerated count and 256-bit SHA-256 multiset sum of (owner,hash).',
        all_input_hashes_unchanged=True,sqlite_integrity=db.execute('PRAGMA quick_check').fetchone()[0]))
    logging.info('Verification complete: %s lines',verified)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    with FileLock(collect.ROOT/'.collection.lock',timeout=0):
        db = collect.connect()
        collect.initialize(db)
        # Millions of provenance index reads share one consistent snapshot instead
        # of opening a fresh filesystem/locking transaction for every passage.
        db.execute('BEGIN')
        try:
            verify(db)
            db.commit()
        except BaseException:
            db.rollback()
            raise
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.close()
