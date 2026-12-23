"""Apply explicit qualitative-review exclusions and rebuild verified outputs."""
import argparse
import json
import logging
from pathlib import Path

import expand
from filelock import FileLock

ROOT = Path(__file__).resolve().parent


def apply_exclusions(db, exclusions):
    removed = []
    with db:
        for exclusion in exclusions:
            row = db.execute('SELECT * FROM sentences WHERE dedup_key=?',
                             (expand.cleaning.duplicate_key(exclusion['text']),)).fetchone()
            if row is None:
                continue
            assert row['text'] == exclusion['text']
            article = db.execute('SELECT article_id,reasons FROM articles WHERE position=?',
                                 (row['article_position'],)).fetchone()
            reasons = json.loads(article['reasons'])
            reasons['qualitative_review'] = reasons.get('qualitative_review', 0) + 1
            db.execute('DELETE FROM used_passages WHERE owner=?', (row['sequence'],))
            db.execute('DELETE FROM sentences WHERE sequence=?', (row['sequence'],))
            db.execute('''UPDATE articles SET accepted=accepted-1,rejected=rejected+1,reasons=?
                          WHERE position=?''', (json.dumps(reasons), row['article_position']))
            removed.append({**exclusion, 'article_id': article['article_id']})
        if removed:
            db.execute('CREATE TEMP TABLE sequence_map AS SELECT sequence AS old_sequence, '
                       'row_number() OVER (ORDER BY sequence) AS new_sequence FROM sentences')
            db.execute('CREATE UNIQUE INDEX sequence_map_index ON sequence_map(old_sequence)')
            db.execute('''UPDATE used_passages SET owner=(SELECT new_sequence FROM sequence_map
                          WHERE old_sequence=used_passages.owner) WHERE owner>0''')
            db.execute('UPDATE sentences SET sequence=-sequence')
            db.execute('''UPDATE sentences SET sequence=(SELECT new_sequence FROM sequence_map
                          WHERE old_sequence=-sentences.sequence)''')
            db.execute('DROP TABLE sequence_map')
        history = expand.base.get_setting(db, 'qualitative_review_exclusions') or []
        history.extend(removed)
        expand.base.set_setting(db, 'qualitative_review_exclusions', history)
    return removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    directory = parser.parse_args().output_dir
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    with FileLock(directory / '.expansion.lock', timeout=0):
        db = expand.base.connect(directory)
        try:
            expand.initialize(db)
            path = ROOT / 'review_exclusions.json'
            exclusions = json.loads(path.read_text(encoding='utf-8'))
            removed = apply_exclusions(db, exclusions)
            print(f'Qualitative review exclusions applied: {len(removed)}', flush=True)
            target = expand.base.get_setting(db, 'target_new_sentences')
            collector = expand.StreamCollector(db)
            if db.execute('SELECT count(*) FROM sentences').fetchone()[0] < target:
                with expand.ProcessPoolExecutor(max_workers=4, initializer=expand.initialize_worker,
                        mp_context=expand.multiprocessing.get_context('spawn')) as pool:
                    while db.execute('SELECT count(*) FROM sentences').fetchone()[0] < target:
                        if not db.execute('SELECT 1 FROM articles WHERE processed=0').fetchone():
                            collector.fill_to(db.execute('SELECT count(*) FROM articles').fetchone()[0] + 2000)
                        expand.clean_pending(db, pool, 4, target)
                        apply_exclusions(db, exclusions)
            expand.export_and_verify(db, directory, target)
            report = {
                'exclusions': expand.base.get_setting(db, 'qualitative_review_exclusions'),
                'exclusion_file_sha256': expand.file_hash(path),
                'review_script_sha256': expand.file_hash(Path(__file__)),
                'note': 'Explicit source errors found during qualitative sampling; whole sentences rejected, not rewritten.',
            }
            metadata_path = directory / 'sherlock_wikipedia_metadata.json'
            metadata = json.loads(metadata_path.read_text())
            metadata['qualitative_review'] = report
            expand.base.atomic_json(metadata_path, metadata)
        finally:
            db.close()


if __name__ == '__main__':
    main()
