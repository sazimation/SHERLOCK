from collections import Counter
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zlib

import expand
from apply_review import apply_exclusions


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = expand.base.connect(Path(self.tmp.name))
        expand.schema(self.db)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_case_and_punctuation_variants_are_excluded(self):
        original = "The city's river flows through the forest before reaching the open sea."
        self.db.execute('INSERT INTO excluded_keys VALUES (?)', (expand.cleaning.duplicate_key(original),))
        self.assertEqual(expand.overlap_reason(self.db, original.upper()), 'previously_taken_sentence')
        self.assertEqual(expand.overlap_reason(self.db, original.replace('.', '!')), 'previously_taken_sentence')

    def test_long_shared_passage_is_excluded(self):
        original = 'The river flows through the forest and across the wide green valley before reaching the sea.'
        self.db.executemany('INSERT INTO used_passages VALUES (?,0)', ((h,) for h in expand.passages(original)))
        variant = original.replace('the sea', 'a large lake')
        self.assertEqual(expand.overlap_reason(self.db, variant), 'previously_taken_passage')

    def test_cipher_compatibility_gates(self):
        good = 'The river flows through the city before reaching the sea.'
        self.assertIsNone(expand.expansion_basic_reason(good))
        self.assertIsNotNone(expand.expansion_basic_reason('The city was founded in 1870 near the mouth of the river.'))
        self.assertIsNotNone(expand.expansion_basic_reason('Dr. Smith discovered the river during his travels across the country.'))

    def test_atomic_article_and_duplicate_counting(self):
        sentence = 'The river flows through the city before reaching the sea.'
        with self.db:
            for i in (1, 2):
                self.db.execute('INSERT INTO articles(position,article_id,title,url,raw,source_sha256) VALUES (?,?,?,?,?,?)',
                                (i, str(i), 'River', 'https://example.org', zlib.compress(sentence.encode()),
                                 expand.base.digest(sentence.encode())))
        a = self.db.execute('SELECT * FROM articles WHERE position=1').fetchone()
        expand.save_article(self.db, a, (1, Counter(), [(sentence, sentence)]))
        b = self.db.execute('SELECT * FROM articles WHERE position=2').fetchone()
        expand.save_article(self.db, b, (1, Counter(), [(sentence, sentence)]))
        self.assertEqual(self.db.execute('SELECT count(*) FROM sentences').fetchone()[0], 1)
        self.assertEqual(tuple(self.db.execute('SELECT sum(extracted),sum(rejected),sum(accepted) FROM articles').fetchone()), (2, 1, 1))

    def test_real_stream_checkpoint_offset_and_network_retry(self):
        failed = False
        starts = []

        class FakeStream:
            def load_state_dict(self, state):
                self.position = state['position']

            def state_dict(self):
                return {'position': self.position}

            def __iter__(self):
                starts.append(self.position)
                return self

            def __next__(self):
                nonlocal failed
                if self.position == 10027 and not failed:
                    failed = True
                    raise OSError('simulated network outage')
                self.position += 1
                return {'id': str(self.position), 'title': 'River', 'url': 'https://example.org', 'text': 'A source article.'}

        with self.db:
            expand.base.set_setting(self.db, 'manifest', {'revision': 'test'})
            expand.base.set_setting(self.db, 'stream_state', {'position': 10000})
            self.db.execute('INSERT INTO previous_articles VALUES (?)', ('10000',))
        with patch('datasets.load_dataset', side_effect=lambda *a, **kw: FakeStream()), patch('expand.time.sleep'):
            collector = expand.StreamCollector(self.db)
            collector.fill_to(30)
            collector.fill_to(40)
        self.assertEqual(starts, [10000, 10025])
        ids = [int(r[0]) for r in self.db.execute('SELECT article_id FROM articles ORDER BY position')]
        self.assertEqual(ids, list(range(10001, 10041)))
        self.assertEqual(expand.base.get_setting(self.db, 'stream_state'), {'position': 10040})

    def test_review_exclusion_reindexes_passage_owners_and_is_idempotent(self):
        texts = [
            'The river flows through the old city and crosses the green valley before reaching the sea.',
            'This deliberately unsuitable sentence has been marked for removal after careful qualitative source review.',
            'Birds gather around the large lake and build their nests among the trees during spring.',
        ]
        for i, sentence in enumerate(texts, 1):
            with self.db:
                self.db.execute('INSERT INTO articles(position,article_id,title,url,raw,source_sha256) VALUES (?,?,?,?,?,?)',
                                (i, str(i), 'Example', 'https://example.org', zlib.compress(sentence.encode()),
                                 expand.base.digest(sentence.encode())))
            row = self.db.execute('SELECT * FROM articles WHERE position=?', (i,)).fetchone()
            expand.save_article(self.db, row, (1, Counter(), [(sentence, sentence)]))
        exclusions = [{'text': texts[1], 'reason': 'test review'}]
        self.assertEqual(len(apply_exclusions(self.db, exclusions)), 1)
        self.assertEqual(apply_exclusions(self.db, exclusions), [])
        rows = self.db.execute('SELECT sequence,text FROM sentences ORDER BY sequence').fetchall()
        self.assertEqual([tuple(r) for r in rows], [(1, texts[0]), (2, texts[2])])
        for row in rows:
            for h in expand.passages(row['text']):
                self.assertEqual(self.db.execute('SELECT owner FROM used_passages WHERE hash=?', (h,)).fetchone()[0], row['sequence'])


if __name__ == '__main__':
    unittest.main()
