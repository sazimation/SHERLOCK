import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zlib

from cleaning import Cleaner, basic_reason, normalize
from pipeline import (clean, cleaned_articles, collect, connect, digest, export, get_setting, set_setting, verify)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cleaner = Cleaner()

    def test_accepts_complete_plain_english(self):
        text = 'The river flows through the city before reaching the sea.'
        extracted, reasons, accepted = self.cleaner.clean(text, 'River')
        self.assertEqual(extracted, 1)
        self.assertEqual(reasons, {})
        self.assertEqual(accepted, [(text, text)])

    def test_rejects_quotes_and_their_interior_sentences(self):
        text = 'The teacher said, "The river flows through the city. The water reaches the sea after passing through the forest."'
        _, _, accepted = self.cleaner.clean(text, 'River')
        self.assertEqual(accepted, [])

    def test_rejects_fragments_and_back_matter(self):
        good = 'The river flows through the city before reaching the sea.'
        text = ('Geography\nThe large river flowing through the city and the nearby forest.\n'
                + good + '\nReferences\n' + good)
        _, reasons, accepted = self.cleaner.clean(text, 'River')
        self.assertEqual([s for s, _ in accepted], [good])
        self.assertGreater(reasons['reference_or_back_matter'], 0)

    def test_contractions_preserved_but_archaic_and_citations_rejected(self):
        self.assertEqual(normalize('The city’s  population'), "The city's population")
        self.assertIsNone(basic_reason("The city's population has increased steadily over the last decade."))
        self.assertIsNotNone(basic_reason('The river hath flowed through the city for many centuries.'))
        self.assertIsNotNone(basic_reason('The river flows through the city before reaching the sea.[12]'))
        self.assertIsNotNone(basic_reason('The river flows through the city (see www.example.org for details).'))

    def test_rejects_source_holes_and_uncertain_abbreviated_endings(self):
        bad = [
            'The first occurred in , but is the subject of controversy, with supporters believing that the team should have won the title.',
            'Any organism that lacks the appropriate gut receptors cannot be affected by the cry protein, and therefore Bt.',
            'The old river was named after the city that it flows through in.',
        ]
        for text in bad:
            with self.subTest(text=text):
                _, _, accepted = self.cleaner.clean(text, 'Example')
                self.assertEqual(accepted, [])

    def test_rejects_unmarked_historical_block_quotes(self):
        old = 'Algorithm signifies the first Principles, and Algorism the practical Part, or knowing how to put the Algorithm in Practice.'
        good = 'The river flows through the city before reaching the sea.'
        text = 'In 1751, the author describes the terms as follows:\n\n' + old + '\n\nGeography\n' + good
        _, reasons, accepted = self.cleaner.clean(text, 'Algorithm')
        self.assertEqual([s for s, _ in accepted], [good])
        self.assertGreater(reasons['introduced_quotation_section'], 0)
        self.assertEqual(self.cleaner.clean(old, 'Algorithm')[2], [])

    def test_transaction_resume_dedup_export_and_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            db = connect(directory)
            text = 'The river flows through the city before reaching the sea.'
            raw = text.encode()
            with db:
                set_setting(db, 'manifest', {'dataset': 'test-fixture'})
                for i in (1, 2):
                    db.execute('INSERT INTO articles(position,article_id,title,url,raw,source_sha256) '
                               'VALUES(?,?,?,?,?,?)', (i, str(i), 'River', 'https://example.org',
                                                       zlib.compress(raw), digest(raw)))
            # A failure before transaction commit must leave no mismatched checkpoint.
            try:
                with db:
                    set_setting(db, 'stream_state', {'position': 99})
                    raise OSError('simulated interrupted transaction')
            except OSError:
                pass
            self.assertIsNone(get_setting(db, 'stream_state'))
            clean(db, 2)
            first = export(db, directory, 2)
            clean(db, 2)
            second = export(db, directory, 2)
            self.assertEqual(first, second)
            self.assertEqual(first['final_sentence_count'], 1)
            self.assertEqual(first['rejection_reasons']['duplicate'], 1)
            verify(db, directory, 2)
            path = directory / 'sherlock_wikipedia_plaintext.txt'
            path.write_text(text.replace('river', 'ocean') + '\n')
            with self.assertRaises(AssertionError):
                verify(db, directory, 2)
            db.close()

    def test_network_interrupt_resumes_exactly_at_committed_batch(self):
        failed = False
        starts = []

        class FakeStream:
            def __init__(self):
                self.position = 0

            def load_state_dict(self, state):
                self.position = state['position']

            def state_dict(self):
                return {'position': self.position}

            def __iter__(self):
                starts.append(self.position)
                return self

            def __next__(self):
                nonlocal failed
                if self.position == 27 and not failed:
                    failed = True
                    raise OSError('simulated network outage after uncommitted rows')
                self.position += 1
                return {'id': str(self.position), 'title': 'River',
                        'url': 'https://example.org', 'text': 'A source article.'}

        with tempfile.TemporaryDirectory() as folder:
            db = connect(Path(folder))
            with db:
                set_setting(db, 'manifest', {'revision': 'test'})
            with patch('datasets.load_dataset', side_effect=lambda *a, **k: FakeStream()), \
                 patch('pipeline.time.sleep'):
                collect(db, 30)
            self.assertEqual(starts, [0, 25])
            self.assertEqual([int(r[0]) for r in db.execute('SELECT article_id FROM articles ORDER BY position')],
                             list(range(1, 31)))
            self.assertEqual(get_setting(db, 'stream_state'), {'position': 30})
            db.close()

    def test_parallel_filtering_matches_serial_order_and_results(self):
        texts = ['The river flows through the city before reaching the sea.',
                 'The city has a large park that attracts many visitors each year.',
                 'The river hath flowed through the city for many centuries.']
        rows = [{'position': i, 'raw': zlib.compress(text.encode()), 'title': 'River'}
                for i, text in enumerate(texts)]
        serial = list(cleaned_articles(iter(rows), 1))
        parallel = list(cleaned_articles(iter(rows), 2))
        self.assertEqual(serial, parallel)


if __name__ == '__main__':
    unittest.main()
