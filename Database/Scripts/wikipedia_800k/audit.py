"""Independent, standard-library audit of the four delivered text files."""
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3

ROOT = Path(__file__).resolve().parent


def canonical(text):
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def audit():
    metadata = json.loads((ROOT/'metadata.json').read_text())
    old = set()
    baseline_rows = {}
    for item in metadata['inputs']:
        path = Path(item['path'])
        assert fingerprint(path) == item['sha256']
        if path.suffix == '.sqlite3':
            db = sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
            old.update(canonical(r[0]) for r in db.execute('SELECT text FROM sentences'))
            db.close()
        elif path.suffix == '.csv':
            with path.open(encoding='utf-8-sig',newline='') as f:
                reader = csv.DictReader(f)
                column = next(c for c in reader.fieldnames if c.upper() in {'PLAINTEXT','SENTENCE'})
                count = 0
                for row in reader:
                    old.add(canonical(row[column])); count += 1
                if path.name in {'dataset1.csv','dataset2.csv','dataset3.csv'}:
                    baseline_rows[path.name] = count
        else:
            with path.open(encoding='utf-8-sig') as f:
                old.update(canonical(line) for line in f if line.strip())
    seen = set()
    results = []
    samples = []
    rng = random.Random(20261121)
    for output in metadata['statistics']['outputs']:
        path = ROOT/output['file']
        assert fingerprint(path) == output['sha256']
        assert path.stat().st_size == output['size_bytes']
        sample_at = set(rng.sample(range(1,200001),12))
        count = words = 0
        with path.open(encoding='utf-8',newline='') as f:
            for number,line in enumerate(f,1):
                assert line.endswith('\n') and '\r' not in line
                text = line[:-1]
                assert text == ' '.join(text.split()) and text
                k = canonical(text)
                assert k not in old and k not in seen
                seen.add(k)
                count += 1; words += len(text.split())
                if number in sample_at:
                    samples.append({'file':path.name,'line':number,'text':text})
        assert count == 200000 == output['lines'] and words == output['words']
        results.append({'file':path.name,'lines':count,'words':words,'sha256':output['sha256']})
    assert len(seen) == 800000
    report = dict(passed=True,new_lines=len(seen),existing_csv_rows=baseline_rows,
                  combined_rows_before_further_filtering=sum(baseline_rows.values())+len(seen),
                  normalized_overlap_with_prior_data=0,internal_duplicates=0,
                  original_input_hashes_unchanged=True,files=results,samples=samples)
    (ROOT/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2))


if __name__ == '__main__':
    audit()
