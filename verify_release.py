from pathlib import Path
import hashlib
import csv

root = Path(__file__).resolve().parent
entries = (root / 'SHA256SUMS').read_text(encoding='utf8').splitlines()
for line in entries:
    expected, name = line.split('  ', 1)
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f'File mismatch: {name}')
with next((root / 'Tables').glob('S02_*.csv')).open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
if len(rows) != 26 or sum(int(r['n_sessions']) for r in rows) != 2139 or len({r['ai_model_preset_id'] for r in rows}) != 14:
    raise SystemExit('Unexpected cohort counts')
print(f'Checked {len(entries)} files, 14 presets and 2,139 sessions.')
