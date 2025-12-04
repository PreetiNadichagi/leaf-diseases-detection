import csv, os
manifest_candidates = [
    os.path.join('..', 'data', '500_images', 'manifest.csv'),
    os.path.join('data', '500_images', 'manifest.csv')
]
manifest_path = None
for p in manifest_candidates:
    if os.path.exists(p):
        manifest_path = p
        break
if manifest_path is None:
    print('MISSING manifest; looked at:', manifest_candidates)
    raise SystemExit(1)
rows = []
with open(manifest_path, encoding='utf-8', newline='') as f:
    r = csv.reader(f)
    next(r, None)
    for row in r:
        if len(row) >= 2 and row[1].strip():
            rows.append(row[1].strip())
need = 500 - 38
entries = rows[:need]
out_path = os.path.join('scripts', 'images_500_entries.txt')
os.makedirs('scripts', exist_ok=True)
with open(out_path, 'w', encoding='utf-8') as o:
    for i, fname in enumerate(entries, start=39):
        fname_esc = fname.replace("'", "\\'")
        o.write(f"    {i}: '{fname_esc}',\n")
print('WROTE', len(entries), 'entries to', out_path)
