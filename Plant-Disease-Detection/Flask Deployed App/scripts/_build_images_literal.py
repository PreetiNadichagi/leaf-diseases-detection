import csv
import os

# Paths relative to this script (scripts/)
base_dir = os.path.dirname(os.path.dirname(__file__))
manifest_path = os.path.join(base_dir, 'data', '500_images', 'manifest.csv')
out_path = os.path.join(base_dir, 'data', '500_images', 'images_500_literal.txt')

entries = []
if os.path.exists(manifest_path):
    with open(manifest_path, encoding='utf-8', newline='') as mf:
        reader = csv.reader(mf)
        next(reader, None)
        for i, row in enumerate(reader):
            if len(row) >= 2 and row[1].strip():
                fname = row[1].strip()
                # escape single quotes
                fname_esc = fname.replace("'", "\\'")
                entries.append((i, fname_esc))

with open(out_path, 'w', encoding='utf-8') as out:
    out.write('images_500 = {\n')
    for idx, fname in entries:
        out.write(f"    {idx}: '{fname}',\n")
    out.write('}\n')

print('WROTE', out_path, 'entries=', len(entries))
