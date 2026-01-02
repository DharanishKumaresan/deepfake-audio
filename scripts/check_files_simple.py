# scripts/check_files_simple.py
# Very small helper: shows first 5 protocol uttids and tries to find each on disk.
import os, sys
from glob import glob

PROT = "datasets/asvspoof/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
ROOT = "datasets/asvspoof"

if not os.path.exists(PROT):
    print("ERROR: protocol file not found at:", PROT)
    sys.exit(1)

# read first 5 uttids
uttids = []
with open(PROT, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        uttids.append(line.split()[0])
        if len(uttids) >= 5:
            break

print("First 5 protocol uttids:")
for u in uttids:
    print(" ", u)

print("\nSearching for these uttids under:", ROOT)
for u in uttids:
    matches = glob(os.path.join(ROOT, "**", f"*{u}*"), recursive=True)
    if matches:
        print(f" {u} -> FOUND {len(matches)} (example: {matches[0]})")
    else:
        print(f" {u} -> NOT FOUND")
