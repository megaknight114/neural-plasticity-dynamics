"""Recompute the headline quantities from archived evidence. Run with Python 3.10+."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O to enable the checks.")

def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))

for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    checksum, filename = line.split("  ", 1)
    assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == checksum, filename

from statistics import mean

data = rows("benchmark/combined/summary.csv")
assert len(data) == len({r["name"] for r in data}) == 48
field = "late_query_acc_at512grad"
for row in data:
    seeds = json.loads(row["late_query_seed_means"])
    assert len(seeds) == 3 and int(row["history_completed"]) == 100
    assert abs(mean(seeds) - float(row[field])) < 1e-6
for role, count in [("candidate", 30), ("literature_baseline", 18)]:
    group = [r for r in data if r["role"] == role]
    assert len(group) == count
    best = max(group, key=lambda r: float(r[field]))
    print(role, best["name"], f"{float(best[field]):.2%}")
