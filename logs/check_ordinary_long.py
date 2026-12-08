import hashlib
import json
from pathlib import Path

root = Path("/mnt/c/Dev/ap-physicalai-final-main")
a = json.loads((root / "configs/ppo_calibrated.json").read_text())
b = json.loads((root / "configs/ppo_ur5e_cup_plate_ordinary_long.json").read_text())
diffs = []


def walk(x, y, p):
    if type(x) is not type(y):
        diffs.append((p, type(x).__name__, type(y).__name__))
        return
    if isinstance(x, dict):
        if set(x) != set(y):
            diffs.append((p, "keys", sorted(set(x) ^ set(y))))
            return
        for k in x:
            walk(x[k], y[k], p + "." + str(k))
    elif isinstance(x, list):
        if len(x) != len(y):
            diffs.append((p, "len", len(x), len(y)))
            return
        for i, (u, v) in enumerate(zip(x, y)):
            walk(u, v, p + f"[{i}]")
    elif x != y:
        diffs.append((p, x, y))


walk(a, b, "")
print("ndiff", len(diffs))
for item in diffs:
    print(item)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


new = root / "runs/ppo_ordinary_long/stage_026/last.zip"
first = root / "runs/ppo/stage_026/last.zip"
failed = root / "runs/ppo_normal_fraction/stage_026/last.zip"
print("matches_first", sha(new) == sha(first))
print("matches_failed", sha(new) == sha(failed))
print("stage027_exists", (root / "runs/ppo_ordinary_long/stage_027").exists())
