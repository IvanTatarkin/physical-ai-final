import json
from pathlib import Path

root = Path("/mnt/c/Dev/ap-physicalai-final-main")
a = json.loads((root / "configs/ppo_calibrated.json").read_text())
b = json.loads((root / "configs/ppo_ur5e_cup_plate_normal_fraction.json").read_text())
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
print("stage026", (root / "runs/ppo_normal_fraction/stage_026/last.zip").exists())
print("stage027", (root / "runs/ppo_normal_fraction/stage_027").exists())
