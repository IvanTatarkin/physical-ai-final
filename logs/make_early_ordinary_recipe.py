import json
from pathlib import Path

src = Path(r"C:\Dev\ap-physicalai-final-main\configs\ppo_calibrated.json")
dst = Path(r"C:\Dev\ap-physicalai-final-main\configs\ppo_ur5e_cup_plate_early_ordinary.json")
original = json.loads(src.read_text(encoding="utf-8"))
data = json.loads(src.read_text(encoding="utf-8"))
ramp = {
    "stage_020": 0.25,
    "stage_021": 0.25,
    "stage_022": 0.5,
    "stage_023": 0.5,
    "stage_024": 0.75,
    "stage_025": 0.75,
    "stage_026": 1.0,
    "stage_027": 1.0,
}
changes = []
for node in data["stages"]:
    if node.get("robot") != "ur5e" or node.get("task") != "cup_plate":
        continue
    train = node["train"]
    if train.get("n_envs", 0) > 4:
        changes.append((node["id"], "n_envs", train["n_envs"], 4))
        train["n_envs"] = 4
    if node["id"] in ramp:
        old = train.get("normal_fraction")
        if old != 0.0:
            raise SystemExit(f"{node['id']} normal_fraction was {old}, expected 0.0")
        train["normal_fraction"] = ramp[node["id"]]
        changes.append((node["id"], "normal_fraction", old, ramp[node["id"]]))

dst.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

def walk(a, b, path):
    diffs = []
    if type(a) != type(b):
        return [(path, a, b)]
    if isinstance(a, dict):
        if set(a) != set(b):
            diffs.append((path + ".keys", sorted(set(a) ^ set(b)), None))
        for key in a:
            if key in b:
                diffs.extend(walk(a[key], b[key], path + "." + str(key)))
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append((path + ".len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(walk(x, y, path + f"[{i}]"))
    elif a != b:
        diffs.append((path, a, b))
    return diffs

written = json.loads(dst.read_text(encoding="utf-8"))
diffs = walk(original, written, "root")
print("changes", len(changes))
for item in changes:
    print("set", *item)
print("semantic_diffs", len(diffs))
for path, old, new in diffs:
    print(f"{path}: {old!r} -> {new!r}")
