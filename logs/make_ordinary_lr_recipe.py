import json
import shutil
from pathlib import Path

root = Path("/mnt/c/Dev/ap-physicalai-final-main")
src_path = root / "configs/ppo_ur5e_cup_plate_ordinary_long.json"
out_path = root / "configs/ppo_ur5e_cup_plate_ordinary_lr.json"
if out_path.exists():
    raise SystemExit(f"refusing to overwrite {out_path}")
src = json.loads(src_path.read_text())
changed = 0
for node in src["stages"]:
    if node["id"] == "stage_027" and node["robot"] == "ur5e" and node["task"] == "cup_plate":
        train = node["train"]
        if train["learning_rate"] != 0.0002:
            raise SystemExit(f"unexpected learning_rate {train['learning_rate']}")
        if train["normal_fraction"] != 1.0 or train["total_steps"] != 200000:
            raise SystemExit("ordinary-reset settings are not the expected ones")
        train["learning_rate"] = 0.0001
        changed += 1
if changed != 1:
    raise SystemExit(f"changed {changed}")
out_path.write_text(json.dumps(src, indent=2) + "\n")

base = json.loads(src_path.read_text())
new = json.loads(out_path.read_text())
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


walk(base, new, "")
print("ndiff", len(diffs))
for item in diffs:
    print(item)

dest = root / "runs/ppo_ordinary_lr"
if dest.exists():
    raise SystemExit(f"refusing to overwrite {dest}")
dest.mkdir(parents=True)
source_run = root / "runs/ppo"
for i in range(27):
    name = f"stage_{i:03d}"
    stage_src = source_run / name
    stage_dst = dest / name
    stage_dst.mkdir()
    for fname in ("last.zip", "last.json", "recipe_node.json"):
        shutil.copy2(stage_src / fname, stage_dst / fname)
print("copied", source_run, "stages 000-026")
print("stage027", (dest / "stage_027").exists())
