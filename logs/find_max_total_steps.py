import json
from pathlib import Path

root = Path("/mnt/c/Dev/ap-physicalai-final-main")
recipe = json.loads((root / "configs/ppo_calibrated.json").read_text())
best = None
for node in recipe["stages"]:
    steps = node["train"].get("total_steps")
    if steps is None:
        continue
    if best is None or steps > best[0]:
        best = (steps, node["id"], node["robot"], node["task"])
print("max", best)
counts = {}
for node in recipe["stages"]:
    steps = node["train"].get("total_steps")
    counts[steps] = counts.get(steps, 0) + 1
for steps in sorted(counts):
    print(steps, counts[steps])
final = next(n for n in recipe["stages"] if n["id"] == recipe["outputs"]["ur5e/cup_plate"])
print("final", final["id"], final["robot"], final["task"], final["train"]["total_steps"], final["train"]["normal_fraction"])
