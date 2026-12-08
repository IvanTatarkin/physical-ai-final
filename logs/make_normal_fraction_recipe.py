import json
import shutil
from pathlib import Path

root = Path("/mnt/c/Dev/ap-physicalai-final-main")
src = json.loads((root / "configs/ppo_calibrated.json").read_text())
changed = 0
for node in src["stages"]:
    if node["id"] == "stage_027" and node["robot"] == "ur5e" and node["task"] == "cup_plate":
        old = node["train"]["normal_fraction"]
        if old != 0.0:
            raise SystemExit(f"unexpected normal_fraction {old}")
        node["train"]["normal_fraction"] = 1.0
        changed += 1
if changed != 1:
    raise SystemExit(f"changed {changed}")
src["description"] = (
    "Copy of ppo_calibrated.json. One change: ur5e/cup_plate stage_027 "
    "normal_fraction 0.0 -> 1.0. All other stages and values are unchanged."
)
out_cfg = root / "configs/ppo_ur5e_cup_plate_normal_fraction.json"
out_cfg.write_text(json.dumps(src, indent=2) + "\n")
dest = root / "runs/ppo_normal_fraction"
if dest.exists():
    raise SystemExit(f"refusing to overwrite {dest}")
dest.mkdir(parents=True)
for i in range(27):
    name = f"stage_{i:03d}"
    stage_src = root / "runs/ppo" / name
    stage_dst = dest / name
    stage_dst.mkdir()
    for fname in ("last.zip", "last.json", "recipe_node.json"):
        shutil.copy2(stage_src / fname, stage_dst / fname)
print("config", out_cfg)
print("copied stages 000-026 into", dest)
