import json
import shutil
from pathlib import Path

root = Path("/mnt/c/Dev/ap-physicalai-final-main")
src = json.loads((root / "configs/ppo_calibrated.json").read_text())
final_id = src["outputs"]["ur5e/cup_plate"]
changed = 0
for node in src["stages"]:
    if node["id"] == final_id and node["robot"] == "ur5e" and node["task"] == "cup_plate":
        train = node["train"]
        if train["normal_fraction"] != 0.0 or train["total_steps"] != 60000:
            raise SystemExit(
                f"unexpected stage values {train['total_steps']} {train['normal_fraction']}"
            )
        train["normal_fraction"] = 1.0
        train["total_steps"] = 200000
        changed += 1
if changed != 1:
    raise SystemExit(f"changed {changed}")
out_cfg = root / "configs/ppo_ur5e_cup_plate_ordinary_long.json"
if out_cfg.exists():
    raise SystemExit(f"refusing to overwrite {out_cfg}")
out_cfg.write_text(json.dumps(src, indent=2) + "\n")
dest = root / "runs/ppo_ordinary_long"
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
print("config", out_cfg)
print("copied", source_run, "stages 000-026 into", dest)
