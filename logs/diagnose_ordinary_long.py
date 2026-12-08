import csv
import json
from pathlib import Path

root = Path("/mnt/c/Dev/ap-physicalai-final-main")


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(row, key):
    return float(row[key])


def summarize(name, rows):
    sr = [num(r, "rollout/success_rate") for r in rows]
    el = [num(r, "rollout/ep_len_mean") for r in rows]
    rw = [num(r, "rollout/ep_rew_mean") for r in rows]
    ts = [int(float(r["time/total_timesteps"])) for r in rows]
    it = [int(float(r["time/iterations"])) for r in rows]
    te = [num(r, "time/time_elapsed") for r in rows]
    print(name)
    print(" data_rows", len(rows))
    print(" first_iter", it[0], "last_iter", it[-1])
    print(" first_timesteps", ts[0], "last_timesteps", ts[-1], "delta_logged", ts[-1] - ts[0])
    print(" first_time", te[0], "last_time", te[-1])
    print(" success min", min(sr), "max", max(sr), "first", sr[0], "last", sr[-1])
    print(" ep_len min", min(el), "max", max(el), "first", el[0], "last", el[-1])
    print(" ep_rew min", min(rw), "max", max(rw), "first", rw[0], "last", rw[-1])
    print(" ep_rew_all_zero", all(v == 0 for v in rw))
    zero_sr = [i for i, v in enumerate(sr) if v == 0]
    print(" first_zero_success_row", (zero_sr[0] + 1) if zero_sr else None)
    if zero_sr:
        i = zero_sr[0]
        print(" at_first_zero", "iter", it[i], "ep_len", el[i], "ep_rew", rw[i], "time", te[i], "timesteps", ts[i])
    print(" success_unique_tail", sr[-5:])
    return ts


long_rows = load(root / "runs/ppo_ordinary_long/stage_027/progress.csv")
short_rows = load(root / "runs/ppo_normal_fraction/stage_027/progress.csv")
long_ts = summarize("ordinary_long", long_rows)
print("---")
short_ts = summarize("normal_fraction", short_rows)

stage26 = json.loads((root / "runs/ppo/stage_026/last.json").read_text())
stage27 = json.loads((root / "runs/ppo_ordinary_long/stage_027/last.json").read_text())
print("---")
print("stage_026_timesteps", stage26["timesteps"])
print("stage_027_timesteps", stage27["timesteps"])
print("added_from_stage_026", stage27["timesteps"] - stage26["timesteps"])
cfg = stage27["config"]
print("ran_total_steps", cfg["total_steps"])
print("ran_normal_fraction", cfg["normal_fraction"])
print("ran_max_steps", cfg["max_steps"])
print("ran_n_envs", cfg["n_envs"], "n_steps", cfg["n_steps"])
print("ran_learning_rate", cfg["learning_rate"])
print("ran_curriculum_phase", cfg["curriculum_phase"])
print("ran_curriculum_bank", cfg["curriculum_bank"])

recipe = json.loads((root / "configs/ppo_ur5e_cup_plate_ordinary_long.json").read_text())
base = json.loads((root / "configs/ppo_calibrated.json").read_text())
node = next(n for n in recipe["stages"] if n["id"] == "stage_027")
base_node = next(n for n in base["stages"] if n["id"] == "stage_027")
print("recipe_stage", node["id"], node["robot"], node["task"])
print("recipe_total_steps", node["train"]["total_steps"])
print("recipe_normal_fraction", node["train"]["normal_fraction"])
print("base_total_steps", base_node["train"]["total_steps"])
print("base_normal_fraction", base_node["train"]["normal_fraction"])
diffs = []


def walk(x, y, p):
    if type(x) is not type(y):
        diffs.append(p)
        return
    if isinstance(x, dict):
        for k in x:
            walk(x[k], y[k], p + "." + k)
    elif isinstance(x, list):
        for i, (u, v) in enumerate(zip(x, y)):
            walk(u, v, p + f"[{i}]")
    elif x != y:
        diffs.append((p, x, y))


walk(base, recipe, "")
print("recipe_diffs", diffs)
