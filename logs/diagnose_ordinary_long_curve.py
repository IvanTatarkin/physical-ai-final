import csv
from pathlib import Path

path = Path("/mnt/c/Dev/ap-physicalai-final-main/runs/ppo_ordinary_long/stage_027/progress.csv")
with open(path, newline="") as f:
    rows = list(csv.DictReader(f))
print("row iter time success ep_len ep_rew timesteps")
for i, r in enumerate(rows, start=1):
    if i in (1, 5, 10, 13, 14, 15, 20, 40, 66) or float(r["rollout/success_rate"]) > 0:
        print(
            i,
            r["time/iterations"],
            r["time/time_elapsed"],
            r["rollout/success_rate"],
            r["rollout/ep_len_mean"],
            r["rollout/ep_rew_mean"],
            r["time/total_timesteps"],
        )
after = rows[13:]
print("rows_from_14", len(after))
print("success_after_13_max", max(float(r["rollout/success_rate"]) for r in after))
print("ep_len_after_13_min", min(float(r["rollout/ep_len_mean"]) for r in after))
print("ep_len_after_13_max", max(float(r["rollout/ep_len_mean"]) for r in after))
print("ep_rew_after_13_min", min(float(r["rollout/ep_rew_mean"]) for r in after))
print("ep_rew_after_13_max", max(float(r["rollout/ep_rew_mean"]) for r in after))
