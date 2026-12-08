import json
from pathlib import Path

data = json.loads(
    Path("/mnt/c/Dev/ap-physicalai-final-main/runs/ur5e/cup_plate/rl_eval_stage026.json").read_text()
)
eps = data["episodes"]
steps = [e["steps"] for e in eps]
rewards = [e["reward"] for e in eps]
failures = {}
for e in eps:
    failures[e["failure"]] = failures.get(e["failure"], 0) + 1
print("n", len(eps))
print("successes", sum(bool(e["success"]) for e in eps))
print("steps_min", min(steps), "steps_max", max(steps))
print("failure_counts", failures)
print("reward_min", min(rewards), "reward_max", max(rewards))
print("keys", sorted(data.keys()))
print("episode_keys", sorted(eps[0].keys()))
