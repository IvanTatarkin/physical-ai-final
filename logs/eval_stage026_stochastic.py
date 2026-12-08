"""One ordinary-reset eval of stage_026 with training's stochastic SDE actions.

Does not train and does not overwrite an existing result.
"""

import json
import sys
from pathlib import Path

ROOT = Path("/mnt/c/Dev/ap-physicalai-final-main")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from physical_ai.evaluate import evaluate, save_result
from physical_ai.rl import load_rl, sha256

CHECKPOINT = ROOT / "runs/ppo/stage_026/last.zip"
OUT = ROOT / "runs/ur5e/cup_plate/rl_eval_stage026_stochastic.json"
EXPECTED = "2412ad51e252e58f0b139776c4952fb6e14882c103dde86bab6e320c4e83932c"


def main():
    if OUT.exists() or OUT.with_suffix(".csv").exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    digest = sha256(CHECKPOINT)
    if digest != EXPECTED:
        raise SystemExit(f"sha256 mismatch: {digest}")
    model, meta = load_rl(CHECKPOINT, "ur5e", "cup_plate")
    if meta["sha256"] != EXPECTED:
        raise SystemExit(f"sidecar sha256 mismatch: {meta['sha256']}")
    use_sde = bool(model.use_sde)
    policy_use_sde = bool(model.policy.use_sde)
    if use_sde != policy_use_sde:
        raise SystemExit(f"use_sde mismatch: model={use_sde} policy={policy_use_sde}")
    sde_sample_freq = int(model.sde_sample_freq)
    predict_deterministic = False
    model.policy.set_training_mode(False)
    torch.manual_seed(0)
    print(
        json.dumps(
            {
                "use_sde": use_sde,
                "policy_use_sde": policy_use_sde,
                "sde_sample_freq": sde_sample_freq,
                "predict_deterministic": predict_deterministic,
                "squash_output": bool(model.policy.squash_output),
            }
        ),
        flush=True,
    )

    class Sampler:
        def __init__(self):
            self.step = 0

        def reset(self):
            self.step = 0
            if use_sde:
                model.policy.reset_noise(1)

        def __call__(self, obs):
            # Same schedule as OnPolicyAlgorithm.collect_rollouts.
            if use_sde and sde_sample_freq > 0 and self.step % sde_sample_freq == 0:
                model.policy.reset_noise(1)
            obs_tensor, _ = model.policy.obs_to_tensor(obs)
            with torch.no_grad():
                actions, _, _ = model.policy(
                    obs_tensor, deterministic=predict_deterministic
                )
            actions = actions.cpu().numpy()
            if model.policy.squash_output:
                actions = model.policy.unscale_action(actions)
            else:
                actions = np.clip(
                    actions, model.action_space.low, model.action_space.high
                )
            self.step += 1
            return np.asarray(actions, dtype=np.float64).reshape(-1)

    result = evaluate(
        "ur5e",
        "cup_plate",
        Sampler(),
        "state",
        range(50000, 50050),
        None,
        1000,
        None,
    )
    result["checkpoint"] = "runs/ppo/stage_026/last.zip"
    result["kind"] = "rl"
    result["checkpoint_sha256"] = digest
    result["use_sde"] = use_sde
    result["predict_deterministic"] = predict_deterministic
    result["sde_sample_freq"] = sde_sample_freq
    rewards = [row["reward"] for row in result["episodes"]]
    timeouts = sum(row["failure"] == "timeout" for row in result["episodes"])
    result["timeouts"] = timeouts
    result["reward_min"] = min(rewards)
    result["reward_max"] = max(rewards)
    save_result(result, OUT)
    print(
        json.dumps(
            {
                "successes": result["successes"],
                "n": result["n"],
                "success_rate": result["success_rate"],
                "timeouts": timeouts,
                "reward_min": result["reward_min"],
                "reward_max": result["reward_max"],
                "use_sde": use_sde,
                "predict_deterministic": predict_deterministic,
                "out": str(OUT),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
