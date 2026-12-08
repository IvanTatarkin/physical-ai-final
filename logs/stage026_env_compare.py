"""Frozen stage_026 policy, ten episodes in each env. No learning."""

import json
import sys
from pathlib import Path

ROOT = Path("/mnt/c/Dev/ap-physicalai-final-main")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from physical_ai.curriculum import CurriculumEnv
from physical_ai.env import ManipulationEnv
from physical_ai.rl import load_rl, sha256

CHECKPOINT = ROOT / "runs/ppo/stage_026/last.zip"
OUT = ROOT / "logs/stage026_env_compare.txt"
EXPECTED = "2412ad51e252e58f0b139776c4952fb6e14882c103dde86bab6e320c4e83932c"
BANK = ROOT / "assets/reset_states/ur5e_cup_plate_source_df07fc965843"


def positions(env):
    name = env.object_names[0]
    cup = np.asarray(env.data.body(name).xpos, dtype=np.float64).copy()
    goal = np.asarray(env.goals[0], dtype=np.float64).copy()
    return {
        "object": name,
        "cup_xpos": cup,
        "goal": goal,
        "distance": float(np.linalg.norm(cup - goal)),
    }


def rollout(env, act, max_steps):
    obs, info = env.reset() if not isinstance(act, dict) else None
    return obs, info


class Stochastic:
    def __init__(self, model):
        self.model = model
        self.step = 0
        self.freq = int(model.sde_sample_freq)
        self.model.policy.set_training_mode(False)
        if self.model.use_sde:
            self.model.policy.reset_noise(1)

    def __call__(self, obs):
        if self.model.use_sde and self.freq > 0 and self.step % self.freq == 0:
            self.model.policy.reset_noise(1)
        obs_tensor, _ = self.model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            actions, _, _ = self.model.policy(obs_tensor, deterministic=False)
        actions = actions.cpu().numpy()
        if self.model.policy.squash_output:
            actions = self.model.policy.unscale_action(actions)
        else:
            actions = np.clip(
                actions, self.model.action_space.low, self.model.action_space.high
            )
        self.step += 1
        return np.asarray(actions, dtype=np.float64).reshape(-1)


def episode(env, obs, act, max_steps):
    info = {"is_success": False, "failure": ""}
    steps = 0
    for steps in range(1, max_steps + 1):
        obs, _, done, truncated, info = env.step(act(obs))
        if done or truncated:
            break
    return steps, bool(info["is_success"]), info.get("failure", "")


def main():
    digest = sha256(CHECKPOINT)
    if digest != EXPECTED:
        raise SystemExit(f"sha256 mismatch: {digest}")
    model, meta = load_rl(CHECKPOINT, "ur5e", "cup_plate")
    if meta["sha256"] != EXPECTED or bool(model.use_sde) is not True:
        raise SystemExit("loaded model does not match the expected checkpoint")
    torch.manual_seed(0)

    lines = []

    def add(text=""):
        lines.append(text)

    add(f"checkpoint: {CHECKPOINT}")
    add(f"sha256: {digest}")
    add(f"use_sde: {bool(model.use_sde)}")
    add(f"sde_sample_freq: {int(model.sde_sample_freq)}")
    add("no learn(); weights frozen")
    add("")
    add("A constructor CurriculumEnv:")
    add("  robot=ur5e task=cup_plate parameters={} reward_stage=place")
    add("  max_steps=400 phase=30 normal_fraction=1.0 phase_window=0")
    add(f"  state_bank={BANK}")
    add("  seed: first reset(seed=0), later resets continue that RNG")
    add("  actions: policy.forward(deterministic=False), reset_noise every sde_sample_freq")
    add("B constructor ManipulationEnv, as evaluate():")
    add("  robot=ur5e task=cup_plate parameters=None reward_stage=place")
    add("  max_steps=1000 observation=state")
    add("  seeds 50000-50009")
    add("  actions: predict(deterministic=True)")
    add("")
    add("fields that differ:")
    add("  phase: A phase=30; B has no phase")
    add("  horizon: A max_steps=400; B max_steps=1000")
    add("  spawn: A state_bank, normal_fraction=1.0, phase_window=0; B has no bank")
    add("  reward: both reward_stage=place")
    add("")

    stochastic = Stochastic(model)
    a_rows = []
    with CurriculumEnv(
        "ur5e",
        "cup_plate",
        parameters={},
        reward_stage="place",
        max_steps=400,
        state_bank=str(BANK),
        phase=30,
        normal_fraction=1.0,
        phase_window=0,
    ) as env:
        for i in range(10):
            obs, info = env.reset(seed=0) if i == 0 else env.reset()
            snap = positions(env)
            steps, success, failure = episode(env, obs, stochastic, 400)
            a_rows.append((success, steps, snap, failure, sorted(info.keys())))
            add(
                "A episode {i}: success={s} steps={n} distance={d:.6f} "
                "cup_xpos={c} goal={g} reset_info_keys={k} failure={f}".format(
                    i=i,
                    s=int(success),
                    n=steps,
                    d=snap["distance"],
                    c=np.array2string(snap["cup_xpos"], precision=6),
                    g=np.array2string(snap["goal"], precision=6),
                    k=sorted(info.keys()),
                    f=failure,
                )
            )

    b_rows = []

    def deterministic(obs):
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float64).reshape(-1)

    with ManipulationEnv(
        "ur5e", "cup_plate", parameters=None, max_steps=1000
    ) as env:
        for seed in range(50000, 50010):
            obs, info = env.reset(seed=seed)
            snap = positions(env)
            steps, success, failure = episode(env, obs, deterministic, 1000)
            b_rows.append((success, steps, snap, failure, sorted(info.keys())))
            add(
                "B episode seed={seed}: success={s} steps={n} distance={d:.6f} "
                "cup_xpos={c} goal={g} reset_info_keys={k} failure={f}".format(
                    seed=seed,
                    s=int(success),
                    n=steps,
                    d=snap["distance"],
                    c=np.array2string(snap["cup_xpos"], precision=6),
                    g=np.array2string(snap["goal"], precision=6),
                    k=sorted(info.keys()),
                    f=failure,
                )
            )

    def summarize(tag, rows):
        successes = sum(r[0] for r in rows)
        mean_len = float(np.mean([r[1] for r in rows]))
        mean_dist = float(np.mean([r[2]["distance"] for r in rows]))
        mean_cup = np.mean([r[2]["cup_xpos"] for r in rows], axis=0)
        mean_goal = np.mean([r[2]["goal"] for r in rows], axis=0)
        add("")
        add(f"{tag} successes: {successes}/10")
        add(f"{tag} mean_episode_length: {mean_len:.4f}")
        add(f"{tag} mean_initial_distance: {mean_dist:.6f}")
        add(f"{tag} mean_cup_xpos: {np.array2string(mean_cup, precision=6)}")
        add(f"{tag} mean_goal: {np.array2string(mean_goal, precision=6)}")
        return successes, mean_len, mean_dist

    a_s, a_len, a_dist = summarize("A", a_rows)
    b_s, b_len, b_dist = summarize("B", b_rows)
    add("")
    add(
        "initial distance A minus B: {delta:.6f}".format(delta=a_dist - b_dist)
    )
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
