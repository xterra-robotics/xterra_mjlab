# Model card — SvanM2 flat velocity policy (mjlab)

A velocity-tracking policy for the SvanM2 quadruped (**M2.4 metal** revision) on
flat terrain, shipped under `checkpoints/svanm2_flat/`. The policy for the
previous SvanM2 model remains on the `master` branch.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-Flat-SvanM2` (flat-terrain velocity tracking).
- **Robot:** SvanM2 M2.4 quadruped, 12 DoF (FL/FR/RL/RR × hip/thigh/calf),
  13.07 kg including the fixed head, lidar and camera.
- **Algorithm:** rsl_rl PPO (rsl-rl-lib 5.x) via mjlab's `VelocityOnPolicyRunner`;
  actor/critic MLP `[512, 256, 128]`, ELU, adaptive-KL LR schedule.
- **Control:** joint-position targets at 50 Hz, per-joint action scale
  (0.25·effort/kp), parallel-mechanism actuator (kp = 20, kd = 0.7, per-stage
  gear 8/8/16, thigh→calf belt coupling 0.5, joint-side effort limits 12 N·m
  hip/thigh, 24 N·m calf).

## Interfaces

- **Policy observation:** a **6-frame history** (term-major) of the per-frame
  layout — velocity command (3) + base angular velocity (3) + projected gravity
  (3) + joint positions (12) + joint velocities (12) + last action (12) =
  45/frame × 6 = **270 dims**.
- **Action:** 12 joint-position targets (leg order FL, FR, RL, RR; within leg
  hip, thigh, calf). Raw actions are **clipped to ±10** before scaling and before
  they enter the last-action observation. The ONNX graph does not include this
  clip, so the deployment runtime must apply it.
- **Critic observation:** proprioception + true base linear velocity + foot
  contact/air-time features (privileged, no history).
- **ONNX metadata note:** `joint_stiffness` / `joint_damping` read 1.0 / 0.0
  because mjlab's exporter reads the MJCF motor gain, not the custom actuator.
  The real gains are kp 20 / kd 0.7 (above). `default_joint_pos` and
  `action_scale` in the metadata are correct.

## Training

- **Command:** `python scripts/train.py xTerra-Mjlab-Velocity-Flat-SvanM2
  --env.scene.num-envs 4096 --agent.seed 42`
- **Environments:** 4096. **Iterations:** 3000. **Seed:** 42.
  **Action clip:** ±10 (`clip_actions` in `rl_cfg.py`).
- **Final mean reward:** 158.6; maximum value loss over the run 0.41.
- **Wall time:** 49 min 50 s.
- **Stack:** mjlab 1.5.2, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.2, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.7.0 (CUDA 12.8), Python 3.11.
- **Hardware:** 1× NVIDIA RTX PRO 4500 Blackwell (32 GB).

## Artifacts (`checkpoints/svanm2_flat/`)

| File | Purpose | SHA256 |
|------|---------|--------|
| `svanm2_flat.pt` | rsl_rl checkpoint, iteration 2999 (`play.py --checkpoint-file`) | `314c974e443902cfd74fdeb116f940e304a2fe0a6225f2bb6ac501646f646cf6` |
| `policy.onnx` | ONNX actor, 270→12 (deployment) | `4392a1e01a883711b085cf2f4cb0b310fdfcd3c96b88d2843eff610099f6087b` |

## Evaluation

Rollout in the mjlab play environment with one robot, 4 s per command, mean of
the last 2 s (nominal stance height 0.33 m). No resets during the rollout.

| Command | Measured | Height (m) | Stable |
|---------|----------|-----------|--------|
| stand (0, 0, 0)       | vx −0.00, vy −0.00, ωz −0.01 | 0.32 | yes |
| forward vx +1.0       | vx +0.97                     | 0.32 | yes |
| backward vx −1.0      | vx −0.98                     | 0.32 | yes |
| strafe left vy +0.6   | vy +0.55                     | 0.32 | yes |
| strafe right vy −0.6  | vy −0.55                     | 0.33 | yes |
| turn left ωz +0.6     | ωz +0.46                     | 0.32 | yes |
| turn right ωz −0.6    | ωz −0.54                     | 0.32 | yes |
| fwd + turn (1.0, 0.4) | vx 0.96, ωz 0.37             | 0.32 | yes |

With domain randomization off, no joint reaches its torque limit or its position
limit during stand, forward, backward or turn-right commands.

## Known limitations

- **Flat terrain only** — no rough/stairs.
- **Angular undershoot** — left-turn commands settle around 75% of target;
  strafe settles around 90%.
- **Not hardware-validated** — simulation only.

## Provenance & license

- Config and code: this repository (Apache-2.0, © xTerra Robotics).
- Robot description (MJCF/URDF/STL): xTerra Robotics (Apache-2.0, see `NOTICE`).
