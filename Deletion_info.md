# Deletion info

Cleanup on 2026-11-29 to free disk space. The code, configs, docs, logs and eval traces were kept.

## Deleted: published on Hugging Face (all confirmed live on 2026-11-29)

| Local path | Hugging Face copy |
|---|---|
| `datasets/cathlab_fr3_instruments_v1` | `aravindsuresh16/cathlab_fr3_instruments_v1` (dataset) |
| `datasets/cathlab_fr3_newton_v1` | `aravindsuresh16/cathlab_fr3_newton_v1` (dataset) |
| `datasets/handover_mujoco_scripted_v1` | `aravindsuresh16/cathlab_handover_mujoco_v1` (dataset) |
| `datasets/cathlab_fr3_instruments_v2_5` | `aravindsuresh16/cathlab_fr3_instruments_v2_5` (dataset) |
| `outputs/smolvla_newton_v1_16k` | `aravindsuresh16/smolvla_cathlab_fr3_newton_v1` (model) |
| `outputs/smolvla_v2_5` | `aravindsuresh16/smolvla_cathlab_fr3_instruments_v2_5` (model) |

To get a copy back: `huggingface-cli download <repo> --repo-type dataset --local-dir datasets/<name>` (drop `--repo-type dataset` for models).

## Deleted: not published (cannot be recovered)

- `outputs/smolvla_instruments_v1`: v2 SmolVLA checkpoints (scored 0/48). Results are in `docs/V2_RESULTS.md`.

Kept on purpose: `datasets/cathlab_fr3_newton_near_s3` (unpublished).

## Deleted: virtual environments

- `.venv`: robosuite 1.5.2 + robosuite_models, mujoco pinned to 3.3.7 (robosuite breaks with mujoco 3.16)
- `.venv-newton`: Newton 1.6.0 (MuJoCo-Warp)
- `.venv-eval`: Newton + LeRobot + ultralytics, used for evaluation

Rebuild them from the install steps in the README if the project is resumed. The venv activate script unset `PYTHONPATH`, because `~/.bashrc` leaks ROS Jazzy into Python environments. Recreate that when you rebuild.
