"""
run_robomme_eval.py

RoboMME evaluation client that queries an OpenVLA-OFT HTTP server.
Adapts the MME-VLA-Suite evaluation loop to use HTTP POST /act instead of WebSocket.

Usage:
  1. Start the VLA server:
     python vla-scripts/deploy.py --pretrained_checkpoint <CKPT> --unnorm_key robomme ...

  2. Run this evaluation client (in a separate terminal / conda env with robomme installed):
     python experiments/robot/robomme/run_robomme_eval.py \
       --host 0.0.0.0 --port 8777 \
       --use_oracle True --subgoal_type simple_subgoal \
       --save_dir runs/robomme_eval
"""

import dataclasses
import json
import os
import shutil
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from env_runner import EnvRunner
from subgoal_predictor import SubgoalPredictorBase, build_subgoal_predictor
from utils import (
    SUBGOAL_TYPES,
    TASK_NAME_LIST,
    TASK_WITH_VIDEO_DEMO,
    EpisodeState,
    RolloutRecorder,
    check_args,
)

# --- HTTP client ---
import json_numpy  # noqa: E402

json_numpy.patch()

import requests  # noqa: E402


# NOTE: `json_numpy.patch()` patches `json.dumps` module-level, but `requests` ignores
# that (it calls its vendored JSON encoder for `json=<payload>`). Pre-serialize with
# `json_numpy.dumps(...)` and pass as raw body via `data=` + explicit content-type.
_JSON_HEADERS = {"Content-Type": "application/json"}


def _post_with_numpy(url: str, payload: dict):
    return requests.post(url, data=json_numpy.dumps(payload), headers=_JSON_HEADERS)


def get_action_from_server(observation: dict, server_endpoint: str) -> list:
    """Send observation to OpenVLA-OFT HTTP server, return action chunk.

    Server-side `json_numpy.patch()` encodes numpy arrays as dicts with a
    `__numpy__` key; `response.json()` (stdlib) leaves them as dicts, so
    decode with `json_numpy.loads` to recover numpy arrays.
    """
    response = _post_with_numpy(server_endpoint, observation)
    return json_numpy.loads(response.text)


# --- Observation formatting ---


def format_instruction(task_goal: str, subgoal: Optional[str]) -> str:
    """Format instruction for OpenVLA-OFT, matching training-time prompt construction.

    During training (robomme_dataset.py), subgoals are prepended as:
        "Current subgoal: {subgoal}. Task: {task_desc}"
    The server then wraps this into:
        "In: What action should the robot take to {instruction}?\nOut:"
    """
    instruction = task_goal.lower()
    if subgoal is not None:
        instruction = f"Task: {instruction}\nCurrent subgoal: {subgoal}"
    return instruction


def build_observation_payload(
    img: np.ndarray,
    wrist_img: np.ndarray,
    robot_state: np.ndarray,
    task_goal: str,
    subgoal: Optional[str],
) -> dict:
    """Convert RoboMME observation to OpenVLA-OFT HTTP server format."""
    return {
        "full_image": img,
        "wrist_image": wrist_img,
        "state": robot_state,
        "instruction": format_instruction(task_goal, subgoal),
    }


# --- Config ---


@dataclasses.dataclass
class RoboMMEEvalConfig:
    # Server connection
    host: str = "0.0.0.0"
    port: int = 8777

    # Evaluation
    num_open_loop_steps: int = 16
    max_steps: int = 1300
    save_dir: str = "runs/robomme_eval"
    overwrite: bool = False

    # Policy info (for save dir naming)
    policy_name: str = "openvla_oft"
    model_seed: int = 42
    model_ckpt_id: int = 0

    # Task control
    re_eval_tasks: str = ""
    only_tasks: str = ""
    exclude_tasks: str = ""

    # Subgoal predictor (same flags as MME-VLA eval.py)
    use_oracle: bool = False
    use_qwenvl: bool = False
    use_memer: bool = False
    use_gemini: bool = False
    subgoal_type: Optional[str] = None
    gemini_model_name: str = "gemini-2.5-pro"
    qwenvl_simpleSG_adapter_path: str = "/home/daiyp/MME-VLA-Suite/runs/ckpts/vlm_subgoal_predictor/qwenvl/simple_subgoal/checkpoint-1400"
    qwenvl_groundSG_adapter_path: str = "/home/daiyp/MME-VLA-Suite/runs/ckpts/vlm_subgoal_predictor/qwenvl/grounded_subgoal/checkpoint-1200"
    memer_adapter_path: str = "/home/daiyp/MME-VLA-Suite/runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300"
    subgoal_keep_period: int = 1

    # Compatibility fields expected by MME-VLA subgoal_predictor / check_args
    obs_horizon: int = 16
    use_history: bool = False  # Not supported via HTTP (stateless server)


# --- Evaluator ---


class EpisodeEvaluator:
    def __init__(self, cfg: RoboMMEEvalConfig, save_dir: Path):
        self.cfg = cfg
        self.save_dir = save_dir
        self.server_endpoint = f"http://{cfg.host}:{cfg.port}/act"
        self.reset_endpoint = f"http://{cfg.host}:{cfg.port}/reset"

    def eval_each_episode(
        self,
        env_runner: EnvRunner,
        subgoal_predictor: SubgoalPredictorBase,
        video_save_dir: Path,
    ) -> str:
        epstate = EpisodeState()
        task_goal, recorder = self._init_episode(env_runner, epstate, video_save_dir)
        subgoal_predictor.start_episode(epstate, env_runner)

        img, wrist_img, robot_state = epstate.get_current_obs()
        success_flag = "unknown"
        subgoal = None
        last_subgoal = None

        while True:
            subgoal_predictor.step(epstate)

            if not epstate.action_plan:
                # Get subgoal
                if epstate.count % self.cfg.subgoal_keep_period == 0 or last_subgoal is None:
                    subgoal, has_api_error = subgoal_predictor.get_subgoal(
                        epstate.count, subgoal, last_subgoal
                    )
                else:
                    subgoal = last_subgoal
                    has_api_error = False

                if has_api_error:
                    break

                # Query VLA server
                action_chunk = self._get_action_chunk(img, wrist_img, robot_state, task_goal, subgoal)
                epstate.action_plan.extend(action_chunk)
                epstate.clear_buffers()
                last_subgoal = subgoal

            # Execute one action
            action = epstate.action_plan.popleft()
            obs, stop_flag, success_flag = env_runner.step(action)
            epstate.count += 1

            if epstate.count > self.cfg.max_steps:
                success_flag = "timeout"
                break

            img, wrist_img, robot_state = obs

            epstate.add_observation(img, wrist_img, robot_state)
            recorder.record(
                image=img.copy(),
                wrist_image=wrist_img.copy(),
                state=robot_state.copy(),
                action=action.copy(),
                subgoal=subgoal,
            )

            # Send frame to server memory buffer (during open-loop steps where /act is not called,
            # the buffer still needs to see every frame to match training-time behavior)
            if epstate.action_plan:
                self._add_frame_to_server(img, robot_state)

            if stop_flag:
                break

        if success_flag == "unknown":
            return "unknown"

        video_filename = (
            f"{env_runner.env_id}_ep{env_runner.episode_id}_{success_flag}_{task_goal}_{env_runner.difficulty}.mp4"
        )
        recorder.save_video(video_filename)

        subgoal_predictor.end_episode(epstate, success_flag)
        return success_flag

    def _add_frame_to_server(self, image: np.ndarray, state: np.ndarray):
        """Send a single frame to the server's memory buffer (no inference)."""
        add_frame_endpoint = f"http://{self.cfg.host}:{self.cfg.port}/add_frame"
        try:
            _post_with_numpy(add_frame_endpoint, {"full_image": image, "state": state})
        except Exception:
            pass  # Non-critical; buffer will still work with fewer frames

    def _reset_server_memory(self, images=None, states=None):
        """Reset the server's memory buffer, optionally seeding with video demo frames."""
        payload = {}
        if images is not None:
            payload["images"] = [np.array(img) for img in images]
            payload["states"] = [np.array(s, dtype=np.float32) for s in (states or [])]
        try:
            _post_with_numpy(self.reset_endpoint, payload)
            print(f"[robomme] Server memory reset (seeded {len(images or [])} frames)")
        except Exception as e:
            print(f"[robomme] Warning: failed to reset server memory: {e}")

    def _init_episode(
        self,
        env_runner: EnvRunner,
        epstate: EpisodeState,
        video_save_dir: Path,
    ) -> Tuple[str, RolloutRecorder]:
        pre_traj = env_runner.get_init_obs()
        task_goal = pre_traj["task_goal"]

        recorder = RolloutRecorder(video_save_dir, task_goal, fps=30)

        print(f"task_goal: {task_goal}")

        epstate.image_buffer.extend(pre_traj["images"])
        epstate.wrist_image_buffer.extend(pre_traj["wrist_images"])
        epstate.state_buffer.extend(pre_traj["states"])

        for i in range(len(pre_traj["images"])):
            recorder.record(
                image=pre_traj["images"][i].copy(),
                wrist_image=pre_traj["wrist_images"][i].copy(),
                state=pre_traj["states"][i].copy(),
                is_video_demo=env_runner.env_id in TASK_WITH_VIDEO_DEMO and i < len(pre_traj["images"]) - 1,
                subgoal=None if self.cfg.subgoal_type is None else "[initializing...]",
            )

        # Reset server memory and seed with pre-trajectory (video demo) frames
        self._reset_server_memory(pre_traj["images"], pre_traj["states"])

        epstate.exec_start_idx = len(epstate.image_buffer) - 1
        print(f"exec_start_idx: {epstate.exec_start_idx}")
        return task_goal, recorder

    def _get_action_chunk(
        self,
        img: np.ndarray,
        wrist_img: np.ndarray,
        robot_state: np.ndarray,
        task_goal: str,
        subgoal: Optional[str],
    ) -> list:
        """Query VLA HTTP server and return action chunk."""
        observation = build_observation_payload(img, wrist_img, robot_state, task_goal, subgoal)
        action_chunk = get_action_from_server(observation, self.server_endpoint)

        # Server returns list of actions; truncate to open-loop horizon
        if isinstance(action_chunk, dict):
            # Handle dict response (e.g. {"action_chunk": [...]})
            for key in ("action_chunk", "actions"):
                if key in action_chunk:
                    action_chunk = action_chunk[key]
                    break

        actions = [np.array(a, dtype=np.float32) for a in action_chunk[: self.cfg.num_open_loop_steps]]
        return actions


# --- Save directory & logging (mirrors MME-VLA eval.py) ---


def setup_save_directory(cfg: RoboMMEEvalConfig) -> Path:
    save_dir = Path(cfg.save_dir) / cfg.policy_name / f"ckpt{cfg.model_ckpt_id}" / f"seed{cfg.model_seed}"

    if cfg.subgoal_type in SUBGOAL_TYPES:
        if cfg.use_gemini:
            save_dir = save_dir / "gemini"
        elif cfg.use_qwenvl:
            save_dir = save_dir / "qwenvl"
        elif cfg.use_memer:
            save_dir = save_dir / "memer"
        else:
            save_dir = save_dir / "oracle"

    if save_dir.exists():
        if cfg.overwrite:
            shutil.rmtree(save_dir)
            print(f"Overwriting evaluation at {save_dir}")
        else:
            print("Resuming evaluation")

    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def setup_log_dict(save_dir: Path, cfg: RoboMMEEvalConfig) -> dict:
    if os.path.exists(save_dir / "progress.json"):
        with open(save_dir / "progress.json", "r") as f:
            log_dict = json.load(f)
    elif os.path.exists(save_dir / "log.json"):
        with open(save_dir / "log.json", "r") as f:
            log_dict = json.load(f)
        log_dict.pop("success_rate", None)
        log_dict.pop("total_success_rate", None)
    else:
        log_dict = {}

    # Remove error entries so they get re-evaluated
    for task_name in log_dict:
        error_keys = [k for k, v in log_dict[task_name].items() if v == "error"]
        for k in error_keys:
            log_dict[task_name].pop(k)

    if cfg.re_eval_tasks:
        for task_name in cfg.re_eval_tasks.split(","):
            if task_name in log_dict:
                del log_dict[task_name]

    with open(save_dir / "progress.json", "w") as f:
        json.dump(log_dict, f, indent=2)

    return log_dict


# --- Main evaluation loop ---


def evaluate(cfg: RoboMMEEvalConfig):
    check_args(cfg)

    save_dir = setup_save_directory(cfg)
    video_save_dir = save_dir / "videos"

    log_dict = setup_log_dict(save_dir, cfg)

    if cfg.only_tasks:
        task_names = cfg.only_tasks.split(",")
    else:
        task_names = TASK_NAME_LIST

    if cfg.exclude_tasks:
        exclude = cfg.exclude_tasks.split(",")
        task_names = [t for t in task_names if t not in exclude]
        for task in exclude:
            log_dict[task] = {str(i): False for i in range(50)}

    subgoal_predictor = build_subgoal_predictor(cfg, save_dir)
    evaluator = EpisodeEvaluator(cfg, save_dir)

    while not os.path.exists(save_dir / "log.json"):
        for task_name in task_names:
            if task_name not in log_dict:
                log_dict[task_name] = {}

            env_runner = EnvRunner(task_name, video_save_dir, max_steps=cfg.max_steps)
            num_episodes = env_runner.num_episodes

            success_flag = "unknown"

            for episode_id in range(num_episodes):
                if str(episode_id) in log_dict[task_name]:
                    print(f"[robomme] episode {episode_id} already evaluated, skipping...")
                    continue

                env_runner.make_env(episode_id)
                print(f"\n[robomme] env for task {task_name} episode {episode_id} setup finished")

                try:
                    success_flag = evaluator.eval_each_episode(env_runner, subgoal_predictor, video_save_dir)
                    if success_flag == "unknown":
                        log_dict[task_name][episode_id] = "error"
                    else:
                        log_dict[task_name][episode_id] = success_flag == "success"
                except Exception as e:
                    print(f"Error evaluating episode {episode_id} for task {task_name}: {e}")
                    log_dict[task_name][episode_id] = "error"

                env_runner.close_env()
                with open(save_dir / "progress.json", "w") as f:
                    json.dump(log_dict, f, indent=2)

                if success_flag == "unknown":
                    print("API calling error, aborting...")
                    return

            del env_runner
            time.sleep(1)

        # Compute final results
        try:
            final_results = {}
            final_results["success_rate"] = {
                task_name: sum(log_dict[task_name].values()) / len(log_dict[task_name].values())
                for task_name in log_dict.keys()
            }
            final_results["total_success_rate"] = sum(final_results["success_rate"].values()) / len(
                final_results["success_rate"].values()
            )
            with open(save_dir / "log.json", "w") as f:
                json.dump(final_results, f, indent=2)

            print("\n=== Final Results ===")
            for task_name, sr in final_results["success_rate"].items():
                print(f"  {task_name}: {sr:.2%}")
            print(f"  Total: {final_results['total_success_rate']:.2%}")

        except Exception as e:
            print(f"Error saving final results: {e}")
            time.sleep(1)


if __name__ == "__main__":
    import tyro

    tyro.cli(evaluate)
