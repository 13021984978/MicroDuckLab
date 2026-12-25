"""Duck lab: run many policies side by side and stream poses to the web viewer.

    uv run duck-lab --checkpoints runs/first-gait ../microduck/policies/alpha_walking.onnx

Each argument becomes one live duck: a .onnx file, a run dir (uses policy.onnx,
exporting it on the fly if the run finished without one), or with --checkpoints
a run's checkpoints/*.zip lined up oldest→newest.

HTTP (default 127.0.0.1:8788):
  GET  /scene       visual geometry pulled from the compiled MuJoCo model
                    (the jenga-stacker extract_visual_scene trick)
  GET  /policies    everything assignable: shipped Pollen policies, local runs,
                    checkpoints — for the viewer's drag-and-drop palette. Runs
                    carry `trick` (the recipe they practised, see run_trick);
                    `tricks` names those ids and `robots` lists the bodies
  DELETE /runs/{name}  permanently delete a training run's directory (policy,
                    checkpoints, progress log). `?chain=true` treats {name} as
                    a curriculum-chain prefix and deletes every stage of it in
                    one go. Refused (409) for any run of the job that is
                    training right now. Shipped Pollen policies are not
                    deletable — they are not ours to delete.
  GET  /behaviors   the teachable-behavior library (cards for the teach panel)
  POST /teach       {"text": "stand on one leg"} → match a behavior and start a
                    local training run (subprocess); progress streams in frames.
                    A behavior with a curriculum trains as a CHAIN of stage
                    runs (…-s1, -s2, …), each fine-tuning from the previous
                    under its own env knobs — orchestrated here, narrated in
                    the frames. Optional: "weights": {termKey: float}
                    reward-weight overrides (sliders), "stageWeights":
                    {"<1-based stage>": {termKey: float}} per-stage overrides
                    layered over weights (stage wins per key), "startStage":
                    N (1-based) to begin the chain at stage N — earlier
                    stages are skipped and stage N warm-starts from the
                    newest existing …-s{N-1} run (refused with a message when
                    none exists), "initFrom": "<run name>" to fine-tune an
                    existing run's policy under the (possibly edited) recipe
                    — that stays a SINGLE run, using the final stage's env
                    knobs, and its weights MERGE over what that run trained
                    under (its behavior.json), so a one-slider edit can't
                    silently reset the rest of the recipe, "steps": N the TOTAL practice budget for the whole
                    job (the panel's "how long should it practice?" control) —
                    a staged chain splits it across its stages in PROPORTION
                    to their declared steps (split_step_budget), so the
                    curriculum keeps its shape instead of the number silently
                    meaning "per stage", "stageSteps": {"<1-based stage>": N}
                    explicit per-stage budgets laid over that split. Both are
                    sticky per behavior, like the weights.
  POST /teach/load  {"policy": "run:<name>"} seat a FINISHED run in the teach
                    panel without training anything: its recipe card/sliders
                    stream in "done" state so ✨ fine-tune targets that run.
                    Accepts palette ids ("run:…", "ckpt:…@Nk") or bare run
                    names; refused while a job is actively training.
  POST /teach/weights  {"stageWeights": {...}} live edit on the active chain:
                    future stages record; a changed ACTIVE stage warm-restarts
  POST /teach/stop  stop the active training run/chain (final policy still saved)

Keyframe animation authoring (the viewer's 🎬 animate panel — pose the robot,
key the poses, save a clip an imitation-RL reward can track):
  GET  /joints      per-joint editing metadata: JOINT_NAMES order, MJCF limits
                    (model.jnt_range), DEFAULT_POSE, and the body/axis/anchor
                    each joint drives — so the editor clamps and picks joints
                    by clicking the 3D duck without hardcoding the model
  POST /pose        {"joints": [14 rad], "rootPitch": rad?, "ground": bool?} →
                    {"bodies": [[x,y,z,qw,qx,qy,qz], …], "joints", "rootPitch"}
                    forward kinematics of an ARBITRARY authored pose, computed
                    on a dedicated scratch model (pose_scratch()) so previewing
                    never disturbs a live duck's episode. Body order matches
                    GET /scene. Joints are clamped to the MJCF limits and the
                    clamped values come back. rootPitch is the right-handed
                    rotation about the trunk's +Y axis: NEGATIVE = lean back
                    (projected gravity acquires -x in the trunk frame),
                    positive = nose-down. ~0.1 ms per call.
  GET  /clips       [{name, duration, loop, keys, modified}] newest first
  GET  /clips/{n}   one clip
  PUT  /clips/{n}   save (validates the clip contract, clamps joints to limits)
  DELETE /clips/{n} remove
Screen captures (the viewer's 🎥 record button — the browser records its
canvas with MediaRecorder and this server makes shareable files of the take):
  POST /captures?name=<duck>  raw video body (any MediaRecorder container) →
                    {name, mp4, gif, mp4Kb, gifKb, dir}: converts with
                    imageio-ffmpeg's bundled binary to captures/<slug>-<ts>.mp4
                    (h264, full resolution) + .gif (480 px palette gif), beside
                    runs/ (MICRODUCK_CAPTURES_DIR relocates it)
  GET  /captures/{file}       download one capture (Content-Disposition set)

  Clips are JSON files in clips/ beside runs/ (MICRODUCK_CLIPS_DIR relocates
  it). Format v1: {version, name, duration, loop, keys: [{t, joints[14],
  rootPitch}]} — t seconds ascending from 0, joints ABSOLUTE radians in
  JOINT_NAMES order, linear interpolation between keys.

WS /ws — ~25 Hz frames:
  {cmd, mode, stats, events,
   ducks: [{id, name, falls, step, rew, speed, cmdSpeed, bodies}],
   training: {runName, status, behavior, progress, weights, stageWeights,
              envs, helpers, restarting,
              stage: {idx, count, label, detail, start} | null} | null}
  progress carries the ACTIVE stage's fields verbatim plus overallSteps /
  overallTotal, cumulative across the stage chain (== steps/total when the
  job is a single run), and overallElapsed: wall-clock seconds since the job
  launched (spans stage handoffs and warm restarts, unlike the per-subprocess
  elapsed_s; frozen at finish, null for adopted runs)
  stats: {cpu, mem: machine-wide %, lab/trainer: {cpu, memMb} per process
          (trainer sums its SubprocVecEnv workers; null when not training),
          trainFps: training steps/s from progress.jsonl | null}
accepts:
  {"cmd": [vx, vy, wz]}                       shared drive command (held 6 s)
  {"reset": true}                             reset every duck
  {"assign": {"duck": "d2", "policy": "pollen:alpha_stand"}}   hot-swap a brain
                           optional "showcase": true (the palette's chain-level
                           "whole trick" chip): rebuild the duck's env as the
                           policy's behavior env under the FINAL curriculum
                           stage's spawn knobs, so spawns rehearse the whole
                           trick arc instead of only a standing start — a
                           no-op for policies without a curriculum behind them
  {"spawn_helper": true}   add a helper duck: another viewer of the same
                           live.onnx snapshot. {"spawn_helper": {"run": …}}
                           names WHICH live job to join; bare `true` means
                           the newest, as it did when the lab held one.
                           Helpers do NOT add trainer
                           workers — measured live-lab, 16 envs ran at
                           10.0k steps/s and 26 envs (5 helpers × +2) at
                           6.8k, because the extra processes fight the
                           lab's own sim loop.
  {"remove_duck": {"duck": "d3"}}   remove ANY duck (declutter the roster);
                           the trainee is only removable when no run is active
  {"spawn_duck": {"policy": "pollen:alpha_stand"}}   add a fresh duck running
                           optional "shove": <bodyweights> — shove the robot
                           once it is up and keep the episode running when it
                           goes down, so the recovery loop is watchable
                           (labelled "— shoved Nbw"); 1.6 floors it 9 of 12,
                           <=0.8 it survives 12 of 12
                           optional "handoff": false — stage this body with
                           the hand-over OFF while keeping the same env, so a
                           handoff can be A/B'd without also changing the
                           world it runs in (labelled "— no handoff")
                           that palette policy (cap 20 ducks); accepts the
                           same optional "showcase" flag as assign
  {"spawn_robot": {"robot": "mars"}}   add a slot for a BODY with no policy —
                           it idles (an arm holds HOME under its zero action,
                           a level-0 body holds its keyframe). The only way
                           onto the stage for a body that ships nothing to
                           assign, which is MARS and every Menagerie model.

The roster persists to lab-state.json next to runs/ (override the path with
the LAB_STATE_PATH env var) and is restored on startup, at which point the CLI
duck args are ignored — pass --fresh to delete the state file and reseed from
the CLI. Training jobs are NOT resumed across restarts (the subprocess dies
with the server): a restored trainee/helper simply keeps its last live.onnx
snapshot brain, frozen until the next /teach.

Testing knobs (env vars): TEACH_STEPS_OVERRIDE / TEACH_SNAP_OVERRIDE shrink new
jobs' total steps / snapshot interval; MICRODUCK_RUNS_DIR relocates runs/.

The frontend lives in ../duck-viewer (Next.js + react-three-fiber).
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import gzip
import hashlib

try:                                    # brotli is optional: gzip alone works
    import brotli
except ImportError:                     # 2.98 MB -> 2.12 MB is nice, not vital
    brotli = None
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import zipfile
from collections import deque
from collections.abc import Sequence
from contextlib import asynccontextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
import psutil

# Top-level on purpose: this module uses `from __future__ import annotations`,
# so FastAPI resolves handler type hints against MODULE globals — a
# function-local `WebSocket` import makes the ws param unresolvable and every
# connection is denied with HTTP 403 (cost an hour; leave these here).
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Imported AS A MODULE so /teach can hot-reload it (behaviors.reload_library /
# motion.reload_self — all-or-nothing, never bare importlib.reload): recipe edits in
# behaviors.py are picked up by the training SUBPROCESS (fresh import) but
# were invisible to this long-running server — the teach panel then showed a
# stale scorecard missing new terms (bit the user twice: head_up, head_up_pull).
from . import ai_choreo
from . import arena as arena_mod
from . import behaviors as behaviors_mod
from . import contract as C
from . import motion as motion_mod
from . import run_record
from .brain.learned import brains_dir
from .lab import robots as lab_robots
from .pose import (  # noqa: F401 — the private names are re-exports for tests
    IkTarget,
    PoseScratch,
    _convex_hull,
    _over,
    _signed_distance,
    pose_scratch,
)
from .train import RUNS_DIR
from .walk_env import MicroduckWalkEnv, shared_model_scope
from .world_server import mount_world

TICK_HZ = 50            # env control rate (real time)
SEND_EVERY = 2          # broadcast at 25 Hz
# Forward-speed readout: mean of the last SPEED_WINDOW control steps.
# 25 @ 50 Hz = 0.5 s, about one stride. Instantaneous forward speed on a
# stepping gait swings by ~100% WITHIN a stride (it peaks at push-off and
# dips through swing), so the raw number is unreadable as text; half a
# second averages the stride out while still following a policy that
# speeds up, stalls or falls over inside a second.
SPEED_WINDOW = 25
EPISODE_RESET_S = 30.0  # periodic reset so wandering ducks regroup
OVERRIDE_HOLD_S = 6.0
# How long a 遥控 command stays in force without a refresh. The page resends
# every 100 ms while a key is held, so this is purely a dead-man's switch: a
# tab that closes mid-stride stops the duck within a second instead of walking
# it into the wall until someone notices.
DRIVE_HOLD_S = 1.2
# An ARMED pad re-sends its twist every 110 ms even with no key held, so a
# silence this long means the tab is gone (closed, slept, wifi dropped) — the
# duck goes back to its own brain instead of standing frozen under a remote
# nobody can see any more. A returning pad re-arms itself on its next packet.
DRIVE_LOST_S = 10.0
# 闭环磕头的触发"按多久"：页面按住 B 时每 1 秒续一次，松手立刻发 off。
# 1.6 s 是两个续约周期的余量——一次磕（低头→贴地→抬回）在实验室里约 2 s，
# 所以松手后它会把这一下磕完再站回去，而不是磕到一半被切断。
BOW_HOLD_S = 1.6
# 一次"按住 B"最多磕多久：磕头权重站不久（实测第 16 秒自己低头、第 21 秒趴地
# 不起），超过这个秒数就自动把动作权还给站姿大脑。一次磕约 2 秒，4 秒=两下。
BOW_MAX_S = 4.0
# 仿真循环崩溃后的重启退避上限：1→2→4→…→30 秒，一直重试。课堂要求"开一天、
# 第二天还有"，所以这里没有"放弃"这一档（见 lifespan 里的 supervised_loop）。
RESTART_BACKOFF_MAX_S = 30.0
# Re-exported: it moved to `lab/robots.py` so a BODY can read it without
# importing this server (`robots/microduck.MicroduckBody.shipped_policies`,
# which used to, under a `PHASE 1B:` note). The name stays here because
# `Duck.tick` and a handful of tests address it as `viz_server.POLICIES_DIR`.
POLICIES_DIR = lab_robots.POLICIES_DIR
# Authored keyframe clips (the 🎬 animate panel), beside runs/ — same
# overridable-path convention as RUNS_DIR/LAB_STATE_PATH so tests and scratch
# servers never write into the real workspace.
CLIPS_DIR = Path(os.environ.get("MICRODUCK_CLIPS_DIR")
                 or RUNS_DIR.parent / "clips")
# 🎥 viewer screen captures (the record button), beside runs/ — the browser
# uploads whatever container MediaRecorder produced and this server converts
# it to a shareable mp4 + gif with imageio-ffmpeg's bundled binary.
CAPTURES_DIR = Path(os.environ.get("MICRODUCK_CAPTURES_DIR")
                    or RUNS_DIR.parent / "captures")
# 🤗 BYOK Hugging Face token (the viewer's ⚙ settings), beside runs/ — same
# overridable-path convention. Holds {"token", "username"}; written 0600 and
# gitignored, validated against whoami() before it is ever saved, and NEVER
# returned to the browser (only a mask + the username go back over the wire).
# This is the doorway to the real-GPU step: the Jobs API trains microduck_rl
# on HF hardware under the user's own account.
HF_TOKEN_PATH = Path(os.environ.get("MICRODUCK_HF_TOKEN_PATH")
                     or RUNS_DIR.parent / "hf-token.json")


def _hf_mask(token: str) -> str:
    return f"{token[:7]}…{token[-4:]}" if len(token) > 14 else "•••"


def load_hf_token() -> dict | None:
    """{"token", "username"} or None. Corrupt files read as absent."""
    try:
        d = json.loads(HF_TOKEN_PATH.read_text())
        return d if isinstance(d, dict) and d.get("token") else None
    except (OSError, ValueError):
        return None

# Trainer env count is FIXED at BASE_ENVS for lab-launched jobs.
#
# 32, not 16. The old 16 came from a live-lab test that seemed to invert the
# idle-machine curve (teach-run-be11cc, "26 envs", held 6.8k steps/s vs 10.0k
# at 16) — but that test was CONFOUNDED: its 26 trainer envs arrived as 5
# helper ducks × 2, so it also carried five extra 50 Hz viewer sims in this
# server. Helpers no longer resize the trainer, and an A/B with helpers-as-
# viewers only (2026-08-30, lab + browser + a competing 16-env trainer all
# live) re-agreed with the idle curve: 16 → 4.7k, 24 → 5.4k (+15%), 32 → 6.5k
# (+37%). Idle the same day: 16 → 14.3k, 24 → 15.6k, 32 → 16.5k, ~17.1k
# asymptote. Profiling says why more-than-cores wins: the parent's serial
# per-vec-step work (policy forward + 32 pipe messages) and the serial PPO
# update leave the workers ~11% busy at 16 envs — extra envs amortize the
# parent, they don't fight it. The serial-update growth the old note feared
# is handled by ppo_hparams.ppo_batch_size (minibatch grows, update stays 4
# × n_epochs optimizer steps).
#
# Helpers stay as extra VIEWERS of live.onnx; they do not resize the trainer.
# ENVS_PER_HELPER is kept at 0 so TrainingJob.scale() / payload arithmetic
# cannot quietly grow --envs if a helper spawn ever calls it again.
#: `train_behavior`'s own --envs default. 32 STAYS, and the attempt to tune it
#: down is worth recording because the micro-benchmark said the opposite of the
#: truth.
#:
#: Timed in a fresh process, best of three 256-step bursts, the Asimov get-up
#: env peaked at 24 envs (12,747 steps/s) against 32 (10,642) — a clean-looking
#: 20 % win. Run as actual training, 24 envs is ~20 % SLOWER:
#:
#: | phase | 32 envs | 24 envs |
#: |---|---|---|
#: | first 10 iterations | 9,092 | 10,383 |
#: | iterations 10-30 | 7,775 | 6,163 |
#: | iterations 30-80 | 7,302 | 5,859 |
#: | iterations 80-200 | 5,599 | 4,439 |
#: | steady state | 4,195 | 3,845 |
#:
#: A short burst measures the COLD, boosted machine — which is the only regime
#: where 24 wins (1.14x in the first ten iterations). Both configurations then
#: decay from ~9,000 to ~4,200 steps/s as sustained load heats the machine, and
#: in that regime 32 is ahead at every phase. **Benchmark throughput over
#: hundreds of iterations of a real run, never over a burst**, and compare the
#: same phase of two runs — comparing one run's first iterations against
#: another's steady state produced a confident, wrong 1.79x.
#:
#: `MICRODUCK_BASE_ENVS` overrides it for a machine with a different core count.
BASE_ENVS = int(os.environ.get("MICRODUCK_BASE_ENVS") or 32)
#: How many envs may be training across ALL jobs at once. Derived from the
#: measurement rather than typed: a 32-env job draws ~4.6 of this machine's
#: usable cores, so ~7 envs ride on a core. Budgeting to two thirds of the
#: cores leaves the 50 Hz lab loop, the viewer and the user's own work a
#: third of the machine, which is the difference between three jobs training
#: and three jobs crawling — this repo has already measured that trading
#: throughput away costs reward-per-step, not just wall-clock.
ENVS_PER_CORE = 7.0
TRAINER_CORE_SHARE = 2.0 / 3.0
#: Never fewer than this for a job: a handful of envs is not a training run —
#: eight is the shipped floor. A classroom that wants EVERY seat to hold a job
#: at once has to go below it (14 seats × 8 envs is 112 envs, which is 11 cores
#: of MuJoCo stepping); the knob is here so the trade is explicit rather than a
#: code edit. Lowering it makes each job slower per wall-clock second, not
#: cheaper in total — the compute is conserved, it is only shared differently.
MIN_JOB_ENVS = int(os.environ.get("MICRODUCK_MIN_JOB_ENVS") or 8)
#: RAM a new training job will actually need — measured, not guessed. Each job
#: forks its own Python that imports torch, so the cost is ~1.2 GB almost
#: regardless of how many envs it runs (2026-12-18: nine jobs took 10.8 GB of
#: this box's 15 GB; the tenth was OOM-killed and took the whole classroom with
#: it, because the trainer's memory is the server's memory). Refusing one job is
#: survivable; losing the server mid-lesson is not.
JOB_RAM_MB = int(os.environ.get("MICRODUCK_JOB_RAM_MB") or 1250)
#: Headroom the box keeps for itself (the 50 Hz loop, the viewer's HTTP, the
#: page cache it needs to not thrash). Raised to 2 GB after two OOM kills: the
#: free-memory reading is a floor, not a ceiling — sixteen browsers receiving
#: frames at once spike far above it for a second or two.
RAM_RESERVE_MB = int(os.environ.get("MICRODUCK_RAM_RESERVE_MB") or 1100)


def max_jobs() -> int:
    """How many trainers this box may hold at once, from its TOTAL memory.

    A floor next to the free-memory check in /teach, because that check samples
    an instant and the kill comes from a peak: eight jobs of 1.3 GB looked fine
    on the free reading right up until the ninth frame burst. Derived from the
    machine, so a bigger box raises the ceiling by itself (a 32 GB classroom
    takes fourteen, this 15 GB one takes eight).
    """
    total_mb = psutil.virtual_memory().total // (1024 * 1024)
    return max(1, int((total_mb - RAM_RESERVE_MB - 1500) // JOB_RAM_MB))

#: How many slots a new job assumes it is sharing the machine with. 1 = the old
#: behaviour (take everything left). Larger values leave room for the seats that
#: have not pressed the button yet: with 8 the first job takes 32//8 = 4 envs
#: and fourteen seats still fit in a 32-env budget.
FAIR_DIV = max(1, int(os.environ.get("MICRODUCK_FAIR_DIV") or 1))


def env_budget() -> int:
    """Total envs the machine will run at once, from ITS cores."""
    from .machine import usable_cores
    return max(BASE_ENVS,
               int(usable_cores() * TRAINER_CORE_SHARE * ENVS_PER_CORE))
ENVS_PER_HELPER = 0
RECOMMENDED_ENVS = BASE_ENVS
MAX_HELPERS = int(os.environ.get("DUCK_MAX_HELPERS", "6"))
RECOMMENDED_HELPERS = MAX_HELPERS

# Bounds on the user-chosen practice budget (the teach panel clamps to the
# same range). The floor is roughly "long enough to produce a snapshot worth
# watching"; the ceiling stops a typo — 40 instead of 4 in the millions
# field — from turning into an overnight run on someone's laptop.
MIN_STEP_BUDGET = 100_000
#: 没选过步数时，第一次开训的默认值。课堂要的是「十几分钟能看到动作变了」，
#: 配方自带的 200–300 万步是给离线长跑的；想跑长由面板里的「练习步数」改。
DEFAULT_STEP_BUDGET = 1_000_000
MAX_STEP_BUDGET = 40_000_000


def split_step_budget(declared: list[int], total: int) -> list[int]:
    """Scale a curriculum's declared per-stage budgets to a chosen TOTAL,
    keeping the stages' RATIOS (backflip's 1/2/1/1.5/1.5 stays 1/2/1/1.5/1.5).

    Reading a user's number as "this many steps per stage" instead would
    silently multiply the real cost by the stage count — exactly the surprise
    the budget control exists to remove. Largest-remainder rounding, so the
    parts sum to EXACTLY `total`: a chain whose stages don't add up to the
    number on screen is that same misreport in miniature. Every stage keeps
    at least one step, so scaling right down can't skip one entirely.
    """
    n = len(declared)
    if n == 0:
        return []
    total = max(int(total), n)
    base = sum(max(0, int(d)) for d in declared)
    exact = ([max(0, int(d)) * total / base for d in declared] if base > 0
             else [total / n] * n)
    out = [max(1, int(x)) for x in exact]
    short = total - sum(out)
    # Remainder goes to the largest fractional parts first (Hamilton).
    order = sorted(range(n), key=lambda i: exact[i] - int(exact[i]),
                   reverse=True)
    for i in range(max(short, 0)):
        out[order[i % n]] += 1
    while short < 0:  # the min-1 clamp overshot — take it back off the top
        j = max(range(n), key=lambda i: out[i])
        if out[j] <= 1:
            break
        out[j] -= 1
        short += 1
    return out


# Auto demo script: (seconds, [vx, vy, wz]) — loops.
DEMO_SCRIPT = [
    # Runway show. The old script demoed every command bucket (turn, sidestep,
    # stop, reverse) — correct behavior that read as "something screwy going
    # on when it restarts": ducks turning aside, stopping, then all sprinting
    # in unison. Now it's mostly the thing being trained: a long straight
    # sprint, with a short walk-up and cooldown. One 30 s episode = one pass.
    # Straight into the sprint — the walk-up was cosmetic staging, not a
    # requirement; the policy handles a standing start at full command
    # (every eval does exactly that, 0/10 falls).
    (27.0, [0.9, 0.0, 0.0]),   # sprint from step one
    (3.0, [0.0, 0.0, 0.0]),    # brief stand so the reset reads as a reset
]


def _zero_infer_for(robot: str = "microduck"):
    """A do-nothing brain of the right width — the 🎓 trainee runs this until
    the first snapshot lands. `_zero_infer` emitted 14 floats for every body,
    which a 29-joint robot's env rejects outright."""
    if robot in (None, "", "microduck"):
        return _zero_infer
    from .robots import spec as _spec
    body = _spec.get(robot)
    # A zero action is not always "do nothing", and on MARS it is exactly
    # the right nothing: its default action map is `delta`, so a = 0 holds
    # the commanded arm target where it is (docs/mars-roadmap.md 4a-2 — an
    # absolute map has no fixed point, which is why it could never sit
    # still). That is the idle a MARS slot runs before its first snapshot.
    zeros = np.zeros(body.num_actions, dtype=np.float32)

    def infer(obs: np.ndarray) -> np.ndarray:
        return zeros
    infer.obs_dim = body.obs_dim
    return infer


def _zero_infer(obs: np.ndarray) -> np.ndarray:
    return np.zeros(14, dtype=np.float32)


# ------------------------------------------------------------- mannequins
# A MANNEQUIN is a body on the stage in a FIXED posture with no brain at all:
# a reference figure you can put beside a policy's duck and compare against,
# or a body to look at before anything has been trained on it. It is
# KINEMATIC — qpos is re-asserted every tick, qvel zeroed — because every
# pose below is one a position-controlled duck would sag out of (measured:
# a stand placed 2 cm high topples to 121 deg inside a second, and a sitting
# duck rolls onto its side). A reference figure that drifts is not a
# reference, and this is also exactly what "no model loaded" should mean.
#
# joints are ABSOLUTE radians in C.JOINT_NAMES order; None = the stand
# keyframe. pitch/roll are the trunk's rotation away from upright, the same
# composition `_getup_spawn` uses (pitch about y, roll about x).
def _m_p_joints(kind: str) -> np.ndarray:
    j = C.DEFAULT_POSE.copy()
    if kind == "prone":          # 趴: belly down, legs trailing
        j[:] = 0.0
        j[1], j[10] = -0.30, 0.30
        j[2], j[11] = -0.10, 0.10
    elif kind == "supine":       # 躺: on its back, legs up and folded
        j[:] = 0.0
        j[2], j[11] = 0.30, -0.30
        j[3], j[12] = 0.45, -0.45
    elif kind == "side":         # 侧躺: rolled onto its side, legs together
        j[:] = 0.0
        j[2], j[11] = 0.20, -0.20
    elif kind == "sit":          # 坐: hips flexed, knees folded, ankles flat
        j[1], j[10] = -0.25, 0.25
        j[2], j[11] = 1.15, -1.15
        j[3], j[12] = 1.90, -1.90
        j[4], j[13] = -0.75, 0.75
        j[5] = 0.15
    return j


MANNEQUIN_POSES: dict[str, dict] = {
    "stand":  {"cn": "站",   "en": "standing", "pitch": 0.0,            "roll": 0.0,            "joints": None},
    "prone":  {"cn": "趴",   "en": "prone",    "pitch": np.pi / 2,      "roll": 0.0,            "joints": "prone"},
    "supine": {"cn": "躺",   "en": "supine",   "pitch": -np.pi / 2,     "roll": 0.0,            "joints": "supine"},
    "side":   {"cn": "侧躺", "en": "on its side", "pitch": 0.0,         "roll": np.pi / 2,      "joints": "side"},
    "sit":    {"cn": "坐",   "en": "sitting",  "pitch": -0.45,          "roll": 0.0,            "joints": "sit"},
}


_FROMTO = np.zeros(6, dtype=np.float64)     # mj_geomDistance's output buffer


def _mannequin_gap(env) -> float | None:
    """Clearance (m) between the posed body and the floor; <0 = penetrating.

    EXACT, between each collision geom and the floor geom — not a bounding
    sphere. `geom_rbound` is the radius of a sphere around the geom, so a
    flat sole's is several centimetres larger than the sole is thick, and
    settling the body by it floated every posed duck 3–4 cm above the stage
    (measured: 0.039 on prone, 0.045 on side). None when the env has no floor
    geom to measure against.
    """
    import mujoco

    d, m = env.data, env.model
    floor = getattr(env, "floor_geom", -1)
    if floor is None or floor < 0:
        return None
    best = None
    for g in range(m.ngeom):
        if g == floor:
            continue
        dist = float(mujoco.mj_geomDistance(m, d, g, floor, 1.0, _FROMTO))
        if best is None or dist < best:
            best = dist
    return best



class Duck:
    """One env + one policy (ONNX session or in-process SB3 checkpoint)."""

    def __init__(self, duck_id: str, label: str, infer, seed: int,
                 policy_id: str | None = None, onnx_path: str | None = None,
                 env_kwargs: dict | None = None, robot: str = "microduck",
                 mannequin: str | None = None, owner: int | None = None):
        self.id = duck_id
        self.label = label
        # WHICH BODY. The lab was one robot deep; a roster entry now says
        # which, so a 99-obs G1 policy can never be stepped in a 61-obs duck
        # env (it would load, run, and produce nonsense).
        self.robot = robot or "microduck"
        self.infer = infer  # (obs[obs_dim]) -> action[num_joints]
        # A caller that passes none gets the RUN'S OWN recorded kwargs, not
        # an empty dict. Only the RESTORE path resolved these, so a duck added
        # from the CLI or the palette built the body's DEFAULT env: for
        # `asimov-getup-h5pd2` (history 5) that is a 78-wide observation for a
        # 390-input policy, and both ducks were removed from the stage on their
        # first tick with "Got: 78 Expected: 390". The lab came up EMPTY.
        #
        # The mirror image of the bug `_restore_run_path` documents — there a
        # fresh spawn was right and the restore wrong, so it needed a restart
        # to appear; here the restore is right and the fresh spawn wrong, so it
        # appears instantly and only for runs whose env differs from the
        # default. `history` and `actuator_force` are exactly those knobs.
        self.env_kwargs = dict(
            env_kwargs if env_kwargs is not None
            else (env_kwargs_for_policy_path(onnx_path) if onnx_path else {}))
        # Brain provenance, for lab-state.json: a palette id, an .onnx path,
        # or neither (a zero-infer trainee before its first snapshot).
        self.policy_id = policy_id
        self.onnx_path = onnx_path
        #: When this roster slot was made — how a restart tells the newest
        #: trainee from the finished ones (`restore_ducks`).
        self.created_at = time.time()
        #: Which seat made this duck (None = the shipped roster / a script).
        #: Only that seat may remove or re-brain it, and it counts against
        #: that seat's three-duck quota.
        self.owner = owner
        # 磕头这种"指令本身就是动作"的闭环策略：它的 twist[0] 不是前进速度，
        # 而是"现在磕/别磕"。实验室的 W 是前进，所以这类鸭子不吃共享方向键，
        # 只吃自己的触发键（按住 B），见 `bow_trigger_declared` 与 50 Hz 循环。
        self.bow_mode = bow_trigger_declared(onnx_path)
        #: 触发键松开 / 页面断线后自动收回的时间点（monotonic 秒）。
        self.bow_hold_until = 0.0
        #: 这只鸭子的"磕头大脑"本身（= 拖上来的 onnx）。它只在按住 B 时接管，
        #: 平时身体由站姿/行走大脑（`stance_infer`）托着，见 50 Hz 循环。
        self.bow_infer = infer if self.bow_mode else None
        #: 这一次按住 B 的起点（monotonic 秒），用来把一次磕限制在 BOW_MAX_S。
        self.bow_since = 0.0
        #: 上一次因为"这只鸭子不是磕头策略"发提示的时间（防刷屏）。
        self.bow_warned_at = 0.0
        # True while this duck runs a chain-level "whole trick" assign — its
        # env rehearses full-arc spawns (see showcase_env_kwargs). Persisted
        # so a restart doesn't silently demote the duck to standing starts
        # while its ✨ label still promises the whole trick.
        self.showcase = False
        # Policy HANDOFF (the robot's real pattern: tricks hot-swap back to a
        # standing/walking brain when they finish). When set, this duck runs
        # `infer` until the trick completes and both feet are down, then runs
        # `handoff_infer` — measured 11/12 stands, 8.1 s holds, where the
        # trick policy alone managed none.
        self.handoff_infer = None
        self.handoff_label = None
        self.handoff_fn = None
        self.handoff_recenter = None
        self.handed = False
        # Kept: rebuild_env re-seeds the env RNG, and every duck must keep
        # drawing its own spawn stream (helpers exist to be independent).
        self.seed = seed
        # A MANNEQUIN: a fixed posture, no brain, no physics of its own — see
        # MANNEQUIN_POSES. None for every ordinary duck.
        self.mannequin = mannequin if mannequin in MANNEQUIN_POSES else None
        self._m_qpos: np.ndarray | None = None   # the settled qpos, once known
        self.env = self._make_env(seed)
        self.obs, _ = self.env.reset(seed=seed)
        if self.mannequin:
            self._apply_mannequin()
        self._hold_yaw = None   # heading-hold anchor (see set_cmd)
        self._settle = 0        # ticks since handoff (see _recenter_wz)
        # 遥控 state (see drive_begin / drive_step): the gait is loaded lazily,
        # and None until a seat actually takes the sticks.
        self._gait = None
        self._gait_t = 0.0
        self._stand_joints = None
        self._drive_z = None
        self._drive_stop_s = self.DRIVE_STOP_S
        # 物理遥控（见 _physics_drive_begin）：真 MuJoCo + 步态脑，不是回放。
        self._physics_drive = False
        self._drive_prev = None
        self._drive_prev_max_steps = None
        # 动作槽（遥控时 1–5 键）：这一段交给出另一只动作脑，做完回摇杆。
        self._play_infer = None
        self._play_id = None
        self._play_left = 0
        self._play_wait = 0
        # 竞技场里那只"我"（见 arena.py）：遥控时进共享模型，交还时退出。
        self._arena: "arena_mod.ArenaEnv | None" = None
        self._arena_slot: int | None = None
        self._arena_place: tuple[float, float, float] | None = None
        self.falls = 0
        self.wins = 0
        self.reward_ema = 0.0
        # Rolling window of heading-frame forward speeds (see sample_speed).
        self.speed_hist: deque[float] = deque(maxlen=SPEED_WINDOW)

    def _apply_mannequin(self) -> None:
        """Write this mannequin's posture into qpos and freeze it there.

        Called on spawn, on every reset, and at the top of every tick, so the
        figure can never drift: qvel is zeroed and no physics step ever runs
        for it. The height is settled ONCE, by dropping the posed body until
        its nearest collision geom is 1 mm above the floor — measured with
        mj_geomDistance, because a geom's bounding sphere (rbound) overstates
        a flat foot by centimetres and left the figure floating 3–4 cm in the
        air (measured). The stand pose keeps the model's own STAND keyframe
        instead, which is where a real stand already sits (2.8 mm clearance).
        """
        import mujoco

        spec = MANNEQUIN_POSES.get(self.mannequin or "")
        env = self.env
        if not spec or not hasattr(env, "joint_qpos_adr"):
            return
        d, m = env.data, env.model
        if self._m_qpos is not None:
            # Settled at spawn: replaying it is what makes the pose exactly
            # reproducible, and keeps a per-tick geom-vs-floor sweep off the
            # render loop.
            d.qpos[:] = self._m_qpos
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            return
        rq = getattr(env, "_root_qpos", 0)
        if spec["joints"] is None:
            # The canonical stand: the keyframe the walker itself starts from.
            mujoco.mj_resetDataKeyframe(m, d, getattr(env, "key_stand", 0))
            joints = np.array(d.qpos[env.joint_qpos_adr], dtype=np.float64)
        else:
            joints = _m_p_joints(spec["joints"])
            d.qpos[:] = 0.0
            d.qpos[env.joint_qpos_adr] = joints
            d.qpos[rq + 2] = 0.6
        pitch, roll = float(spec["pitch"]), float(spec["roll"])
        cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
        cr, sr = np.cos(roll / 2), np.sin(roll / 2)
        d.qpos[rq:rq + 3] = (0.0, 0.0, float(d.qpos[rq + 2]))
        d.qpos[rq + 3:rq + 7] = (cp * cr, cp * sr, sp * cr, sp * sr)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        if spec["joints"] is not None:
            gap = _mannequin_gap(env)
            if gap is not None:
                d.qpos[rq + 2] += 0.001 - gap
                mujoco.mj_forward(m, d)
        try:
            env._write_ctrl(np.asarray(joints, dtype=np.float64))
        except Exception:
            pass          # a body without position actuators still renders
        self._m_qpos = np.array(d.qpos, copy=True)

    # ---------------------------------------------------------- 遥控 (drive)
    # A duck with no walking brain cannot be steered: its env holds a stand,
    # and a zero-action body does not walk. Training a `run` brain is the
    # honest way and we had no shipped walker on this machine
    # (`policies/alpha_walking.onnx` is absent), so remote control plays the
    # authored `run` clip KINEMATICALLY: the base is integrated at the commanded
    # velocity and the joints follow the cycle. It looks like walking and it
    # responds instantly; the feet do slip, and it is not physics — which is
    # why the page labels it 遥控 (step replay) rather than a learned gait.
    DRIVE_CLIP = "run"
    DRIVE_TOP_SPEED = 0.8      # m/s at full stick — the clip's authored pace
    DRIVE_STOP_S = 0.35        # how long it takes to settle into the stand pose
    DRIVE_HZ = 50.0            # the lab loop's tick rate

    def drive_begin(self, physics: bool = True,
                    place: tuple[float, float, float] | None = None) -> str | None:
        """Take this duck off its brain and put it under the sticks.

        Returns an error string (nothing changed) or None. Idempotent: a second
        call for a duck already under remote control keeps its gait phase, so
        handing the controller between two teachers does not reset the walk.

        TWO WAYS TO WALK, and the caller says which:

        * `physics=True` (the default since 2026-12-03) — the duck is put in the
          real walk env and driven by a velocity-tracking gait brain: WASD
          writes `twist_cmd`, the brain outputs 14 joint targets, MuJoCo
          integrates and the feet genuinely push against the floor. Gravity,
          contacts, foot slip and the occasional fall are all real. This is the
          same contract `policies/alpha_walking.onnx` (61 obs → 14 acts) is
          trained on, i.e. what the robot runs on board.
        * `physics=False` — the old kinematic replay of `clips/run.json`: base
          integrated at the commanded velocity, joints following the authored
          cycle, feet slipping by construction. Kept as the fallback for a duck
          with no walker available.

        A MANNEQUIN is drivable on purpose: its env is replaced by the walk env
        here, which is exactly what "put a gait on this body" means.
        """
        if not hasattr(self.env, "joint_qpos_adr"):
            return "这个身体没有关节表，不能遥控"
        if physics:
            err = self._physics_drive_begin(place=place)
            return err
        if self._gait is None:
            try:
                clip = motion_mod.load_clip(self.DRIVE_CLIP)
            except Exception as e:            # missing / broken clip file
                return f"没有走路片段 clips/{self.DRIVE_CLIP}.json（{e}）"
            if int(clip.joints.shape[1]) != len(self.env.joint_qpos_adr):
                return "走路片段的关节数和这个身体对不上"
            self._gait = clip
            self._gait_t = 0.0
        if self._stand_joints is None:
            self._stand_joints = self._keyframe_joints()
        d = self.env.data
        rq = getattr(self.env, "_root_qpos", 0)
        # The height it walked in at: the clip is authored on the floor, so its
        # own z would sink or float every duck on a different-mesh slot.
        self._drive_z = float(d.qpos[rq + 2])
        self._drive_stop_s = self.DRIVE_STOP_S   # start settled, not mid-stride
        return None

    # -------------------------------------------------- 物理遥控 (physics drive)
    # 同一个 61 维观测、14 维动作的接口，换成真物理：
    #   摇杆 → twist_cmd（+直线航向保持）→ 步态脑输出关节目标 → env.step()
    # 足底接触、重力、打滑、摔倒全部由 MuJoCo 算，和机器人在板上跑的是同一套。
    WALKER_FILE = "alpha_walking.onnx"

    def _walker(self):
        """(infer, None) 或 (None, 说明为什么没有)。整机只加载一次。"""
        path = POLICIES_DIR / self.WALKER_FILE
        if not path.exists():
            return None, f"这台机器上还没有步态脑：policies/{self.WALKER_FILE}"
        if Duck._walker_infer is None and not Duck._walker_missing:
            try:
                Duck._walker_infer = _onnx_infer(path)
            except Exception as e:
                Duck._walker_missing = True
                return None, f"步态脑加载失败：{type(e).__name__}: {e}"
        if Duck._walker_infer is None:
            return None, f"步态脑加载失败：policies/{self.WALKER_FILE}"
        return Duck._walker_infer, None

    def _physics_drive_begin(self, place: tuple[float, float, float] | None = None) -> str | None:
        """把这只鸭子放进真走路 env，交给步态脑。"""
        infer, why = self._walker()
        if why:
            return why
        obs_dim = getattr(infer, "obs_dim", None)
        # 先换环境：干活的必须是 MicroduckWalkEnv（有 twist_cmd、有足底接触）
        saved = (dict(self.env_kwargs), self.env, self.infer, self.label,
                 self.policy_id, self.onnx_path, self.mannequin)
        if getattr(self.env, "twist_cmd", None) is None:
            try:
                self.rebuild_env({})
            except Exception as e:
                return f"换不到走路环境：{type(e).__name__}: {e}"
        if getattr(self.env, "twist_cmd", None) is None:
            return "这个环境不吃速度指令，不能物理遥控"
        if obs_dim is not None and int(obs_dim) != int(
                self.env.observation_space.shape[0]):
            return (f"步态脑要 {obs_dim} 维观测，这只鸭子给 "
                    f"{self.env.observation_space.shape[0]} 维")
        self._drive_prev = saved
        self._physics_drive = True
        self._gait = None
        self.mannequin = None            # 有脑袋了，别再按姿态钉住
        self._m_qpos = None
        self.infer = infer
        self.label = "步态脑（物理仿真）"
        # `policy_id` must stay a DISCOVERABLE id: it is what gets written to
        # lab-state.json, and a made-up "walker:…" id makes the next start skip
        # the duck ("skipping d0: KeyError") and leave an empty stage.
        self.policy_id = "pollen:alpha_walking"
        self.onnx_path = str(POLICIES_DIR / self.WALKER_FILE)
        self.falls = 0
        self.wins = 0
        self.reward_ema = 0.0
        self.speed_hist.clear()
        self._hold_yaw = None
        self._settle = 0
        self._reset_policy_state()
        self._play_infer = None
        self._play_id = None
        self._play_left = 0
        self._play_wait = 0
        self.obs, _ = self.env.reset(seed=self.seed)
        # 摇杆独占命令通道：env 每 5 s 自己重采一次 twist_cmd 会和人抢，
        # 实测走两步停一下、越走越歪。
        if hasattr(self.env, "teleop"):
            self.env.teleop = True
        # 遥控期间不许按 20 s 的 episode 截断：截断会 reset()，而 reset() 把底座
        # 放回出生点 —— 人眼看着鸭子"走到一半被瞬移回起点"，实测 8 s 只前进 37 cm
        # 就是撞上第 1000 步截断。摇杆在手上时，这一集由人结束，不由计时器。
        self._drive_prev_max_steps = getattr(self.env, "max_steps", None)
        self.env.max_steps = 10 ** 9
        # 进场：从这一刻起这只鸭子的物理在**共享竞技场**里算 —— 撞得上别人，
        # 也会被别人撞。位置用它在舞台上的格位，人眼看着就是"从原地开始走"。
        self._arena = None
        self._arena_slot = None
        self._arena_place = None
        ar = get_arena()
        if ar is not None:
            x, y, yaw = place if place else (0.0, 0.0, 0.0)
            try:
                self._arena_slot = ar.join(self.id, infer, x, y, yaw,
                                           label=self.label)
                self._arena = ar
                self._arena_place = (x, y, yaw)
            except Exception as e:
                # 场满了（8 只同时在遥控）或模型出问题：退回单鸭仿真，能玩，
                # 只是不撞人。页面上有自己的提示，不刷全班动态。
                self._arena = None
                self._arena_slot = None
                print(f"[arena] {self.id} 没进场：{type(e).__name__}: {e}")
        return None

    def _step_walker(self) -> None:
        """一步真物理：策略看 obs 出动作，env 积分。

        观测里有 twist_cmd（48:51），而 self.obs 是上一步结束时算的 —— 摇杆换了
        方向之后必须重算一次，否则策略永远在追上一帧的指令，转向要慢半拍。
        """
        if hasattr(self.env, "_get_obs"):
            self.obs = self.env._get_obs()
        here = self._base_xy_yaw()
        brain = self._play_infer
        if brain is not None:
            # 动作槽里的动作（摇头/蹲起/翻……）都是零速度命令下训的：把 twist
            # 清零，别让摇杆的残留把动作带歪；摇杆这一小段也交出去，做完就收回。
            self.env.twist_cmd[:] = 0.0
            if self._play_wait > 0:
                # 先让步态脑把手里的速度卸干净（人还在往前走着按的 1），否则动作
                # 脑一接手就是从"半跑"状态做动作 —— 实测摇头 0.4 s 就摔。
                self._play_wait -= 1
                brain = None
                if self._play_wait == 0:
                    # 交接的那一刻再补一刀：原地回到"训练起点"的姿态（直立、
                    # 速度归零、脚摆在标准位）。动作脑训练时看到的第一帧就是
                    # 这个，从走路结束的任意关节角接手它认不出来。
                    self.reset()
                    self._respawn_at(here)
            else:
                self._play_left -= 1
        action = (brain or self.infer)(self.obs)
        self.obs, reward, terminated, truncated, info = self.env.step(action)
        self.reward_ema = 0.98 * self.reward_ema + 0.02 * float(reward)
        self.sample_speed()
        if brain is not None and (terminated or truncated or self._play_left <= 0):
            self._play_infer = None
            self._play_id = None
        if terminated or truncated:
            if terminated:
                self.falls += 1
            self.reset()
            # 摔了要站起来，但不必滚回出生点：把人眼看的那只鸭子留在原地，
            # 只把姿态换成 reset 给的直立姿态。否则一次摔就是一个"瞬移"。
            self._respawn_at(here)

    # ------------------------------------------------------------ 动作槽 (1–5)
    #: 一个动作放多久：2.5 s。够做完摇头/蹲起/站起，翻跟头这类更长的按下一次
    #: 继续；不管多长，摇杆都不用松手 —— 做完自动回到步态脑。
    PLAY_STEPS = 125
    #: 动作脑接手前先站住 0.6 s（30 步）：人常常是边走边按 1，半跑状态下让
    #: "钉死脚"的动作脑接手，实测 0.4 s 就摔。
    PLAY_SETTLE_STEPS = 30

    def play_action(self, policy_id: str) -> str | None:
        """把这只鸭子这一小段交给出 `policy_id` 这个动作脑（遥控时按 1–5）。

        Returns None on success, else a one-line reason for the page.
        """
        if not self._physics_drive:
            return "先拿起遥控（开始遥控）再放动作"
        try:
            infer = load_policy_infer(policy_id)
        except Exception as e:
            return f"动作加载失败：{policy_id} ({type(e).__name__})"
        dim = getattr(infer, "obs_dim", None)
        if dim is not None:
            want = int(self.env.observation_space.shape[0])
            if int(dim) != want:
                return f"{policy_id} 要 {dim} 维观测，这只鸭子给 {want} 维"
        self._play_infer = infer
        self._play_id = policy_id
        self._play_left = self.PLAY_STEPS
        self._play_wait = self.PLAY_SETTLE_STEPS
        if self._arena is not None and self._arena_slot is not None:
            # 竞技场里放动作：同一段消息，只是由共享模型来步进。
            self._arena.play(self.id, infer, self.PLAY_STEPS, policy_id=policy_id,
                             settle=self.PLAY_SETTLE_STEPS)
        return None

    def acting(self) -> str | None:
        """The action slot currently playing, for the roster row / page badge."""
        if self._arena is not None and self._arena_slot is not None:
            return self._arena.acting(self.id)
        return self._play_id


    def _base_xy_yaw(self):
        """底座在地面上的 (x, y, yaw)；没有自由基座时 None。"""
        env = self.env
        rq = getattr(env, "_root_qpos", None)
        if rq is None:
            return None
        q = env.data.qpos[rq:rq + 7]
        yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                               1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        return float(q[0]), float(q[1]), yaw

    def _respawn_at(self, here) -> None:
        """把刚 reset 过的鸭子摆回 `here` 的平位置上（高度/姿态用新的）。"""
        import mujoco

        env = self.env
        rq = getattr(env, "_root_qpos", None)
        if here is None or rq is None:
            return
        x, y, yaw = here
        q = env.data.qpos[rq:rq + 7]
        q[0], q[1] = x, y
        q[3], q[4], q[5], q[6] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        if hasattr(env, "_step_cache"):
            env._step_cache.clear()
        self._hold_yaw = yaw     # 站在原来的朝向上，别重新找锚点
        self.obs = env._get_obs()

    def _physics_drive_end(self) -> None:
        prev = self._drive_prev
        self._physics_drive = False
        self._drive_prev = None
        # 出场：把这只鸭子从共享竞技场搬走，记下它在场上最后的位置 —— 交还
        # 之后它回自己的大脑，但**站在原地**，不会瞬移回格位。
        here = None
        if self._arena is not None:
            try:
                here = self._arena.leave(self.id)
            except Exception as e:
                print(f"[arena] {self.id} 出场出错：{e}")
        # 折算回单鸭坐标：舞台把每只鸭子画在"格位 + 自己 env 的 xy"上，
        # 而竞技场的 xy 已经是全场共享坐标 —— 直接写进去会让鸭子视觉上再
        # 平移一个格位，所以先减掉进场时的格位。
        if here is not None and self._arena_place is not None:
            here = (here[0] - self._arena_place[0],
                    here[1] - self._arena_place[1], here[2])
        self._arena = None
        self._arena_slot = None
        self._arena_place = None
        if hasattr(self.env, "teleop"):
            self.env.teleop = False
        if self._drive_prev_max_steps is not None:
            self.env.max_steps = self._drive_prev_max_steps
            self._drive_prev_max_steps = None
        if prev is None:
            self.reset()
            if here is not None:
                self._respawn_at(here)
            return
        env_kwargs, env, infer, label, policy_id, onnx_path, mannequin = prev
        self.env = env
        self.env_kwargs = env_kwargs
        self.infer = infer
        self.label = label
        self.policy_id = policy_id
        self.onnx_path = onnx_path
        self.mannequin = mannequin
        self.obs, _ = self.env.reset(seed=self.seed)
        self.speed_hist.clear()
        self._hold_yaw = None
        self._play_infer = None
        self._play_id = None
        self._play_left = 0
        self._play_wait = 0
        if here is not None:
            self._respawn_at(here)

    def _keyframe_joints(self) -> np.ndarray | None:
        """The model's own STAND keyframe, in joint-vector order — where a
        released duck should settle instead of freezing mid-cycle."""
        import mujoco

        env = self.env
        if not hasattr(env, "key_stand") or not hasattr(env, "joint_qpos_adr"):
            return None
        d = env.data
        keep = np.array(d.qpos, copy=True)
        try:
            mujoco.mj_resetDataKeyframe(env.model, d, env.key_stand)
            return np.array(d.qpos[env.joint_qpos_adr], copy=True)
        except Exception:
            return None
        finally:
            d.qpos[:] = keep
            mujoco.mj_forward(env.model, d)

    def drive_step(self, cmd, dt: float = 1.0 / 50.0) -> None:
        """One tick of remote control under a twist command [vx, vy, wz].

        PHYSICS mode (the default) hands the command to `set_cmd` — which also
        runs the deployment heading-hold, because the 61-obs contract carries no
        yaw — and then steps the real sim with the gait brain.

        REPLAY mode is the old kinematic walk: gait sampled at the control rate
        scaled by commanded speed, base integrated by hand, feet slipping by
        construction."""
        if self._physics_drive:
            if self._arena is not None and self._arena_slot is not None:
                # 物理在共享竞技场里算（lab_loop 每 tick 统一 step 一次），
                # 这里只把摇杆写进去：0.3 ms 挤不进每只鸭子各自的 tick。
                tw = np.asarray(cmd, np.float32)
                self._arena.set_cmd(self.id, tw)
                self.set_cmd(tw)          # 面板的 cmdSpeed / 调试行读 env
                self.env.step_count += 1  # 只当计数显示
                return
            self.set_cmd(np.asarray(cmd, np.float32))
            self._step_walker()
            return
        import mujoco

        env = self.env
        d, m = env.data, env.model
        rq = getattr(env, "_root_qpos", 0)
        vx, vy, wz = (float(cmd[0]), float(cmd[1]), float(cmd[2]))
        qw, qx, qy, qz = (float(v) for v in d.qpos[rq + 3:rq + 7])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy),
                         1.0 - 2.0 * (qy * qy + qz * qz))
        yaw += wz * dt
        d.qpos[rq] += (math.cos(yaw) * vx - math.sin(yaw) * vy) * dt
        d.qpos[rq + 1] += (math.sin(yaw) * vx + math.cos(yaw) * vy) * dt
        d.qpos[rq + 2] = self._drive_z
        speed = math.hypot(vx, vy)
        gait = self._gait
        if speed > 1e-3:
            self._drive_stop_s = 0.0
            self._gait_t += dt * (speed / self.DRIVE_TOP_SPEED)
        else:
            self._drive_stop_s += dt
        i = int(round((self._gait_t * gait.duration) % max(gait.steps, 1))) % gait.steps
        joints = np.array(gait.joints[i], copy=True)
        pitch = float(gait.pitch[i])
        blend = min(1.0, self._drive_stop_s / self.DRIVE_STOP_S) if speed <= 1e-3 else 0.0
        if blend > 0.0 and self._stand_joints is not None:
            joints = (1.0 - blend) * joints + blend * self._stand_joints
            pitch *= (1.0 - blend)
        # yaw about +Z composed with the clip's body pitch about +Y (w, x, y, z)
        cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
        cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
        d.qpos[rq + 3] = cy * cp
        d.qpos[rq + 4] = -sy * sp
        d.qpos[rq + 5] = cy * sp
        d.qpos[rq + 6] = sy * cp
        if hasattr(env, "joint_qpos_adr"):
            d.qpos[env.joint_qpos_adr] = joints
            if hasattr(env, "_write_ctrl"):
                try:
                    env._write_ctrl(np.asarray(joints, dtype=np.float64))
                except Exception:
                    pass
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        # The roster's speed column reads the policy's heading-frame velocity,
        # which a kinematic duck does not have — report what was ordered so the
        # number is not a permanent 0.00 while it visibly walks.
        self.speed_hist.append(speed)
        if hasattr(self.env, "step_count"):
            self.env.step_count += 1

    def drive_end(self) -> None:
        """Back to the brain: a fresh episode, standing, at the spot it was
        driven to (reset() only rewrites joint state, not the base XY)."""
        if self._physics_drive:
            self._physics_drive_end()
            return
        self._drive_stop_s = self.DRIVE_STOP_S
        self.reset()

    def _make_env(self, seed: int, kwargs: dict | None = None):
        """A `behavior_id` in env_kwargs asks for the behavior's OWN env class
        — the walk env is only for policies that actually walk. Every policy
        with a behavior behind it needs this: the walk env resamples a random
        locomotion twist into the observation, which a trick policy trained on
        pinned-zero twist reads as a walk order (measured: an assigned one_leg
        policy fell 106x per 1500 steps there, 0x in its own env).

        `spawn_overrides` then carries the active curriculum stage's knobs per
        instance — that's the trainee preview, where spawn families matter: the
        walk env only ever spawns STANDING, so during "learning to land" the
        user watched stand-then-topple while the real trainer practiced
        mid-roll drops invisibly. `standing_spawns` asks for the opposite
        (keyframe starts under the behavior's own physics) — see
        env_kwargs_for_behavior."""
        # `kwargs` lets a caller build an env BEFORE committing it to
        # self.env_kwargs (see rebuild_env), so a failed build can't poison
        # the memo the rebuild guard compares against.
        kw = dict(self.env_kwargs if kwargs is None else kwargs)
        behavior_id = kw.pop("behavior_id", None)
        standing = kw.pop("standing_spawns", False)  # BehaviorEnv-only knob
        # 30 s episodes, matching EPISODE_RESET_S: the env default of 10 s
        # truncated preview ducks mid-sprint (the user watched a 1.0 m/s run
        # get cut off by the reset).
        common = dict(obs_noise=False, domain_rand=False, action_delay=False,
                      random_yaw=False, seed=seed)
        # DEFAULT only — a behavior/stage env that declares its own episode
        # length (kw) wins; the env's 10 s default truncated preview ducks
        # mid-sprint otherwise.
        kw.setdefault("max_episode_s", 30.0)
        # One compiled mjModel per (scene, actuator) for the whole roster. A
        # model costs ~470 MB as a process's first compile and ~90-140 MB per
        # extra copy, against the ~0.9 MB of mjData that is all a duck actually
        # owns — a 6-duck lab was paying ~1.4 GB to simulate ~5 MB of state.
        # Safe in particular because `common` pins domain_rand=False, so no env
        # here ever writes to the model, and the frame loop steps ducks
        # serially. BAM is the exception: it rewrites dof_frictionloss every
        # physics substep, so a lab launched with MICRODUCK_ACTUATOR=bam
        # (resolved exactly as the env resolves it) keeps private models.
        # actuator_force FIRST — it is what walk_env resolves as the winner, so
        # this mirror has to agree with it or the two disagree in the worst
        # possible way: a stage declaring bam on a lab whose process env does
        # not (uv run duck-lab, no MICRODUCK_ACTUATOR) computed "xml" here,
        # entered the SHARED-model scope, and handed every duck one mjModel
        # that the BAM actuator then rewrites every substep — walk_env refuses it
        # outright, and the raise lands inside the 50 Hz loop.
        actuator = (
            kw.get("actuator_force")
            or os.environ.get("MICRODUCK_ACTUATOR", kw.get("actuator", "xml"))
        ).strip().lower()
        # A PREVIEW THAT MIRRORS THE TRAINER MAY RANDOMISE, and domain
        # randomisation WRITES to the model — so such a duck takes a private
        # compile, exactly as BAM does and for the same reason. This is what
        # lets the watched trainee run the trainer's real settings instead of
        # a sanitised copy of them: the shared model was the reason the
        # preview pinned `domain_rand=False`, and a private one removes it.
        # ...and so does "dc": `robots/asimov_motor.DcMotorClip` rewrites
        # `model.actuator_forcerange` from THIS env's qvel before every
        # physics substep, which is the same hazard BAM has with
        # `dof_frictionloss`. Two dc bodies on one shared mjModel would clamp
        # each other's torques, and `walk_env` refuses a shared model for it —
        # but it can only SEE the sharing when the model arrives through the
        # scope, because an explicitly passed model sets `_model_shared =
        # False` by definition. So the decision has to be right HERE.
        writes_model = bool(kw.get("domain_rand")) or actuator == "dc"
        scope = (nullcontext() if (actuator == "bam" or writes_model)
                 else shared_model_scope(exclusive=False))
        with scope:
            if self.robot != "microduck":
                # Another body: its own env class (99-obs G1, robots/g1_env;
                # 32-obs MARS, robots/mars_env) — or, for a body at level 0
                # of docs/mars-roadmap.md §7.1, no env at all and a
                # kinematic idle at its keyframe (lab/robots.slot_env).
                #
                # `task` picks WHICH env: the caller's when a teach job named
                # one (the trainee mirrors what the trainer is practising),
                # otherwise the BODY's `default_task` — "walk" is not a
                # question MARS can be asked, and `env_class("walk")` rightly
                # raises rather than handing an arm a walker's env.
                kw.pop("actuator", None)
                # "xml" UNLESS the caller named a model this body publishes.
                # This used to assign "xml" unconditionally, which silently
                # overrode the palette entry that asked for "dc" — so
                # openhorizon's get-up ran on the stage inside the FLAT
                # clamp while the roster row and the entry both said it was
                # inside the speed-torque envelope. A stage that disagrees
                # with its own label is the fault this file keeps hitting
                # ("the stage must show the physics the trainer is
                # running"). "bam" is still forced away: it is the duck's
                # XL330 model and no other body speaks it.
                if actuator == "dc":
                    kw["actuator_force"] = "dc"
                else:
                    kw["actuator_force"] = "xml"
                # THE SILENT DISCARD, made loud. `behavior_id` and
                # `standing_spawns` are DUCK knobs and were popped above; for
                # another body they simply vanished, and what was left could
                # be `{}` — which `slot_env` honours by falling back to the
                # body's `default_task`. That is how a finished Asimov get-up
                # came back as a WALK: nothing was wrong, nothing was logged,
                # and the only symptom was a robot standing still. A caller
                # that names a behavior and not a task is a bug in the
                # caller, so say so where the lab log will show it, and keep
                # going — a raise here runs inside the 50 Hz loop and costs
                # the WHOLE roster, not one body.
                if behavior_id and not kw.get("task"):
                    MISROUTED_PREVIEWS.append((self.robot, behavior_id))
                    print(f"[lab] {self.id} ({self.robot}) was handed the "
                          f"DUCK's preview kwargs for {behavior_id!r} and no "
                          f"task — falling back to this body's default task. "
                          f"See env_kwargs_for_behavior.", flush=True)
                return lab_robots.slot_env(self.robot, seed,
                                           {**common, **kw})
            # MERGED, not double-splatted: `kw` may now carry keys `common`
            # also sets (a trainee mirroring the trainer's `domain_rand`),
            # and `f(**common, **kw)` raises on a duplicate where a merge
            # simply lets the caller win — which is the intent.
            merged = {**common, **kw}
            if behavior_id:
                return behaviors_mod.BehaviorEnv(
                    behavior_id, standing_spawns=standing, **merged)
            return MicroduckWalkEnv(**merged)

    def set_cmd(self, cmd: np.ndarray) -> None:
        # A body with no drive channel is not steered rather than crashed:
        # `MarsArmEnv` has no `twist_cmd` (its base is disabled for every arm
        # task — rolling the whole robot at the target is the cheapest way to
        # satisfy a reach and not the thing being taught), and a level-0
        # body's `KinematicIdle` has none either. This runs inside the 50 Hz
        # loop, where an AttributeError stops the sim for the WHOLE roster.
        if not self.steers():
            return
        tw = np.asarray(cmd, np.float32).copy()
        # Deployment heading-hold, same 3 lines the robot runtime would run:
        # the policy is compass-blind (61 obs carry no yaw), so an unsteered
        # duck MUST drift into circles — which is exactly what the user was
        # shown while the videos (steered) ran straight. The viewer shows
        # DEPLOYED behavior now: driving forward with no explicit turn command
        # closes the loop on measured yaw. An explicit turn command wins.
        if tw[0] > 0.05 and abs(float(tw[2])) < 1e-6:
            rq = getattr(self.env, "_root_qpos", 0)
            q = self.env.data.qpos[rq + 3:rq + 7]
            yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                                   1 - 2 * (q[2] ** 2 + q[3] ** 2)))
            # Hold the heading the duck HAS when the straight segment begins —
            # not world zero. Holding to zero made every post-turn straight
            # segment command a saturated spin-back while also asking full
            # forward speed: the duck whipped around and fell ~3 s in, and
            # softer versions of the same fight read as "veers off slow".
            if self._hold_yaw is None:
                self._hold_yaw = yaw
            err = yaw - self._hold_yaw
            err = float(np.arctan2(np.sin(err), np.cos(err)))
            tw[2] = float(np.clip(-4.0 * err, -1.0, 1.0))
        else:
            self._hold_yaw = None   # turns/sidesteps release the hold
        self.env.twist_cmd[:] = tw
        if self.robot == "microduck":
            self.env.head_cmd[:] = 0.0
            self.env.body_cmd[:] = 0.0

    def steers(self) -> bool:
        """Does this slot's env take a drive command at all?

        Asked of the ENV, not of the robot id: a walking env carries
        `twist_cmd` and an arm env does not, and a level-0 body's
        `KinematicIdle` has no channel to steer. Answering by capability is
        what keeps WASD from raising inside the 50 Hz loop for a body nobody
        thought about — the failure mode a hard-coded id list has here is a
        dead lab, not a dead duck (`lab_loop`'s exception is unretrieved).
        """
        return hasattr(self.env, "twist_cmd")

    def set_robot(self, robot: str) -> None:
        """Move this roster slot to another body.

        Clears the rebuild memo: `rebuild_env` returns early when the kwargs
        are unchanged, and a robot swap usually carries the SAME kwargs — so
        without this the slot kept the old body's env and the new policy's
        observations went into the wrong robot.
        """
        robot = robot or "microduck"
        if robot == self.robot:
            return
        self.robot = robot
        self.env_kwargs = {"__robot_swap__": robot}   # force the next rebuild

    def rebuild_env(self, env_kwargs: dict) -> None:
        """Recreate the sim with different physics (scene/termination) — needed
        when a duck takes on a policy trained on the full-collision scene
        (headstand): in the walk scene its head would clip through the floor
        and fall-termination would reset it every couple of seconds."""
        if env_kwargs == self.env_kwargs:
            return
        # The duck's OWN seed, not a constant: _make_env and env.reset both
        # re-seed the env RNG that picks spawn families and pose noise, so
        # rebuilding every duck with one seed (a stage handoff rebuilds the
        # trainee AND every helper) made the helpers draw identical starts
        # episode after episode — they stop being independent samples, which
        # is the whole point of having them.
        seed = self.seed
        # Build FIRST, commit after. Committing env_kwargs up front meant a
        # construction failure left the duck describing an env it does not
        # have — and because the guard above compares against that memo, every
        # retry with the same kwargs then returned instantly without rebuilding.
        want = dict(env_kwargs)
        want.pop("__robot_swap__", None)   # set_robot's rebuild trigger
        env = self._make_env(seed, kwargs=want)
        self.env_kwargs = want
        self.env = env
        self.obs, _ = self.env.reset(seed=seed)
        # Per-episode heading state belongs to the env that just died: the
        # hold anchor is a yaw in the OLD sim's frame, and carrying it into a
        # fresh one commands a saturated turn until the next episode reset.
        self._hold_yaw = None
        self._settle = 0
        # Same reasoning as reset(): speed samples from the dead sim would be
        # averaged into the HUD for the next half second, and a duck that had
        # already handed off would run the stand policy in the fresh episode
        # instead of the trick it was rebuilt to perform.
        self.speed_hist.clear()
        self.handed = False
        self._reset_policy_state()

    def _reset_policy_state(self) -> None:
        """Clear any episode state the POLICY itself keeps.

        Almost every brain here is a pure function of the observation, but a
        history-stacking adapter is not: openhorizon's get-up answers 5 frames
        at a time, and a ring carried across a reset feeds the new episode
        frames from the one that just ended — their own runner calls
        `pol.reset()` once per episode for exactly this reason. Duck-typed
        rather than isinstance'd so a second adapter needs nothing here, and
        guarded because a raise inside the 50 Hz loop costs the whole roster.
        """
        for fn in (getattr(self.infer, "reset", None),
                   getattr(self.handoff_infer, "reset", None)):
            if callable(fn):
                try:
                    fn()
                except Exception as exc:
                    print(f"[lab] {self.id}: policy reset failed: "
                          f"{type(exc).__name__}: {exc}")

    def swap_policy(self, label: str, infer, policy_id: str | None = None,
                    onnx_path: str | None = None) -> None:
        self.label = label
        self.infer = infer
        self.policy_id = policy_id
        self.onnx_path = onnx_path
        self.falls = 0
        self.wins = 0
        self.reward_ema = 0.0
        self.speed_hist.clear()  # the old brain's speed is not this one's
        # Handoff state belongs to the OUTGOING brain. Left standing, a duck
        # that had already handed off kept handed=True while do_assign cleared
        # handoff_infer for the incoming plain policy — the next tick called
        # None(obs) and the TypeError killed the whole 50 Hz loop.
        self.handed = False
        self.handoff_infer = None
        self.handoff_label = None
        self.handoff_fn = None
        self.handoff_recenter = None
        self._settle = 0
        self._reset_policy_state()

    def _handoff_due(self) -> bool:
        """The trick is finished and the duck is on both feet.

        A behavior may own this (Behavior.handoff_fn) — find_ball hands to a
        kick once it is squared up on the ball, which has nothing to do with
        rotation. render_rollout.handoff_due consults the same field, so a
        behavior that brings a predicate gets both callers from one
        implementation instead of two copies kept in step by comment.
        """
        env = self.env
        # THE DUCK'S OWN PREDICATE FIRST. This used to read `handoff_fn` off
        # `env.behavior` alone — an attribute only the duck's `BehaviorEnv`
        # has. Every other body builds through `lab/robots.slot_env`, which
        # attaches no behavior, so a non-duck recipe's handoff predicate was
        # never consulted and this fell through to the duck-only `_bf_rot`
        # rule, which is None on those bodies and returns False forever.
        # Measured on the Asimov get-up: the condition fires 23 of 24
        # episodes offline and fired 0 times in 1750 lab frames, while the
        # roster cheerfully advertised "handoff: asimov1-shipped".
        # Same shape as `env_kwargs_for_behavior` — a duck-shaped lookup
        # that silently no-ops for another body.
        fn = getattr(self, "handoff_fn", None)
        if fn is None:
            fn = getattr(getattr(env, "behavior", None), "handoff_fn", None)
        if fn is not None:
            return bool(fn(env))
        rot = getattr(env, "_bf_rot", None)
        if rot is None or rot < 5.2:
            return False
        c = getattr(env, "foot_contact_state", {})
        if not (c.get("left") and c.get("right")):
            return False
        # ...and the ROTATION IS BRAKED. Handing off while still spinning gave
        # alpha_stand (heading-indifferent by design — yaw is unobservable)
        # the leftover angular momentum, which it absorbed by pivoting: the
        # "it lands then turns to the side" the user kept seeing. The trick
        # policy carries the braking incentives (stick_it, calm_landed), so
        # it keeps the wheel until the spin is actually killed.
        w = env.data.sensordata[env.gyro_adr]
        return float(w[0] ** 2 + w[1] ** 2 + w[2] ** 2) < 2.0

    _walker_infer = None   # class-level lazy alpha_walking for recentering
    _walker_missing = False  # upstream policies/ absent: try once, then skip

    #: Hand BACK below this uprightness, held this many ticks. Both are read
    #: off the observation the robot actually has (projected gravity), never
    #: off trunk height or the contact list, which an Asimov cannot sense —
    #: see `getup_acceptance.obs_switch_due` for the measurements.
    #:
    #: The DWELL is the settle clause, not a debounce: handing the get-up a
    #: state mid-fall is the mistake that cost 7.5M steps, where 21 of 24
    #: start states were the robot already horizontal with downward momentum
    #: and nothing recovered from any of them. 0.6 s is long enough that the
    #: fall has finished.
    DOWN_UPRIGHT = 0.40
    DOWN_DWELL = 30

    def _down_due(self) -> bool:
        """Is the robot DOWN — by what it can sense — and settled there?"""
        try:
            g = self.obs[slice(*_asimov_obs_gravity(self.robot))]
        except Exception:                        # noqa: BLE001
            return False
        if g is None or len(g) < 3:
            return False
        down = float(-g[2]) < self.DOWN_UPRIGHT
        self._down_n = (getattr(self, "_down_n", 0) + 1) if down else 0
        return self._down_n >= self.DOWN_DWELL

    def _recenter_wz(self) -> float | None:
        """After the trick settles, drive yaw back to the spawn heading.

        The policy cannot learn this (yaw is unobservable — the whole
        heading saga), so the COMMANDER owns it, exactly like the run's
        heading-hold: hand the settled duck to alpha_walking with a turn
        command until it faces its spawn vector again, then hand back to the
        stand. Returns the wz command while recentring, else None.
        """
        if not self.handed:
            self._settle = 0
            return None
        # Opt-out for a behavior whose heading is the point: find_ball turned
        # to face the ball, and "drive yaw back to the spawn heading" would
        # undo exactly the work it just did (and aim the kick at nothing).
        # THE DUCK'S FLAG FIRST, for the same reason `_handoff_due` reads its
        # own: `env.behavior` exists only on the duck's `BehaviorEnv`, so a
        # non-duck recipe's `handoff_recenter=False` was silently ignored.
        # The cost was not a missed preference — recentring loads the DUCK'S
        # 61-obs alpha_walking and runs it, so on a 78-obs Asimov it raised
        # inside tick() and the lab REMOVED the body:
        #   "Got invalid dimensions for input: obs ... Got: 78 Expected: 61"
        # A 70 s watch showed 26 frames and an empty stage.
        _rc = getattr(self, "handoff_recenter", None)
        if _rc is None:
            _rc = getattr(getattr(self.env, "behavior", None),
                          "handoff_recenter", True)
        # ...and NEVER for a body the duck's walker cannot drive. The width
        # is the backstop: this path hardcodes a 61-obs policy, so it is only
        # ever valid for the duck.
        if self.robot != "microduck":
            _rc = False
        if not _rc:
            return None
        q = self.env.data.qpos[3:7]
        yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                               1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        # Read home_yaw LIVE, deliberately. It is not a spawn anchor —
        # BehaviorEnv re-anchors it to the current heading every ~5 s — so this
        # correction only fires between resamples and self-heals afterwards.
        # Latching it at handoff was measurably worse: a mid-flip spawn (~85%
        # of a showcase mix) reports home_yaw ≈ ±180° because the ZYX yaw
        # degenerates at trick pitch, and freezing that spun the duck ~140°
        # on every landing. A real fix needs an upright-measured spawn anchor
        # the env does not currently keep.
        err = yaw - float(getattr(self.env, "home_yaw", 0.0) or 0.0)
        err = float(np.arctan2(np.sin(err), np.cos(err)))
        self._settle = getattr(self, "_settle", 0) + 1
        if self._settle < 50:              # let the landing settle ~1 s first
            return None
        # Wider deadband + a timeout: at 8 deg the walker chased tiny errors
        # and read as "shuffling toward the old vector" (alpha_walking's
        # turn-in-place drifts forward slightly). 20 deg only triggers on
        # genuinely crooked landings, and after ~3 s it stands wherever it is
        # rather than pacing forever.
        if abs(err) < 0.35 or self._settle > 200:
            return None
        return float(np.clip(-2.0 * err, -0.8, 0.8))

    def tick(self) -> None:
        if self.mannequin:
            # Kinematic sample: re-assert the pose, step nothing. No episode,
            # no reward, and therefore no "fall" counter ticking up on a duck
            # that is lying down ON PURPOSE.
            self._apply_mannequin()
            return
        if self.handoff_infer is not None and not self.handed and self._handoff_due():
            self.handed = True
        elif self.handed and self._down_due():
            # HAND BACK. The switch used to be one way, so a robot shoved
            # over stayed down for the rest of the episode even when it could
            # rise — measured over 12 x 30 s episodes under 506 N shoves:
            # one way 12 stands / 0 recoveries / 0 of 12 up at the end,
            # two way 44 stands / 32 recoveries / 11 of 12 up at the end.
            self.handed = False
            self._down_n = 0

        # handed without a brain to hand off to is the one combination that
        # calls None(obs) and kills the loop; make it unrepresentable here
        # rather than relying on every writer of handoff_infer to pair them.
        if self.handed and self.handoff_infer is None:
            self.handed = False
        wz = self._recenter_wz() if self.handoff_infer is not None else None
        if wz is not None:
            if Duck._walker_infer is None and not Duck._walker_missing:
                # POLICIES_DIR, not a cwd-relative path: this load happens
                # deep inside the duck loop, where an exception kills the
                # whole loop (every duck freezes while HTTP/WS stay green),
                # and it would fire for any lab started outside
                # microduck_local/.
                try:
                    Duck._walker_infer = _onnx_infer(
                        POLICIES_DIR / "alpha_walking.onnx")
                except Exception:
                    # The upstream microduck/ clone is optional (the roster
                    # loader already checks POLICIES_DIR.exists()), and this
                    # runs inside lab_loop — an unguarded raise here stops the
                    # sim for every duck while HTTP/WS stay green. Recentring
                    # is a nicety; losing the whole loop is not.
                    Duck._walker_missing = True
        if wz is not None and Duck._walker_infer is not None:
            self.env.twist_cmd[:] = (0.0, 0.0, wz)
            action = Duck._walker_infer(self.obs)
        else:
            action = (self.handoff_infer if self.handed else self.infer)(self.obs)
        self.obs, reward, terminated, truncated, info = self.env.step(action)
        self.reward_ema = 0.98 * self.reward_ema + 0.02 * float(reward)
        self.sample_speed()
        if terminated:
            # A TERMINATION IS NOT A FALL. It is for a walking duck, where
            # the only way an episode ends early is on the floor, and the
            # counter was named for that. A task env ends early when it
            # SUCCEEDS too: MOSS's pick env terminates on `knocked or
            # picked`, so the lab showed `moss-pick-v1` a red 921 falls for
            # what was measured at 20 picks out of 20 — a perfect score
            # displayed as a catastrophe. An env that knows the difference
            # says so in `info["success"]`; one that does not is unchanged,
            # and every termination still counts as a fall.
            if info.get("success"):
                self.wins += 1
            else:
                self.falls += 1
            self.reset()
        elif truncated:
            self.reset()

    def reset(self) -> None:
        # The shared drive command survives the episode — for a body that has
        # one. An arm env and a kinematic idle have none (see `steers`), and
        # reading `twist_cmd` off them here would raise inside the 50 Hz loop
        # at the first episode boundary rather than at the first keypress.
        cmd = self.env.twist_cmd.copy() if self.steers() else None
        self._hold_yaw = None   # new episode, new heading anchor
        self.handed = False   # each episode starts on the trick's own brain
        self._down_n = 0      # and with no partial down-dwell carried over
        # Speed is reported PER EPISODE: carrying the last half second of a
        # run that ended in a faceplant into the fresh episode would show a
        # duck standing still at 0.3 m/s.
        self.speed_hist.clear()
        self.obs, _ = self.env.reset()
        if self.mannequin:
            self._apply_mannequin()   # reset() drops it back to its posture
        if cmd is not None:
            self.set_cmd(cmd)  # resets resample commands; keep the shared one

    def sample_speed(self) -> None:
        """Record this step's forward speed, in the HEADING frame.

        ``behaviors._base_vel`` (→ ``MicroduckWalkEnv.heading_lin_vel``) is the
        only correct source, and this must never be swapped for the obvious
        ``mj_objectVelocity(..., flg_local=1)``: that returns the trunk's
        INERTIAL (principal-axis) frame, so its "forward" component is
        actually sideways, and a body-axis projection also pays for DIVING —
        a duck falling nose-down scores metres per second while covering no
        ground. That trap already cost this project a reward term that
        rewarded a side shuffle for hours; test_lab pins the frame.

        Reached through the module (not a `from … import`) so the hot
        reload in POST /teach keeps this binding live.

        A body whose env has no heading frame records NOTHING, and
        `forward_speed()` then shows "—": `heading_lin_vel` is
        `MicroduckWalkEnv`'s, an arm env has no trunk to measure and a
        `KinematicIdle` never moves, so a zero here would be a made-up
        reading rather than a missing one.
        """
        if not hasattr(self.env, "heading_lin_vel"):
            return
        self.speed_hist.append(float(behaviors_mod._base_vel(self.env)[0]))

    def forward_speed(self) -> float | None:
        """Smoothed forward speed in m/s, or None when the window is empty
        (the single tick right after a reset) — the UI shows "—" rather than
        inventing a zero."""
        if self._arena is not None and self._arena_slot is not None:
            return round(self._arena.speed(self._arena_slot), 3)
        if not self.speed_hist:
            return None
        mean = sum(self.speed_hist) / len(self.speed_hist)
        # A blown-up sim puts NaN/inf in qvel, and json.dumps would then emit a
        # bare `NaN` into the frame — invalid JSON, so the BROWSER's JSON.parse
        # throws and the viewer loses the whole frame, not just this cell.
        return round(mean, 3) if math.isfinite(mean) else None

    def pose_payload(self) -> list[list[float]]:
        """One pose per body of `GET /scene`, IN ITS ORDER.

        The viewer zips this list against the scene's bodies positionally, so
        the two have to be the same shape. They are NOT: the scene carries
        bodies the walk model does not (the bill hangs off the head there), so
        this env has fewer bodies than the scene has. Emit in SCENE order and
        look each body up by NAME; a body the
        walk model does not have rides its scene parent, which is where the
        bill actually hangs."""
        d, m = self.env.data, self.env.model
        out = []
        mapping = (_scene_to_env(m) if self.robot == "microduck"
                   else _robot_scene_to_env(m, self.robot))
        if self._arena is not None and self._arena_slot is not None:
            # 竞技场里这只鸭子的 body 名字都带 `_k` 后缀 —— 按名字到共享模型里
            # 重新解析一遍，场景顺序不变，前端照旧按位置 zip。
            am = self._arena.model
            k = self._arena_slot
            by_name = {am.body(i).name: i for i in range(am.nbody)}
            for env_b, parent_b in mapping:
                b = env_b if env_b >= 0 else parent_b
                name = m.body(b).name
                aid = by_name.get(f"{name}_{k}", 0)
                p, q = self._arena.data.xpos[aid], self._arena.data.xquat[aid]
                out.append([round(float(v), 4) for v in (*p, *q)])
            return out
        for env_b, parent_b in mapping:
            b = env_b if env_b >= 0 else parent_b
            p, q = d.xpos[b], d.xquat[b]
            out.append([round(float(v), 4) for v in (*p, *q)])
        return out


# ------------------------------------------------------------ policy loading

@lru_cache(maxsize=32)
def _scene_to_env(model) -> tuple[tuple[int, int], ...]:
    """For each body of `GET /scene`, in scene order: (index of the body of
    the same name in `model`, or -1; index of its scene PARENT resolved the
    same way). Cached per model — the scene's body list is static."""
    from .world.compose import scene_model

    sm = scene_model()
    by_name = {model.body(b).name: b for b in range(model.nbody)}
    out: list[tuple[int, int]] = []
    for b in range(sm.nbody):
        own = by_name.get(sm.body(b).name, -1)
        par = by_name.get(sm.body(int(sm.body_parentid[b])).name, 0)
        out.append((own, par))
    return tuple(out)


@lru_cache(maxsize=4)
def _robot_scene_to_env(model, robot: str) -> tuple[tuple[int, int], ...]:
    """`_scene_to_env` for a body that is not the duck.

    Same contract: one (own, parent) pair per body of `GET /scene?robot=<id>`,
    IN THAT ORDER, resolved by NAME. The viewer zips the streamed poses
    against the scene's body list positionally, so a robot whose training
    scene and visual scene were compiled from different files (they are —
    the visual one has no floor) must still line up name by name.

    Generic since Phase 1b: the names come from the BODY's own
    `visual_scene()` (`lab/robots.scene_body_names`), so MARS's 18 bodies and
    a Menagerie quadruped's line up exactly as the G1's did, with no branch
    here. A body whose assets are gone raises, which is the same
    `KeyError`-shaped absence the `g1` check used to produce.
    """
    names = lab_robots.scene_body_names(robot)
    by_name = {model.body(b).name: b for b in range(model.nbody)}
    out: list[tuple[int, int]] = []
    for name in names:
        own = by_name.get(name, -1)
        # The parent of an unknown body is the world (index 0): a body the
        # env does not have rides the root rather than sitting at the origin.
        out.append((own, 0))
    return tuple(out)


#: Every time a non-duck body was built from duck-shaped preview kwargs with
#: no task — see `Duck._make_env`. Empty is the invariant;
#: `test_a_preview_env_NAMES_THE_TASK_for_every_body` keeps it that way, and
#: this list is how a test sees the fallback actually fire.
MISROUTED_PREVIEWS: list[tuple[str, str]] = []


def _onnx_infer(path: Path):
    import onnxruntime as ort
    # One thread per session, like brain_env's walker. The lab steps its whole
    # roster serially in one frame loop, so a session's own thread pool can
    # never overlap with anything — but ORT's DEFAULT is a thread per core, so
    # an 8-duck roster meant 8 pools of N spinning threads in this one process,
    # competing with the trainer subprocess a teach run just launched.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts)
    in_name = sess.get_inputs()[0].name

    # What this brain expects to be fed. The roster can hold two bodies now,
    # and a policy stepped in the wrong one runs happily on garbage.
    shape = sess.get_inputs()[0].shape
    want = int(shape[1]) if (len(shape) == 2 and isinstance(shape[1], int)) \
        else None

    def infer(obs: np.ndarray) -> np.ndarray:
        o = obs
        # A HANDOFF PARTNER NEED NOT READ THE SAME VECTOR. Asimov's get-up
        # takes 390 floats (5 stacked frames of Menlo's 78, NEWEST LAST) and
        # their shipped walker takes 78, so once a get-up behavior declares
        # `handoff_policy="asimov1-shipped"` the lab hands the stacked vector
        # to a single-frame policy and ORT raises `Got: 390 Expected: 78` —
        # inside the 50 Hz loop, which is how a body gets dropped from the
        # stage (`handoff_recenter` did exactly that with `Got: 78 Expected:
        # 61`).
        #
        # The slice is deliberately NARROW: only when the incoming width is
        # an exact MULTIPLE of what the model wants, which is what frame
        # stacking produces (390 = 5 x 78). A duck's 61-obs policy fed an
        # Asimov's 390 gives 390 % 61 = 24, so it still raises instead of
        # silently running on the last 61 floats of another robot — the
        # whole point of the `obs_dim` guard below.
        if want is not None and o.shape[-1] != want:
            if o.shape[-1] > want and o.shape[-1] % want == 0:
                o = o[-want:]
        return sess.run(None, {in_name: o[None]})[0][0].astype(np.float32)

    if want is not None:
        infer.obs_dim = want
    return infer


def _checkpoint_infer(zip_path: Path, vecnorm_path: Path):
    import pickle

    import torch
    from stable_baselines3 import PPO

    from .export_onnx import OnnxWalkPolicy

    model = PPO.load(str(zip_path), device="cpu")
    with open(vecnorm_path, "rb") as f:
        vn = pickle.load(f)
    wrapper = OnnxWalkPolicy(model.policy, vn.obs_rms.mean, vn.obs_rms.var, vn.clip_obs).eval()

    def infer(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return wrapper(torch.tensor(obs[None])).numpy()[0].astype(np.float32)
    infer.obs_dim = int(model.policy.observation_space.shape[0])
    return infer


def _run_mtime(run: Path) -> float | None:
    """A run's newest-artifact timestamp (epoch seconds, float): policy.onnx
    is the finished product; live.onnx then progress.jsonl cover runs still
    training or stopped before export. None for a dir with none of them."""
    for name in ("policy.onnx", "live.onnx", "progress.jsonl"):
        f = run / name
        if f.exists():
            return f.stat().st_mtime
    return None


def _run_size(run: Path) -> int:
    """Bytes a run dir occupies, checkpoints included — what deleting it
    frees. The delete confirmation shows this, so a user can tell a 4 MB
    scratch run from the 900 MB chain that is eating the disk. Unreadable
    entries are skipped rather than failing the whole listing."""
    total = 0
    for f in run.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            continue
    return total


# Curriculum-chain run names: teach-<behavior>-<hash>-sN. The palette folds
# the stages of one chain into a single family row.
_CHAIN_RE = re.compile(r"^(teach-.+)-s(\d+)$")


# --- robots: every answer below is the registry's, via lab/robots.py -------
#
# `docs/mars-roadmap.md` counted 15 `"g1"` literals in this file, and §6.4's
# fix is that a body ANSWERS instead of being branched on. What remains here
# are thin re-exports, kept under the names the rest of this module, the
# tests and the viewer's HTTP surface already address.

#: Which body a policy drives — see `lab/robots.policy_robot` (it resolves the
#: policy's own CONTRACT now, which is what lets a stamped .onnx answer for
#: itself after it has been moved away from its run directory).
policy_robot = lab_robots.policy_robot

#: One-click asset downloads, PER BODY (`POST /robots/{id}/fetch`). It was one
#: module-level dict called `_G1_FETCH`, so a MARS download would have shown
#: up in the palette as a G1 one.
start_fetch = lab_robots.start_fetch

#: What a SENTENCE calls a body ("teach the {noun} a trick").
robot_noun = lab_robots.robot_noun

#: The palette's robot switch. Every `registry.ids()` entry, `ready` per body.
available_robots = lab_robots.available_robots


#: The RECIPE a run practised, as a behaviors id — what the palette groups
#: "Our runs" by. Through `Body.tasks()` now, so a body's recipes are the
#: body's (`lab/robots.run_trick`).
run_trick = lab_robots.run_trick


def trick_names(policies: list[dict]) -> dict[str, dict]:
    """Heading text for every trick id `policies` mentions: the recipe's own
    title and emoji. An id with no recipe behind it (a bare task name, a
    recipe since deleted) is left out and the palette shows the id."""
    out: dict[str, dict] = {}
    for tid in {p["trick"] for p in policies if p.get("trick")}:
        b = behaviors_mod.BEHAVIORS.get(tid)
        if b is not None:
            out[tid] = {"title": b.title, "emoji": b.emoji}
    return out


def discover_policies(me: int | None = None) -> list[dict]:
    """Everything assignable, grouped for the palette. Run entries carry
    `mtime` (epoch seconds, see _run_mtime) and are sorted newest-first —
    the user couldn't tell which run was fresh from bare name chips. Stage
    runs additionally carry `chain` (the prefix without -sN) and `stage`
    (1-based) so the panel can group a curriculum chain as one family.
    `sizeBytes` (run entries) is what deleting the run would free — the
    palette's delete confirmation shows it.
    `me` is the asking seat: run entries then also say `mine` and
    `canDelete`, so the palette can show U07's model as U07's (colour +
    U0x prefix) and only offer Delete where it would be allowed."""
    # Every body's SHIPPED drop, from the body (`Body.shipped_policies`).
    # This was two hand-written blocks — a `pollen` glob and a `g1`
    # try/except — and a third body would have been a third. A body that
    # ships nothing contributes nothing and its section disappears from the
    # palette, which is MARS's case: Innate's learned skills are ACT
    # checkpoints trained from demonstrations, not ONNX, and `innate-os`
    # vendors none.
    out: list[dict] = list(lab_robots.shipped_entries())
    run_entries: list[dict] = []
    ckpt_entries: list[dict] = []
    if RUNS_DIR.exists():
        runs = [r for r in RUNS_DIR.iterdir() if r.is_dir()]
        # mtime descending, name as the tiebreak so the order is stable.
        runs.sort(key=lambda r: (-(_run_mtime(r) or 0.0), r.name))
        for run in runs:
            # 跑完的用 policy.onnx；中途停掉的只有 live.onnx（最新快照）—— 那也是
            # 一个能跑的 ONNX，标成「未完成」放进列表。之前只认 policy.onnx，
            # 于是「练到一半停下来」的模型在策略库里根本看不到，学生以为丢了。
            policy_file = run / "policy.onnx"
            partial = False
            if not policy_file.exists():
                live = run / "live.onnx"
                if live.exists():
                    policy_file, partial = live, True
            if policy_file.exists():
                # 显示名用「动作名 + 短 id」：目录名是 teach-imitate-鞠躬-d91a41，
                # 直接摆出来学生分不清哪条是哪条；id 仍然是完整目录名。
                shown = run.name
                for_prefix = run.name[len("teach-"):] if run.name.startswith("teach-") else run.name
                parts = for_prefix.rsplit("-", 1)
                if len(parts) == 2 and len(parts[1]) == 6:
                    body = parts[0]
                    for beh in ("imitate-", "stand-", "kick_right-", "getup-"):
                        if body.startswith(beh):
                            body = body[len(beh):]
                            break
                    if body:
                        shown = f"{body} · {parts[1]}"
                entry = {"id": f"run:{run.name}", "label": shown,
                         "group": "runs", "path": str(policy_file),
                         "robot": policy_robot(run),
                         "mtime": _run_mtime(run),
                         "sizeBytes": _run_size(run)}
                # Whose model is this? A shared palette is the point of the
                # seats — U03 must be able to see that U07's run is U07's
                # before dropping it on a duck or exporting it. Runs trained
                # before seats existed have no owner.json: seat None, no chip.
                if partial:
                    # UI 用这个字段说清楚：能拖、能预览，但还没练完。
                    entry["partial"] = True
                    entry["label"] = f"{entry['label']}（未完成）"
                owner_seat = run_owner(run)
                if owner_seat is not None:
                    entry["seat"] = owner_seat
                    entry["seatTag"] = seat_tag(owner_seat)
                    entry["seatColor"] = seat_color(owner_seat)
                if me is not None:
                    entry["mine"] = owner_seat == me
                    entry["canDelete"] = me == 0 or owner_seat == me
                # A duck lab lists duck runs only. A g1/one-leg run stays on
                # disk and stays loadable by path, it just is not a training
                # option the palette offers.
                if not lab_robots.robot_allowed(entry["robot"]):
                    continue
                # What a PERSON reads (run_record.py): the chip's title, the
                # measured sentence behind it, and the ★ on the stage of a
                # chain worth using. Absent for a run nobody has described —
                # the panel falls back to the directory name, as it always
                # did. `label` stays the run NAME whatever the title says:
                # it is the identifier --init-from and the docs address.
                label = run_record.read_label(run)
                if label.get("title"):
                    entry["title"] = str(label["title"])
                if label.get("note"):
                    entry["note"] = str(label["note"])
                if label.get("pick"):
                    entry["pick"] = True
                trick = run_trick(run, entry["robot"])
                if trick:
                    entry["trick"] = trick
                m = _CHAIN_RE.match(run.name)
                if m:
                    entry["chain"] = m.group(1)
                    entry["stage"] = int(m.group(2))
                run_entries.append(entry)
            for z in sorted(run.glob("checkpoints/model_*_steps.zip"),
                            key=lambda p: int(p.stem.split("_")[1])):
                steps = z.stem.split("_")[1]
                vn = z.parent / f"model_vecnormalize_{steps}_steps.pkl"
                if vn.exists() and lab_robots.robot_allowed(policy_robot(run)):
                    label = f"{run.name}@{int(steps) // 1000}k"
                    ckpt_entries.append({"id": f"ckpt:{label}", "label": label,
                                         "group": "checkpoints", "path": str(z),
                                         "robot": policy_robot(run)})
    return out + run_entries + ckpt_entries


# Run names as they arrive off the wire on DELETE /runs/{name}. Restrictive on
# purpose (same reasoning as clip_path): the string selects a DIRECTORY TREE to
# erase, so no separators, no leading dot, nothing that could climb out of
# runs/.
RUN_NAME_RE = re.compile(r"^[\w][\w.\-]{0,95}$")   # \w 含中日韩：鞠躬、磕头这类动作名
                                                     # 之前只允许 ASCII，中文名 run 连删除都被拒


_EXPORTING: set[str] = set()
_EXPORT_LOCK = threading.Lock()


def start_export(run: Path) -> None:
    """Export a finished run's `policy.onnx`, off the sim loop.

    **A run without `policy.onnx` is INVISIBLE.** `discover_policies` lists a
    run only `if (run / "policy.onnx").exists()`, and nothing on the teach
    path ever wrote one: a job trained its full budget, saved `model.zip`,
    `vecnormalize.pkl` and its terminal record, set `status = "done"` — and
    then simply never appeared in the palette. The user had to know to run
    `export-walk` by hand on a directory name they had no way to see. On
    2026-10-06 that was **338 of 1085** trained runs on this machine,
    including the from-scratch get-up chain whose entire purpose was to be
    looked at, and it read as the lab losing the training run.

    Called for EVERY stage as it finishes, not just a chain's last one: a
    curriculum's stages are each a policy worth comparing (`--pick` names the
    one worth using, and on the G1 kick chain that was stage 3 of 4), and
    exporting only the tail is what left `…-s1` through `…-s4` unlistable.

    Off the caller's thread because `export` loads the checkpoint and traces
    the network, and this is reached from the 50 Hz poll.
    """
    with _EXPORT_LOCK:
        if run.name in _EXPORTING:
            return
        _EXPORTING.add(run.name)

    def work() -> None:
        try:
            onnx = run / "policy.onnx"
            model = run / "model.zip"
            if not model.exists():
                print(f"[lab] {run.name}: nothing to export (no model.zip)",
                      flush=True)
                return
            # Re-export when the CHECKPOINT is newer than the artefact. Both
            # halves matter: "a stale artefact is not a fresh one" (AGENTS.md)
            # cost this repo a policy scored from a 98 k-step checkpoint, and
            # a NEWER `policy.onnx` is someone's deliberate export of a chosen
            # checkpoint, which this must not clobber.
            if onnx.exists() and onnx.stat().st_mtime >= model.stat().st_mtime:
                return
            from .export_onnx import export
            export(run, onnx)
            # The board wants the bundle, not a bare graph: write the contract
            # and manifest beside it here too, so a run re-exported by the lab
            # server is as importable as one exported by the trainer.
            try:
                from .deploy_bundle import build_bundle
                build_bundle(run)
            except Exception as bundle_exc:
                print(f"[lab] {run.name} deploy bundle skipped: "
                      f"{type(bundle_exc).__name__}: {bundle_exc}", flush=True)
            print(f"[lab] exported {run.name}/policy.onnx — it is in the "
                  f"palette now", flush=True)
        except Exception as exc:        # a contract refusal, a bad checkpoint
            print(f"[lab] {run.name} export failed: "
                  f"{type(exc).__name__}: {exc}", flush=True)
        finally:
            with _EXPORT_LOCK:
                _EXPORTING.discard(run.name)

    threading.Thread(target=work, name=f"export-{run.name}",
                     daemon=True).start()


def exporting_runs() -> list[str]:
    """Runs whose `policy.onnx` is being written right now.

    The palette refetches on the training -> done transition, which lands
    BEFORE a background export has produced the file — so without this the
    run the user just watched train still would not appear until they poked
    the panel. Streamed so the panel can poll while it is non-empty, exactly
    as it already does for a robot download (`robots.some(r => r.fetching)`).
    """
    with _EXPORT_LOCK:
        return sorted(_EXPORTING)


def run_dir(name: str) -> Path:
    """Path of a run directory inside RUNS_DIR, or ValueError.

    fullmatch, not match: `$` also matches before a trailing newline, so
    `.match()` waved through "my-run\\n" — and this name reaches a spawned
    trainer's --init-from. No real run name ends in one (all 373 on disk
    validate identically either way), so this only ever rejects more."""
    if not isinstance(name, str) or not RUN_NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError("run name must be 1-96 chars of letters, digits, "
                         "Chinese/Japanese/Korean, dot, dash or underscore, "
                         "starting alphanumeric")
    return RUNS_DIR / name


def chain_run_names(name: str) -> list[str]:
    """Every EXISTING run dir belonging to chain `name`: the stage runs
    <name>-s1, -s2, … in stage order, plus a bare <name> dir if one exists
    (a non-curriculum job trained under the same base name). Used by
    DELETE /runs/{name}?chain=true so a five-stage trick goes in one act
    instead of five half-confirmed ones."""
    if not RUNS_DIR.exists():
        return []
    staged: list[tuple[int, str]] = []
    bare: list[str] = []
    for d in RUNS_DIR.iterdir():
        if not d.is_dir():
            continue
        m = _CHAIN_RE.match(d.name)
        if m and m.group(1) == name:
            staged.append((int(m.group(2)), d.name))
        elif d.name == name:
            bare.append(d.name)
    return bare + [n for _, n in sorted(staged)]


def training_run_names(st: "LabState") -> set[str]:
    """Run names the ACTIVE job owns — its current stage plus every other
    stage of the same chain. A chain stage warm-starts from the previous
    stage's dir, so deleting an already-finished stage mid-chain would break
    the launch of the next one; the whole chain is off limits until the job
    stops."""
    # EVERY training job, not just the newest. With one job these are the
    # same set; with several concurrent ones, guarding only the active job
    # would let a delete pull the run dir out from under another live
    # trainer mid-chain.
    jobs = [j for j in getattr(st, "jobs", []) if j.status == "training"]
    if not jobs:
        return set()
    dirs = [] if not RUNS_DIR.exists() else list(RUNS_DIR.iterdir())
    names: set[str] = set()
    for job in jobs:
        base = job._base_name
        names |= {job.run_name, base} | {
            d.name for d in dirs
            if d.is_dir() and (m := _CHAIN_RE.match(d.name))
            and m.group(1) == base
        }
    return names


def delete_runs(names: list[str], st: "LabState | None" = None) -> dict:
    """Erase run directories. All-or-nothing on the guards: if ANY target is
    off limits (bad name, missing, still training) nothing is deleted, so a
    chain can't end up half-gone. Returns {deleted, freedBytes}.

    Deleting a run does NOT disturb ducks already running its brain — an
    onnx session is loaded in memory and keeps stepping. They simply drop out
    of the roster on the next lab restart (restore_ducks skips entries whose
    file is gone)."""
    active = training_run_names(st) if st is not None else set()
    targets: list[Path] = []
    for name in names:
        d = run_dir(name)                       # raises ValueError on junk
        if name in active:
            raise PermissionError(
                f"“{name}” belongs to the job training right now — stop the "
                f"training first")
        if not d.is_dir():
            raise FileNotFoundError(name)
        targets.append(d)
    if not targets:
        raise FileNotFoundError(", ".join(names) or "(nothing)")
    freed = 0
    deleted: list[str] = []
    for d in targets:
        freed += _run_size(d)
        shutil.rmtree(d)
        deleted.append(d.name)
        # A cached infer keeps a deleted policy assignable by id — drop it so
        # a stale palette chip fails honestly instead of resurrecting it.
        _infer_cache.pop(f"run:{d.name}", None)
        for key in [k for k in _infer_cache if k.startswith(f"ckpt:{d.name}@")]:
            _infer_cache.pop(key, None)
    return {"deleted": deleted, "freedBytes": freed}


_infer_cache: dict[str, object] = {}


def load_policy_infer(policy_id: str):
    """Resolve a palette id to an infer callable (cached). Runs in a thread."""
    if policy_id in _infer_cache:
        return _infer_cache[policy_id]
    entry = next((p for p in discover_policies() if p["id"] == policy_id), None)
    if entry is None:
        raise KeyError(policy_id)
    adapter = str(entry.get("adapter") or "")
    if adapter:
        # NOT cached: an adapter carries the episode state its policy needs
        # (openhorizon's get-up keeps a 5-frame observation ring), so two
        # ducks sharing one instance would feed each other's frames. The ORT
        # SESSION is still shared — that part is stateless.
        return _adapter_infer(adapter)
    path = Path(entry["path"])
    if path.suffix == ".onnx":
        infer = _onnx_infer(path)
    else:
        steps = path.stem.split("_")[1]
        infer = _checkpoint_infer(path, path.parent / f"model_vecnormalize_{steps}_steps.pkl")
    _infer_cache[policy_id] = infer
    return infer


def _adapter_infer(adapter: str):
    """Build a fresh stateful policy adapter from its `<kind>:<name>` id.

    The indirection exists so a palette entry can name a controller this
    server does not know how to construct — openhorizon's get-up takes 375
    inputs and this lab speaks 78, and the adapter is what reconciles them
    (it stacks 5 frames of Menlo's own layout; see
    `robots/asimov_openhorizon`).
    """
    kind, _, name = adapter.partition(":")
    if kind == "openhorizon":
        from .robots import asimov_openhorizon as _oh
        return _oh.OpenHorizonPolicy(name or "getup")
    raise KeyError(f"unknown policy adapter {adapter!r}")


def _same_run_dir(p: Path) -> bool:
    """Is `p` the run dir that `run:<p.name>` resolves to?

    is_trick_duck() and the palette both address a run by BARE NAME under
    RUNS_DIR, so tagging a duck `run:<name>` is only honest when the directory
    it came from really is that one. A run dir given by some other path
    (a scratch copy, another checkout, MICRODUCK_RUNS_DIR pointing elsewhere)
    keeps policy_id=None and the old conservative behavior."""
    try:
        return p.resolve() == (RUNS_DIR / p.name).resolve()
    except OSError:
        return False


def build_ducks(args) -> list[Duck]:
    ducks: list[Duck] = []

    def add(label, infer, policy_id=None, onnx_path=None, robot=None):
        ducks.append(Duck(f"d{len(ducks)}", label, infer, seed=len(ducks),
                          policy_id=policy_id, onnx_path=onnx_path,
                          robot=robot or policy_robot(onnx_path)))

    if args.checkpoints:
        run = Path(args.checkpoints)
        zips = sorted(run.glob("checkpoints/model_*_steps.zip"),
                      key=lambda p: int(p.stem.split("_")[1]))
        robot = policy_robot(run)
        for z in zips:
            steps = z.stem.split("_")[1]
            vn = z.parent / f"model_vecnormalize_{steps}_steps.pkl"
            if vn.exists():
                label = f"{run.name}@{int(steps) // 1000}k"
                add(label, _checkpoint_infer(z, vn), policy_id=f"ckpt:{label}",
                    robot=robot)
        if (run / "policy.onnx").exists():
            add(f"{run.name}@final", _onnx_infer(run / "policy.onnx"),
                onnx_path=str(run / "policy.onnx"), robot=robot)

    for spec in args.policies:
        p = Path(spec)
        # A PALETTE ID first. A fetched policy (openhorizon's get-up, the
        # shipped ones) has no run directory and needs its ADAPTER: their
        # get-up reads 375 floats TERM-major where ours reads 390 FRAME-major,
        # so `_onnx_infer` on the bare file hands the session the wrong
        # observation and the body is dropped on its first tick. `.onnx` paths
        # and run dirs below are unchanged; this only adds a spelling the CLI
        # could not express at all, which is why their policy could only be
        # compared from the browser palette.
        if p.suffix != ".onnx" and not p.exists():
            hit = next((e for e in discover_policies()
                        if e["id"] == spec), None)
            if hit is not None:
                add(hit.get("label") or spec, load_policy_infer(spec),
                    policy_id=spec,
                    onnx_path=(str(hit["path"])
                               if str(hit.get("path", "")).endswith(".onnx")
                               else None),
                    robot=hit.get("robot"))
                continue
            print(f"[lab] skipping {spec}: not a run dir, .onnx, or palette id")
            continue
        if p.suffix == ".onnx":
            add(p.parent.name if p.name == "policy.onnx" else p.stem,
                _onnx_infer(p), onnx_path=str(p))
        elif p.is_dir():
            onnx = p / "policy.onnx"
            if not onnx.exists() and (p / "model.zip").exists():
                from .export_onnx import export
                export(p, onnx)
                print(f"[lab] exported {onnx} on the fly")
            if onnx.exists():
                # policy_id, not just a label: is_trick_duck() classifies on a
                # "run:" prefix, so without this a run dir passed on the CLI is
                # not recognised as a trick and the lab drives it with the
                # WASD velocity command. For a ball/trick brain that command is
                # pure out-of-distribution noise — `duck-lab runs/find_ball`
                # measured 1058 falls and r̄ -3.2 in four minutes, while the
                # identical dir dropped from the 🧠 palette (which does set
                # policy_id) stood there quite happily.
                same = _same_run_dir(p)
                add(p.name, _onnx_infer(onnx),
                    policy_id=f"run:{p.name}" if same else None,
                    onnx_path=str(onnx))
            else:
                print(f"[lab] skipping {p}: no policy.onnx / model.zip")
        else:
            print(f"[lab] skipping {spec}: not an .onnx or run dir")
    if not ducks and not getattr(args, "world", None):
        # 一条训练结果都没有：老师清空过 runs/，或者刚装好。以前这里是直接
        # SystemExit，于是"清空旧策略"会把教室一起关在门外 —— 现在退回出厂
        # 策略开门，页面照常用，想要别的脑子再从 🧠 策略库拖。
        from .lab.robots import POLICIES_DIR
        shipped = sorted(POLICIES_DIR.glob("*.onnx")) if POLICIES_DIR.exists() else []
        if shipped:
            print(f"[lab] no runs — booting on the shipped {shipped[0].name}")
            add(shipped[0].stem, _onnx_infer(shipped[0]),
                policy_id=f"pollen:{shipped[0].stem}", onnx_path=str(shipped[0]))
        else:
            raise SystemExit(
                "no ducks — pass run dirs or .onnx paths (or --world <scenario>)")
    return ducks


# ------------------------------------------------------------ training jobs


#: Every `MICRODUCK_*` knob an env class declares as a `*_ENV` constant, plus
#: the lab's own run-scoped ones. Collected from the classes themselves so a new
#: knob needs no second list to stay in sync.
_LAB_OWN_ENV_KEYS = frozenset({
    "MICRODUCK_CLIP", "MICRODUCK_RUNS_DIR", "MICRODUCK_RUN_TITLE",
    "MICRODUCK_BASE_ENVS",
})


@functools.lru_cache(maxsize=1)
def known_env_keys() -> frozenset[str]:
    """Every `MICRODUCK_*` name the PACKAGE mentions, read off its source.

    A source scan and not a registry of `*_ENV` class constants: most knobs are
    read inline (`os.environ.get("MICRODUCK_MOSS_PICK_RUNG")`), so collecting
    only the declared constants found 14 of them and would have REFUSED every
    real MOSS knob. A guard that rejects working input is worse than no guard,
    so this is deliberately a superset — it catches typos, not misuse.
    """
    pat = re.compile(r"MICRODUCK_[A-Z0-9_]+")
    found: set[str] = set(_LAB_OWN_ENV_KEYS)
    root = Path(__file__).resolve().parent
    for f in root.rglob("*.py"):
        try:
            found.update(pat.findall(f.read_text()))
        except OSError:
            continue
    return frozenset(found)


def unknown_env_keys(env: dict[str, str]) -> None:
    """Refuse a `/teach` request that names a knob nothing reads.

    THE BUG THIS EXISTS FOR. Three Asimov get-up runs were launched with a
    `track_tol` knob spelled `..._ASIMOV_GETUP_TOL`. The real name is
    `MICRODUCK_ASIMOV_GETUP_TRACK_TOL`, so all three silently trained at the
    recipe's default 0.25 while being described, in writing, as 0.90 runs. A
    misspelled knob is not a smaller version of the experiment — it is a
    different one, reported under the wrong name, and `run.json` is the only
    place it shows (which is the same reason `train_env_kwargs` exists at all).

    A typo is the common case, so the message names the nearest real knob.

    `known_env_keys` reads the package SOURCE, so a wrong name written out in
    full anywhere in it becomes "known" — this docstring named the typo it was
    built to catch and silently whitelisted it. Spell bad examples with a
    leading ellipsis, and keep in mind a comment can widen this set.
    """
    import difflib
    import os.path

    known = known_env_keys()
    bad = sorted(k for k in env if k.startswith("MICRODUCK_") and k not in known)
    if not bad:
        return

    def rank(k: str, cand: str) -> tuple:
        # Shared PREFIX first, then shared SUFFIX, then similarity. A plain
        # difflib ratio ranked `..._GETUP_LAG` above `..._GETUP_TRACK_TOL` for
        # the typo `..._GETUP_TOL`, because the right answer is LONGER — and an
        # inserted word is the typo this is for.
        pre = len(os.path.commonprefix([k, cand]))
        suf = len(os.path.commonprefix([k[::-1], cand[::-1]]))
        return (pre, suf, difflib.SequenceMatcher(None, k, cand).ratio())

    lines = []
    for k in bad:
        near = sorted(known, key=lambda c: rank(k, c), reverse=True)[:2]
        near = [c for c in near if rank(k, c)[0] > len("MICRODUCK_")]
        lines.append(f"  {k}" + (f"   did you mean {' or '.join(near)}?"
                                 if near else "   (nothing reads this)"))
    raise ValueError(
        "these env knobs are not read by anything, so the run would train "
        "under the recipe's defaults while claiming otherwise:\n"
        + "\n".join(lines))


class TrainingJob:
    """One logical teach job: a `train-behavior` subprocess chain + its
    progress/snapshot state.

    `trainee_id` is a CLASS attribute as well as a constructor argument
    because `adopt()` builds a job without running `__init__`: an adopted
    run seats itself in the panel and owns no preview duck, so the historic
    "trainee" is the right answer for it.

    A behavior with a curriculum trains as a SEQUENCE of stages — run names
    `teach-<id>-<hash>-s1`, `-s2`, … — where each stage `--init-from`s the
    previous stage's dir (a cross-dir fine-tune: fresh step budget) under its
    own env knobs. `run_name`/`dir` always point at the ACTIVE stage, so the
    progress tail, live.onnx watcher and helper guards follow the chain
    without knowing about it.

    Practice budget: `steps` is the TEST knob (TEACH_STEPS_OVERRIDE) and
    keeps its own meaning — that many steps for EVERY stage. `budget` is the
    user-facing control: ONE total for the whole job, split across the stages
    in proportion to their declared steps (split_step_budget) so a curriculum
    keeps its shape, with `stage_budgets` ({1-based stage: steps}) replacing
    individual stages outright. `steps` wins over both, so a probe still runs
    a tiny job whatever budget the user last picked.

    Helper scaling: SB3 can't add envs to a live SubprocVecEnv, so scale()
    SIGTERMs the trainer and relaunches it warm — `--init-from` its own run
    dir, same run name (progress.jsonl keeps appending), new `--envs`. The
    relaunch rewinds to the last snapshot, so progress may step back by up to
    one snapshot interval. The `restarting` flag covers the gap for the UI.
    """

    #: Which trainee duck on the stage is this job's window (see the class
    #: docstring for why it is a class attribute too).
    trainee_id: str = "trainee"

    #: Which seat asked for this run — a CLASS default on purpose: adopt()
    #: builds through `__new__` and never runs __init__, and /teach/status
    #: reads `j.owner` on every poll. Without this default a seated (adopted)
    #: run made GET /teach/status raise AttributeError → 500, which killed the
    #: panel's whole status stream (2026-12-17: the 记分板 froze and the chat
    #: said 训练 cancelled while nothing was cancelled).
    owner: int | None = None

    def __init__(self, behavior_id: str, helpers: int = 0,
                 steps: int | None = None, snap_steps: int | None = None,
                 weights: dict[str, float] | None = None,
                 init_from: Path | None = None,
                 stage_weights: dict | None = None,
                 start_stage: int = 1,
                 stage_init_from: Path | None = None,
                 extra_env: dict[str, str] | None = None,
                 budget: int | None = None,
                 stage_budgets: dict | None = None,
                 envs: int | None = None,
                 trainee_id: str = "trainee",
                 owner: int | None = None):
        self.behavior = behaviors_mod.BEHAVIORS[behavior_id]
        #: Which seat asked for this run. Written beside the run (owner.json)
        #: so it survives the server, which is what DELETE /runs and
        #: /teach/stop check — a job object only lives as long as the process.
        self.owner = owner
        # Run-scoped knobs that are not stage knobs — currently the reference
        # CLIP an imitation run tracks, so a user can author several motions
        # in the timeline editor and train whichever one they mean.
        self.extra_env = dict(extra_env or {})
        unknown_env_keys(self.extra_env)
        clip_slug = ""
        if (extra_env or {}).get("MICRODUCK_CLIP"):
            # `\w` 在 Python 3 里包含中日韩字符：以前只允许 [a-zA-Z0-9]，于是
            # 中文动作名（鞠躬、磕头…）统统被删成空串，run 目录变成
            # teach-imitate--a1b2c3 —— 策略库里全是这种名字，谁也认不出哪次是哪次。
            clip_slug = "-" + re.sub(r"[^\w]+", "_", extra_env["MICRODUCK_CLIP"],
                                     flags=re.UNICODE)[:24].strip("_")
        base = f"teach-{behavior_id}{clip_slug}-{uuid.uuid4().hex[:6]}"
        curriculum = tuple(self.behavior.curriculum)
        # An explicit initFrom is the user fine-tuning an EXISTING run —
        # re-running the whole chain would throw away what they chose to
        # keep, so that stays a single run, trained under the FINAL stage's
        # env (the finished trick's spawn window).
        self.stages = curriculum if (curriculum and init_from is None) else ()
        # startStage begins the chain partway (the earlier stages already
        # trained elsewhere) — the caller resolves stage_init_from to the
        # prev-stage run the first launched stage warm-starts from. Overall
        # progress counts only the stages actually being run.
        self._start_idx = (min(max(int(start_stage), 1), len(self.stages)) - 1
                           if self.stages else 0)
        self.stage_idx = self._start_idx
        if self.stages:
            declared = [s.steps for s in self.stages]
            self.run_name = f"{base}-s{self.stage_idx + 1}"
            self._stage_env = dict(self.stages[self.stage_idx].env)
            # Whatever the caller resolved — a prev-stage run for a startStage
            # jump, or a donor brain the whole chain warm-starts from (stage 1
            # included, which is how the chain inherits a skill like standing).
            launch_init = stage_init_from
        else:
            declared = [self.behavior.default_steps]
            self.run_name = base
            self._stage_env = dict(curriculum[-1].env) if curriculum else {}
            launch_init = init_from
        # How long the user asked it to practice, in total, clamped —
        # None means "use what the recipe declares". Kept separate from
        # stage_steps so the sticky value can't drift with a per-stage
        # override folded in.
        self.budget = (None if (budget is None or steps)
                       else max(MIN_STEP_BUDGET,
                                min(int(budget), MAX_STEP_BUDGET)))
        self.stage_budgets = self._clamp_stage_budgets(stage_budgets)
        self.stage_steps = self._resolve_stage_steps(declared, steps)
        self._base_name = base
        # What the CURRENT stage warm-started from — scale() falls back to it
        # when no snapshot exists yet, so a restart can't silently drop a
        # stage's (or fine-tune's, or a startStage jump's) inheritance.
        self._stage_init_from = launch_init
        self.dir = RUNS_DIR / self.run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self._write_owner()
        self.helpers = helpers
        #: This job's slice of `env_budget()`. Concurrent jobs share the
        #: machine, so the second and third get what is left rather than
        #: another full `BASE_ENVS` each.
        self.base_envs = int(envs) if envs else BASE_ENVS
        self.envs = self.base_envs + ENVS_PER_HELPER * helpers
        #: Which trainee duck on the lab stage is THIS job's window. One job
        #: per duck: with several training at once a single well-known
        #: "trainee" would have them all writing over each other's preview.
        self.trainee_id = trainee_id
        # Set by stop(); scale() honours it instead of relaunching (see stop()).
        self.stop_requested = False
        self.total_steps = self.stage_steps[self.stage_idx]  # ACTIVE stage's budget
        self.snap_steps = snap_steps
        # Mirror BehaviorEnv's clamp so the payload shows the weights actually
        # in force, not what a client asked for. Weight keys OUTSIDE the recipe
        # adopt that CATALOG term (the "＋ add a term" channel — BehaviorEnv
        # composes them at launch; unknown keys are dropped here).
        self.weights = self._clamp_weights(weights)
        # Per-stage overrides LAYERED over the behavior-level weights (stage
        # wins per key) — {1-based stage: {key: weight}}. Only meaningful for
        # staged chains; a single-run job (incl. initFrom fine-tunes) ignores
        # them so a fine-tune can't half-apply one stage's crank.
        self.stage_weights: dict[int, dict[str, float]] = (
            self._clamp_stage_weights(stage_weights) if self.stages else {})
        self._refresh_extra_keys()
        self.restarting = False
        # Live handles on the trainer's SubprocVecEnv workers, refreshed by
        # poll() while it is alive — the only way to reach them once it is not.
        self._workers: list[psutil.Process] = []
        self.progress: dict = {"steps": 0, "total": self.total_steps}
        self._offset = 0
        self._live_mtime = 0.0
        # Run dirs whose interrupted-snapshot temps have been cleared. A SET
        # rather than a flag: a chain's stages share the job, so the reset
        # would otherwise have to be remembered in _advance_stage.
        self._swept: set[str] = set()
        self._fps_points: list[tuple[float, float]] = []  # (steps, elapsed_s)
        # Job-lifetime wall clock: elapsed_s restarts with every subprocess
        # (stage handoffs, helper warm-restarts), so the "how long has this
        # been training" number lives here instead. Frozen when the job
        # leaves "training" so a finished run doesn't keep counting.
        self._t0: float | None = time.time()
        self._elapsed_final: float | None = None
        self.status = "training"  # training | done | stopped | failed
        # A launched job creates the trainee/helpers, so its card owns them.
        self.owns_preview_ducks = True
        self.proc = self._launch(init_from=launch_init)

    # Does this job own the trainee/helper ducks? A LAUNCHED job creates them,
    # so dismissing its card takes them along. An ADOPTED one (POST /teach/load,
    # fired by merely selecting a duck) created nothing and must never sweep a
    # roster it did not build — including the one restore_ducks just brought
    # back after a restart.
    #
    # Defaults FALSE and is turned on in __init__, not the other way round:
    # this flag guards an irreversible roster delete, so a construction path
    # that forgets it must fail toward leaving ducks alone. (adopt() builds via
    # cls.__new__ and hand-assigns its fields, so it never runs __init__ — it
    # simply inherits this default.)
    owns_preview_ducks = False

    @classmethod
    def adopt(cls, run_name: str) -> "TrainingJob":
        """Seat a FINISHED run as the panel's current job — no subprocess.

        POST /teach/load uses this so clicking a duck (or dropping a chip on
        the teach panel) pulls that run's recipe up for refinement: the
        payload streams in "done" state, which is exactly the state whose
        sliders unlock and whose ✨ fine-tune targets `run_name`. Built from
        the run's behavior.json (the weights actually trained under — written
        so an inspected run can't show a different scorecard than it ran).
        Always a single-run seat, even for a chain stage: fine-tuning `-s3`
        should warm-start from THAT brain, and retrain re-runs the chain via
        the behavior title as usual. `proc` is None; poll()/stop()/sample()
        guard for it.
        """
        run = RUNS_DIR / run_name
        meta = json.loads((run / "behavior.json").read_text())
        behavior_id = meta.get("behavior")
        if behavior_id not in behaviors_mod.BEHAVIORS:
            raise ValueError(
                f"{run_name} trained behavior {behavior_id!r}, which is no "
                "longer in behaviors.py — nothing to refine")
        self = cls.__new__(cls)
        self.behavior = behaviors_mod.BEHAVIORS[behavior_id]
        # Seated, not launched: created no preview ducks (redundant with the
        # class default, stated here so the contract is visible at the site).
        self.owns_preview_ducks = False
        # The run's clip comes back with it (train_behavior records it), so
        # the card says `Perform “<clip>”` and a fine-tune trains the SAME
        # motion. Older runs predate the record: they seat clip-less.
        clip = meta.get("clip")
        self.extra_env = {"MICRODUCK_CLIP": clip} if clip else {}
        self.stages = ()
        self._start_idx = 0
        self.stage_idx = 0
        self.run_name = run_name
        self._base_name = run_name
        # The run's seat comes back with it: the panel's seat chip and the
        # "/teach/stop may only touch your own run" check both read it.
        self.owner = run_owner(run)
        curriculum = tuple(self.behavior.curriculum)
        self._stage_env = dict(curriculum[-1].env) if curriculum else {}
        self.budget = None
        self.stage_budgets = {}
        steps = int(meta.get("steps") or self.behavior.default_steps)
        self.stage_steps = [steps]
        self._stage_init_from = None
        self.dir = run
        self.helpers = 0
        self.envs = BASE_ENVS
        self.stop_requested = False
        self.total_steps = steps
        self.snap_steps = None
        self.weights = self._clamp_weights(meta.get("weights") or None)
        self.stage_weights = {}
        self._refresh_extra_keys()
        self.restarting = False
        self._workers = []
        self.progress = {"steps": 0, "total": steps}
        self._offset = 0  # poll() replays progress.jsonl → real final numbers
        # live.onnx here is old news, not a fresh snapshot — don't let the
        # first poll() flag it.
        self._live_mtime = time.time()
        # Run dirs whose interrupted-snapshot temps have been cleared. A SET
        # rather than a flag: a chain's stages share the job, so the reset
        # would otherwise have to be remembered in _advance_stage.
        self._swept: set[str] = set()
        self._fps_points = []
        self._t0 = None  # adopted after the fact — its wall clock is unknown
        self._elapsed_final = None
        self.status = "done"
        self.proc = None
        return self

    def _clamp_stage_budgets(self, stage_budgets: dict | None) -> dict[int, int]:
        """Explicit per-stage step counts, 1-based (JSON keys arrive as
        strings), mirroring _clamp_stage_weights. A single-run job has no
        stages to key, so it drops the whole layer."""
        out: dict[int, int] = {}
        if not self.stages:
            return out
        for i, v in (stage_budgets or {}).items():
            try:
                idx, n = int(i), int(v)
            except (TypeError, ValueError):
                continue
            if 1 <= idx <= len(self.stages) and n > 0:
                out[idx] = min(n, MAX_STEP_BUDGET)
        return out

    def _resolve_stage_steps(self, declared: list[int],
                             steps: int | None) -> list[int]:
        """The per-stage budgets this job actually trains under. Precedence,
        narrowest last: the recipe's declared steps → the user's TOTAL budget
        split proportionally → an explicit per-stage number. The test knob
        (`steps`) short-circuits all of it — TEACH_STEPS_OVERRIDE must keep
        meaning "tiny job", not "tiny job unless a budget is sticky"."""
        if steps:
            return [int(steps)] * len(declared)
        out = (split_step_budget(declared, self.budget)
               if self.budget is not None else list(declared))
        for i, v in self.stage_budgets.items():
            out[i - 1] = v
        return out

    def _clamp_weights(self, weights: dict | None) -> dict[str, float]:
        recipe_keys = {t.key for t in self.behavior.terms}
        return {
            k: max(0.0, float(v)) for k, v in (weights or {}).items()
            if k in recipe_keys or k in behaviors_mod.CATALOG
        }

    def _clamp_stage_weights(self, stage_weights: dict | None
                             ) -> dict[int, dict[str, float]]:
        """Same clamp per stage; wire keys are 1-based stage indices (JSON
        keys arrive as strings). Out-of-range stages and empty dicts drop."""
        out: dict[int, dict[str, float]] = {}
        for i, sw in (stage_weights or {}).items():
            try:
                idx = int(i)
            except (TypeError, ValueError):
                continue
            if not 1 <= idx <= len(self.stages):
                continue
            clamped = self._clamp_weights(sw)
            if clamped:
                out[idx] = clamped
        return out

    def _refresh_extra_keys(self) -> None:
        """Adopted catalog terms, unioned across the behavior-level weights
        and every stage's overrides — the card must show a slider row for a
        term any layer adopted."""
        recipe_keys = {t.key for t in self.behavior.terms}
        self.extra_keys = tuple(dict.fromkeys(
            k for src in (self.weights, *self.stage_weights.values())
            for k in src
            if k not in recipe_keys and k in behaviors_mod.CATALOG
        ))

    def stage_launch_weights(self) -> dict[str, float]:
        """What the ACTIVE stage actually trains under: behavior-level weights
        with this stage's overrides layered on top (stage wins per key)."""
        return {**self.weights, **self.stage_weights.get(self.stage_idx + 1, {})}

    def set_stage_weights(self, stage_weights: dict | None) -> bool:
        """Replace the whole per-stage override map (the panel sends it in
        full). Future stages pick the new values up at their handoff launch
        (_launch re-reads the map). Returns True when the ACTIVE stage's
        merged weights changed — the caller then warm-restarts it via
        scale() with the current helper count (the helper-join pattern:
        terminate, relaunch --init-from the stage's own snapshot)."""
        if not self.stages:
            return False
        before = self.stage_launch_weights()
        self.stage_weights = self._clamp_stage_weights(stage_weights)
        self._refresh_extra_keys()
        return self.stage_launch_weights() != before

    def clip_name(self) -> str | None:
        return self.extra_env.get("MICRODUCK_CLIP")

    def display_title(self) -> str:
        """What the panel and the trainee duck are called. An imitation run is
        about a SPECIFIC authored motion, so it says which one."""
        clip = self.clip_name()
        return f"Perform “{clip}”" if clip else self.behavior.title

    def _behavior_card(self) -> dict:
        card = behaviors_mod.behavior_card(self.behavior, extra_keys=self.extra_keys)
        clip = self.clip_name()
        if clip:
            card["title"] = self.display_title()
            card["clip"] = clip
        return card

    def stage_env(self) -> dict[str, str]:
        """The ACTIVE stage's env knobs — what the lab mirrors onto the
        trainee's preview env. Includes `extra_env` (the run's MICRODUCK_CLIP)
        because the trainer subprocess merges the same two dicts into its
        environment (see _launch): an imitation run whose clip only rode
        extra_env gave the preview duck the recipe's DEFAULT clip, so the
        watched duck tracked a different motion than the one training."""
        return self._job_env()

    def _job_env(self) -> dict[str, str]:
        """The knobs this job runs under — ONE definition, so the preview env
        and the trainer subprocess cannot disagree.

        For a STAGED chain the stage wins: the stage IS the recipe, and a
        request must not quietly redefine a rung of it.

        For a single-run `initFrom` fine-tune the REQUEST wins, because there
        is no stage the person chose — `_stage_env` there is only the final
        stage's knobs borrowed as a default. `TeachRequest.env` documents itself
        as the escape hatch for exactly this case ("an initFrom fine-tune has no
        stage, so it inherits the LAB's own environment"), and with the staged
        order applied to a single run it was silently dropped: a fine-tune of
        the Asimov get-up launched with
        `env={"MICRODUCK_ASIMOV_GETUP_START": "pike,quadruped"}` recorded the
        full seven-rung set instead and trained the wrong experiment for 8192
        steps before `run.json` gave it away (2026-10-04).
        """
        if self.stages:
            return {**self.extra_env, **self._stage_env}
        return {**self._stage_env, **self.extra_env}

    def _write_behavior_record(self) -> None:
        """Name the RECIPE on the run, whichever trainer produced it.

        `train_behavior.py` writes `behavior.json`; `train.py` — the trainer
        every NON-DUCK body uses — does not. So no Asimov, G1, MOSS or MARS
        teach run has ever carried one, and `/teach/load` refuses a run
        without it ("predates recipe records"). The consequence was not
        subtle: on 2026-10-10 the best get-up this project has — 24/24 rises,
        a 7.00 s hold — could not be put on the stage at all, so Jonathan
        spent an afternoon watching training runs that did not stand while
        the one that did sat in `runs/` unloadable.
        
        Written by the LAB rather than by either trainer, because the lab is
        the only place that knows the recipe behind a job regardless of which
        trainer it spawns. Non-fatal: a run that cannot write this still
        trains, it just stays unloadable, which is the old behaviour.
        """
        rec = self.dir / "behavior.json"
        if rec.exists():
            return
        try:
            rec.write_text(json.dumps({
                "behavior": self.behavior.id,
                "steps": self.total_steps,
                "weights": dict(self.weights or {}),
                "env": dict(self._job_env()),
            }, indent=2))
        except OSError:
            pass

    def _launch(self, init_from: Path | None) -> subprocess.Popen:
        self._write_behavior_record()
        if self.behavior.trainer:
            # Another body's task: its own trainer, same artifacts. train.py
            # writes progress.jsonl + live.onnx exactly as train_behavior
            # does, which is what makes the job watchable in the panel.
            cmd = [sys.executable, *self.behavior.trainer,
                   "--run-name", self.run_name, "--envs", str(self.envs),
                   "--steps", str(self.total_steps)]
            if self.snap_steps:
                cmd += ["--snap-steps", str(self.snap_steps)]
            if init_from is not None:
                cmd += ["--init-from", str(init_from)]
            log = open(self.dir / "train.log", "a")
            # …including the STAGE's knobs: a task curriculum steers its
            # trainer exactly as a trick's does, through the environment.
            return _niced(subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT,
                cwd=str(Path(__file__).resolve().parents[2]),
                # MICRODUCK_RUN_TITLE: the trainer writes the run's record
                # (run_record.py) and cannot know what the LAB called this
                # job — "Perform “g1-front-kick”" is the name the person
                # watching it saw, so it is the name the palette should keep.
                env={**os.environ, "MICRODUCK_RUN_TITLE": self.display_title(),
                     **TRAINER_THREAD_CAPS, **self._job_env()}))
        cmd = [sys.executable, "-m", "microduck_local.train_behavior",
               self.behavior.id, "--run-name", self.run_name,
               "--envs", str(self.envs), "--steps", str(self.total_steps),
               "--update-device", training_device()]
        if self.snap_steps:
            cmd += ["--snap-steps", str(self.snap_steps)]
        # Merged per launch, not cached: a handoff (_advance_stage) and a
        # weight-edit restart (scale) both land here with stage_idx /
        # stage_weights already updated.
        weights = self.stage_launch_weights()
        if weights:
            cmd += ["--weights-json", json.dumps(weights)]
        if init_from is not None:
            cmd += ["--init-from", str(init_from)]
        log = open(self.dir / "train.log", "a")
        # Stage env knobs (spawn windows etc.) ride the subprocess
        # environment — the trainer itself stays curriculum-agnostic.
        return _niced(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                       cwd=str(Path(__file__).resolve().parents[2]),
                                       env={**os.environ, **TRAINER_THREAD_CAPS,
                                            **self._job_env()}))

    def _wrote_terminal_record(self) -> bool:
        """Did this stage write the `{"done": true}` line `train.py` emits last?

        That line is written after `model.save` and `venv.save`, so its
        presence means the artefacts are complete whatever the exit code was.
        """
        try:
            with open(self.dir / "progress.jsonl") as f:
                tail = f.readlines()[-3:]
        except (OSError, IndexError):
            return False
        for line in reversed(tail):
            try:
                if json.loads(line).get("done"):
                    return True
            except ValueError:
                continue
        return False

    def _log_stage_failure(self, rc: int, salvaged: bool) -> None:
        """Say WHY a stage exited non-zero, with the last of its own output.

        The trainer writes to `<run>/train.log`; nothing used to read it back,
        so a failed stage reported `status: failed` and nothing else — no exit
        code, no traceback, no last line. Diagnosing one meant knowing that file
        existed and going to find it by hand.
        """
        tail = ""
        try:
            with open(self.dir / "train.log") as f:
                lines = [ln.rstrip() for ln in f.readlines()[-40:] if ln.strip()]
            tail = next((ln for ln in reversed(lines)
                         if not ln.startswith("|") and "---" not in ln), "")
        except OSError:
            pass
        verdict = ("the work was COMPLETE (terminal record written) — "
                   "continuing the chain" if salvaged else "the work was NOT finished")
        print(f"[teach] {self.run_name} exited {rc}: {verdict}", flush=True)
        if tail:
            print(f"[teach]   last line of {self.dir.name}/train.log: {tail}",
                  flush=True)

    def _write_owner(self) -> None:
        """Stamp the run directory with the seat that started it."""
        if getattr(self, "owner", None) is None:
            return
        try:
            owner_file(self.dir).write_text(
                json.dumps({"seat": int(self.owner)}), encoding="utf-8")
        except Exception:
            pass

    def _advance_stage(self) -> None:
        """Launch the next curriculum stage: a fresh run fine-tuned from the
        one that just finished (`--init-from` a DIFFERENT dir = full new step
        budget), under the new stage's env knobs. Watcher state resets so
        poll() tails the new run dir from byte 0 and the first snapshot of the
        new stage lands on the trainee like any other."""
        prev_dir = self.dir
        self.stage_idx += 1
        stage = self.stages[self.stage_idx]
        self.run_name = f"{self._base_name}-s{self.stage_idx + 1}"
        self.dir = RUNS_DIR / self.run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self._write_owner()
        self.total_steps = self.stage_steps[self.stage_idx]
        self._stage_env = dict(stage.env)
        self._stage_init_from = prev_dir
        self.progress = {"steps": 0, "total": self.total_steps}
        self._offset = 0
        self._live_mtime = 0.0
        self._fps_points.clear()
        self.proc = self._launch(init_from=prev_dir)

    def effective_weights(self) -> dict[str, float]:
        """Recipe defaults with the job's BEHAVIOR-LEVEL overrides folded in —
        what the UI's whole-chain sliders read (per-stage overrides layer on
        top client-side, from the payload's stageWeights). Adopted catalog
        terms ride along at their given weight; one adopted only by a stage
        shows its catalog default at the behavior level."""
        out = {t.key: self.weights.get(t.key, t.weight)
               for t in self.behavior.terms}
        for k in self.extra_keys:
            out[k] = self.weights.get(k, behaviors_mod.CATALOG[k].weight)
        return out

    def owned_pids(self) -> list[int]:
        """Every pid this job is RESPONSIBLE for: the trainer and its workers.

        Published by `/teach/status` so something outside the lab can tell a
        teach job apart from any other trainer on the machine. The restart
        guard is the caller that needed it: it reads the process table, and the
        process table alone cannot say WHOSE trainer a pid is — this repo's
        tests spawn real (short) `train_behavior` runs, so "a trainer is
        running" was true in two completely different situations with the same
        evidence. A pid the lab names here is work a restart would destroy; a
        pid it does not name is somebody else's problem to identify.

        The workers come from the snapshot `poll()` keeps fresh rather than a
        fresh `children()` call: under the `fork` backend a worker inherits the
        trainer's argv, so it matches a `pgrep -f microduck_local.train…` too,
        and a guard that saw the trainer but not its workers would be left with
        a handful of pids it could not place. Dead handles are dropped, never
        signalled — see `_snapshot_workers` on why these are psutil handles.
        """
        if self.proc is None or self.proc.poll() is not None:
            return []          # adopted run, or already finished: owns nothing
        pids = [self.proc.pid]
        for w in self._workers:
            try:
                if w.is_running():
                    pids.append(w.pid)
            except psutil.Error:
                continue
        return pids

    def _snapshot_workers(self) -> list[psutil.Process]:
        """Remember the trainer's SubprocVecEnv workers WHILE it is alive.

        The moment the trainer exits its workers are reparented to init and
        `children()` can no longer name them, so the list has to be kept fresh
        (poll() refreshes it ~1 Hz) rather than looked up at kill time — that
        is the only way the poll()-found-it-dead path has anything to sweep.

        psutil handles rather than bare pids on purpose: a Process is
        identified by (pid, create_time), so a stale entry whose pid has been
        recycled raises NoSuchProcess instead of signalling whatever process
        now owns that number.
        """
        if self.proc.poll() is None:
            try:
                self._workers = psutil.Process(self.proc.pid).children(
                    recursive=True)
            except psutil.Error:
                pass  # racing its death — the last live snapshot still stands
        return self._workers

    def _sweep_workers(self, workers: list[psutil.Process] | None = None) -> None:
        """SIGTERM every remembered worker.

        Under the `fork` backend a worker never sees EOF on its pipe when the
        trainer dies — it inherited its siblings' copies of the parent end, so
        the read side stays open forever (`forkserver`, the old default, had
        no such inheritance and the fleet drained itself). A worker therefore
        outlives an un-swept trainer at 0% CPU holding ~32 MB, which is how
        one stop stranded ~322 MB for the rest of a session.

        Idempotent: an already-dead handle just raises NoSuchProcess. Every
        psutil error is swallowed per worker so one bad handle cannot strand
        the rest of the fleet.
        """
        for c in (self._workers if workers is None else workers):
            try:
                c.terminate()
            except psutil.Error:
                pass

    def _terminate_tree(self, wait_s: float = 20.0) -> None:
        """SIGTERM the trainer AND every SubprocVecEnv worker beneath it.

        The child list must be snapshotted while the trainer is still alive
        (see _snapshot_workers). Skipping the sweep is how a stop stranded ~10
        workers for the rest of the session — scale() had it right and stop()
        did not, so both now share this.

        wait_s=0 skips reaping the parent, for callers on the event loop
        (/teach/stop is an async handler; blocking it stalls the WebSocket
        stream for every watching duck). The workers still get their own
        SIGTERM either way, which is the part that matters for the leak.
        """
        # Held locally as well as cached: scale() runs on a worker thread, so
        # a concurrent poll() may rebind self._workers between these two
        # lines, and the fleet we are killing is the one we just named.
        if self.proc is None:  # adopted run: no subprocess ever existed
            return
        workers = self._snapshot_workers()
        if self.proc.poll() is None:
            self.proc.terminate()
            if wait_s:
                try:
                    self.proc.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
        self._sweep_workers(workers)

    def scale(self, helpers: int) -> None:
        """Warm-restart the trainer. Blocking (SIGTERM + wait) — call it
        from a thread. Env count stays BASE_ENVS: helpers are extra
        viewers, not extra workers (see the module comment on live-lab
        steps/s). Used by /teach/weights, not by spawn_helper."""
        self.restarting = True
        try:
            self._terminate_tree()
            self.helpers = helpers
            self.envs = self.base_envs + ENVS_PER_HELPER * helpers
            # Old-process rates would otherwise keep showing as trainFps while
            # the new trainer boots (venv spawn + PPO.load take seconds) —
            # null is the honest reading until two fresh lines land.
            self._fps_points.clear()
            # model.zip appears with the first snapshot; before that, fall
            # back to what this stage warm-started from (the previous stage's
            # dir, or a /teach initFrom) — a cold relaunch here would silently
            # drop that inheritance. None only for a genuinely cold first run.
            init = (self.dir if (self.dir / "model.zip").exists()
                    else self._stage_init_from)
            # A /teach/stop that landed while we were tearing the old trainer
            # down wins. Relaunching here would strand a live trainer (plus its
            # fork workers) behind status == "stopped", which poll() never
            # looks at again.
            if self.stop_requested:
                self.status = "stopped"
                return
            self.proc = self._launch(init_from=init)
        finally:
            self.restarting = False

    def poll(self) -> tuple[bool, bool]:
        """Returns (progress_changed, new_snapshot)."""
        changed = snap = False
        pf = self.dir / "progress.jsonl"
        if pf.exists():
            with open(pf) as f:
                f.seek(self._offset)
                for line in f:
                    if line.endswith("\n"):
                        self._offset += len(line)
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        self.progress = {**self.progress, **rec}
                        changed = True
                        if "elapsed_s" in rec:
                            self._fps_points.append(
                                (float(rec["steps"]), float(rec["elapsed_s"])))
                            del self._fps_points[:-2]
        live = self.dir / "live.onnx"
        if live.exists():
            m = live.stat().st_mtime
            if m > self._live_mtime + 0.5:
                self._live_mtime = m
                snap = True
        if self.proc is None:  # adopted run: nothing running, nothing to reap
            return changed, snap
        # Clear a dead trainer's half-written snapshot temps — whatever the
        # status. This CANNOT live in the branch below, which is the obvious
        # place and the wrong one: that branch is gated on
        # `status == "training"`, and `stop()` sets "stopped" BEFORE the
        # process exits (deliberately — that is what keeps poll() from
        # chaining the next stage). Since a STOP is the only thing that leaves
        # a temp behind, a sweep down there would never once have run. Put
        # there first and measured: a planted model.tmp + live.onnx.tmp
        # survived a /teach/stop untouched, in a run with no model.zip, so
        # nothing else could have taken them either.
        #
        # Keyed by directory, so a stage handoff re-arms it without a reset
        # and a dead stage is swept exactly once.
        if self.proc.poll() is not None and str(self.dir) not in self._swept:
            self._swept.add(str(self.dir))
            swept = run_record.sweep_snapshot_tmps(self.dir)
            if swept:
                print(f"[lab] {self.run_name}: cleared "
                      f"{', '.join(swept)} from an interrupted snapshot",
                      flush=True)
        # During scale() the old proc is dead on purpose — not a failure.
        if (self.proc.poll() is not None and self.status == "training"
                and not self.restarting):
            # A trainer the lab did not kill itself (OOM, a stray kill -9, a
            # crash by signal) never runs multiprocessing's atexit hook, so it
            # orphans its workers exactly as an un-swept stop did. This is the
            # last moment anything knows their pids — spend the snapshot.
            # A clean exit already reaped them via atexit, making this a
            # no-op, and a stage handoff sweeps the finished stage's fleet
            # before _advance_stage() rebinds self.proc to the next one.
            self._sweep_workers()
            rc = self.proc.returncode
            # DID THE WORK FINISH? That is a different question from "did the
            # process exit cleanly", and on 2026-10-04 the difference threw
            # away a 2.7 M-step chain. A stage trained its full budget, saved
            # model.zip and vecnormalize.pkl, wrote its terminal record — and
            # then died in teardown:
            #
            #   libc++abi: terminating due to uncaught exception of type
            #   std::__1::system_error: recursive_mutex lock failed
            #
            # …a MuJoCo/threading shutdown race on macOS, with every artefact
            # already on disk. The chain stopped at stage 2 of 8 because of a
            # crash that happened after the work was done. The terminal record
            # exists precisely so "has this run finished?" has an answer in the
            # ARTEFACT rather than in a process's exit code, so ask it.
            done_record = self._wrote_terminal_record()
            if rc != 0:
                self._log_stage_failure(rc, salvaged=done_record)
            # The stage that just finished, captured BEFORE _advance_stage()
            # rebinds self.dir to the next one.
            if rc == 0 or done_record:
                start_export(self.dir)
            if ((rc == 0 or done_record)
                    and self.stage_idx < len(self.stages) - 1):
                # Stage complete → chain the next one. Advancing on process
                # EXIT (not the progress "done" line) guarantees the finished
                # stage's model.zip/vecnormalize.pkl are fully written before
                # the next stage warm-starts from them.
                self._advance_stage()
            else:
                ok = rc == 0 or done_record
                self.status = "done" if ok else "failed"
                self.finished_clean = self.status == "done"
                self._freeze_elapsed()
            changed = True
        else:
            self._snapshot_workers()
        return changed, snap

    def train_fps(self) -> float | None:
        """Steps/sec from the last two progress lines. None right after a
        restart — elapsed_s starts over in the new subprocess, so the deltas
        only make sense between lines from the same one. Also None once the
        job is no longer training: a frozen "6.4k steps/s" after completion
        reads as a live-but-stuck run (a user hit exactly that)."""
        if self.status != "training":
            return None
        if len(self._fps_points) < 2:
            return None
        (s0, e0), (s1, e1) = self._fps_points
        if s1 <= s0 or e1 <= e0:
            return None
        return (s1 - s0) / (e1 - e0)

    def stop(self) -> None:
        """Stop the whole job: kill the current stage's subprocess, and the
        "stopped" status keeps poll() from ever chaining the next stage."""
        # Non-blocking: this runs on the event loop, so the trainer is not
        # reaped here (poll() collects it later) — but its workers are swept,
        # which is the leak that mattered.
        #
        # stop_requested is checked by scale(), which runs on a worker thread:
        # without it, a stop landing MID-RESCALE killed the old (already dead)
        # process, set status="stopped", and then scale() went on to launch a
        # brand-new trainer and rebind self.proc. poll() is gated on
        # status == "training", so that trainer — plus its 16-32 fork workers —
        # ran unreachable until the lab exited.
        self.stop_requested = True
        self._terminate_tree(wait_s=0)
        self.status = "stopped"
        self._freeze_elapsed()

    def stage_payload(self) -> dict | None:
        """The frame's `training.stage` field — null for single-run jobs.
        `start` (1-based) is where this chain actually began (startStage);
        stages before it were skipped, warm-started from an earlier run."""
        if not self.stages:
            return None
        stage = self.stages[self.stage_idx]
        return {"idx": self.stage_idx + 1, "count": len(self.stages),
                "label": stage.label, "detail": stage.detail,
                "start": self._start_idx + 1}

    def _freeze_elapsed(self) -> None:
        if self._t0 is not None and self._elapsed_final is None:
            self._elapsed_final = time.time() - self._t0

    def overall_elapsed(self) -> float | None:
        """Wall-clock seconds the JOB has been training — across stage
        handoffs and warm restarts, where progress.elapsed_s starts over.
        Frozen at the moment the job stops training; None for adopted runs
        (they finished before this lab ever saw them)."""
        if self._t0 is None:
            return None
        if self._elapsed_final is not None:
            return self._elapsed_final
        return time.time() - self._t0

    def overall_progress(self) -> tuple[int, int]:
        """(steps, total) cumulative across the stages actually being RUN,
        using each stage's declared budget — what long-lived counters show,
        so progress never appears to reset when a stage hands off, and a
        startStage jump doesn't book skipped stages as instant progress."""
        done = sum(self.stage_steps[self._start_idx:self.stage_idx])
        return (done + int(self.progress.get("steps", 0) or 0),
                sum(self.stage_steps[self._start_idx:]))

    def payload(self) -> dict:
        overall_steps, overall_total = self.overall_progress()
        return {
            "runName": self.run_name,
            "status": self.status,
            # WHOSE RUN. Two seats training at once see both cards; the card
            # says which seat's work it is, and the stop button is only live
            # for the owner (the server enforces it too — see teach_stop).
            "seat": getattr(self, "owner", None),
            "seatTag": seat_tag(getattr(self, "owner", None)),
            "seatColor": seat_color(getattr(self, "owner", None)),
            # WHICH BODY ON STAGE THIS IS. Without it the viewer had to guess,
            # and it guessed the literal id "trainee" — which is the FIRST
            # slot, not the one a job actually got. `next_trainee_slot` hands
            # out trainee2, trainee3, ... as jobs come and go, so after the
            # first run of a session the 🎓 decoration landed on an idle
            # leftover while the body actually practising rendered as an
            # ordinary policy row. A human watching the lab reported "I don't
            # see any runs in flight" repeatedly, and was right: nothing on
            # the stage said which robot was training.
            "trainee": self.trainee_id,
            # Still writing policy.onnx for a finished stage. The palette
            # polls while this is true: the run does not EXIST for the
            # palette until the export lands (discover_policies lists a run
            # only if policy.onnx is there), and "done" arrives first.
            "exporting": exporting_runs(),
            "behavior": self._behavior_card(),
            "weights": self.effective_weights(),
            # Per-stage fields stay exactly as streamed (existing consumers);
            # overall* are cumulative across the stage chain (== steps/total
            # for single-run jobs).
            "progress": {**self.progress, "overallSteps": overall_steps,
                         "overallTotal": overall_total,
                         "overallElapsed": (
                             None if (el := self.overall_elapsed()) is None
                             else round(el, 1))},
            "stage": self.stage_payload(),
            # Per-stage OVERRIDES only (1-based string keys) — the panel
            # layers them over `weights` to show a stage's merged sliders.
            "stageWeights": {str(i): dict(w)
                             for i, w in sorted(self.stage_weights.items())},
            # The practice budget IN FORCE: per-stage counts in stage order
            # (one entry for a single-run job) and their sum. The panel shows
            # these rather than the recipe's declared numbers, so an
            # inspected run can never advertise a budget it isn't training
            # under. stageBudgets is the explicitly-pinned subset (what the
            # stage inspector marks as overridden), like stageWeights.
            "stageSteps": list(self.stage_steps),
            "stepBudget": sum(self.stage_steps),
            # The TOTAL the user chose, or null when the recipe's own plan is
            # in force. stepBudget above already has per-stage pins folded
            # in, so the panel needs this to re-split around an edit.
            "chosenBudget": self.budget,
            "stageBudgets": {str(i): v
                             for i, v in sorted(self.stage_budgets.items())},
            "envs": self.envs,
            "helpers": self.helpers,
            "maxHelpers": MAX_HELPERS,
            "restarting": self.restarting,
        }


class StatsSampler:
    """~1 Hz psutil sampling for the frame stream.

    cpu_percent(interval=None) measures since the previous call on the SAME
    Process object (first call reads 0.0), so handles are cached per pid —
    fresh objects every poll would read 0.0 forever.
    """

    def __init__(self):
        self.lab = psutil.Process()
        self._tracked: dict[int, psutil.Process] = {}
        self._gpu_cache: tuple[float, dict | None] | None = None
        psutil.cpu_percent(interval=None)  # prime the machine-wide window
        self.lab.cpu_percent(interval=None)

    def _gpu(self) -> dict | None:
        """First GPU's utilization + VRAM, read from nvidia-smi at most every
        ~2 s. Returns None on a machine without one (or without the driver on
        PATH): the HUD then simply omits the chip instead of showing 0%, which
        would read as "the GPU is idle" when there is no GPU at all."""
        import subprocess
        import time

        now = time.monotonic()
        if self._gpu_cache is not None and now - self._gpu_cache[0] < 2.0:
            return self._gpu_cache[1]
        out: dict | None = None
        try:
            raw = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=utilization.gpu,memory.used,memory.total,name",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if raw.returncode == 0 and raw.stdout.strip():
                util, used, total, name = [
                    p.strip() for p in raw.stdout.strip().splitlines()[0].split(",")
                ]
                out = {"util": float(util), "memUsedMb": float(used),
                       "memTotalMb": float(total), "name": name}
        except (OSError, ValueError, subprocess.SubprocessError):
            out = None
        self._gpu_cache = (now, out)
        return out

    def _tree(self, root_pid: int) -> tuple[float, float] | None:
        """(cpu%, rss MB) summed over a process and its live descendants — the
        trainer plus its SubprocVecEnv workers. Workers churn during scale
        restarts, so every psutil touch races process death gracefully."""
        try:
            root = psutil.Process(root_pid)
            procs = [root, *root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return None
        cpu = rss = 0.0
        tracked: dict[int, psutil.Process] = {}
        for p in procs:
            p = self._tracked.get(p.pid, p)
            try:
                cpu += p.cpu_percent(interval=None)
                rss += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            tracked[p.pid] = p
        self._tracked = tracked
        return cpu, rss / 2**20

    def sample(self, job: TrainingJob | None) -> dict:
        stats = {
            "cpu": psutil.cpu_percent(interval=None),
            "mem": psutil.virtual_memory().percent,
            "lab": {"cpu": round(self.lab.cpu_percent(interval=None), 1),
                     "memMb": round(self.lab.memory_info().rss / 2**20, 1)},
            "trainer": None,
            "trainFps": None,
            "gpu": self._gpu(),
        }
        if job is not None:
            if job.proc is not None and job.proc.poll() is None:
                tree = self._tree(job.proc.pid)
                if tree is not None:
                    stats["trainer"] = {"cpu": round(tree[0], 1),
                                        "memMb": round(tree[1], 1)}
            fps = job.train_fps()
            stats["trainFps"] = round(fps, 1) if fps is not None else None
        return stats


# ------------------------------------------------------------ lab persistence

def lab_state_path() -> Path:
    """Roster persistence target. LAB_STATE_PATH lets a scratch server (tests,
    a second port) keep its hands off the real lab's file."""
    env = os.environ.get("LAB_STATE_PATH")
    return Path(env) if env else RUNS_DIR.parent / "lab-state.json"


#: The lab the viewer, /teach and every skill talk to. Any other port is a
#: SCRATCH lab (filming, A/Bs, a review) — see `scratch_state_path` and
#: `idle_exit_minutes`.
DEFAULT_LAB_PORT = 8788
#: Minutes a scratch lab stays up with nobody watching and nothing training.
SCRATCH_IDLE_EXIT_MIN = 30.0
#: How often the idle watch looks.
IDLE_POLL_S = 30.0


def scratch_state_path(port: int) -> Path | None:
    """The roster file a SCRATCH lab uses when LAB_STATE_PATH is unset.

    Before this, a second port fell through to the real lab's
    `lab-state.json`: `duck-lab --port 8799 --fresh ...` (the filming
    recipe) DELETED the main lab's roster and then saved its own over it.
    None for the default port, and whenever LAB_STATE_PATH already says.
    """
    if port == DEFAULT_LAB_PORT or os.environ.get("LAB_STATE_PATH"):
        return None
    return RUNS_DIR.parent / f"lab-state-{port}.json"


def idle_exit_minutes(port: int, flag: float | None) -> float:
    """`--idle-exit`, resolved: what the flag says, else never on the default
    port and `SCRATCH_IDLE_EXIT_MIN` on any other. MEASURED 2026-09-28: a
    scratch lab from a filming session was still stepping its roster three
    days later at ~20% of a core, with no viewer and no job."""
    if flag is not None:
        return max(0.0, float(flag))
    return 0.0 if port == DEFAULT_LAB_PORT else SCRATCH_IDLE_EXIT_MIN


class IdleWatch:
    """True once `busy` has been False for `limit_s` without a break."""

    def __init__(self, limit_s: float):
        self.limit_s = float(limit_s)
        self.since: float | None = None

    def update(self, busy: bool, now: float) -> bool:
        if busy:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= self.limit_s


def teach_weights_path() -> Path:
    return lab_state_path().with_name("teach-weights.json")


# The layers of one behavior's sticky panel settings. Everything a user
# adjusts by hand in the teach panel remembers itself per behavior.
STICKY_KEYS = ("weights", "stageWeights", "steps", "stageSteps")


def empty_sticky() -> dict:
    return {"weights": {}, "stageWeights": {}, "steps": None, "stageSteps": {}}


def load_teach_weights() -> dict[str, dict]:
    """Per-behavior sticky panel settings, normalized to four layers:
    {behavior: {"weights": {key: w}, "stageWeights": {"<1-based>": {key: w}},
                "steps": total practice budget | None,
                "stageSteps": {"<1-based>": steps}}}.
    A user who cranked a term — or who always practices for 4M steps —
    expects the NEXT 'do a backflip' to keep it; before this, any fresh
    /teach without explicit weights silently reset every slider to the recipe
    defaults (and the user lost track of what they had set). Files from
    before per-stage weights stored the flat behavior-level dict
    ({"backflip": {"legs_over": 2.5}}) — still read, as the behavior-level
    layer, so existing files stay valid."""
    try:
        raw = json.loads(teach_weights_path().read_text())
    except (OSError, ValueError):
        return {}
    out: dict[str, dict] = {}
    for bid, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        if any(k in entry for k in STICKY_KEYS):
            out[bid] = {
                "weights": dict(entry.get("weights") or {}),
                "stageWeights": {str(i): dict(sw) for i, sw in
                                 (entry.get("stageWeights") or {}).items()},
                "steps": _sticky_int(entry.get("steps")),
                "stageSteps": {str(i): int(n) for i, n in
                               (entry.get("stageSteps") or {}).items()
                               if _sticky_int(n)},
            }
        else:  # legacy flat shape = behavior-level weights only
            out[bid] = {**empty_sticky(), "weights": dict(entry)}
    return out


def _sticky_int(v) -> int | None:
    """A stored step count, or None for anything unusable — a hand-edited or
    older file must not crash the panel."""
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _atomic_write_json(path: Path, obj, mode: int = 0o644) -> None:
    """The ONE json writer for every file this server persists (roster, sticky
    teach weights, clips, the HF token).

    tmp+replace so a crash mid-write cannot leave a truncated file in place,
    and the tmp name carries pid+uuid because a FIXED one is not per-writer:
    FastAPI runs sync handlers in a threadpool and the sim loop saves the
    roster too, so two overlapping saves interleaved their json into ONE inode
    and renamed the garbled result into place (lab-state.json then fails to
    parse; hf-token.json then reads as "not configured"). Creation mode is
    explicit rather than a chmod afterwards — a secret must never be
    world-readable for even the window between the two calls — and the scratch
    file is removed on any failure, since for the token it holds the secret and
    sits at a path .gitignore does not cover.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_teach_weights(w: dict[str, dict]) -> None:
    """Callers pass the normalized shape load_teach_weights returns."""
    _atomic_write_json(teach_weights_path(), w)


def save_lab_state(ducks: list[Duck]) -> None:
    state = {"version": 1, "ducks": [
        {"id": d.id, "label": d.label, "policy": d.policy_id,
         "onnxPath": d.onnx_path,
         "robot": getattr(d, "robot", "microduck"),
         # WHOSE duck this is. Dropped on a restart, every duck would come
         # back ownerless — i.e. deletable by seat 0 only, and no longer
         # counting against anyone's three, so a seat could spawn three more.
         **({"owner": int(d.owner)} if getattr(d, "owner", None) is not None else {}),
         # getattr: tests build rosters from bare namespaces without the flag
         "showcase": bool(getattr(d, "showcase", False)),
         # THE SHOVE, or a restart leaves a duck whose LABEL still says
         # "— shoved 1.6bw" while nothing pushes it. A demo that claims a
         # force it is not applying is the same fault as previewing an
         # assisted get-up as unaided; both mislead in the viewer's favour.
         **({"shove": float(getattr(d, "shove", 0.0))}
            if getattr(d, "shove", 0.0) else {}),
         # A mannequin is a reference figure, not a roamer: a restart that
         # forgets the posture would put a brainless duck back on its feet.
         **({"pose": d.mannequin} if getattr(d, "mannequin", None) else {}),
         **({"createdAt": d.created_at}
            if getattr(d, "created_at", None) is not None else {})}
        for d in ducks
    ]}
    # ~11 call sites, one of them inside the sim loop — the writer that most
    # needs _atomic_write_json's per-call tmp name.
    _atomic_write_json(lab_state_path(), state)


def _one_duck_per_seat(state: dict, path: Path) -> dict:
    """Trim a restored roster to DUCKS_PER_SEAT ducks per seat, rewriting the
    file so they stay trimmed.

    The quota used to be three, so every lab-state.json written before the
    remote-control round comes back with three ducks a seat — 38 on this
    machine, all named "… · 站". The teacher asked for ONE duck each, and the
    file is the only place the old three survive a restart.

    The seat's FIRST duck is the one kept: it is the one the roster lists first
    and the one its owner has been clicking. Trainee/helper slots and
    mannequins are left alone — they are a job's preview and the room's
    reference figures, not anybody's quota."""
    entries = list(state.get("ducks", []))
    keep: list[dict] = []
    seen: dict = {}
    dropped: list[str] = []
    for e in entries:
        owner = e.get("owner")
        did = str(e.get("id"))
        if owner is None or is_trainee(did) or did.startswith("helper"):
            keep.append(e)
            continue
        seen[owner] = seen.get(owner, 0) + 1
        if seen[owner] > DUCKS_PER_SEAT:
            dropped.append(did)
            continue
        keep.append(e)
    if not dropped:
        return state
    print(f"[lab] {DUCKS_PER_SEAT} ducks per seat: dropping {len(dropped)} extra duck(s) "
          f"from {path.name}: {', '.join(dropped)}")
    state = {**state, "ducks": keep}
    _atomic_write_json(path, state)
    return state


def _newest_trainee_only(state: dict, path: Path) -> list[dict]:
    """The saved roster with every trainee but the NEWEST dropped — and the
    file rewritten to match, so they stay dropped.

    Training dies with the server, so each trainee a restart finds belongs to
    a finished job, and each one would step a full MuJoCo env in the 50 Hz
    loop. `reap_trainee_ducks` cannot clear them (no job claims a restored
    duck, on purpose), so they piled up one per job: on 2026-09-27 eight
    finished MOSS trainees pinned the lab at ~90% of a core and /sim ran at
    RTF 0.12. The newest is kept, as `reap_trainee_ducks` keeps the newest
    job's: its finished card is still looked at after a restart, and a G1 job
    once needed a restored trainee to guess its body. Newest by `createdAt`;
    files from before it go by list order (a trainee joins the roster when
    its job starts).
    """
    entries = list(state.get("ducks", []))
    tr = [(i, e) for i, e in enumerate(entries) if is_trainee(str(e.get("id")))]
    if len(tr) <= 1:
        return entries
    keep = max(tr, key=lambda ie: (ie[1].get("createdAt") is not None,
                                   ie[1].get("createdAt") or 0.0, ie[0]))[0]
    gone = {i for i, _ in tr} - {keep}
    print(f"[lab] not restoring {len(gone)} finished trainee(s): "
          + ", ".join(str(entries[i].get("id")) for i in sorted(gone)))
    entries = [e for i, e in enumerate(entries) if i not in gone]
    _atomic_write_json(path, {**state, "ducks": entries})
    return entries


def restore_ducks(path: Path) -> list[Duck]:
    """Rebuild the roster from lab-state.json. Training jobs die with the
    server, so a trainee/helper comes back frozen at its last live.onnx
    snapshot; entries whose brain can't be loaded any more are skipped."""
    state = json.loads(path.read_text())
    state = _one_duck_per_seat(state, path)
    entries = _newest_trainee_only(state, path)
    ducks: list[Duck] = []
    for i, entry in enumerate(entries):
        try:
            if entry.get("pose") and str(entry.get("robot") or "microduck") == "microduck":
                # A MANNEQUIN: no brain by definition, and its posture is the
                # whole record. Dropping it on restore would leave the stage
                # without the reference figures it is being compared against.
                infer = _zero_infer_for("microduck")
            elif entry.get("policy"):
                infer = load_policy_infer(entry["policy"])
            elif entry.get("onnxPath"):
                infer = _onnx_infer(Path(entry["onnxPath"]))
            elif entry.get("robot") and entry["robot"] != "microduck":
                # A slot put on the stage with no brain (`spawn_robot`): MARS
                # before anything is trained on it, a Menagerie model at
                # level 0. Its idle IS the zero action, so there is nothing
                # to load and dropping the row would silently empty the
                # stage across a restart.
                infer = _zero_infer_for(str(entry["robot"]))
            else:
                raise ValueError("no brain recorded")
        except Exception as e:
            print(f"[lab] skipping {entry.get('id')} from {path.name}: "
                  f"{type(e).__name__}: {e}")
            continue
        run_path = _restore_run_path(entry)
        # A showcase duck comes back showcasing — falling back to the plain
        # preview env when the behavior can't be resolved any more (the flag
        # then quietly drops rather than mislabeling the env).
        skw = showcase_env_kwargs(run_path) if entry.get("showcase") else None
        shove = float(entry.get("shove") or 0.0)
        if shove > 0.0 and skw is not None:
            # the same three the spawn applies — see `do_spawn_duck`
            skw["push_bw"] = shove
            skw["fell_cut"] = False
            skw["push_every"] = PUSH_EVERY_DEMO_S
            skw["max_episode_s"] = max(30.0, float(skw.get("max_episode_s") or 0.0))
        try:
            duck = Duck(str(entry["id"]), str(entry["label"]), infer, seed=i,
                        policy_id=entry.get("policy"),
                        onnx_path=(entry.get("onnxPath")
                                   or policy_file(entry.get("policy"))),
                        robot=str(entry.get("robot") or policy_robot(run_path)),
                        mannequin=entry.get("pose"),
                        owner=seat_of(entry.get("owner")),
                        env_kwargs=(skw if skw is not None
                                    else env_kwargs_for_policy_path(run_path)))
        except Exception as e:
            # Its BODY can't be built — a G1 saved on a machine whose G1
            # assets are gone. Skip it like an unloadable brain: one missing
            # robot must not stop the whole lab from starting.
            print(f"[lab] skipping {entry.get('id')} from {path.name}: "
                  f"{type(e).__name__}: {e}")
            continue
        duck.showcase = skw is not None
        duck.shove = shove
        if duck.bow_mode:
            # 磕头鸭子：动作权归磕头权重，身体平时由站姿大脑托着（同 do_assign）。
            # 少了这一步，重启后的磕头鸭子会拿磕头权重当默认大脑：先僵站，
            # 十几秒后自己趴下，按住 B 又因为 `bow_mode` 没算出来而"没反应"。
            duck.bow_infer = infer
            st_inf = stance_infer()
            if st_inf is not None:
                duck.infer = st_inf
            else:
                duck.bow_mode = False
        if entry.get("createdAt") is not None:
            duck.created_at = float(entry["createdAt"])
        ho = handoff_for(run_path) if skw is not None else None
        duck.handoff_infer, duck.handoff_label = ho if ho else (None, None)
        # `run_path`, NOT `path`: these resolve `behavior.json` beside the
        # POLICY, and `path` here is lab-state.json — so a restored duck's
        # predicate was looked up in the lab's own directory, found nothing,
        # and came back None. The handoff then never fired after a restart,
        # silently, while the frame still advertised the handoff policy.
        duck.handoff_fn = handoff_fn_for(run_path) if ho else None
        duck.handoff_recenter = handoff_recenter_for(run_path) if ho else None
        ducks.append(duck)
    # SEAT-NAMED ON THE WAY BACK IN TOO. A duck saved before this naming
    # existed says "shake · 摇头" on a stage that now reads "学生3 的 microduck";
    # a restart is exactly when the roster is rebuilt, so the names are
    # normalised here instead of waiting for the next spawn. Unnamed (script)
    # ducks keep whatever the policy gave them, and two legs of the same seat
    # do not both come back as "学生3 的 microduck" (the second gets " 2").
    taken: dict[int, set[str]] = {}
    for d in ducks:
        owner = getattr(d, "owner", None)
        if owner is None:
            continue
        bucket = taken.setdefault(owner, set())
        label = str(d.label)
        if not label.startswith(f"{seat_tag(owner)} 的"):
            base = f"{seat_tag(owner)} 的 microduck"
            label, n = base, 2
            while label in bucket:
                label, n = f"{base} {n}", n + 1
            d.label = label
        bucket.add(label)
    return ducks


class HfTokenReq(BaseModel):
    """POST /settings/hf body: the user's own Hugging Face access token
    (BYOK). Needs write scope on their namespace for the Jobs API."""
    token: str


class TeachReq(BaseModel):
    text: str
    # Reference motion for an imitation run — a clip saved by the viewer's
    # timeline editor ("⚡ train this" sends the clip it has open).
    clip: str | None = None
    weights: dict[str, float] | None = None   # reward-weight overrides (sliders)
    # Per-stage overrides layered over `weights` (stage wins per key), keyed
    # by 1-based stage index as a string: {"1": {"legs_over": 4.0}}. Ignored
    # for single-run jobs (incl. initFrom fine-tunes).
    stageWeights: dict[str, dict[str, float]] | None = None
    # 1-based stage to START the chain at; earlier stages are skipped and the
    # first launched stage warm-starts from the newest matching prev-stage
    # run (resolve_stage_init). Only valid for staged behaviors, without
    # initFrom.
    startStage: int | None = None
    initFrom: str | None = None               # run name under runs/ to fine-tune
    #: Environment knobs for THIS job's trainer, `{"MICRODUCK_MOSS_PICK_RUNG":
    #: "2"}`. Only `MICRODUCK_*` keys are accepted, because this reaches a
    #: subprocess environment and nothing else here needs to.
    #:
    #: It exists for the case a curriculum cannot express: an `initFrom`
    #: fine-tune has no stage, so it inherits the LAB's own environment and
    #: therefore every env's DEFAULT rung. Continuing MOSS's shipped pickup —
    #: which is 12/12 at rung 2 — would have retrained it at rung 0 and put
    #: exactly the competence worth keeping at risk. A staged chain is
    #: unaffected: `_stage_env` is merged last and still wins.
    env: dict[str, str] | None = None
    # Which body to teach, as the panel's robot switch says. None = the old
    # rule (the trainee's body, else a one-robot roster, else the duck).
    robot: str | None = None
    # TOTAL practice budget for the whole job, in steps — the panel's "how
    # long should it practice?" control. None means "unchanged": the user's
    # last sticky choice for this behavior, or the recipe's declared budgets
    # when they have never set one. For a staged behavior this is the total
    # ACROSS the chain, split proportionally to the declared per-stage steps
    # — never a per-stage number.
    steps: int | None = None
    # Explicit per-stage budgets laid over that split ({"2": 3000000}), keyed
    # by 1-based stage index as a string. Staged behaviors only, like
    # stageWeights.
    stageSteps: dict[str, int] | None = None


class StageWeightsReq(BaseModel):
    """POST /teach/weights — live per-stage weight edits on the ACTIVE job.
    Same shape as TeachReq.stageWeights; sent in full (it replaces the map)."""
    stageWeights: dict[str, dict[str, float]]


class AiReviseReq(BaseModel):
    """POST /ai/revise-clip — 当前动作（inline 或磁盘上的名字）+ 一句话。"""
    clip: dict | None = None
    name: str | None = None
    feedback: str


class AiTuneReq(BaseModel):
    """POST /ai/tune-recipe — 动作名 + 老师的一句话 + 当前权重。"""
    clip: str
    feedback: str
    weights: dict[str, float] | None = None


class AiPlanReq(BaseModel):
    """POST /ai/plan — one sentence of Chinese, nothing else. `robot` is
    validated against the same list the clip validator uses.

    `previous` + `feedback` are the second round: the plan the panel is
    showing, plus what the teacher wants changed about it ("摇得再慢一点").
    One more model round trip that edits that plan instead of starting over —
    which is the only honest way to let a person steer the reward weights and
    the step budget the AI picked."""
    text: str
    robot: str = "microduck"
    previous: dict | None = None
    feedback: str | None = None


class AiCommitReq(BaseModel):
    """POST /ai/commit — the plan exactly as /ai/plan returned it (the viewer
    posts it back untouched). `overwrite` only matters when the name is taken.

    `seat` (or the X-Lab-Seat header) becomes the clip's owner, so the 🎬 list
    can say whose action it is and who may delete it."""
    plan: dict
    overwrite: bool = False
    seat: int | None = None
    text: str | None = None


class LoadRunReq(BaseModel):
    """POST /teach/load — seat a FINISHED run in the teach panel without
    starting anything: its recipe card, sliders and ✨ fine-tune target become
    that run's (TrainingJob.adopt). `policy` is a palette id ("run:<name>",
    "ckpt:<name>@Nk") or a bare run name under runs/. Refused while a job is
    actively training."""
    policy: str


class TeacherLoginReq(BaseModel):
    """POST /login/teacher — 老师账号只靠密码登录。"""
    password: str = ""


def teach_env_knobs(requested: dict | None) -> dict[str, str]:
    """A teach job's own env knobs — `MICRODUCK_*` and nothing else.

    An ALLOW-LIST rather than a passthrough, because this dict lands in the
    environment of a process this server spawns: a request must not be able
    to set `PATH` or `PYTHONPATH` for it.

    It exists for the one thing a curriculum cannot express. An `initFrom`
    fine-tune has no stage, so it inherits the LAB's environment and with it
    every env's DEFAULT rung — continuing MOSS's shipped pickup, which is
    12/12 at rung 2, would have retrained it at rung 0 and put exactly the
    competence worth keeping at risk. A staged chain is untouched: the
    stage's own env is merged last and still wins.
    """
    out: dict[str, str] = {}
    for k, v in (requested or {}).items():
        if not str(k).startswith("MICRODUCK_"):
            raise HTTPException(
                422, f"env key {k!r} is not allowed — a teach job may set "
                     "MICRODUCK_* knobs and nothing else")
        out[str(k)] = str(v)
    return out


def resolve_stage_init(behavior_id: str, start_stage: int) -> Path:
    """Warm start for a chain beginning at stage N>1: the most recently
    trained run dir matching teach-<behaviorId>-*-s{N-1} (any chain hash)
    whose snapshot artifacts exist — "most recent" by model.zip mtime, the
    newest actual training rather than newest mkdir. Raises ValueError with
    a client-facing message when the previous stage was never trained."""
    pattern = f"teach-{behavior_id}-*-s{start_stage - 1}"
    candidates = [d for d in RUNS_DIR.glob(pattern)
                  if d.is_dir() and (d / "model.zip").exists()
                  and (d / "vecnormalize.pkl").exists()]
    if not candidates:
        raise ValueError(
            f"starting at stage {start_stage} needs a trained stage "
            f"{start_stage - 1} to build on — no runs/{pattern} with a "
            "model.zip snapshot found; train the earlier stages first")
    return max(candidates, key=lambda d: (d / "model.zip").stat().st_mtime)


def run_trained_weights(run: Path) -> dict[str, float]:
    """The reward weights a finished run ACTUALLY trained under — its
    behavior.json (written by train_behavior before the first step, and the
    same record TrainingJob.adopt seats in the panel). {} for a run that
    predates the file or whose record is unreadable: a fine-tune of such a
    run falls back to the recipe defaults, which is all anyone knows."""
    try:
        meta = json.loads((run / "behavior.json").read_text())
    except (OSError, ValueError):
        return {}
    weights = meta.get("weights") if isinstance(meta, dict) else None
    return dict(weights) if isinstance(weights, dict) else {}


def resolve_init_from(name: str) -> Path:
    """Validate a /teach initFrom run name into a warm-startable run dir.
    Raises ValueError with a client-facing message."""
    # run_dir() is the ONE run-name validator (RUN_NAME_RE), shared with
    # DELETE /runs, /teach/load and the .onnx download. The hand-rolled
    # `Path(name).name != name` this used to do is strictly looser — it waved
    # through leading dots, spaces and unbounded length — and this name goes
    # straight onto a spawned trainer's --init-from.
    try:
        run = run_dir(name)
    except ValueError as e:
        raise ValueError(f"initFrom must be a plain run name under runs/, "
                         f"not {name!r} ({e})") from None
    if not run.is_dir():
        raise ValueError(f"initFrom run {name!r} does not exist under runs/")
    missing = [f for f in ("model.zip", "vecnormalize.pkl")
               if not (run / f).exists()]
    if missing:
        raise ValueError(f"initFrom run {name!r} has no {' / '.join(missing)} "
                         "yet — it can't be warm-started")
    return run


def run_clip(run: Path) -> str | None:
    """The clip a run trained against, from its behavior.json — None for
    runs without one (non-imitation recipes, or records that predate it)."""
    try:
        clip = json.loads((run / "behavior.json").read_text()).get("clip")
    except (OSError, ValueError):
        return None
    return clip if isinstance(clip, str) and clip else None


# The lab's OWN display title for an imitation job (TrainingJob.display_title).
# A client that echoes it back as the /teach text — the panel did, before it
# learned to send the behavior id — must reach the imitation recipe with that
# clip, never a recipe that happens to own a keyword inside the clip's name.
_DISPLAY_TITLE_RE = re.compile(r"\s*perform\s+[“\"](.+?)[”\"]\s*$", re.IGNORECASE)


def match_teach_text(text: str, robot: str = "microduck"
                     ) -> tuple["behaviors_mod.Behavior | None", str | None]:
    """(behavior, clip-implied-by-the-text) for a /teach message.

    Matching is scoped to the ROBOT the roster is teaching: the duck's trick
    recipes and another body's tasks live in one registry, and neither can be
    trained on the other's geometry."""
    m = _DISPLAY_TITLE_RE.match(text)
    if m:
        b = imitation_behavior(robot)
        if b is not None:
            return b, m.group(1)
    return behaviors_mod.match_behavior(text, robot), None


#: The 🎓 panel's suggestion chips for a body, through `Body.tasks()`
#: (`lab/robots.teach_suggestions`). A body with nothing to teach — a
#: Menagerie model at level 0 — gets an empty list and therefore no chip,
#: rather than the duck's.
teach_suggestions = lab_robots.teach_suggestions

#: The recipe that tracks a saved clip on a body (the duck's `imitate`).
imitation_behavior = lab_robots.imitation_behavior


#: 每个 trainer 一个 BLAS 线程。torch 默认按核数开线程，N 个任务就是 N×核数
#: 个线程一起和 50 Hz 主循环抢那 4 个核——实测 6 个任务时课堂掉到 0.4 fps。
#: trainer 的 PPO 更新只是个小 MLP，一个线程够用；真正要并行的是
#: SubprocVecEnv 里的物理步进，那不是 BLAS 线程。
TRAINER_THREAD_CAPS = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}

#: 训练子进程的 nice 值。线程数压到 1 只解决"线程抢核"，没解决"进程抢核"：实测每个
#: trainer 主进程固定吃 1.65 核（PPO 更新 + 模型），14 个座位就是 23 核，再加每 env
#: ~0.3 核的物理步进，32 核教室会被占满 —— 50 Hz 主循环拿不到 CPU，/seats 要 7-11 秒，
#: 页面表现为"CPU 98% 卡死、只有几只鸭子还在画"。让训练让路（nice 10）后同样的任务
#: 数下 /seats 回到毫秒级；不减少任何计算量，优先级可逆。
TRAINER_NICE = int(os.environ.get("MICRODUCK_TRAINER_NICE") or 10)


def _niced(proc: "subprocess.Popen") -> "subprocess.Popen":
    """把刚 spawn 的训练进程（及其继承 nice 的子进程）降到 TRAINER_NICE。"""
    try:
        os.setpriority(os.PRIO_PROCESS, proc.pid, TRAINER_NICE)
    except (OSError, AttributeError):
        pass
    return proc

class LabState:
    def __init__(self, ducks: list[Duck]):
        self.ducks = ducks
        self.clients: set[WebSocket] = set()
        # 占座表：seat -> 当前以这个账号在线的那条 WS 连接。同一账号同时只允许
        # 一条活连接（登录页"有人正在用这个账号就不让再登"的服务器依据）。
        self.seat_socks: dict[int, WebSocket] = {}
        # 每条 WS 最近一次"确实收发过"的时间（monotonic）：心跳/失联判定用。
        # 页面关掉、断网、关机后，连接可能来不及走 finally 或 send 报错，这里
        # 超时就当它已经死了，自动把座位腾出来。
        self.ws_seen: dict[WebSocket, float] = {}
        # 每条 WS 所属页面实例的随机 id（页面自己生成，连接时带 cid=）：页面关闭
        # 时 sendBeacon 的 /logout 认这个 id，刷新时旧页面的迟到通知不会误踢
        # 新页面刚占上的座位。
        self.sock_cid: dict[WebSocket, str] = {}
        #: 每条 WS 上一帧还没发完就记在这里。广播遇到它们就跳过这一帧，而不是
        #: 等它——这个循环同时还在推进物理，一个学生的跨境链路慢一点，以前会把
        #: 全班一起卡住（实测症状：拖一下鸭子，十几秒后才动）。
        self.sending: set[WebSocket] = set()
        self.override: np.ndarray | None = None
        self.override_until = 0.0
        # 遥控: duck id -> {"cmd": (3,), "until": monotonic, "seat": int|None}.
        # Presence in this dict IS "this duck is off its brain": the lab loop
        # steps it kinematically instead of calling d.tick(), which is also how
        # the frame tells every viewer who is holding the sticks.
        self.remotes: dict[str, dict] = {}
        self.script_t = 0.0
        #: EVERY live teach job. The lab used to hold exactly one, and a
        #: second /teach was refused outright — which was a software limit
        #: rather than a machine one: MEASURED, one 32-env job costs 463% CPU,
        #: about 4.6 of this machine's 18 usable cores, so two more fit
        #: alongside it with room to spare. What is actually scarce is ENVS,
        #: and `ENV_BUDGET` is what gets divided.
        self.jobs: list[TrainingJob] = []
        # Bounded: events are drained only when a client is attached, so a
        # headless lab (a long training chain with no browser open) grew
        # this forever while only the last few are ever sent.
        self.events: deque[str] = deque(maxlen=200)  # one-shot toast lines for the UI
        self.scaling = False  # a spawn/remove scale is in flight — hold others
        self.stats: dict = {}

    @property
    def job(self) -> "TrainingJob | None":
        """The NEWEST job, or None.

        A property rather than a field so that every caller written when the
        lab could only hold one job keeps working unchanged and keeps meaning
        what it meant: with a single job this is that job. Callers that must
        see all of them read `st.jobs`.
        """
        return self.jobs[-1] if self.jobs else None

    @job.setter
    def job(self, value: "TrainingJob | None") -> None:
        if value is None:
            if self.jobs:
                self.jobs.pop()
        elif self.jobs and self.jobs[-1].status not in ("training",
                                                        "restarting"):
            # Nothing is running under the newest entry, so this REPLACES it.
            # Appending unconditionally meant every /teach/load — the panel
            # fires one on each duck selection — left another dead job behind.
            self.jobs[-1] = value
        else:
            self.jobs.append(value)

    def training_jobs(self) -> list["TrainingJob"]:
        return [j for j in self.jobs if j.status in ("training", "restarting")]

    def envs_in_use(self) -> int:
        return sum(j.envs for j in self.training_jobs())

    def duck(self, duck_id: str) -> Duck | None:
        return next((d for d in self.ducks if d.id == duck_id), None)

    def trainee(self) -> Duck | None:
        return self.duck("trainee")


# ------------------------------------------------------------ helper ducks

def helper_ducks(ducks: list[Duck]) -> list[Duck]:
    return [d for d in ducks if d.id.startswith("helper")]


def is_trainee(duck_id: str) -> bool:
    """Is this duck some job's training window?

    There used to be exactly one, called "trainee", and a dozen places tested
    for that literal. With several jobs training at once each needs its own
    duck or they write over each other's preview, so the later ones are
    "trainee2", "trainee3", … and every one of those tests goes through here.
    """
    return duck_id == "trainee" or bool(re.fullmatch(r"trainee\d+", duck_id))


def next_trainee_slot(ducks: list[Duck], jobs: "list[TrainingJob]" = ()) -> str:
    """The lowest free trainee id, so ids stay stable as jobs come and go.

    A job CLAIMS its id at construction and only creates the duck afterwards,
    so the ducks alone are not the full picture: asked twice in a row this
    handed two concurrent jobs the same slot, and they would have written
    over each other's preview window. The live jobs' claims count as used.
    """
    used = {d.id for d in ducks} | {
        j.trainee_id for j in jobs
        if j.status in ("training", "restarting")}
    if "trainee" not in used:
        return "trainee"
    n = 2
    while f"trainee{n}" in used:
        n += 1
    return f"trainee{n}"


def reap_trainee_ducks(st: "LabState") -> list[str]:
    """Drop trainee ducks whose OWN job has finished, and those jobs with them.

    When the lab held one job it reused one duck called "trainee" forever.
    Per-job ids allocate a fresh one each time and nothing removed the old:
    after nine starts the stage carried nine trainees, six of them identical
    copies of a stopped approach run, each still stepping a full MuJoCo env
    in the 50 Hz loop — the roster filled up and the CPU went with it.

    A duck is reaped only when a job in `st.jobs` CLAIMS it and that job has
    finished. A trainee duck that no job claims is left alone, because it is
    almost certainly a restored one: after a lab restart `st.jobs` is empty
    while `restore_ducks` has legitimately brought the roster back, and a
    sweep that went by name alone deleted it — the same trap `teach_clear`
    documents, which this walked into and which cost a G1 test its trainee
    (the body guess then fell back to the duck and the job trained the wrong
    robot).

    The newest job keeps its duck whatever its status, so a finished run's
    card can still be looked at and cleared by hand.
    """
    live = {j.trainee_id for j in st.jobs
            if j.status in ("training", "restarting")}
    keep = live | ({st.job.trainee_id} if st.job else set())
    # Only ids some job in the list actually claims are candidates.
    claimed = {j.trainee_id for j in st.jobs} - keep
    gone = [d.id for d in st.ducks if d.id in claimed]
    if gone:
        st.ducks[:] = [d for d in st.ducks if d.id not in gone]
    # The finished jobs go too, except the newest — otherwise the list grows
    # without bound and `envs_in_use` walks ever more dead entries.
    newest = st.job
    st.jobs[:] = [j for j in st.jobs
                  if j.status in ("training", "restarting") or j is newest]
    return gone


def next_helper_slot(ducks: list[Duck]) -> int:
    """Smallest free helper number — reusing freed slots keeps ids stable for
    the UI when helpers come and go out of order."""
    used = {d.id for d in ducks}
    n = 1
    while f"helper{n}" in used:
        n += 1
    return n


def spawn_helper_job(st: LabState, run: str | None):
    """The job a helper should join: the one NAMED, else the newest training.

    The ＋ button sits on EVERY training row now that the lab runs several
    jobs at once, but the message carried no name and the server took
    `st.job` — the newest. Clicking ＋ on the older row silently added a
    helper to the other run. Resolving by name here is what makes the two
    rows mean different things; `None` keeps the old meaning for a caller
    written when the lab held a single job.
    """
    live = st.training_jobs()
    if run is None:
        return live[-1] if live else None
    return next((j for j in live if j.run_name == run), None)


def spawn_helper_error(st: LabState, run: str | None = None) -> str | None:
    """Why {"spawn_helper": ...} can't be honored right now (None = go)."""
    # A job that is actually TRAINING, not merely the newest — the newest is
    # often a finished one once the lab runs several at a time.
    live = st.training_jobs()
    if not live:
        return "no active training for a helper to join"
    job = spawn_helper_job(st, run)
    if job is None:
        return f"no job named {run!r} is training"
    if st.scaling:
        return "trainer is mid-restart — try again in a moment"
    # The cap is on the ROSTER, not on one job: helper ducks are a single
    # pool (`helper1`, `helper2`, …) that no job owns. The viewer counts the
    # same ducks, so the button's enabled state matches this answer.
    if len(helper_ducks(st.ducks)) >= MAX_HELPERS:
        return f"helper cap reached ({MAX_HELPERS})"
    if not (job.dir / "model.zip").exists():
        return "helpers can join after the first training snapshot — moments away"
    return None


# --------------------------------------------------------------- the seats
# 14 fixed seats (0-13). A seat is an IDENTITY, not a password: the classroom
# model — walk up, type your number. The split is deliberate:
#
#   · what a seat OWNS is writable by that seat only — its duck (max ONE),
#     the training jobs it started, the runs those jobs produced;
#   · what a seat can READ is global — the roster, every run, every live job,
#     every policy. A class watches each other work, and a finished policy is
#     shared property: anyone may drop it on their OWN duck or export it.
#
# Seat 0 is the host/teacher and seat 13 is the second teacher: they run the
# room, may remove anything, and may take the sticks of ANY duck (see
# `drive_error`).
LAB_SEATS = 16
# 座位表（2026-12-18 起）：12 个学生座位沿用原来的 1–12（老数据 owner.json 不用
# 迁移）；4 个老师账号占 0 / 13 / 14 / 15，老师座位不再画成选座按钮 —— 只能靠
# 输入密码登录（密码表 TEACHER_PASSWORDS，见 /login/teacher）。
TEACHER_SEATS = (0, 13, 14, 15)
TEACHER_NAMES = {0: "老师1", 13: "老师2", 14: "老师3", 15: "老师4"}
TEACHER_PASSWORDS = {0: "moonshot0", 13: "moonshot1",
                     14: "moonshot2", 15: "moonshot3"}
STUDENT_SEATS = tuple(i for i in range(LAB_SEATS) if i not in TEACHER_SEATS)
# TWO ducks per seat since 2026-12-04: one to drive, one to park/train beside
# it. The owner may only hold the sticks of ONE duck at a time (see the WS
# `drive` branch) — two ducks per seat is a roster rule, not a second pair of
# hands.
DUCKS_PER_SEAT = 2
# The cap is no longer seats x per-seat: one trainee duck per live job and the
# trainer's helpers still have to fit beside the class, so 14 + headroom.
MAX_DUCKS = 20

# --------------------------------------------------- 竞技场（多鸭真碰撞）
# 只有**正在被遥控**的鸭子进竞技场：一个 MjModel 里最多 ARENA_DUCKS 只，鸭子
# 之间真解接触（撞上会推、会堵、会倒）。没在遥控的鸭子仍是各自独立的单鸭
# 仿真 —— 训练、回放、摆拍都不受影响，也不会被别人的鸭子撞飞。
# = 座位数：每人一次只能开一只，所以 14 个座位同时开满就是 14 只。再多就没有
# 意义了 —— 第 15 只只可能来自"一个人开第三只"，那件事在 WS 层就已经被拒。
ARENA_DUCKS = LAB_SEATS
ARENA: "arena_mod.ArenaEnv | None" = None
ARENA_ERR: str | None = None


def get_arena() -> "arena_mod.ArenaEnv | None":
    """第一次有人要遥控时才建（编译一次约 0.3 s，别拖慢启动）。"""
    global ARENA, ARENA_ERR
    if ARENA is not None:
        return ARENA
    try:
        ARENA = arena_mod.ArenaEnv(n=ARENA_DUCKS)
    except Exception as e:      # 模型编译失败不能把整台 lab 拖死
        ARENA_ERR = f"{type(e).__name__}: {e}"
        print(f"[arena] 建不起来，遥控退回单鸭仿真：{ARENA_ERR}")
        return None
    print(f"[arena] 竞技场就绪：{ARENA_DUCKS} 只鸭子共用一个模型，鸭子之间真接触")
    return ARENA
SEAT_COLORS = ("#e0574f", "#e08a3c", "#d8b53c", "#7cb342", "#3fa66b",
               "#2fa3a3", "#3d8fd1", "#5a6fd1", "#8a63c9", "#c2589f",
               "#d1607a", "#a1793f", "#6b8f9c", "#9b8ec4",
               "#b5651d", "#8c4f6e")


def seat_of(raw) -> int | None:
    """A seat number from a header / query string, or None (anonymous)."""
    if raw is None or raw == "":
        return None
    try:
        n = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return n if 0 <= n < LAB_SEATS else None


def seat_color(seat: int | None) -> str | None:
    return None if seat is None else SEAT_COLORS[seat % len(SEAT_COLORS)]


def seat_name(seat: int) -> str:
    """What the room CALLS this seat: 老师1–4 (0/13/14/15) / 学生1–12 (1–12).

    The number is still the identity — it is what the page stores and what
    every header carries — the name is what gets printed on the roster, the
    duck labels and the "that duck belongs to …" refusals."""
    if seat in TEACHER_NAMES:
        return TEACHER_NAMES[seat]
    return f"学生{seat}"


def seat_tag(seat: int | None) -> str | None:
    return None if seat is None else seat_name(seat)


def is_teacher(seat: int | None) -> bool:
    """The four teacher accounts — 老师1–4 (0 / 13 / 14 / 15), all equal admins.

    They run the room: may remove/re-brain any duck, may take the sticks of any
    duck, may stop or delete any run, may edit any clip."""
    return seat is not None and seat in TEACHER_NAMES


def teacher_seat_for_password(password: str | None) -> int | None:
    """密码 → 老师座位；不认识就 None。"""
    pw = str(password or "").strip()
    for seat, p in TEACHER_PASSWORDS.items():
        if pw and pw == p:
            return seat
    return None


def ws_is_live(sock) -> bool:
    """这条 WebSocket 还算不算在线（CONNECTED）。收到断线/发不出去后就 False。"""
    try:
        return getattr(sock, "client_state", None) == WebSocketState.CONNECTED
    except Exception:
        return False


#: 一条座位 WS 多久没"动静"就算失联（关机 / 断网 / 进程被杀时对端不会再发
#: FIN）。活着的连接每 1/25 秒都在收帧、lab_loop 发成功也会刷新 ws_seen，所以
#: 20 秒已经非常宽 —— 训练忙时偶尔卡几秒不会误判。
SEAT_STALE_S = 20.0


def seat_socket_taken(st: "LabState", seat: int) -> bool:
    """这个账号现在是否已经有人在线（有活着的 WS 连接）。

    对方关掉页面 / 关机 / 断网后：连接要么被 finally 摘掉（即时），要么发帧
    失败被摘掉，要么超过 SEAT_STALE_S 没动静 —— 这里顺手清掉，不把好座位
    永远锁住。"""
    sock = st.seat_socks.get(seat)
    if sock is None:
        return False
    fresh = time.monotonic() - st.ws_seen.get(sock, 0.0) < SEAT_STALE_S
    if ws_is_live(sock) and fresh:
        return True
    if st.seat_socks.get(seat) is sock:
        st.seat_socks.pop(seat, None)
        st.ws_seen.pop(sock, None)
        st.sock_cid.pop(sock, None)
        print(f"[lab] seat {seat} ({seat_tag(seat)}) 的连接已失联，自动释放",
              flush=True)
    return False


def drop_client(st: "LabState", sock) -> None:
    """把一个客户端从两边都摘干净（clients、占座表、心跳表）。"""
    st.clients.discard(sock)
    st.ws_seen.pop(sock, None)
    st.sock_cid.pop(sock, None)
    for k, v in list(st.seat_socks.items()):
        if v is sock:
            st.seat_socks.pop(k, None)


def request_seat(request) -> int | None:
    """The caller's seat: `X-Lab-Seat`, else `?seat=` (the page sets both)."""
    raw = request.headers.get("x-lab-seat")
    if raw is None:
        raw = request.query_params.get("seat")
    return seat_of(raw)


def seat_ducks(st: "LabState", seat: int) -> list:
    """The ducks this seat OWNS, for its three-duck quota. Helpers are
    excluded: they are disposable viewers of a running job (already capped
    globally), not someone's duck."""
    return [d for d in st.ducks
            if getattr(d, "owner", None) == seat
            and not str(d.id).startswith("helper")]


def seat_duck_name(st: "LabState", seat: int, what: str = "microduck",
                   suffix: str = "") -> str:
    """What a duck the seat just made is called: "学生7 的 microduck".

    The classroom reads the stage, not the policy column — three "shake · 摇头"
    labels said nothing about whose duck was whose, and the only cue was a
    colour on a badge in the roster. The name now carries the seat's NAME
    (老师1 / 学生7 / 老师2) and the viewer paints it in the seat's colour. A
    second and third duck of the same seat get " 2" / " 3" so the roster stays
    clickable by name. `what` / `suffix` are for the palette's bodiless spawns
    ("学生6 的 microduck · 站")."""
    base = f"{seat_tag(seat)} 的 {what}{suffix}"
    taken = {d.label for d in seat_ducks(st, seat)}
    if base not in taken:
        return base
    for n in range(2, DUCKS_PER_SEAT + 2):
        candidate = f"{base} {n}"
        if candidate not in taken:
            return candidate
    return base


def duck_write_error(st: "LabState", duck_id: str, seat: int | None) -> str | None:
    """May `seat` re-brain or remove this duck? (None = go.)

    The shipped roster has no owner; it is the room's furniture, so only the
    host (seat 0) rearranges it. Everyone else touches only what they made.
    """
    d = st.duck(duck_id)
    if d is None:
        return f"no duck {duck_id}"
    owner = getattr(d, "owner", None)
    if owner is None:
        return None if is_teacher(seat) else "that duck is shared — only a teacher can change it"
    if seat is None:
        return "pick a seat first"
    # 四个老师账号都是管理员：可以清掉任何一只鸭子（自己的、学生的、公用的）。
    if seat != owner and not is_teacher(seat):
        return f"that duck belongs to {seat_tag(owner)}"
    return None


def drive_error(st: "LabState", duck_id: str, seat: int | None) -> str | None:
    """May `seat` take the sticks of this duck? (None = go.)

    A student drives exactly one duck — their own. The two teachers drive
    anything on the stage, which is the point of the feature in a classroom:
    the room watches 老师2 walk 学生5's duck, and the owner gets it back by
    asking (or by taking the sticks again, which hands control over).
    """
    d = st.duck(duck_id)
    if d is None:
        return f"no duck {duck_id}"
    if seat is None:
        return "pick a seat first"
    if is_teacher(seat):
        return None
    owner = getattr(d, "owner", None)
    if owner is None:
        return "那是公用的鸭子，只有老师能遥控"
    if owner != seat:
        return f"那是 {seat_tag(owner)} 的鸭子，遥控不了"
    return None


def job_write_error(job, seat: int | None) -> str | None:
    """May `seat` stop / clear this job? (None = go.) Same rule as ducks: the
    owner only, and the host for jobs that predate seats."""
    owner = getattr(job, "owner", None)
    if owner is None:
        return None if is_teacher(seat) else "that run was started without a seat — ask a teacher"
    if seat is None:
        return "pick a seat first"
    # 四个老师账号都能停/清任何人的训练任务，不只是 seat 0。
    if seat != owner and not is_teacher(seat):
        return f"that run belongs to {seat_tag(owner)}"
    return None


def owner_file(run_dir: Path) -> Path:
    return Path(run_dir) / "owner.json"


def run_owner(run_dir: Path) -> int | None:
    """Which seat started this run. None for runs from before seats existed
    (and for anything a script made) — those are readable by all, writable by
    seat 0 only."""
    p = owner_file(run_dir)
    if not p.exists():
        return None
    try:
        return seat_of(json.loads(p.read_text()).get("seat"))
    except Exception:
        return None


def remove_duck_error(st: LabState, duck_id: str) -> str | None:
    """Why {"remove_duck": ...} can't be honored (None = go). ANY duck can be
    removed (declutter: the default checkpoint roster crowds the view during a
    training run) except the trainee mid-training — it's the run's only
    window. Helpers additionally wait out an in-flight trainer restart."""
    if st.duck(duck_id) is None:
        return f"no duck {duck_id}"
    # Is THIS duck's own job training? Asking whether the NEWEST job is
    # refused every trainee duck on the stage the moment anything trained,
    # including the orphans left behind by jobs that had already stopped —
    # so the one pile the user most wanted to clear was the unclearable one.
    if is_trainee(duck_id) and any(
            getattr(j, "trainee_id", "trainee") == duck_id
            and j.status in ("training", "restarting")
            for j in st.jobs):
        return "can't remove the trainee while it's training — stop the run first"
    if duck_id.startswith("helper") and st.scaling:
        return "trainer is mid-restart — try again in a moment"
    return None


def env_kwargs_for_behavior(b, stage_env: dict[str, str] | None = None) -> dict:
    """Lab-preview physics matching a behavior's training env.

    ANOTHER BODY'S TASK IS AN ENV, NOT A SPAWN RECIPE, and that branch is
    first because its absence hid every non-duck run the moment it finished.
    The duck shape below returns `behavior_id` + `standing_spawns`, and
    `Duck._make_env` POPS both before it reaches a non-duck body: what was
    left was `{}`, so the rebuild fell through to `slot_env` and the body's
    `default_task`. An Asimov get-up that had just trained to rise off the
    floor was re-seated in the WALK env — standing, with nothing to get up
    from — and Jonathan had to drag the policy back off the palette by hand
    to see the thing he had just trained.

    It was never one call site: measured over the registry, this returned
    NO TASK for **28 behaviours across all four non-duck bodies** (Asimov,
    G1, MOSS, MARS). The first fix branched at the caller, which left the
    function wrong for every future caller — so the branch lives here, where
    `test_a_preview_env_NAMES_THE_TASK_for_every_body` can hold it for the
    next body somebody adds.

    `behavior_id` is the load-bearing key: without it `Duck._make_env` builds a
    plain MicroduckWalkEnv, and a trick policy then runs under the WALKING
    contract — the walk env resamples a random locomotion twist into the
    observation (at reset and every resample window), which the lab's
    `set_cmd(zeros)` cannot undo because the obs is already built. Measured on
    an assigned one_leg policy: 106 falls per 1500 steps in the walk env, 0 in
    its own env with the same weights. `standing_spawns` then holds the visible
    contract of a plain assign — a finished trick shows off from its feet, not
    dropped mid-roll (that is what the ✨ showcase assign is for) and not lying
    on the floor (`stand`'s 50% ground-spawn family).
    """
    if getattr(b, "robot", "microduck") != "microduck":
        # The stage the caller knows about, else the behavior's last — the
        # same choice `showcase_env_kwargs` makes for "the whole trick".
        last = b.curriculum[-1].env if getattr(b, "curriculum", None) else None
        return trainee_env_kwargs(b, stage_env or last)
    kw: dict = {"behavior_id": b.id, "standing_spawns": True}
    if getattr(b, "scene", "walk") == "all":
        kw["scene_xml"] = str(C.SCENE_ALL_XML)
    if not getattr(b, "terminate_on_fall", True):
        kw["terminate_on_fall"] = False
    # Preview episodes as long as training ones — a 10 s lab default made
    # long-hold tricks look like they reset mid-pose.
    ep = getattr(b, "episode_s", None)
    if ep and ep > 10.0:
        kw["max_episode_s"] = float(ep)
    if not getattr(b, "height_termination", True):
        kw["height_termination"] = False
    return kw


def _body_env_kwargs(b, stage_env: dict[str, str] | None) -> dict:
    """Ask the BODY to translate a stage's env knobs into env kwargs.

    The trainer subprocess gets this for nothing: it inherits the variables
    and `robots/<body>.train_env_kwargs` reads them. The preview runs
    in-process, so they are staged into `os.environ` for the length of the
    call and put back. Returns {} for a body with no such translation, which
    is every body that has no ladder.
    """
    knobs = {k: v for k, v in (stage_env or {}).items()
             if k.startswith("MICRODUCK_")}
    if not knobs:
        return {}
    try:
        from .robots import registry
        body = registry.get(getattr(b, "robot", "microduck"))
    except Exception:
        return {}
    fn = getattr(body, "train_env_kwargs", None)
    if fn is None:
        return {}
    import types
    prev = {k: os.environ.get(k) for k in knobs}
    try:
        os.environ.update(knobs)
        return dict(fn(types.SimpleNamespace(task=getattr(b, "task", None))))
    except (SystemExit, Exception):  # noqa: BLE001
        # `SystemExit`, not just `Exception`: `train_env_kwargs` is the
        # TRAINER's hook and a missing CLI flag is fatal THERE, spelled
        # `raise SystemExit` (the G1's does it for `--task imitate` with no
        # `--clip`). It is a `BaseException`, so `except Exception` let it out
        # of a PREVIEW builder — reachable on any stage that carries a
        # MICRODUCK_ knob, since the early return above skips this call when
        # none do. Same fix and same reason as `lab/robots.slot_env`; found by
        # checking every caller of the hook after fixing that one.
        return {}
    finally:
        for k, old_v in prev.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v


def trainee_env_kwargs(b, stage_env: dict[str, str] | None = None) -> dict:
    """The 🎓 trainee's preview physics: the behavior's OWN env class (spawn
    families included) under the active curriculum stage's spawn knobs — the
    in-process mirror of what the trainer subprocess sees via its
    environment. Plain values only, so Duck.rebuild_env's kwargs-equality
    check treats a stage handoff (different knobs) as a real change.

    One deliberate divergence from the trainer: when a stage's spawn mix is
    dominated by one family (a focused rehearsal stage), the PREVIEW leans
    that family up to 85% — the trainer's exact mix includes spawns that are
    visually indistinguishable from a plain standing start, and a watcher
    concluded the mirroring was broken outright. The preview is a viewport;
    the stage inspector states the trainer's true percentages."""
    if getattr(b, "robot", "microduck") != "microduck":
        # Another body's task is an ENV, not a spawn-knob recipe: the preview
        # is simply that env, and the trainer's own knobs (command mix) are
        # its defaults. `task` is read by Duck._make_env.
        kw = {"task": b.task,
              "max_episode_s": float(getattr(b, "episode_s", 10.0)),
              # Same rule as the duck below: the trainee previews the task
              # the trainer is actually scoring, randomisation included.
              "domain_rand": True, "obs_noise": True}
        # An imitation task tracks the SAME clip the trainer was handed, and
        # is judged at the same strictness rung (robots/g1_imitate).
        if (stage_env or {}).get("MICRODUCK_CLIP"):
            kw["clip_name"] = stage_env["MICRODUCK_CLIP"]
        if (stage_env or {}).get("MICRODUCK_G1_LIFT_MIN"):
            try:
                kw["lift_min_got"] = float(stage_env["MICRODUCK_G1_LIFT_MIN"])
            except ValueError:
                pass
        # ...AND EVERY OTHER KNOB THE BODY KNOWS HOW TO READ. The two special
        # cases above were the only ones mirrored, so a stage or a /teach
        # `env` dict that set anything else trained one task and PREVIEWED
        # another — MOSS's curriculum trains rung 2 and the watched trainee
        # ran the default rung 0, silently, because both look plausible.
        # Found by a peer session hitting the same thing on the duck.
        #
        # `train_env_kwargs` is the body's OWN translation from environment
        # variable to env kwarg, which the trainer subprocess gets for free
        # by inheriting the environment. The preview is in-process, so the
        # variables have to be staged around the call.
        kw.update(_body_env_kwargs(b, stage_env))
        return kw
    overrides = dict(stage_env or {})
    probs_env = overrides.get("MICRODUCK_SPAWN_FAMILY_PROBS")
    if probs_env:
        try:
            probs = [float(x) for x in probs_env.split(",")]
        except ValueError:
            probs = []
        # Only ever lean UP: a stage that already declares ~all of one family
        # (the stand-steady stage is 1.0/0.0) must not be watered down to 85%.
        if probs and 0.5 <= max(probs) < 0.85:
            rest = sum(p for p in probs if p != max(probs)) or 1.0
            overrides["MICRODUCK_SPAWN_FAMILY_PROBS"] = ",".join(
                "0.85" if p == max(probs) else f"{0.15 * p / rest:.3f}"
                for p in probs)
    kw = {**env_kwargs_for_behavior(b), "behavior_id": b.id,
          # MIRROR THE TRAINER, including the things that make the task hard.
          # The preview used to inherit `common`'s domain_rand=False /
          # obs_noise=False, so the watched duck practised a sanitised task:
          # MOSS's can spawned upright EVERY episode while the trainer saw a
          # 50/50 upright/lying mix, and the person watching reasonably
          # concluded the robot only ever met one case. Three separate knobs
          # were found wrong this way in one session, each patched by name;
          # this is the rule instead of the third patch.
          "domain_rand": True, "obs_noise": True,
          # The trainee/showcase preview mirrors the TRAINER's spawns, so it
          # drops the standing pin a plain assign carries.
          "standing_spawns": False,
          "spawn_overrides": overrides}
    # Trainee preview should see the same plant the trainer subprocess uses.
    # BAM cannot share a model with the rest of the roster, and _make_env
    # already falls back to a private compile when actuator is bam.
    if getattr(b, "forward_cmd", 0.0):
        kw["actuator"] = "bam"
    # PHYSICS knobs mirror per instance too, not just spawns. The lab process
    # runs with MICRODUCK_ACTUATOR=bam and no current scale, so before this a
    # stage declaring xml (the headstand ladder's training wheels) or bam@1.3
    # trained on those servos while the watched preview duck ran honest bam —
    # a policy that holds in training visibly crumples in the viewer, which is
    # exactly the "am I watching the trainer?" confusion this function exists
    # to prevent. actuator_force/bam_current_scale beat the process env.
    act = overrides.get("MICRODUCK_ACTUATOR")
    if act:
        kw["actuator_force"] = act
    cur = overrides.get("MICRODUCK_BAM_CURRENT_SCALE")
    if cur:
        try:
            kw["bam_current_scale"] = float(cur)
        except ValueError:
            pass
    if overrides.get("MICRODUCK_CLIP"):
        kw["clip_name"] = overrides["MICRODUCK_CLIP"]
    return kw


def on_stage_handoff(st: "LabState", job: "TrainingJob | None" = None) -> None:
    """A curriculum stage just advanced: narrate it ("Training …" so the
    teach panel's event filter folds it into the chat) and re-mirror the
    trainee's preview env onto the NEW stage's spawn knobs — the trainer
    subprocess gets them via its environment, but the lab's in-process
    preview needs them per instance or it keeps rehearsing the old stage.

    `job` names WHICH job advanced; it defaults to the newest for callers
    written when there was only one. With several training at once the
    newest is usually not the one that moved, and re-mirroring on its behalf
    would rebuild another run's preview onto the wrong stage."""
    job = job or st.job
    if job is None:
        return
    sp = job.stage_payload()
    st.events.append(
        f"Training stage {sp['idx']}/{sp['count']} — {sp['label']}")
    kw = trainee_env_kwargs(job.behavior, job.stage_env())
    trainee = st.duck(job.trainee_id)
    if trainee is not None:
        trainee.rebuild_env(kw)
    for h in helper_ducks(st.ducks):  # helpers rehearse the same stage
        h.rebuild_env(kw)


def poll_job(st: "LabState", job: "TrainingJob",
             on_snapshot=None) -> None:
    """Advance ONE job by a tick: poll it, narrate a stage handoff, relabel
    its duck when it ends.

    Split out of the lab loop so the loop can do this for every job and so
    the behaviour is testable. The loop used to poll `st.job` alone — the
    newest — and `TrainingJob.poll()` is what launches a chain's next stage,
    so any other job stranded the moment its current stage finished: a stow
    chain sat reading "training" with no trainer alive, stage 1 complete and
    stage 2 never launched, because a later job had taken over `st.job`.
    """
    prev_status = job.status
    prev_stage = job.stage_idx
    _, snap = job.poll()
    if snap and on_snapshot is not None:
        on_snapshot(job)
    if job.stage_idx != prev_stage:
        on_stage_handoff(st, job)
    if job.status != prev_status and job.status in ("done", "stopped",
                                                    "failed"):
        # THIS job's own duck: with several training at once `st.trainee()`
        # is some other run's window, and relabelling it would put a
        # finished run's name on a duck that is still practising.
        t = st.duck(job.trainee_id)
        if t is not None:
            short = job.run_name.removeprefix("teach-")
            mark = {"done": "✔", "stopped": "■", "failed": "✗"}[job.status]
            t.label = f"{job.behavior.emoji} {short} {mark}"
            # Preview goes back to ordinary standing spawns once the run
            # ends — mid-trick drops mirror TRAINING; a finished trick shows
            # off from its feet.
            #
            # ANOTHER BODY'S TASK IS NOT A TRICK, and that rule hid every
            # Asimov run the moment it finished. `env_kwargs_for_behavior`
            # returns the DUCK's shape — `behavior_id` + `standing_spawns` —
            # and `Duck._make_env` pops both before reaching a non-duck body,
            # so the rebuild fell through to `slot_env` and the body's
            # `default_task`: a get-up run that had just spent 26 M steps
            # learning to rise off the floor was re-seated in the WALK env,
            # standing up, with nothing to get up from. Jonathan watched a
            # finished get-up stand there and had to drag the policy back in
            # off the palette by hand to see the thing he had just trained.
            # Keep the env it TRAINED under — for a task, that is the whole
            # of "show me what it learned".
            # A rebuild can fail on data this job inherited rather than on
            # anything the teacher did — a run trained against a clip that is
            # not in this copy of the repo (`clips/backflip.json`) raises
            # ValueError from BehaviorEnv.__init__. That must cost THIS body
            # its nice pose, not the roster: the raise used to travel up
            # through poll_all into the 50 Hz loop and end every frame for
            # every duck (2026-12-17, right after a run finished: live badge
            # green, empty stage, nothing could be spawned or driven).
            try:
                want = env_kwargs_for_behavior(job.behavior, job.stage_env())
                # The run's OWN clip, not the behavior's default. `imitate`'s
                # default clip is `backflip`, which this tree does not ship,
                # and a single-run job's stage_env is empty — so rebuilding the
                # finished duck's env raised "要动作片段 clips/backflip.json"
                # on EVERY finished imitation run and took the 50 Hz loop down
                # with it (2026-12-17, minutes after the 8 M-step run ended).
                clip = (job.extra_env or {}).get("MICRODUCK_CLIP")
                if clip and "clip_name" not in want:
                    # BehaviorEnv's kwarg is `clip_name`; Duck._make_env
                    # splats these straight into it.
                    want["clip_name"] = clip
                t.rebuild_env(want)
            except Exception as exc:
                print(f"[lab] {job.run_name}: 这只鸭子没法切回训练时的场景"
                      f"（{type(exc).__name__}: {exc}）——保留原样，不影响"
                      f"其它鸭子", flush=True)
                st.events.append(
                    f"{job.run_name} 换场景失败，鸭子保持原样："
                    f"{type(exc).__name__}"[:160])
            seat_finished_policy(st, job, t)
            save_lab_state(st.ducks)
        st.events.append(f"training {job.status} — saved as {job.run_name}")


def seat_finished_policy(st: "LabState", job: "TrainingJob", duck) -> bool:
    """Put the run's FINAL exported policy on its own preview body.

    Until now a finished run left whatever `live.onnx` snapshot happened to
    land last — which is a mid-training checkpoint, not the artefact the run
    is judged on and not what `policy.onnx` exports (the snapshot is taken on
    a schedule; the export is taken at the end). A stopped or failed run has
    no final export at all, and the body simply keeps what it had.

    Refusals are the same ones `apply_snapshot` applies, for the same reason:
    a width mismatch raises inside the 50 Hz loop and takes the WHOLE roster
    down, not one chip. Returns whether the policy was seated.
    """
    final = job.dir / "policy.onnx"
    if not final.is_file():
        return False
    try:
        infer = _onnx_infer(final)
    except Exception:  # noqa: BLE001  (a half-written export must not kill the loop)
        return False
    why = lab_robots.policy_refusal(
        str(final), duck.robot, getattr(infer, "obs_dim", None),
        int(duck.env.observation_space.shape[0]))
    if why:
        st.events.append(f"{duck.id} kept its own brain — {why}")
        return False
    duck.swap_policy(duck.label, infer, policy_id=f"run:{job.run_name}",
                     onnx_path=str(final))
    # AND ITS HANDOFF. The deliverable for the Asimov get-up is the rise PLUS
    # the shipped walker taking over (`Behavior.handoff_policy`), and this
    # function seated only the rise — so the body Jonathan is pointed at when
    # a run finishes stood up and then did nothing, which is the exact
    # complaint the handoff was built to answer. `handoff_for` returns None
    # for any recipe that cannot ask for one, so this is a no-op elsewhere.
    ho = handoff_for(str(final))
    duck.handoff_infer, duck.handoff_label = ho if ho else (None, None)
    duck.handoff_fn = handoff_fn_for(str(final)) if ho else None
    duck.handoff_recenter = handoff_recenter_for(str(final)) if ho else None
    duck.handed = False
    return True


def snapshot_targets(st: "LabState", job: "TrainingJob") -> list:
    """The ducks that should receive THIS job's latest snapshot.

    Its own preview duck, plus the helpers (which are clones of a trainee and
    follow the job that owns them). It used to be every duck whose id looked
    like a trainee, fed from the NEWEST job — so with two jobs training, one
    run's brain was loaded into the other run's window and a stow trainee
    could be watched practising the approach policy.
    """
    mine = st.duck(job.trainee_id)
    targets = [d for d in st.ducks if d.id.startswith("helper")]
    if mine is not None:
        targets.append(mine)
    return targets


def poll_all(st: "LabState", on_snapshot=None) -> None:
    """Advance EVERY live job by a tick.

    The lab loop called this for `st.job` alone, and since
    `TrainingJob.poll()` is what launches a chain's next stage, every other
    job stranded the moment its stage finished. `list(...)` because a poll
    can retire a job.
    """
    for job in list(st.jobs):
        poll_job(st, job, on_snapshot=on_snapshot)


def env_kwargs_for_task_run(run: Path) -> dict:
    """Lab-preview env for a WALK/TASK run of another body, from its run.json.

    A `train-walk --robot g1 --task …` run writes no behavior.json, so the
    lookup below returned {} and `Duck._make_env` fell through to
    `task="walk"`: the G1's measured-best front kick (`g1_imitate` on the
    "g1-front-kick" clip) was stepped in G1WalkEnv, where the three command
    slots carry a locomotion twist instead of the clip's clock. The policy
    read each held twist as ONE frozen phase — filmed on the lab page it
    kicked once after a reset and then stood in a split stance; measured
    headless, 2 lifts in 12 s against 4 (one per 3 s loop) in its own env.
    The same hole swallowed every task env that owns those slots (stand,
    squat, front_kick, punch). Mirrors `trainee_env_kwargs`' other-body
    branch: `task` (read by Duck._make_env), the clip, the episode length.

    {} for the duck, a walk run, an unknown task or a clip that is gone —
    the slot then previews in the walk env as before, because a raise here
    lands in a spawn/assign/restore path and an unbuildable env there costs
    the whole roster, not one chip."""
    try:
        rj = json.loads((run / "run.json").read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(rj, dict):
        return {}
    robot, task = rj.get("robot") or "microduck", rj.get("task")
    if robot == "microduck" or task in (None, "", "walk"):
        return {}
    from .train import env_class
    try:
        env_class(robot, str(task))
    except (SystemExit, Exception):  # noqa: BLE001  (env_class raises SystemExit on an unknown task)
        return {}
    kw: dict = {"task": str(task)}
    ekw = rj.get("env_kwargs") if isinstance(rj.get("env_kwargs"), dict) else {}
    clip = ekw.get("clip_name")
    if clip:
        from . import motion
        try:
            motion.load_clip(str(clip))
        except Exception:  # noqa: BLE001  (a deleted/renamed clip must not kill a restore)
            return {}
        kw["clip_name"] = str(clip)
    elif str(task) == "imitate":
        return {}                       # G1ImitateEnv raises without a clip
    try:
        ep = float(ekw.get("max_episode_s") or 0.0)
    except (TypeError, ValueError):
        ep = 0.0
    if ep > 0.0:
        kw["max_episode_s"] = ep
    # THE REST OF THE RUN'S RECORDED KNOBS, so the lab previews a policy under
    # the conditions it was TRAINED under.
    #
    # Only `clip_name` and `max_episode_s` used to come through, and for the
    # Asimov get-up that meant the lab built the env at its DEFAULT start — the
    # `pike`, where every one of these policies scores 0/12 — while the policy
    # had been trained to stand from `fold`, where it scores 12/12 and holds
    # 7.76 s. Jonathan loaded the stages one after another and said he could
    # not see any of them working. They worked; the lab was starting them in a
    # pose they were never trained for. It is `train-loop`'s first rule ("a
    # policy is evaluated under the flags it trained with") applied to the one
    # place a human actually LOOKS, and it had never been applied there.
    #
    # Forwarded by name rather than wholesale: `domain_rand` and `obs_noise`
    # belong to training, and a preview should show the clean motion.
    # One definition, shared with `render-rollout`: `run_record.REPLAY_KWARGS`.
    # Two consumers each had this bug and each would have been fixed alone.
    from .run_record import REPLAY_KWARGS
    for key in REPLAY_KWARGS:
        if key in ekw and key not in kw:
            kw[key] = ekw[key]
    return kw


def env_kwargs_for_policy_path(path: str | None) -> dict:
    """Same, derived from a run artifact's sibling behavior.json (assigned or
    restored teach-run policies) — or, for another body's walk/task run,
    from its run.json (`env_kwargs_for_task_run`).

    A FETCHED policy has neither file, and this returned `{}` for one, which
    `slot_env` honours by falling back to the body's `default_task`. That is
    how both of Asimov's vendor policies landed in the WALK env: Menlo's
    shipped walker (correct by luck) and openhorizon's GET-UP (standing, with
    nothing to get up from, which read as "the policy does nothing"). It is
    the `AGENTS.md` shape — a run-shaped question asked of a policy that has
    no run — and the branch belongs HERE rather than at a call site, because
    there are three (`do_assign`, `do_spawn_duck`, `restore_ducks`) and the
    next one would need it too.
    """
    if not path:
        return {}
    declared = _entry_env_kwargs(path)
    if declared is not None:
        return declared
    run = Path(path).parent
    try:
        behavior_id = json.loads((run / "behavior.json").read_text()).get("behavior")
        # OVERLAID WITH WHAT THE RUN RECORDED. Only `showcase_env_kwargs` did
        # this, so a PLAIN spawn or assign of a teach run was previewed purely
        # from the recipe — and a recipe knows nothing about the knobs an
        # individual run was launched with. That is how a 390-input narrow
        # stand got a 78-float env and was refused from the stage outright.
        return _as_the_run_trained(
            env_kwargs_for_behavior(behaviors_mod.BEHAVIORS[behavior_id]),
            path)
    except (OSError, KeyError, json.JSONDecodeError):
        return env_kwargs_for_task_run(run)


def _restore_run_path(entry: dict) -> str | None:
    """The policy FILE a saved roster entry refers to, or None.

    Extracted from `restore_ducks` so it can be tested: inline, the only way
    to exercise it was to restart a lab.

    It resolves ANY policy id against the palette, not just a `run:` one. The
    `run:` restriction meant a FETCHED policy (`asimov1-openhorizon-getup`,
    `asimov1-shipped`) — which has no `onnxPath` and no run directory —
    resolved to None, so `env_kwargs_for_policy_path(None)` returned `{}` and
    `slot_env` fell back to the body's `default_task` with the default
    actuator. openhorizon's get-up was spawned as `dc` and came back as
    `xml`. A FRESH spawn was always correct, which is exactly what made it
    invisible: the bug needed a restart to appear.
    """
    run_path = entry.get("onnxPath")
    if run_path:
        return str(run_path)
    pid = entry.get("policy")
    if not pid:
        return None
    try:
        hit = next((p for p in discover_policies() if p["id"] == pid), None)
    except Exception:
        return None
    return str(hit["path"]) if hit else None


def _entry_env_kwargs(path: str) -> dict | None:
    """A palette entry's own `envKwargs` for this file, or None.

    A fetched policy is the only thing that can carry these — it has no run
    to read them off — so the lookup is by PATH and an entry that declares
    none is indistinguishable from no entry at all.
    """
    try:
        entries = discover_policies()
    except Exception:          # a palette that cannot be listed is not fatal
        return None
    want = str(path)
    for e in entries:
        if str(e.get("path") or "") == want and e.get("envKwargs"):
            return dict(e["envKwargs"])
    return None


def showcase_env_kwargs(path: str | None) -> dict | None:
    """Env kwargs for a showcase assign (the palette's chain-level "whole
    trick" chip). The FINAL stage's policy carries the whole curriculum, but
    from a standing start it attempts little — so rebuild the duck's env as
    the behavior's OWN env under the LAST curriculum stage's knobs, which is
    the "whole trick" stage by definition (behaviors own their knob names;
    the server never hardcodes them). None = no behavior/curriculum behind
    this policy; callers then treat the flag as a plain assign."""
    if not path:
        return None
    bj = Path(path).parent / "behavior.json"
    try:
        b = behaviors_mod.BEHAVIORS[json.loads(bj.read_text()).get("behavior")]
    except (OSError, KeyError, json.JSONDecodeError):
        return None
    if not b.curriculum:
        return None
    if b.spotter_fn is not None:
        # Spotted showcase: START FROM STANDING (what a viewer asks to see —
        # "the walk pose, then the roll") and let the demo assist carry the
        # arc the actuators can't, releasing into the policy's own territory.
        # No mid-trick spawns needed; the trick plays start to finish.
        kw = trainee_env_kwargs(b, {**b.curriculum[-1].env,
                                    "MICRODUCK_SPAWN_FAMILY_PROBS": "0.0,0.0"})
        kw["spotter"] = True
        return _as_the_run_trained(kw, path)
    # UNSPOTTED showcase (the headstand ladder is the first such trick: a
    # curriculum with no spotter_fn). This tail used to sit — unreachable —
    # after handoff_for's return, so every unspotted chain fell through to
    # None and do_assign silently downgraded the ✨ chip to a plain standing
    # assign with no handoff.
    env = dict(b.curriculum[-1].env)
    # Lean the spawn mix toward the trick's arc for VIEWING: the final stage
    # trains mostly from plain starts (right for training, but a policy that
    # rationally refuses a blocked entry then just stands there — a 12 s
    # showcase sample showed exactly that). Pre-scaling past 0.5 total also
    # triggers trainee_env_kwargs' dominant-family lean, so the net showcase
    # mix is 85% dominant family / 15% the rest / no idle standing starts —
    # exactly what a viewer should see. Knob names stay behavior-owned.
    probs_env = env.get("MICRODUCK_SPAWN_FAMILY_PROBS")
    if probs_env:
        try:
            probs = [float(x) for x in probs_env.split(",")]
            total = sum(probs)
            if 0 < total < 0.85:
                env["MICRODUCK_SPAWN_FAMILY_PROBS"] = ",".join(
                    f"{p * 0.85 / total:.3f}" for p in probs)
        except ValueError:
            pass
    return _as_the_run_trained(trainee_env_kwargs(b, env), path)


#: Knobs a PREVIEW must never inherit from the run, however the run trained.
#:
#: * `handoff_pay` is a TRAINING TERMINAL: non-zero, `AsimovGetupEnv.step`
#:   ends the episode the instant `handoff_ready()`. Inherited into a
#:   showcase it reset every episode the moment the robot stood — the exact
#:   "it stands up and then just stops" symptom this work started from.
#:   `getup_acceptance.build()` pops it for the same reason: a training
#:   terminal is not a cut the deployment has.
#: * `getup_assist` and `getup_blend` are DEMO ASSISTS — a pelvis force
#:   carrying up to half the robot's weight, and a start blended most of the
#:   way to standing. Eleven existing runs record assist 0.3-0.5. Inheriting
#:   them would show an assisted get-up with no "spotter-driven" label, and
#:   `showcase_label` exists precisely because "a viewer must never mistake
#:   that for the policy doing it unaided".
#: Seconds STANDING between shoves in a watched demo — long enough to see it
#: come up, settle and take a step before the next one lands.
PUSH_EVERY_DEMO_S = 5.0

NOT_FROM_THE_RUN = frozenset({"handoff_pay", "getup_assist", "getup_blend"})


#: Knobs a preview must take from the RUN even when the recipe never set
#: them — because they do not tune the preview, they define the CONTRACT the
#: policy speaks and the robot it learned on.
#:
#: `_as_the_run_trained` is intersection-only by design (see its docstring),
#: and that rule is right for every reward weight and spawn knob: it cannot
#: introduce a kwarg the body does not speak. It is WRONG for these two, and
#: the failure is not subtle. `history` sets the observation WIDTH: a run
#: trained at 5 frames speaks 390 floats, the recipe sets no history, so the
#: preview built a 78-float env and `policy_refusal` turned the spawn away
#: with "speaks asimov1-390-hist5-control, a asimov1 speaks asimov1-78-v0" —
#: the narrow stand could not be put on the stage at all. `actuator_force`
#: decides which ROBOT it is previewed on, and a dc-trained policy shown
#: under the flat clamp is the stage disagreeing with its own label, which
#: this file has now had three times.
FROM_THE_RUN_ALWAYS = frozenset({"history", "actuator_force"})


def _as_the_run_trained(kw: dict, path: str | None) -> dict:
    """Overlay what the RUN recorded onto the recipe's final-stage knobs.

    A showcase previews a RUN, and the knobs came from the recipe — so a run
    that trained on something else is shown doing something else. Measured
    2026-10-13: `teach-asimov_getup_turn-967072` trained on
    `getup_label="supine,prone"` and the recipe's last stage says `"supine"`,
    so the stage would have started it on its BACK every episode and the roll
    it was trained for — the entire new capability, prone 12/48 -> 47/48 —
    would have been invisible. Same shape as the three duck-shaped lookups
    this file has already had: the preview answered from the wrong source.

    INTERSECTION ONLY: a key is overlaid only when the stage already
    sets it, so this can never introduce a kwarg the body does not speak
    (`Duck._make_env` would discard it silently) nor a knob the recipe has
    deliberately left out. And `NOT_FROM_THE_RUN` is subtracted on top — see
    there for the two ways this went wrong before the review caught them.
    """
    if not path:
        return kw
    try:
        from .run_record import replay_kwargs
        rec = dict(replay_kwargs(Path(path).parent))
    except Exception:                        # noqa: BLE001  (never break a preview)
        return kw
    for k, v in rec.items():
        if k in NOT_FROM_THE_RUN:
            continue
        if k in FROM_THE_RUN_ALWAYS or (k in kw and kw[k] != v):
            kw[k] = v
    # THE CLIP THE RUN WAS TRAINED ON, PASSED EXPLICITLY. `BehaviorEnv` resolves
    # a clip as kwarg → MICRODUCK_CLIP → the RECIPE's default, and the
    # intersection rule above could never supply the kwarg (the recipe's shape
    # carries no `clip_name`), so an assigned imitate run always fell back to
    # the recipe default "backflip". That clip is not in this copy of the repo,
    # so building the env raised FileNotFoundError and the assign died before
    # it swapped the brain (2026-12-16, "拖到鸭子上没反应"). A run that names a
    # clip is the authority on which clip it learned; hand it over.
    bid = kw.get("behavior_id")
    b = behaviors_mod.BEHAVIORS.get(bid) if bid else None
    if getattr(b, "clip_name", None) and not kw.get("clip_name"):
        rec_clip = _run_clip_name(Path(path).parent)
        if rec_clip:
            kw["clip_name"] = rec_clip
    return kw


def bow_trigger_declared(path: str | Path | None) -> bool:
    """这个策略是不是"指令通道本身就是动作"的闭环动作（磕头就是这一类）。

    声明写在策略文件旁边，不靠猜文件名或 ONNX 里的 run 名字：
    ``bow_kowtow.onnx`` 旁边的 ``bow_kowtow.bow.json``::

        {"closed_loop_bow": true}

    猜错的代价是用户拖一个动作上去、鸭子却听不懂自己的按键（"没反应"），
    所以这里只认声明。没有声明 = False，这个策略照旧吃共享方向键。
    """
    if not path:
        return False
    try:
        side = Path(path).with_suffix(".bow.json")
        return bool(json.loads(side.read_text(encoding="utf-8"))
                    .get("closed_loop_bow"))
    except (OSError, json.JSONDecodeError):
        return False


def stance_infer():
    """站姿/行走大脑（alpha_walking）——磕头鸭子的"平时身体"。

    磕头权重只能磕一会儿（实测第 16 秒自己低头、第 21 秒趴地不起），所以它
    不能当默认大脑。平时由 alpha_walking 托着：站得稳（60 秒躯干 0.116），
    W/A/S/D 照常能走；只有按住 B 的那几秒才把动作权交给磕头权重。
    缺这个文件时返回 None，调用方保持原大脑（不崩、不静默乱走）。
    """
    if Duck._walker_infer is None and not Duck._walker_missing:
        try:
            Duck._walker_infer = _onnx_infer(POLICIES_DIR / "alpha_walking.onnx")
        except Exception:
            Duck._walker_missing = True
    return Duck._walker_infer


def policy_file(policy_id: str | None) -> str | None:
    """调色板 id → 策略文件路径（给"恢复鸭子"用）。

    `lab-state.json` 只记 `policy: "trained:bow_kowtow"` 和 `onnxPath: null`，
    恢复时如果只把 `onnxPath` 传给 `Duck`，`bow_trigger_declared` 看不到声明
    → 重启后这只磕头鸭子立刻变回"吃方向键的普通鸭子"，按住 B 只会得到
    "它跑的不是闭环动作"。实测就是这么发生的（2026-12-17 19:0x 重启后）。
    """
    if not policy_id:
        return None
    try:
        entry = next((p for p in discover_policies() if p["id"] == policy_id),
                     None)
    except Exception:
        return None
    path = entry.get("path") if entry else None
    return str(path) if path else None


def _run_clip_name(run: Path) -> str | None:
    """The reference clip this run was trained against, or None.

    Read from the run's own `behavior.json` — `clip` is the field the trainer
    wrote, `env.MICRODUCK_CLIP` is what it handed the subprocess. Either is
    authoritative; a run with neither (a pose or leg trick) says None.
    """
    try:
        rec = json.loads((Path(run) / "behavior.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    clip = rec.get("clip") or (rec.get("env") or {}).get("MICRODUCK_CLIP")
    return str(clip) if clip else None


def _push_payload(duck) -> dict | None:
    """The external shove on this body's trunk, or None when nothing pushes.

    `{at: [x, y, z], vec: [fx, fy, 0], n: newtons}` — the arrow's origin is
    the trunk, the direction is the force, and `n` is reported so the viewer
    can label it rather than guessing a scale from a length.
    """
    env = getattr(duck, "env", None)
    tb = getattr(env, "trunk_body_id", None)
    if env is None or tb is None:
        return None
    try:
        f = env.data.xfrc_applied[tb]
        fx, fy = float(f[0]), float(f[1])
    except Exception:                        # noqa: BLE001  (never kill the loop)
        return None
    n = (fx * fx + fy * fy) ** 0.5
    if n < 1.0:                              # below a newton is not a shove
        return None
    at = env.data.xpos[tb]
    return {"at": [round(float(v), 4) for v in at],
            "vec": [round(fx, 2), round(fy, 2), 0.0],
            "n": round(n, 1)}


def _asimov_obs_gravity(robot: str):
    """The projected-gravity slice of THIS body's observation, or a miss.

    Read from the body's own contract rather than hardcoded, because the
    duck's 61-obs layout and Menlo's 78-obs layout put gravity in different
    places — the shape of bug this file has already had four times (a
    duck-shaped question asked of another body).
    """
    if robot == "asimov1":
        from .robots import asimov_walk as _W
        return _W.OBS_GRAVITY
    return (0, 0)                 # no known gravity slice: `_down_due` says no


HANDOFF_POLICY = "pollen:alpha_stand"


def handoff_for(path: str | None):
    """The brain a finished trick hands control to — the robot's own pattern
    (policies hot-swap behind the shared 61-obs contract). A trick policy
    lands in a crouch it cannot rise from; alpha_stand rises from that exact
    pose and holds. Returns (infer, label) or None."""
    if not path:
        return None
    bj = Path(path).parent / "behavior.json"
    try:
        b = behaviors_mod.BEHAVIORS[json.loads(bj.read_text()).get("behavior")]
    except (OSError, KeyError, json.JSONDecodeError):
        return None
    if not b.curriculum:
        return None
    # Only offer the hand-off if the duck can ever ASK for it. A behavior
    # that declares handoff_fn answers that itself; otherwise the fallback
    # rule tests env._bf_rot, the rotation accumulator that only the flip
    # family's state_fn advances — a headstand never sets it, so attaching
    # alpha_stand to that chain advertised "handoff: alpha_stand" in every
    # frame for a swap that could not happen.
    if (getattr(b, "handoff_fn", None) is None
            and getattr(b, "state_fn", None) is not behaviors_mod._bf_update):
        return None
    policy = getattr(b, "handoff_policy", None) or HANDOFF_POLICY
    try:
        return load_policy_infer(policy), policy.split(":", 1)[-1]
    except Exception:
        return None


def handoff_recenter_for(path: str | None):
    """The recipe's `handoff_recenter` flag, resolved off the RUN. See
    `Duck._recenter_wz` for why reading it off `env.behavior` was wrong."""
    if not path:
        return None
    try:
        bj = Path(path).parent / "behavior.json"
        b = behaviors_mod.BEHAVIORS[json.loads(bj.read_text()).get("behavior")]
    except (OSError, KeyError, json.JSONDecodeError):
        return None
    return bool(getattr(b, "handoff_recenter", True))


def handoff_fn_for(path: str | None):
    """The recipe's handoff predicate for a policy, from its run.

    Resolved HERE rather than off `env.behavior`, because only the duck's
    env carries that attribute — see `Duck._handoff_due`.
    """
    if not path:
        return None
    try:
        bj = Path(path).parent / "behavior.json"
        b = behaviors_mod.BEHAVIORS[json.loads(bj.read_text()).get("behavior")]
    except (OSError, KeyError, json.JSONDecodeError):
        return None
    return getattr(b, "handoff_fn", None)


def showcase_label(policy_id: str, spotted: bool = False) -> str:
    """Roster label for a showcase duck: the CHAIN's name rather than one
    stage's run name, marked ✨ so it reads as "the whole trick" next to a
    single-stage assign's plain run-name label. A SPOTTED showcase says so
    permanently — a demo assist carries part of the trick, and a viewer must
    never mistake that for the policy doing it unaided."""
    name = policy_id.split(":", 1)[-1]
    m = _CHAIN_RE.match(name)
    chain = (m.group(1) if m else name).removeprefix("teach-")
    # "spotter-driven", not "spotted": measured honestly, the assist does most
    # of the roll (a LIMP duck reaches 291° under the same torque, and the
    # trick policy RESISTS tipping at lower torque — 59° vs limp's 134°).
    # Calling it "spotted" implied a gymnast doing the work with a hand
    # nearby; it is closer to the hand doing the work.
    return f"{chain} ✨ spotter-driven" if spotted else f"{chain} ✨"


_TRICK_DUCK_CACHE: dict[str, bool] = {}


def is_trick_duck(d: Duck) -> bool:
    """Trick policies trained on zero twist commands — the lab never sends
    them drive commands, and the UI surfaces them as non-steerable (a fully
    decluttered roster of trick ducks once made WASD look broken: every
    command was correctly ignored by everyone)."""
    if is_trainee(d.id) or d.id.startswith("helper"):
        # trainee/helpers mirror the ACTIVE job; the loop already sends drive
        # commands to locomotion behaviors via the env.behavior check.
        return True
    pid = d.policy_id or ""
    if not pid.startswith("run:"):
        return False
    # Name-based classification called every teach-run a trick — including
    # LOCOMOTION runs, so a dragged-in run policy stood still at cmd (0,0,0)
    # and the user rightly asked why it didn't move. The run dir records what
    # it trained: behavior.json {"behavior": "run", ...}. Zero commands only
    # for behaviors that actually trained on zero twist (forward_cmd == 0).
    name = pid.split(":", 1)[1]
    # MEMOIZED: this is called once per duck per 50 Hz tick and twice more per
    # broadcast frame, and it used to read+parse behavior.json from disk every
    # time — ~100 synchronous file reads/second per assigned run duck, on the
    # event loop that also runs the sim and the WS broadcast. A run's recorded
    # behavior never changes once written, so the answer is cacheable for the
    # life of the process (a re-trained run keeps the same behavior id).
    cached = _TRICK_DUCK_CACHE.get(name)
    if cached is not None:
        return cached
    verdict = name.startswith("teach-")   # unknown: old conservative rule
    try:
        rec = json.loads((RUNS_DIR / name / "behavior.json").read_text())
        b = behaviors_mod.BEHAVIORS.get(rec.get("behavior", ""))
        if b is not None:
            verdict = not bool(getattr(b, "forward_cmd", 0.0))
        _TRICK_DUCK_CACHE[name] = verdict
    except (OSError, ValueError):
        # Cache the name-based fallback for anything that is not "the run dir
        # isn't there yet". A run that exists without a readable behavior.json
        # (train-walk and distill write none; a kill mid-write can truncate
        # one; a permission or not-a-directory error is permanent) would
        # otherwise re-attempt the failing open() ~100x/second per duck on the
        # event loop that also steps the sim — exactly the traffic this memo
        # exists to remove. The cache is dropped on every recipe reload and on
        # run deletion, which are the events that can change the answer.
        if (RUNS_DIR / name).is_dir():
            _TRICK_DUCK_CACHE[name] = verdict
    return verdict


def next_duck_slot(ducks: list[Duck]) -> int:
    """Smallest free d<n> number (mirrors next_helper_slot)."""
    used = {int(d.id[1:]) for d in ducks
            if d.id.startswith("d") and d.id[1:].isdigit()}
    n = 0
    while n in used:
        n += 1
    return n


# ----------------------------------------------------------- stage layout
#
# One slot's pitch is a property of its ROBOT, not of the lab. The viewer used
# to lay the grid out itself on a single 0.65 m constant, which is the duck's:
# six G1 helpers plus a trainee (a 1.3 m humanoid is 0.53 m wide) landed 0.12 m
# apart and interpenetrated into one unreadable clump. The layout moved here so
# there is ONE definition and it can read each robot's spec.

_LAB_SPACING: dict[str, float] = {}


def lab_spacing_m(robot: str | None) -> float:
    """`RobotSpec.lab_spacing_m` for a roster row's robot, in metres.

    Falls back to the duck's pitch for a body this process cannot resolve (a
    lab-state row naming a robot whose assets have since been removed): a
    layout number must never be able to stop the 50 Hz loop.
    """
    key = robot or "microduck"
    hit = _LAB_SPACING.get(key)
    if hit is not None:
        return hit
    from .robots import spec as _spec
    try:
        val = float(_spec.get(key).lab_spacing_m)
    except Exception:
        return float(_spec.RobotSpec.lab_spacing_m)   # the dataclass default
    _LAB_SPACING[key] = val                           # cache successes only
    return val


def lab_slot_offsets(robots: Sequence[str | None]) -> list[tuple[float, float]]:
    """Where each roster slot stands on the lab floor, in MuJoCo XY metres.

    The same square grid the viewer has always drawn — columns across x,
    centred on the row the first slots occupy, rows growing toward +y — with
    one change: a column's half-pitch is the widest half-pitch IN that column
    and a row's is the widest in that row, instead of one duck-sized constant
    everywhere. So the gap between two neighbours is always at least what the
    larger of the two asks for, and a MIXED roster spaces a duck from a duck by
    the duck's pitch while the G1 beside them gets its own.

    For a roster of one robot this is arithmetically the old expression, to the
    bit: the duck's layout is unchanged (tests/test_lab_robots.py pins it
    against values taken from the viewer's own function before the change).
    """
    n = len(robots)
    if n == 0:
        return []
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    half = [lab_spacing_m(r) / 2.0 for r in robots]
    col_half = [max(half[i] for i in range(n) if i % cols == c)
                for c in range(cols)]
    row_half = [max(half[i] for i in range(n) if i // cols == r)
                for r in range(rows)]
    xs = [0.0] * cols
    for c in range(1, cols):
        xs[c] = xs[c - 1] + col_half[c - 1] + col_half[c]
    ys = [0.0] * rows
    for r in range(1, rows):
        ys[r] = ys[r - 1] + row_half[r - 1] + row_half[r]
    # Centred on the columns the FIRST row occupies, exactly as the viewer was.
    span = xs[min(n, cols) - 1] - xs[0]
    return [(xs[i % cols] - span / 2.0, ys[i // cols]) for i in range(n)]


def _slot_place(st: LabState, duck_id: str) -> tuple[float, float, float] | None:
    """That duck's own place on the lab floor (x, y, yaw), for entering the
    shared arena — so it keeps walking from where the class saw it standing,
    instead of teleporting to the middle."""
    ids = [d.id for d in st.ducks]
    if duck_id not in ids:
        return None
    i = ids.index(duck_id)
    offs = lab_slot_offsets([d.robot for d in st.ducks])
    if i >= len(offs):
        return None
    x, y = offs[i]
    return (float(x), float(y), 0.0)


def spawn_duck_error(st: LabState, policy_id: str | None,
                     seat: int | None = None) -> str | None:
    """Why {"spawn_duck": ...} can't be honored (None = go)."""
    if not policy_id:
        return "spawn_duck needs a policy id"
    if seat is None:
        return "pick a seat first — a duck needs an owner"
    if len(seat_ducks(st, seat)) >= DUCKS_PER_SEAT:
        return (f"{seat_tag(seat)} 已经有 {DUCKS_PER_SEAT} 只鸭子了（每人两只）"
                f" — 想换就先把旧的删掉")
    if len(st.ducks) >= MAX_DUCKS:
        return f"lab is full ({MAX_DUCKS} ducks) — remove one first"
    return None


#: The DUCK's mesh dump for the viewer. It moved to `lab/robots.py` so
#: `robots/microduck.MicroduckBody.visual_scene` can call it without
#: importing this server (that method carried a `PHASE 1B:` note saying the
#: import pointed the wrong way). Re-exported under the name `make_app` and
#: two test modules already address.
extract_scene = lab_robots.extract_scene


def spawn_robot_error(st: LabState, robot: str | None) -> str | None:
    """Why {"spawn_robot": ...} can't be honored (None = go).

    A slot with no POLICY, which `spawn_duck` cannot express: it needs a
    palette id, and the two bodies that ship no policy at all are exactly the
    ones a person most needs to be able to put on the stage — MARS before
    anybody has trained it anything, and every Menagerie model (level 0 of
    docs/mars-roadmap.md §7.1 is "you can see it", and there is nothing to
    assign). The slot idles: an arm env holds HOME under a zero action (its
    default map is `delta`, so zero means stay), a level-0 body holds its
    keyframe (`lab/robots.KinematicIdle`).
    """
    if not robot:
        return "spawn_robot needs a robot id"
    if len(st.ducks) >= MAX_DUCKS:
        return f"lab is full ({MAX_DUCKS} ducks) — remove one first"
    if robot not in registry_ids():
        return f"no robot {robot!r} — have {', '.join(registry_ids())}"
    return None


def spawn_mannequin_error(st: LabState, robot: str | None, pose: str | None) -> str | None:
    """Why a MANNEQUIN can't be put on the stage (None = go)."""
    base = spawn_robot_error(st, robot)
    if base:
        return base
    if pose and pose not in MANNEQUIN_POSES:
        return (f"no posture {pose!r} — have {', '.join(MANNEQUIN_POSES)}")
    if robot and robot != "microduck":
        # The poses are the DUCK's joint table; another body would get 14
        # numbers written into a 29-joint arm's qpos.
        return "mannequin postures are authored for the duck only"
    return None


def registry_ids() -> tuple[str, ...]:
    """Every body id this install knows, fetched or not (`registry.ids`)."""
    from .robots import registry as _registry
    return _registry.ids()


# ------------------------------------------------- keyframe animation (🎬)
#
# The authoring half of motion imitation: pose the robot, key the poses, save
# a clip. The RL half (a reward that tracks a saved clip) reads the same JSON,
# so the on-disk format below is a CONTRACT — see the module docstring.
#
# SIGN CONVENTION, stated once: `rootPitch` is the right-handed rotation of the
# trunk about its +Y axis. NEGATIVE = lean BACK — the trunk's projected gravity
# acquires -x, which is the sim's own reading (gravity_x = sin(rootPitch), see
# contract.quat_rotate_inverse). Positive = nose-down / lean forward.

CLIP_VERSION = 1
# Any language is allowed (a Chinese action name is what a Chinese-speaking
# classroom types); the charset still keeps the name safe as a FILENAME: \w is
# letters/digits/_ in Unicode and excludes / \ : * ? " < > | and whitespace
# control chars, the first character can't be a space-dot-dash, `..` can't
# sneak in because a dot never starts one, and the length is bounded.
CLIP_NAME_RE = re.compile(r"^[\w][\w .\-]{0,63}$")
MAX_CLIP_KEYS = 512
MAX_CLIP_DURATION_S = 120.0


class RecipeFromClipReq(BaseModel):
    """POST /recipe/from-clip — 给一段动作取名（clips/ 下的 clip）。"""
    clip: str


class PoseReq(BaseModel):
    joints: list[float]
    rootPitch: float = 0.0
    #: 根横滚（弧度，右手绕 +X）：躯干侧倾。编辑器「trunk」栏的第二条滑块。
    rootRoll: float = 0.0
    # Drop the pose so its lowest point sits where the standing pose's does —
    # a crouch then plants its feet instead of floating with the trunk pinned.
    # Presentation only: the clip contract carries joints + rootPitch, and the
    # RL side owns the real height.
    ground: bool = True


# The posing engine itself — forward kinematics, the balance read and the IK
# solve — lives in pose.py, one scratch model per ROBOT (the G1 has an editor
# too); it is imported at the top with the other modules, and the helper
# names the tests grew up on are re-exported from there.
SOLE_TOL = C.MICRODUCK.sole_tol
GROUND_TOL = C.MICRODUCK.ground_tol


class IkTargetReq(BaseModel):
    pos: list[float]
    # Hold the effector level (a foot flat on the floor); default for feet.
    level: bool | None = None
    weight: float = 1.0


class IkReq(BaseModel):
    """POST /ik — drag a foot or a hand: joints that put each named effector
    at its target, every OTHER foot pinned where the input pose has it."""
    joints: list[float]
    rootPitch: float = 0.0
    rootRoll: float = 0.0
    ground: bool = True
    targets: dict[str, IkTargetReq]
    # Effector ids to hold at their current world position while the targets
    # are reached. None = every foot that is not itself a target.
    pins: list[str] | None = None


def robot_of(robot: str | None) -> str:
    """The robot id a `?robot=` query names — the duck when it names none."""
    return "microduck" if not robot or robot in ("duck", "microduck") else robot


#: MuJoCo 的 mjData 不是线程安全的：一个教室十几个人同时拖关节时，多个 /pose
#: 会并发跑在同一个 scratch 上，nefc 计数被互相踩坏 →
#: `FatalError: mj_makeConstraint: nefc under-allocation` → 进程退出。
#: 一次 FK 约 0.2ms、IK 约 1ms，串行化的代价可以忽略，换来的是不崩。
POSE_LOCK = threading.RLock()


def scratch_for(robot: str | None) -> PoseScratch:
    """pose_scratch(), with a missing body reported as a 404 rather than a
    500 (the G1's assets are optional — `uv run fetch-g1`).

    A body the editor cannot pose is a 404 too, and by CAPABILITY rather
    than by id: `PoseScratch` is a walker's tool — effectors, soles, a base
    body — so `pose_scratch("mars")` died with `AttributeError: 'MarsBody'
    object has no attribute 'base_body'`, a 500 with a traceback in the log
    for a question that has a perfectly good answer (`docs/mars-roadmap.md`
    §2a found this the moment a third body was registered). `GET /robots`
    carries the same flag as `animate`, so the panel never offers the body
    in the first place; this is the door being locked as well as unlisted.
    """
    rid = robot_of(robot)
    try:
        if not lab_robots.available_animate(rid):
            raise HTTPException(
                404, f"the 🎬 editor cannot pose a {lab_robots.robot_noun(rid)}"
                     " — it poses walkers (effectors, soles, a base link)")
        return pose_scratch(rid)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, f"{robot_of(robot)} assets missing — {e}")


def clips_dir() -> Path:
    """Clip store, resolved per call so MICRODUCK_CLIPS_DIR set after import
    (tests, a scratch server on another port) still wins."""
    env = os.environ.get("MICRODUCK_CLIPS_DIR")
    return Path(env) if env else CLIPS_DIR


def _finite(x) -> float:
    """A float that is safe to write into the contract, or ValueError."""
    v = float(x)
    if not np.isfinite(v):
        raise ValueError("not a finite number")
    return v


def clean_joints(raw, robot: str = "microduck") -> list[float]:
    """The robot's joint count of finite floats in joint_names order, CLAMPED
    to the MJCF limits (14 for the duck, 29 for the G1).

    Clamping rather than rejecting: an out-of-range angle is unreachable on the
    real servo, so the honest fix is the nearest reachable one — and the caller
    gets the clamped values back so its UI can show what actually happened."""
    scratch = pose_scratch(robot_of(robot))
    n = scratch.spec.num_joints
    if not isinstance(raw, (list, tuple)) or len(raw) != n:
        raise ValueError(f"joints must be {n} numbers for the {scratch.spec.id}, "
                         f"got {len(raw) if hasattr(raw, '__len__') else type(raw).__name__}")
    vals = np.array([_finite(v) for v in raw], dtype=np.float64)
    return [round(float(v), 6) for v in scratch.clamp(vals)]


def clean_clip(name: str, raw: dict) -> dict:
    """Validate + normalize a clip against the v1 contract, or ValueError.

    Rejects anything the RL resampler could silently misread (missing t=0,
    out-of-order keys, a duration that would truncate the last key); clamps
    only what has one obvious right answer (joint angles → servo limits).

    `robot` names the body the clip poses (absent = the duck, so every clip
    saved before there was a second body still reads); the joint count and
    limits are that body's, and the trainer refuses a clip for another."""
    if not isinstance(raw, dict):
        raise ValueError("clip must be an object")
    robot = robot_of(raw.get("robot") or None)
    try:
        pose_scratch(robot)
    except KeyError:
        raise ValueError(f"unknown robot {robot!r}")
    except FileNotFoundError:
        raise ValueError(f"{robot} assets missing — `uv run fetch-g1`")
    keys_raw = raw.get("keys")
    if not isinstance(keys_raw, list) or not keys_raw:
        raise ValueError("clip needs at least one key")
    if len(keys_raw) > MAX_CLIP_KEYS:
        raise ValueError(f"too many keys (max {MAX_CLIP_KEYS})")
    keys: list[dict] = []
    prev_t = None
    for i, k in enumerate(keys_raw):
        if not isinstance(k, dict):
            raise ValueError(f"key {i} must be an object")
        try:
            t = round(_finite(k.get("t", 0.0)), 6)
        except (TypeError, ValueError):
            raise ValueError(f"key {i}: t must be a finite number")
        if t < 0:
            raise ValueError(f"key {i}: t must be >= 0")
        if i == 0 and t != 0.0:
            raise ValueError("the first key must be at t = 0")
        if prev_t is not None and t <= prev_t:
            raise ValueError(f"key {i}: times must ascend (got {t} after {prev_t})")
        prev_t = t
        keys.append({
            "t": t,
            "joints": clean_joints(k.get("joints"), robot),
            "rootPitch": round(_finite(k.get("rootPitch", 0.0) or 0.0), 6),
        })
    duration = round(_finite(raw.get("duration", keys[-1]["t"])), 6)
    if duration <= 0:
        raise ValueError("duration must be > 0")
    if duration > MAX_CLIP_DURATION_S:
        raise ValueError(f"duration must be <= {MAX_CLIP_DURATION_S} s")
    if duration < keys[-1]["t"]:
        raise ValueError(
            f"duration {duration}s would cut off the last key at {keys[-1]['t']}s")
    return {
        "version": CLIP_VERSION,
        "name": name,
        "robot": robot,
        "duration": duration,
        "loop": bool(raw.get("loop", False)),
        "keys": keys,
    }


_AI_CLIP_BAD = re.compile(r"[^\w\u4e00-\u9fff .\-]", re.UNICODE)


def _ai_clip_name(name: str, behavior: str = "imitate") -> str:
    """A legalese-safe clip name for an AI plan: "AI-点头问好-3f2a".

    The name comes from a model and becomes a filename, so it goes through the
    same restrictive charset as every other clip — CJK kept (the classroom
    reads these), everything else stripped, and a 4-char tag so two "点头问好"
    plans do not collide."""
    base = _AI_CLIP_BAD.sub("", str(name or "")).strip(" .-")
    base = re.sub(r"\s+", " ", base)[:24].strip() or (behavior or "motion")
    return f"AI-{base}-{uuid.uuid4().hex[:4]}"


def clip_robot(name: str) -> str:
    """Which body a saved clip poses (the duck when the file predates the
    field). Missing/unreadable clips read as the duck: the caller checks
    existence separately and reports that instead."""
    try:
        return robot_of(json.loads(clip_path(name).read_text()).get("robot") or None)
    except (OSError, ValueError):
        return "microduck"


def clip_path(name: str) -> Path:
    """Path for a clip name, or ValueError. The charset is restrictive on
    purpose — the name comes off the wire and becomes a filename."""
    if not isinstance(name, str) or not CLIP_NAME_RE.match(name):
        raise ValueError("clip name must be 1-64 chars of letters (any language), "
                         "digits, space, dot, dash or underscore, starting with "
                         "a letter, digit or underscore")
    return clips_dir() / f"{name}.json"


def save_clip(name: str, clip: dict) -> None:
    _atomic_write_json(clip_path(name), clip)


# --------------------------------------------------------------------------
# 动作片段的归属 —— 一个 sidecar，不污染 clip 的合约
#
# clips/*.json 是给训练器读的合约文件（`clean_clip` 只认那几个键），所以「这
# 是谁的动作、是不是 AI 编的、AI 当时想让它练什么」不能塞进 clip 本身：任何一
# 次在 🎬 面板里保存都会把它洗掉。改放 clips/_index.json：
#
#   {"AI-摇头-1a2b": {"owner": 3, "from": "ai", "created": 1764…, "ai": {…}}}
#
# `owner` 是座位号（0/13 是老师），`null` = 公共（老片段、`run` 这类系统片段），
# 公共片段只有老师能改/删。片段被删时这里也删，但即使漏了也无害（找不到文件就
# 读不到），下次同名重建时 `set_clip_meta` 会覆盖。
CLIP_INDEX_NAME = "_index.json"


def clip_index_path() -> Path:
    return clips_dir() / CLIP_INDEX_NAME


def load_clip_index() -> dict:
    try:
        raw = json.loads(clip_index_path().read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def save_clip_index(idx: dict) -> None:
    try:
        clips_dir().mkdir(parents=True, exist_ok=True)
        _atomic_write_json(clip_index_path(), idx)
    except OSError as e:          # 只读盘上仍然要能存 clip，别让归属拦死它
        print(f"[clips] 归属索引写不进去：{e}")


def clip_meta(name: str) -> dict:
    meta = load_clip_index().get(name)
    return meta if isinstance(meta, dict) else {}


def set_clip_meta(name: str, seat: int | None, source: str | None = None,
                  ai: dict | None = None, keep_owner: bool = False) -> None:
    idx = load_clip_index()
    cur = idx.get(name) if isinstance(idx.get(name), dict) else {}
    if not keep_owner and (seat is not None or "owner" not in cur):
        cur["owner"] = seat
    if source:
        cur["from"] = source
        if source == "editor" and cur.get("from") == "ai":
            cur["from"] = "ai"          # 改编的 AI 动作还是 AI 动作
            cur["edited"] = True
    if ai is not None:
        cur["ai"] = ai
    cur.setdefault("created", round(time.time(), 3))
    idx[name] = cur
    save_clip_index(idx)


def drop_clip_meta(name: str) -> None:
    idx = load_clip_index()
    if idx.pop(name, None) is not None:
        save_clip_index(idx)


def clip_write_error(name: str, seat: int | None) -> str | None:
    """能不能改/删这个片段？能 → None，不能 → 一句人话。

    `owner is None` 是公共片段（`run`、`stand`、asimov 那批、以及这个功能之前
    存下来的老片段）——学生只读，老师可管。匿名（没有座位头）按本地工具处理：
    放行，因为 lab 一直是"本机上的东西不受座位约束"，座位只约束教室里的页面。
    """
    if seat is None:
        return None
    owner = clip_meta(name).get("owner")
    # 老师对任何片段都有权，**包括公共的**。这一行以前在"公共"那条判断
    # 之后，于是 `run`/`stand`/bake 出来那批公共片段连老师都删不掉 ——
    # 讲台上想清掉一条错动作，被自己的规则挡住了。
    if owner == seat or is_teacher(seat):
        return None
    if owner is None:
        return f"「{name}」是公共动作，只有老师能改或删"
    return f"「{name}」是 {seat_name(owner)} 的动作，只有本人和老师能改或删"


def load_clips() -> list[dict]:
    """Every readable clip, newest first (the runs/ convention). Unparseable
    files are skipped rather than failing the whole listing.

    Each entry carries where it came from (`owner`/`ownerTag`, `from` =
    "ai" | "editor", and the AI's own plan under `ai` when it has one), so the
    🎬 panel can badge it and the server can refuse other people's edits.
    A file whose name starts with "_" is lab bookkeeping (`_index.json`), not a
    clip."""
    d = clips_dir()
    if not d.exists():
        return []
    idx = load_clip_index()
    out = []
    for f in sorted(d.glob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            clip = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(clip, dict):
            continue
        clip.setdefault("name", f.stem)
        clip["modified"] = round(f.stat().st_mtime, 3)
        meta = idx.get(f.stem) if isinstance(idx.get(f.stem), dict) else {}
        owner = meta.get("owner")
        clip["owner"] = owner if isinstance(owner, int) else None
        clip["ownerTag"] = seat_tag(clip["owner"]) or "公共"
        src = meta.get("from")
        clip["from"] = src if src in ("ai", "editor") else (
            "ai" if str(clip["name"]).startswith("AI-") else "editor")
        if meta.get("edited"):
            clip["edited"] = True
        if isinstance(meta.get("ai"), dict):
            clip["ai"] = meta["ai"]
        out.append(clip)
    out.sort(key=lambda c: c.get("modified", 0.0), reverse=True)
    return out


# --------------------------------------------------------------------------
# 🎥 screen captures — the viewer records its canvas with MediaRecorder and
# uploads the take here; ffmpeg (imageio-ffmpeg's bundled binary, same as
# render_rollout) turns it into a shareable mp4 + palette gif in captures/.

CAPTURE_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
CAPTURE_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.(mp4|gif)$")
CAPTURE_MAX_BYTES = 300 * 1024 * 1024
CAPTURE_GIF_WIDTH = 480


def captures_dir() -> Path:
    """Capture store, resolved per call (clips_dir convention) so
    MICRODUCK_CAPTURES_DIR set after import still wins."""
    env = os.environ.get("MICRODUCK_CAPTURES_DIR")
    return Path(env) if env else CAPTURES_DIR


def capture_slug(name: str) -> str:
    """Duck names carry emoji/spaces — reduce to a safe filename stem."""
    slug = CAPTURE_SLUG_RE.sub("-", name).strip("-").lower()[:40].strip("-")
    # CAPTURE_FILE_RE (what GET /captures/{fname} will accept) demands an
    # alphanumeric first character, but the slug charset keeps "_" — a duck
    # named "_experimental" produced a file the panel's own download links
    # then refused to serve with 422.
    slug = slug.lstrip("_-")
    return slug or "duck"


def capture_base(name: str) -> str:
    """Unique stem for a new capture: slug + timestamp (+ -2, -3… on a
    same-second collision, so a quick retake never overwrites the last one)."""
    stem = f"{capture_slug(name)}-{time.strftime('%Y%m%d-%H%M%S')}"
    d = captures_dir()
    base, n = stem, 2
    while (d / f"{base}.mp4").exists() or (d / f"{base}.gif").exists():
        base = f"{stem}-{n}"
        n += 1
    return base


def _ffmpeg(*args: str, timeout: float = 180.0) -> None:
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run([exe, "-y", "-hide_banner", "-loglevel", "error", *args],
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        raise RuntimeError("; ".join(tail) or f"ffmpeg exited {proc.returncode}")


def convert_capture(src: Path, base: str) -> dict:
    """Browser upload → captures/<base>.mp4 + .gif. Blocking — call it in a
    thread. ffmpeg sniffs the container, so whatever MediaRecorder produced
    (webm on Chrome/Firefox, mp4 on Safari) works unchanged."""
    d = captures_dir()
    mp4, gif = d / f"{base}.mp4", d / f"{base}.gif"
    # h264 yuv420p rejects odd dimensions and browser canvases often are —
    # the same trap render_rollout hit; crop-to-even instead of failing.
    # …and the ducks' voices, when the take carried them (the /sim page's
    # 🔊 quacks put an opus track in the upload). `-c:a aac` is inert on a
    # silent take, so there is no branch here.
    _ffmpeg("-i", str(src), "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", str(mp4))
    # gif from the cleaned mp4: two-pass palette at a README-friendly width.
    # (Plain palettegen/paletteuse only — imageio-ffmpeg's bundled binary is
    # an older build without stat_mode/diff_mode.)
    # -an: a gif has no soundtrack. The bundled build maps only the filter's
    # output and ignores the mp4's aac either way (checked both ways on this
    # binary) — this says so rather than resting on a default.
    _ffmpeg("-i", str(mp4), "-an", "-filter_complex",
            f"[0:v] fps=15,scale={CAPTURE_GIF_WIDTH}:-1:flags=lanczos,"
            "split [a][b];[a] palettegen [p];"
            "[b][p] paletteuse=dither=bayer:bayer_scale=5",
            str(gif))
    return {
        "name": base,
        "mp4": f"/captures/{mp4.name}", "mp4Kb": mp4.stat().st_size // 1024,
        "gif": f"/captures/{gif.name}", "gifKb": gif.stat().st_size // 1024,
        "dir": str(d),
    }


# --------------------------------------------------------------------------
# Front-door origin policy — ONE definition, three enforcement points.
#
# The lab binds 127.0.0.1, so "same machine" is the whole legitimate surface
# and every legitimate browser origin is a loopback one (the viewer is served
# from localhost on a dev port that varies, and may be pointed at this lab via
# ?lab=host:port). Non-browser clients — curl, the CLI, the tests — send no
# Origin at all; that is not a forgeable state, so it passes.
# Shared with the training studio. The name matches its default exactly, so a
# Windows box needs no environment setup on either side.
LAB_TRAINING_FILE = Path(os.environ.get("DUCK_LAB_TRAINING_FILE",
                                        str(Path.home() / ".microduck-lab-training.json")))
LAB_TRAIN_DEVICES = ("cpu", "cuda")


def training_device() -> str:
    """cpu or cuda for the PPO update loop.

    Shared with the studio (`/mnt/workspace/lab-training.json`) so the device
    picked on either page applies to the next job; MICRODUCK_TRAIN_DEVICE
    wins when set, which is how a scratch lab pins itself.
    """
    env = os.environ.get("MICRODUCK_TRAIN_DEVICE")
    if env in LAB_TRAIN_DEVICES:
        return env
    try:
        data = json.loads(LAB_TRAINING_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        data = {}
    device = data.get("device") if isinstance(data, dict) else None
    if device not in LAB_TRAIN_DEVICES:
        device = "cuda"
    # A machine without a discrete GPU must not advertise CUDA: the trainer
    # would silently fall back, and the panel would keep claiming GPU.
    if device == "cuda":
        try:
            import torch  # imported here: the lab runs without torch on a docs-only box
            available = torch.cuda.is_available()
        except Exception:
            available = False
        if not available:
            return "cpu"
    return device

LOCAL_ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")

# A classroom is one LAN, not one laptop. Seat 2 sits at another machine and
# opens http://192.168.3.24:8094/lab — and then EVERY call (the /scene fetch,
# the POSTs, the /ws handshake) arrives with that Origin, which the loopback
# rule above refuses: the page loads, the canvas stays black, and the seat
# header never lands. Private ranges are therefore allowed by default, and
# only private ones: a public host still needs DUCK_LAB_ALLOWED_ORIGINS.
LAN_ORIGIN_RE = re.compile(
    r"^https?://(?:"
    r"localhost"
    r"|127\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|\[::1\]"
    r"|[a-z0-9-]+\.local"
    r")(?::\d+)?$",
    re.IGNORECASE,
)
ALLOW_LAN_ORIGINS = os.environ.get("DUCK_LAB_ALLOW_LAN", "1").strip().lower() not in (
    "0", "false", "no", "off")

# A tunnel serves the viewer from a public host, so a browser pointed at
# ?lab=<tunnel host> sends a non-loopback Origin and every /scene, POST and
# /ws call is refused — the page loads and the canvas stays black. Those
# origins are opt-in per run via DUCK_LAB_ALLOWED_ORIGINS (comma separated,
# full host or bare suffix such as .trycloudflare.com) instead of widening the
# loopback rule: a wildcard would hand DELETE /runs and the HF token to any
# site the user happens to have open.
ALLOWED_ORIGIN_SUFFIXES = tuple(
    item.strip().lower().lstrip(".")
    for item in os.environ.get("DUCK_LAB_ALLOWED_ORIGINS", "").split(",")
    if item.strip().lstrip(".")
)


def _suffix_origin_pattern(suffixes: Sequence[str]) -> str | None:
    if not suffixes:
        return None
    hosts = "|".join(re.escape(suffix) for suffix in suffixes)
    return rf"^https?://([a-z0-9-]+\.)*({hosts})(:\d+)?$"


EXTRA_ORIGIN_PATTERN = _suffix_origin_pattern(ALLOWED_ORIGIN_SUFFIXES)
_ORIGIN_PARTS = [LOCAL_ORIGIN_RE.pattern]
if ALLOW_LAN_ORIGINS:
    _ORIGIN_PARTS.append(LAN_ORIGIN_RE.pattern)
if EXTRA_ORIGIN_PATTERN:
    _ORIGIN_PARTS.append(EXTRA_ORIGIN_PATTERN)
ORIGIN_PATTERN = "|".join(rf"(?:{part})" if len(_ORIGIN_PARTS) > 1 else part
                          for part in _ORIGIN_PARTS)

# CORS-safelisted request content types. A cross-origin POST carrying one of
# these is a "simple" request: the browser dispatches it with NO preflight, so
# CORSMiddleware never gets the chance to refuse it and the side effect lands
# even though the response is opaque to the attacker.
CORS_SIMPLE_CONTENT_TYPES = frozenset({
    "text/plain", "application/x-www-form-urlencoded", "multipart/form-data",
})


def origin_allowed(origin: str | None) -> bool:
    """May a request carrying this Origin act on the lab? Absent = a
    non-browser client (curl/python/the CLI), which keeps working; browsers
    always stamp Origin on a WebSocket handshake and on any cross-origin
    fetch, so an absent header cannot be a forged cross-site request.

    fullmatch, not match, because sharing LOCAL_ORIGIN_RE is not by itself
    enough to keep this in step with CORSMiddleware: Starlette calls
    fullmatch, and Python's `$` also matches just BEFORE a trailing newline,
    so `.match()` here accepted "http://localhost\\n" where the middleware
    refused it. One pattern, two verdicts — the drift the shared constant
    was meant to prevent, hiding in the call instead of the regex."""
    return origin is None or bool(re.fullmatch(ORIGIN_PATTERN, origin))


#: The prefix the exported page uses for its API calls (`/labapi/...`). It was
#: the training studio's proxy spelling; the lab now answers it itself.
LABAPI_PREFIX = "/labapi"


class LabApiAlias:
    """Spell `/labapi/...` as `/...` (HTTP and the /ws upgrade alike).

    The static viewer asks for `/labapi/<path>` when its own path starts with
    /lab, because that is what the studio's reverse proxy expected. Standalone,
    the lab serves the page AND the API on one origin, so the same request
    would 404 against its own router unless the prefix is stripped here. One
    alias keeps both deployments working: this one, and the studio's /lab.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            path = scope.get("path") or ""
            if path == LABAPI_PREFIX or path.startswith(LABAPI_PREFIX + "/"):
                scope = dict(scope)
                scope["path"] = path[len(LABAPI_PREFIX):] or "/"
                if "raw_path" in scope:
                    scope["raw_path"] = scope["path"].encode()
        await self.app(scope, receive, send)


def _rounded_scene(scene: dict) -> dict:
    """Mesh vertices rounded to 0.01 mm, in place.

    The dumps carry float32 noise — `-0.0005000000237487257`, twenty characters
    for a coordinate that came out of a model in millimetres. Rounding to five
    decimals is invisible on a 25 cm robot and takes the duck's JSON from
    20.1 MB to 11.1 MB, which gzip/brotli turn into 2.41/2.12 MB instead of
    2.98 MB. Cheap, and the viewer needs no change: same shape, same numbers,
    fewer characters.
    """
    for mesh in scene.get("meshes") or ():
        v = mesh.get("v")
        if v:
            mesh["v"] = [round(x, 5) for x in v]
    return scene


#: A frame that a socket will not accept within this many seconds is a dead
#: connection, not a slow one: frames are ~2 KB of latest-wins state, so
#: anything still stuck after five of them is gone (half-open TCP, a laptop
#: closed mid-frame). Kept under DRIVE_LOST_S=10 so the sender frees a seat
#: before the drive watchdog has to.
FRAME_SEND_TIMEOUT_S = 5.0

#: Requests slower than this land in the log (`[slow] GET /path 1234ms`). The
#: classroom reports delays in tens of seconds; without a number in the log
#: there is no way to tell a slow origin from a slow last mile.
SLOW_REQUEST_MS = 1500.0


class SceneCache:
    """`GET /scene` as wire bytes, encoded once per body.

    The duck's dump is 20 MB of millimetre-int mesh vertices; gzip is what
    makes it a classroom page at all (2.9 MB), but encoding costs ~9 s of CPU
    and the result is identical for every seat. Recomputing it per request
    meant 16 students joining together paid 16 encodes on one core, and every
    reload paid another 2.9 MB. So the bytes are built here, the ETag lets a
    reload answer 304, and `warm` moves the one encode off the first student's
    clock.
    """

    def __init__(self, fetch):
        self._fetch = fetch                      # robot key -> the scene dict
        self._lock = threading.Lock()
        self._built: dict[str, tuple[bytes, dict[str, bytes], str]] = {}

    def get(self, robot: str) -> tuple[bytes, dict[str, bytes], str]:
        """`(json, {encoding: bytes}, etag)` for `robot`, built on first ask."""
        hit = self._built.get(robot)
        if hit is not None:
            return hit
        with self._lock:                         # one encode even under a
            hit = self._built.get(robot)         # simultaneous first ask
            if hit is None:
                # Compact separators: the default ", " / ": " adds
                # 2 MB to a 20 MB dump, and gzip does not give it back.
                raw = json.dumps(self._fetch(robot),
                                 separators=(",", ":")).encode()
                encodings = {"gzip": gzip.compress(raw, 6)}
                if brotli is not None:            # ~12 % under gzip on this dump
                    encodings["br"] = brotli.compress(raw, quality=5)
                hit = (raw, encodings, hashlib.sha256(raw).hexdigest()[:16])
                self._built[robot] = hit
            return hit

    def warm(self, robot: str) -> None:
        """Encode in the background so the first student does not wait."""
        threading.Thread(target=self.get, args=(robot,),
                         name=f"scene-warm-{robot}", daemon=True).start()


def make_app(ducks: list[Duck], idle_exit_s: float = 0.0):
    scene = extract_scene()
    st = LabState(ducks)
    stats = StatsSampler()
    st.stats = stats.sample(None)  # frames carry the full stats shape from #1
    # Ducks apply_snapshot has already refused to re-brain, so the reason is
    # said once instead of at every snapshot. Cleared when a new job starts.
    snapshot_skipped: set[str] = set()

    async def idle_watch(limit_s: float) -> None:
        """`--idle-exit`: shut the lab down once nobody has watched /lab or
        /sim and nothing has trained for `limit_s`. SIGTERM, so uvicorn runs
        the lifespan's shutdown like a Ctrl-C would."""
        import signal
        watch = IdleWatch(limit_s)
        polled = time.monotonic()
        while True:
            await asyncio.sleep(min(IDLE_POLL_S, limit_s))
            now = time.monotonic()
            # An HTTP request counts as someone using the lab: an agent that
            # drives /world/load and /world/speed and reads results over REST
            # never opens a socket, and must not be shut down mid-experiment.
            busy = bool(st.clients or world.clients or st.training_jobs()
                        or app.state.last_request > polled)
            polled = now
            if watch.update(busy, now):
                print(f"[lab] nobody watching and nothing training for "
                      f"{limit_s / 60:g} min — exiting (--idle-exit)", flush=True)
                os.kill(os.getpid(), signal.SIGTERM)
                return

    @asynccontextmanager
    async def lifespan(_app):
        # A raise inside the 50 Hz loop used to be TERMINAL: no frames, every
        # duck gone from the stage, while HTTP and the WebSocket handshake
        # kept working so the page still showed a green "live" badge. The
        # last time this happened a restored duck's behaviour named a clip
        # that is not in this copy of the repo (`clips/backflip.json`) and
        # `BehaviorEnv.__init__` raised while the roster was being rebuilt.
        # One bad duck must cost one restart, not the whole lab.
        #
        # NO GIVE-UP. This used to be five tries and then `raise`, which ended
        # the uvicorn app: a classroom left the lab running all day, one
        # repeated loop fault burned the budget in five seconds, and the next
        # morning the port was simply closed with the log ending on "第 5/5 次"
        # (measured 2026-12-16, lab4.out.log). A lab that is meant to survive a
        # night unattended cannot have a finite restart budget: back off to
        # RESTART_BACKOFF_MAX_S and keep trying, forever. The log says which
        # attempt this is, so a genuinely poisoned state is still visible.
        restart_delay_s = 1.0

        async def supervised_loop() -> None:
            # `restart_delay_s` is REBOUND below, so without `nonlocal` it is a
            # fresh local and the first read in the except block raises
            # UnboundLocalError — which killed the loop for good on the very
            # first fault, however carefully the backoff was written
            # (2026-12-17: the log ended on exactly that traceback).
            nonlocal restart_delay_s
            attempt = 0
            while True:
                try:
                    await lab_loop()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    attempt += 1
                    traceback.print_exception(type(exc), exc,
                                              exc.__traceback__)
                    print(f"[lab] 仿真循环抛异常，{restart_delay_s:g}s 后重启"
                          f"（第 {attempt} 次，上限 {RESTART_BACKOFF_MAX_S:g}s 退避，"
                          f"不再放弃）: {type(exc).__name__}: {exc}", flush=True)
                    st.events.append(
                        f"仿真循环重启（第 {attempt} 次）: "
                        f"{type(exc).__name__}"[:160])
                    await asyncio.sleep(restart_delay_s)
                    restart_delay_s = min(restart_delay_s * 2,
                                          RESTART_BACKOFF_MAX_S)
                else:
                    return

        task = asyncio.create_task(supervised_loop())
        world.start()   # the /sim world loop, beside the roster loop
        # Nothing else ever retrieves this task's exception. Logged loudly so
        # the remaining failure mode (a state the loop cannot survive even
        # once) is visible in the log instead of being a silent empty stage.
        def _loop_died(t: asyncio.Task) -> None:
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                traceback.print_exception(type(exc), exc, exc.__traceback__)
                print("[lab] FATAL: the duck loop stopped for good — no frames "
                      "will be sent. Restart the lab.", flush=True)

        task.add_done_callback(_loop_died)
        idle_task = (asyncio.create_task(idle_watch(idle_exit_s))
                     if idle_exit_s > 0 else None)
        yield
        task.cancel()
        if idle_task is not None:
            idle_task.cancel()
        world.stop()
        for j in st.jobs:
            j.stop()

    app = FastAPI(title="Duck lab", lifespan=lifespan)
    app.state.lab = st  # the roster/job the handlers close over, for tests
    #: When the last HTTP request arrived — `--idle-exit`'s evidence of use.
    app.state.last_request = time.monotonic()

    @app.middleware("http")
    async def _stamp_request(request, call_next):
        app.state.last_request = time.monotonic()
        started = app.state.last_request
        resp = await call_next(request)
        # The HTML shell must not come out of a browser cache. It names its JS
        # chunks by content hash and a rebuild renames them, so a cached shell
        # asks for chunks that no longer exist (404), the bundle never boots and
        # the stage stays empty — which is what the 2026-12-18 rebuild did to a
        # classroom. Chunk files keep their own long cache; only the shell is
        # told to revalidate.
        if resp.headers.get("content-type", "").startswith("text/html"):
            resp.headers["Cache-Control"] = "no-cache, must-revalidate"
        # A classroom reports "it takes ten seconds" and the log says nothing,
        # so the slow ones are written down here: path and milliseconds only,
        # above a threshold that leaves normal frames and scene hits out.
        took = (time.monotonic() - started) * 1000.0
        if took > SLOW_REQUEST_MS:
            print(f"[slow] {request.method} {request.url.path} {took:.0f}ms", flush=True)
        return resp
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    # `/labapi/...` -> `/...`, so the exported page talks to the lab it was
    # served from. Added AFTER the stamp middleware so nothing else has to
    # know the page's spelling.
    app.add_middleware(LabApiAlias)
    # LOCAL origins only. This was allow_origins=["*"], which was harmless
    # while every route was a read or a duck nudge — but the lab now owns
    # DELETE /runs/{name} (rmtree of a whole training chain) and the BYOK
    # Hugging Face token. With a wildcard, ANY page the user browses while
    # the lab runs could enumerate /policies and delete every run, or swap
    # the stored token, from the user's own machine. Both of those are
    # preflighted requests (DELETE; POST with application/json), so an
    # origin allowlist is what actually stops them.
    # The viewer is served from localhost (63317 by default, any port in a
    # dev setup) and may be pointed at this lab via ?lab=host:port, so the
    # allowlist is "any localhost origin", expressed as a regex because the
    # port varies. Non-browser clients (curl, the CLI) are unaffected —
    # CORS only ever constrained browsers.
    app.add_middleware(
        CORSMiddleware,
        # LOOPBACK ONLY. An earlier revision also admitted RFC1918 and
        # *.local origins so the "Network: http://192.168.x.x:63317" URL that
        # `next dev` prints would work — on the reasoning that such an origin
        # is the same machine. That reasoning is wrong: a page served by ANY
        # other host on the LAN (a neighbour's laptop, a router admin UI, a
        # captive portal) is a genuine 192.168 origin, forges nothing, and
        # would have been handed DELETE /runs and the HF token routes. The
        # lab binds 127.0.0.1, so loopback is the whole legitimate surface;
        # open the viewer at http://localhost:63317, not the Network URL.
        # The pattern is LOCAL_ORIGIN_RE, not a copy: /ws and POST /captures
        # enforce the same rule outside CORS, and a second literal here would
        # let the two drift apart on the next port-scheme change.
        allow_origin_regex=ORIGIN_PATTERN,
        allow_methods=["*"], allow_headers=["*"])

    # World mode (the /sim page): its own World, routes and /ws/sim socket —
    # see world_server.py. Mounted first so its routes exist before the
    # lifespan starts its loop.
    world = mount_world(app, load_infer=load_policy_infer, origin_allowed=origin_allowed)

    def _scene_for(robot: str):
        """The scene dict of a roster body, by KEY (aliases already resolved)."""
        if robot == "microduck":
            return _rounded_scene(scene)
        return _rounded_scene(lab_robots.robot_scene(robot))

    scenes = SceneCache(_scene_for)
    scenes.warm("microduck")                     # 9 s, off the first student

    @app.get("/scene")
    def get_scene(request: Request, robot: str = "microduck") -> Response:
        """Visual meshes for a body in the roster.

        The duck's scene is precompiled at startup; every other body builds
        its own on demand and caches it (`Body.visual_scene` — the G1's mesh
        dump is ~21 MB of millimetre ints, MARS's is 9 meshes of STL, a
        Menagerie model's is whatever its visual group holds).

        Answers BYTES rather than a dict so the 2.9 MB gzip copy is built once
        per body (see `SceneCache`) instead of once per seat, and carries an
        ETag so a reload is a 304 instead of another 2.9 MB. `Vary` is not
        decoration: the same URL answers gzip to a browser and 20 MB of raw
        JSON to a client that cannot inflate, and a cache must not confuse the
        two.

        The 404 carries the SETUP HINT, because "unknown robot" and "you have
        not downloaded it yet" are different problems and the palette's ⤓
        button is the answer to only one of them."""
        key = "microduck" if robot in ("", "microduck", "duck") else robot
        try:
            raw, encodings, etag = scenes.get(key)
        except FileNotFoundError as e:              # known body, no assets
            raise HTTPException(404, str(e))
        except KeyError:
            raise HTTPException(404, f"unknown robot {robot!r}")
        quoted = f'"{etag}"'
        headers = {"ETag": quoted, "Cache-Control": "public, max-age=86400",
                   "Vary": "Accept-Encoding"}
        if quoted in (request.headers.get("if-none-match") or ""):
            return Response(status_code=304, headers=headers)
        accept = (request.headers.get("accept-encoding") or "").lower()
        for encoding in ("br", "gzip"):          # browsers accept br; curl may not
            if encoding in encodings and encoding in accept:
                headers["Content-Encoding"] = encoding
                return Response(encodings[encoding], media_type="application/json",
                                headers=headers)
        return Response(raw, media_type="application/json", headers=headers)

    @app.post("/recipe/from-clip")
    def recipe_from_clip(req: RecipeFromClipReq) -> dict:
        """给一段动作反推一份训练配方（imitate 的奖惩权重）。

        动作本身就把答案写好了：头在动还是腿在动、俯仰翻不翻、是循环还是一锤子、
        动得快不快。这里把这几件事量出来，映射到 imitate 已有的奖惩项上，权重随
        动作走，而不是永远用「摇头」那套默认值。`why` 逐项说明为什么给这个数。
        """
        try:
            clip = motion_mod.load_clip(req.clip)
        except FileNotFoundError:
            raise HTTPException(404, f"no clip named “{req.clip}”")
        except (ValueError, KeyError) as e:
            raise HTTPException(422, str(e))
        from .contract import HEAD_JOINT_IDS, LEG_JOINT_IDS
        J = np.asarray(clip.joints, dtype=np.float64)
        head = J[:, HEAD_JOINT_IDS]
        legs = J[:, LEG_JOINT_IDS]
        head_amp = float(np.abs(head.max(axis=0) - head.min(axis=0)).mean())
        leg_amp = float(np.abs(legs.max(axis=0) - legs.min(axis=0)).mean())
        pitch_rng = float(clip.pitch.max() - clip.pitch.min()) if clip.steps else 0.0
        speed = float(np.abs(np.diff(J, axis=0)).mean()) if clip.steps > 1 else 0.0
        weights = {
            "pose_match": 2.0, "head_match": 14.0, "rotation_match": 0.5,
            "on_feet": 10.0, "stay_upright": 3.0, "no_slip": 1.0, "no_spin": 0.6,
            "gentle_head": 1.5, "soft_landings": 1.0, "no_limit_parking": 1.2,
            "save_energy": 0.3, "smooth_moves": 0.6, "jitter": 1.0,
            "stick_it": 0.0, "travel": 0.0,
        }
        why = {}
        if head_amp > 2.0 * max(leg_amp, 1e-6):
            weights.update(head_match=18.0, pose_match=1.2, on_feet=12.0)
            why["head_match"] = f"头动得比腿多（{head_amp:.2f} vs {leg_amp:.2f} rad）"
        elif leg_amp > 2.0 * max(head_amp, 1e-6):
            weights.update(pose_match=3.0, on_feet=8.0, no_slip=1.4)
            why["pose_match"] = f"腿动得比头多（{leg_amp:.2f} vs {head_amp:.2f} rad）"
        if pitch_rng > 1.0:
            weights.update(stick_it=6.0, on_feet=4.0, gentle_head=2.5, head_match=8.0)
            why["stick_it"] = f"俯仰摆了 {pitch_rng:.1f} rad，落地站稳单独给分"
            why["gentle_head"] = "翻滚动作容易磕头，磕碰惩罚加重"
        if clip.loop:
            weights["on_feet"] = max(weights["on_feet"], 10.0)
            if leg_amp > 0.5:
                weights["travel"] = 1.5
                why["travel"] = "循环动作且腿部幅度大，鼓励真的往前走"
        else:
            weights["stick_it"] = max(weights["stick_it"], 4.0)
            why.setdefault("stick_it", "一次性动作，结尾站在两只脚上给分")
        if speed > 0.12:
            weights.update(smooth_moves=0.4, jitter=0.8)
            why["smooth_moves"] = f"动作本身很快（{speed:.2f} rad/步），平滑惩罚放松"
        summary = (f"{'循环' if clip.loop else '一次性'}动作 · 头 {head_amp:.2f} / 腿 "
                   f"{leg_amp:.2f} rad · 俯仰 {pitch_rng:.1f} rad · {clip.duration:.1f}s")
        return {"ok": True, "behavior": "imitate", "clip": req.clip,
                "weights": weights, "why": why, "summary": summary,
                "steps": DEFAULT_STEP_BUDGET,
                "features": {"headAmp": round(head_amp, 3), "legAmp": round(leg_amp, 3),
                             "pitchRange": round(pitch_rng, 3), "speed": round(speed, 4),
                             "loop": bool(clip.loop), "duration": round(float(clip.duration), 2)}}


    @app.get("/runs/{name}/recipe")
    def run_recipe(name: str) -> dict:
        """一次训练用的动作片段 + 它实际训练时的奖惩权重。

        用途：训练跑完之后，老师想「把这次的设置调一调再训一次」——面板拿这个
        就能带着同一个动作、同一套权重重新打开准备窗口（AI 调奖惩也就在那儿）。"""
        try:
            path = run_dir(name)
        except ValueError as e:
            raise HTTPException(422, str(e))
        if not path.is_dir():
            raise HTTPException(404, f"no run named “{name}”")
        return {"ok": True, "run": name, "clip": run_clip(path),
                "weights": run_trained_weights(path)}

    @app.get("/policies")
    def get_policies(request: Request) -> dict:
        me = request_seat(request)
        policies = discover_policies(me)
        # `shipped` names the palette's shipped SECTIONS and their headings.
        # The viewer used to hold that list itself, so a third body would
        # have meant a fourth literal in a TypeScript file.
        return {"policies": policies, "robots": available_robots(),
                "shipped": lab_robots.shipped_groups(),
                "seat": me, "seatTag": seat_tag(me), "seatColor": seat_color(me),
                "tricks": trick_names(policies)}

    @app.post("/robots/{robot}/fetch")
    def fetch_robot(robot: str) -> dict:
        """Download a robot's assets from the palette. Returns at once; poll
        GET /policies until the robot reports `ready`.

        Any body with a `fetch()`: the G1's ~140 MB clone, MARS's 7.2 MB of
        STLs, or a Menagerie model — a `menagerie:<name>` id routes to the
        NAMESPACE's own download, because at that moment there is no body in
        the cache to ask (`lab/robots.start_fetch`, and `fetch_robot.py`'s
        CLI has the same branch for the same reason)."""
        try:
            return lab_robots.start_fetch(robot)
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.delete("/runs/{name}")
    def delete_run(name: str, chain: bool = False, request: Request = None) -> dict:
        """Permanently delete a training run (or a whole curriculum chain with
        ?chain=true): policy.onnx, checkpoints, progress log, the lot. The
        viewer confirms first — this endpoint is the point of no return."""
        names = chain_run_names(name) if chain else [name]
        # A run is the seat's own property. Everyone can SEE and export every
        # run (that is the point of a shared lab); only the seat that trained
        # it may delete it, and the host may delete anything. owner.json is
        # what makes that survive a restart.
        seat = request_seat(request) if request is not None else None
        for n in names:
            owner = run_owner(RUNS_DIR / n)
            if owner is None:
                if not is_teacher(seat):
                    raise HTTPException(
                        403, f"“{n}” was trained before seats existed — "
                             "only a teacher can delete it")
            elif owner != seat and not is_teacher(seat):
                raise HTTPException(
                    403, f"“{n}” belongs to {seat_tag(owner)}")
        try:
            result = delete_runs(names, st)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except PermissionError as e:
            raise HTTPException(409, str(e))
        except FileNotFoundError:
            raise HTTPException(404, f"no run named \u201c{name}\u201d")
        except OSError as e:
            raise HTTPException(500, f"could not delete \u201c{name}\u201d: {e}")
        # Drop a teach card that was showing one of these runs. A finished run
        # seated by /teach/load is adopted as status "done", so it is NOT
        # protected by training_run_names (nor should it be \u2014 finished runs are
        # ordinary data): without this the panel kept streaming a card for a
        # deleted dir, and its \u2728 fine-tune launched against nothing.
        for gone in result["deleted"]:
            _TRICK_DUCK_CACHE.pop(gone, None)
        # Find the job whose run was deleted — ANY of them, not just the
        # newest. With several jobs the card left streaming for a deleted dir
        # was as likely to be an older one, and its fine-tune then launched
        # against nothing.
        hit = next((j for j in st.jobs
                    if j.run_name in set(result["deleted"])), None)
        if hit is not None:
            owned = hit.owns_preview_ducks
            st.jobs.remove(hit)
            # ...and its preview ducks go with it — but ONLY if this card
            # actually built them. A seated card (teach/load, fired by mere
            # duck selection) may be showing run B while the trainee and
            # helpers on the pitch belong to run A and still preview it; those
            # must survive B's deletion. Same ownership rule teach_clear uses.
            if owned:
                kept = [d for d in st.ducks
                        if not is_trainee(d.id) and not d.id.startswith("helper")]
                if len(kept) != len(st.ducks):
                    st.ducks = kept
                    save_lab_state(st.ducks)
        mb = result["freedBytes"] / 1e6
        st.events.append(
            f"\U0001f5d1 deleted {name}"
            + (f" ({len(result['deleted'])} stages)" if chain and len(result["deleted"]) > 1 else "")
            + f" \u2014 {mb:.0f} MB freed")
        return result

    @app.get("/runs/{name}/policy.onnx")
    def download_policy(name: str) -> FileResponse:
        """The deployable brain for a run, one click from the policies panel.

        Serves policy.onnx (the export with the obs normalizer baked in \u2014
        the only artifact worth handing anyone; the playbook forbids raw
        checkpoints), falling back to the newest live.onnx snapshot while
        the run is still training. Same restrictive name rule as DELETE:
        the string picks a directory, so it must not be able to climb."""
        try:
            d = run_dir(name)
        except ValueError as e:
            raise HTTPException(422, str(e))
        for fname in ("policy.onnx", "live.onnx"):
            p = d / fname
            if p.exists():
                return FileResponse(p, media_type="application/octet-stream",
                                    filename=f"{name}.onnx")
        raise HTTPException(404, f"no exported policy in \u201c{name}\u201d yet")

    def _attachment(filename: str) -> str:
        """Content-Disposition for a download whose name may be non-ASCII.

        HTTP header values travel as latin-1, so a Chinese run name inside
        filename="..." makes uvicorn raise before the body is written — the browser
        only reports it as a failed download ("无法下载 - 出现问题"). RFC 5987 puts
        the real name in filename*, and an ASCII filename keeps old clients happy.
        """
        ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "_",
                            filename.encode("ascii", "ignore").decode()).strip("_")
        return (f'attachment; filename="{ascii_name or "download"}"; '
                f"filename*=UTF-8''{quote(filename, safe='')}")


    @app.get("/runs/{name}/policy-bundle.zip")
    def download_policy_bundle(name: str) -> Response:
        """The same zip the training studio ships: policy.onnx + manifest.json
        + deployment-contract.json.

        The board's importer takes the three files together, not a bare graph,
        so the lab's one-click export hands out the folder shape instead of a
        loose .onnx. `build_bundle` is re-run here (idempotent) so a run whose
        contract was written by an older export \u2014 or never written \u2014 still
        ships a manifest whose digests match the graph it travels with.
        """
        try:
            d = run_dir(name)
        except ValueError as e:
            raise HTTPException(422, str(e))
        policy = d / "policy.onnx"
        if not policy.is_file() or not policy.stat().st_size:
            raise HTTPException(
                409, f"\u201c{name}\u201d \u8fd8\u6ca1\u6709 policy.onnx\uff08\u53ef\u80fd\u8fd8\u5728\u8bad\u7ec3\uff09\uff0c"
                     f"\u73b0\u5728\u53ea\u80fd\u4e0b\u8f7d\u5b9e\u65f6\u5feb\u7167 live.onnx")
        from .deploy_bundle import build_bundle, BundleError
        try:
            build_bundle(d)
        except BundleError as e:
            raise HTTPException(500, str(e))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(policy, "policy.onnx")
            for fname in ("manifest.json", "deployment-contract.json"):
                p = d / fname
                if p.is_file():
                    archive.write(p, fname)
        buf.seek(0)
        return Response(
            content=buf.read(), media_type="application/zip",
            headers={"Content-Disposition": _attachment(f"{name}-policy-bundle.zip")})

    # ---- \u2699 settings: BYOK Hugging Face token -----------------------------
    # The browser never sees the token again after POSTing it: GET returns a
    # mask + the username captured at validation time, and the file sits
    # 0600 + gitignored beside runs/. The token's job is the REAL training
    # step \u2014 launching microduck_rl on HF Jobs GPUs under the user's account.

    @app.get("/settings/training")
    def training_settings() -> dict:
        """cpu or cuda for the next job — shared with the studio's lab page."""
        return {"device": training_device(), "devices": list(LAB_TRAIN_DEVICES),
                "file": str(LAB_TRAINING_FILE)}

    @app.post("/settings/training")
    async def set_training_settings(request: Request) -> dict:
        payload = await request.json()
        device = str(payload.get("device") or "")
        if device not in LAB_TRAIN_DEVICES:
            raise HTTPException(422, "device must be cpu or cuda")
        LAB_TRAINING_FILE.write_text(json.dumps({"device": device}, ensure_ascii=False), encoding="utf-8")
        return training_settings()

    @app.get("/settings/hf")
    def hf_settings() -> dict:
        d = load_hf_token()
        if not d:
            return {"configured": False}
        return {"configured": True, "username": d.get("username", ""),
                "masked": _hf_mask(d["token"])}

    @app.post("/settings/hf")
    def hf_settings_save(req: HfTokenReq) -> dict:
        tok = req.token.strip()
        if not tok:
            raise HTTPException(422, "empty token")
        # Validate BEFORE persisting: whoami() is the cheapest call that
        # proves the token is real, and its username is worth keeping.
        try:
            from huggingface_hub import HfApi
            who = HfApi(token=tok).whoami()
        except Exception as e:
            raise HTTPException(401, f"Hugging Face rejected that token: {e}")
        username = who.get("name", "") if isinstance(who, dict) else ""
        # 0600 FROM CREATION, not write_text()+chmod: that left the token
        # world-readable under the default umask for the window between the
        # two calls — and permanently if the process died in between. The rest
        # of the write (per-call tmp name, atomic rename, and the unlink that
        # keeps a live token out of a stray scratch file at a path .gitignore
        # does not cover) is _atomic_write_json's job, shared with the roster,
        # the sticky weights and the clips.
        _atomic_write_json(HF_TOKEN_PATH, {"token": tok, "username": username},
                           mode=0o600)
        st.events.append(f"\ud83e\udd17 Hugging Face connected as {username}")
        return {"configured": True, "username": username,
                "masked": _hf_mask(tok)}

    @app.delete("/settings/hf")
    def hf_settings_delete() -> dict:
        HF_TOKEN_PATH.unlink(missing_ok=True)
        # Scratch files from interrupted saves hold the same secret. Two
        # shapes exist: the current "<name>.<pid>.<hex>.tmp" and the fixed
        # "<name>.tmp" an earlier build wrote — a glob with `.*.` misses the
        # latter, and someone upgrading may still have one on disk.
        for pat in (HF_TOKEN_PATH.name + ".tmp", HF_TOKEN_PATH.name + ".*.tmp"):
            for stray in HF_TOKEN_PATH.parent.glob(pat):
                stray.unlink(missing_ok=True)
        return {"configured": False}

    @app.get("/seats")
    def get_seats() -> dict:
        """The 13 seats, their colours, and how many ducks each already has.

        The login gate and the roster both read this, so the palette lives in
        exactly one place (SEAT_COLORS) instead of being copied into the
        viewer. `ducks` counts only non-helper ducks — the quota.
        """
        return {"seats": [{"seat": i, "tag": seat_tag(i),
                           "color": seat_color(i),
                           "teacher": is_teacher(i),
                           "online": seat_socket_taken(st, i),
                           "ducks": len(seat_ducks(st, i)),
                           "live": sum(1 for j in st.training_jobs()
                                       if getattr(j, "owner", None) == i)}
                          for i in range(LAB_SEATS)],
                "ducksPerSeat": DUCKS_PER_SEAT}

    @app.post("/login/teacher")
    def login_teacher(req: TeacherLoginReq) -> dict:
        """老师账号登录：只认密码（moonshot0–3 → 老师1–4）。

        同一个老师账号同一时间只允许一个人在线：如果这个座位已经有一条活着的
        页面连接（WS），别人的密码正确也不让登，直接告诉他"已经有人在用了"。
        """
        seat = teacher_seat_for_password(req.password)
        if seat is None:
            raise HTTPException(403, "管理员密码不对")
        if seat_socket_taken(st, seat):
            raise HTTPException(
                409, f"{seat_tag(seat)} 已经有人在用了，换一个老师账号登录"
                     "（对方关掉页面或断线后会自动释放）")
        return {"ok": True, "seat": seat, "tag": seat_tag(seat)}

    @app.post("/logout")
    async def logout_seat(seat: int | None = None, cid: str | None = None) -> dict:
        """页面关闭 / 刷新时的主动退座（navigator.sendBeacon 调这里）。

        只认带着同一个页面实例 cid 的连接：刷新时旧页面的 beacon 晚到，
        也不能把新页面刚占上的座位踢掉。"""
        if seat is None or seat < 0 or seat >= LAB_SEATS:
            return {"ok": True}
        sock = st.seat_socks.get(seat)
        if sock is None:
            return {"ok": True}
        own = st.sock_cid.get(sock)
        if own and cid and str(cid) != own:
            return {"ok": True, "ignored": True}
        st.seat_socks.pop(seat, None)
        st.ws_seen.pop(sock, None)
        st.sock_cid.pop(sock, None)
        st.clients.discard(sock)
        try:
            await sock.close(code=4010)   # 4010: 页面已关闭，主动退座
        except Exception:
            pass
        return {"ok": True}

    @app.get("/behaviors")
    def get_behaviors() -> dict:
        return {"behaviors": [behaviors_mod.behavior_card(b)
                              for b in behaviors_mod.BEHAVIORS.values()]}

    # ------------------------------------------------- ✨ AI 编排（DeepSeek）
    # 一句话需求 → 关键帧动作组 + 奖惩权重 + 训练步数。模型只出「数字和
    # 配方选择」，绝不执行代码：奖励项永远是 behaviors/ 里已注册的那些
    # term，AI 只能调它们的权重；关键帧走 clean_clip 的同一条校验。
    def ai_cards() -> list[dict]:
        out = []
        for b in behaviors_mod.for_robot("microduck"):
            card = behaviors_mod.behavior_card(b)
            if b.id == "imitate":
                out.append(card)          # the keyframe path gets the full card
            else:
                out.append({
                    "id": card["id"], "title": card["title"],
                    "description": card["description"],
                    "defaultSteps": card["defaultSteps"],
                    "terms": [{"key": t["key"], "weight": t["weight"],
                               "isPenalty": t["isPenalty"]}
                              for t in card["terms"]],
                })
        return out

    @app.get("/ai/config")
    def ai_config() -> dict:
        """Is the assistant wired up, and to which model/key? Never the key."""
        cfg = ai_choreo.config()
        return {"enabled": bool(cfg["apiKey"]), "model": cfg["model"],
                "key": ai_choreo.masked_key()}

    @app.post("/ai/revise-clip")
    def ai_revise_clip(req: "AiReviseReq") -> dict:
        """在**同一段动作**上连续改关键帧：老师一句话，模型返回整段改过的 clip。

        不落盘：面板拿到就替换时间轴，满意了再按 💾 保存。返回的 clip 已经过
        `clean_clip` 校验（t 升序、首帧 t=0、角度夹到舵机限位），模型给出不合规
        的东西时不会污染编辑器。"""
        feedback = (req.feedback or "").strip()
        if not feedback:
            return {"ok": False, "message": "先写一句要改什么，比如「张开得再慢一点」。"}
        if len(feedback) > 600:
            return {"ok": False, "message": "一句话就够，600 字以内。"}
        raw = req.clip if isinstance(req.clip, dict) else None
        if raw is None:
            if not req.name:
                return {"ok": False, "message": "没有动作可改：先加载或生成一段"}
            try:
                raw = json.loads((clips_dir() / f"{req.name}.json").read_text(encoding="utf-8"))
            except OSError:
                return {"ok": False, "message": f"读不到动作「{req.name}」"}
        try:
            meta = scratch_for("microduck").meta()
        except Exception:
            meta = {}
        try:
            out = ai_choreo.ask_clip_revision(raw, meta, feedback)
        except Exception as e:  # 网络/额度/JSON 形状：都当这次没改成
            return {"ok": False, "message": f"AI 调用失败：{e}"}
        name = str(raw.get("name") or req.name or "AI 调试")
        try:
            clip = clean_clip(name, out["clip"])
        except ValueError as e:
            return {"ok": False, "message": f"AI 给的动作不合规（{e}）—— 换个说法再试一次"}
        return {"ok": True, "clip": clip, "message": out.get("message") or "已按你说的改"}

    @app.post("/ai/tune-recipe")
    def ai_tune_recipe(req: "AiTuneReq") -> dict:
        """老师一句话 → 模型只调奖惩权重（动作、步数都不动）。

        和 `/recipe/from-clip` 的分工：那个是几何规则给一个起点，这个是让老师
        用话把起点改成他想要的样子（「头再抬高一点」「别让它往后退」）。"""
        feedback = (req.feedback or "").strip()
        if not feedback:
            return {"ok": False, "message": "先写一句问题，比如「头抬得太低」「落地太砸」。"}
        if len(feedback) > 600:
            return {"ok": False, "message": "一句话就够，600 字以内。"}
        try:
            clip = motion_mod.load_clip(req.clip)
        except FileNotFoundError:
            return {"ok": False, "message": f"没有叫「{req.clip}」的动作"}
        except (ValueError, KeyError) as e:
            return {"ok": False, "message": f"动作读不出来：{e}"}
        from .contract import HEAD_JOINT_IDS, LEG_JOINT_IDS
        J = np.asarray(clip.joints, dtype=np.float64)
        head_amp = float(np.abs(J[:, HEAD_JOINT_IDS].max(axis=0)
                                - J[:, HEAD_JOINT_IDS].min(axis=0)).mean())
        leg_amp = float(np.abs(J[:, LEG_JOINT_IDS].max(axis=0)
                               - J[:, LEG_JOINT_IDS].min(axis=0)).mean())
        summary = (f"{'循环' if clip.loop else '一次性'}动作，头 {head_amp:.2f} / 腿 "
                   f"{leg_amp:.2f} rad，{clip.duration:.1f}s")
        try:
            out = ai_choreo.ask_reward(feedback, dict(req.weights or {}), summary)
        except Exception as e:  # 网络/额度/JSON 形状，都当「这次没调成」告诉老师
            return {"ok": False, "message": f"AI 调用失败：{e}"}
        if not out.get("weights"):
            return {"ok": False, "message": out.get("message") or "AI 没有给出可用的调整"}
        return {"ok": True, "summary": summary, **out}

    @app.post("/ai/plan")
    def ai_plan(req: AiPlanReq, request: Request) -> dict:
        """One DeepSeek round trip. Returns the plan AND the clip name it
        would be saved under — nothing is written until /ai/commit."""
        text = (req.text or "").strip()
        if not text:
            return {"ok": False, "message": "先写一句需求，比如“站着左右摇三次头再点头”。"}
        if len(text) > 2000:
            return {"ok": False, "message": "需求写短一点（2000 字以内）。"}
        robot = req.robot if req.robot in ("microduck",) else "microduck"
        try:
            meta = scratch_for(robot).meta()
        except Exception as e:
            return {"ok": False, "message": f"拿不到 {robot} 的关节表：{e}"}
        # 第二轮：把上一版和"要改什么"一起发过去，让它改而不是重想。
        ask_text = text
        if isinstance(req.previous, dict) and req.previous:
            prev = {k: req.previous.get(k) for k in
                    ("name", "summary", "behavior", "clip", "weights", "steps")
                    if req.previous.get(k) is not None}
            ask_text = (
                f"{text}\n\n【上一版方案（用户已经看过，正在改）】\n"
                f"{json.dumps(prev, ensure_ascii=False)}\n\n"
                f"【用户对上一版的意见】\n{(req.feedback or '').strip() or '再改一版'}\n\n"
                "请在上一版基础上修改：保留它对的骨架，只改用户指出的地方；"
                "weights 只能用该 recipe 的 term key，steps 仍要在 10 万–500 万之间。")
        try:
            raw = ai_choreo.ask(ask_text, meta, ai_cards())
        except Exception as e:
            return {"ok": False, "message": str(e)}
        try:
            plan = ai_choreo.normalize(raw, meta, ai_cards())
        except Exception as e:
            return {"ok": False, "message": f"AI 的回答不合合约：{e}"}
        # 落盘前先过 clean_clip：夹角度、排时间、查时长，和编辑器保存同一条路。
        clip_name = None
        if plan.get("clip"):
            clip_name = _ai_clip_name(plan["name"], plan["behavior"])
            try:
                plan["clip"] = clean_clip(clip_name, plan["clip"])
            except ValueError as e:
                return {"ok": False, "message": f"关键帧不合合约：{e}", "plan": plan}
            plan["clip"]["name"] = clip_name
        return {"ok": True, "plan": plan, "clipName": clip_name,
                "request": text, "model": ai_choreo.config()["model"]}

    @app.post("/ai/commit")
    def ai_commit(req: AiCommitReq, request: Request) -> dict:
        """Save the AI's clip into clips/ (what the 🎬 panel lists), so the
        normal ⚡ train-this path — and /teach — can use it unchanged.

        The saver becomes the clip's owner (the panel sends the seat; the
        fetch hook also stamps X-Lab-Seat), and the plan itself is kept in the
        sidecar index — that is what lets the 🎬 list show "🤖 AI 编的 · 谁
        的" and reopen the same reward weights later."""
        plan = req.plan if isinstance(req.plan, dict) else {}
        clip_raw = plan.get("clip")
        if not isinstance(clip_raw, dict):
            return {"ok": False, "message": "这个方案没有关键帧，只有训练配方。"}
        seat = req.seat if req.seat is not None else request_seat(request)
        name = str(clip_raw.get("name") or plan.get("clipName") or "")
        if not CLIP_NAME_RE.match(name):
            name = _ai_clip_name(str(plan.get("name") or "AI 动作"),
                                 str(plan.get("behavior") or "imitate"))
        try:
            clip = clean_clip(name, clip_raw)
        except ValueError as e:
            return {"ok": False, "message": f"关键帧不合合约：{e}"}
        path = clip_path(name)
        if path.exists():
            if not req.overwrite:
                name = f"{name} 2"
                clip = clean_clip(name, clip)
            else:
                refuse = clip_write_error(name, seat)
                if refuse:
                    return {"ok": False, "message": refuse}
        save_clip(name, clip)
        set_clip_meta(name, seat, source="ai", ai={
            "name": str(plan.get("name") or ""),
            "summary": str(plan.get("summary") or ""),
            "behavior": str(plan.get("behavior") or ""),
            "behaviorTitle": str(plan.get("behaviorTitle") or ""),
            "steps": int(plan.get("steps") or 0) or None,
            "weights": plan.get("weights") or {},
            "risks": plan.get("risks") or [],
            "request": (req.text or "").strip() or None,
        })
        return {"ok": True, "clip": name, "duration": clip["duration"],
                "keys": len(clip["keys"]),
                "teach": {"text": str(plan.get("behavior") or "imitate"),
                          "clip": name,
                          "weights": plan.get("weights") or {},
                          "steps": int(plan.get("steps") or 0) or None}}

    # ------------------------------------------------ 🧠 brain training runs

    # train-brain is a plain CLI process: nothing about it reaches the lab, so
    # a brain run has always been invisible while a teach job is watchable.
    # This reads the artifacts the trainer already writes — brain.json (the
    # contract) and progress.jsonl (one row per rollout) — so the viewer's
    # /train page can chart a run live without the trainer knowing about it.
    # Read-only and derived entirely from disk: nothing here can steer a run.
    BRAIN_ACTIVE_S = 30.0     # a progress file touched this recently is live
    BRAIN_MAX_POINTS = 400    # downsample the curve; 2M steps is ~1300 rows

    @app.get("/brains")
    def get_brains() -> dict:
        try:
            root = brains_dir()
        except Exception:
            return {"brains": []}
        if not root.is_dir():
            return {"brains": []}
        now = time.time()
        out = []
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            card: dict = {"name": d.name}
            try:
                card.update(json.loads((d / "brain.json").read_text()))
            except Exception:
                pass                      # a run mid-flight may not have one yet
            card["shipped"] = (d / "brain.onnx").exists()
            prog = d / "progress.jsonl"
            rows = []
            if prog.is_file():
                try:
                    for ln in prog.read_text().splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            rows.append(json.loads(ln))
                        except json.JSONDecodeError:
                            continue      # a half-written last line while training
                except OSError:
                    rows = []
                card["active"] = (now - prog.stat().st_mtime) < BRAIN_ACTIVE_S
            else:
                card["active"] = False
            card["rollouts"] = len(rows)
            if rows:
                last = rows[-1]
                card["last"] = last
                done, want = last.get("steps") or 0, card.get("steps") or 0
                el = last.get("elapsed_s") or 0
                card["progress"] = min(1.0, done / want) if want else None
                card["steps_per_s"] = round(done / el, 1) if el else None
                card["eta_s"] = (round((want - done) / (done / el))
                                 if card["active"] and el and done and want > done else None)
            # Downsample evenly, always keeping the first and last row.
            if len(rows) > BRAIN_MAX_POINTS:
                step = len(rows) / BRAIN_MAX_POINTS
                idx = sorted({int(i * step) for i in range(BRAIN_MAX_POINTS)} | {len(rows) - 1})
                rows = [rows[i] for i in idx]
            card["curve"] = [{"steps": r.get("steps"), "ep_rew": r.get("ep_rew"),
                              "ep_len": r.get("ep_len"), "elapsed_s": r.get("elapsed_s")}
                             for r in rows]
            out.append(card)
        return {"brains": out}

    # ------------------------------------------------ 🎬 animation authoring

    @app.get("/robots")
    def get_robots() -> dict:
        """Every body, for the 🎬 editor and the 🎓 panel.

        `ready` is each body's own answer now (`Body.ready`). It used to be
        `True if rid == "microduck" else bool(g1_ready())`, so the moment a
        THIRD body was registered it inherited the G1's download state — and
        the endpoint then hand-patched an absent G1 back onto the end of the
        list it had just built, because `registry()` drops a body whose
        assets are missing.

        `animate` says whether the 🎬 pose editor can open it: `PoseScratch`
        is a WALKER's tool (effectors, soles, a base body) and
        `pose_scratch("mars")` raised `AttributeError: no attribute
        'base_body'` — so the panel filters by CAPABILITY, which is what the
        flag carries (`lab/robots._animates`). `kind` lets the viewer pick an
        emoji and a verb without a table of ids."""
        return {"robots": lab_robots.robot_entries()}

    @app.get("/joints")
    def get_joints(robot: str = "microduck") -> dict:
        return scratch_for(robot).meta()

    @app.get("/mannequin")
    def get_mannequin() -> dict:
        """The reference postures a duck can be planted in, for the UI."""
        return {"poses": [{"id": k, "cn": v["cn"], "en": v["en"]}
                          for k, v in MANNEQUIN_POSES.items()]}

    @app.post("/mannequin")
    async def post_mannequin(pose: str = "stand") -> dict:
        """Plant a brainless duck in `pose` as a reference figure.

        Same path as the WS `{"spawn_robot": {"robot": "microduck",
        "pose": ...}}` command — this one exists so the button needs no
        socket, and so the result comes back with a status instead of only
        a line in the event log."""
        err = spawn_mannequin_error(st, "microduck", pose)
        if err:
            raise HTTPException(422, err)
        await app.state.do_spawn_robot("microduck", pose)
        return {"ok": True, "pose": pose,
                "duck": next(({"id": d.id, "label": d.label}
                              for d in reversed(st.ducks)
                              if getattr(d, "mannequin", None)), None)}

    @app.post("/pose")
    def post_pose(req: PoseReq, robot: str = "microduck") -> dict:
        with POSE_LOCK:          # 见 POSE_LOCK：mjData 不可并发
            return _post_pose_locked(req, robot)

    def _post_pose_locked(req: PoseReq, robot: str) -> dict:
        scratch = scratch_for(robot)
        try:
            joints = clean_joints(req.joints, scratch.spec.id)
        except ValueError as e:
            raise HTTPException(422, str(e))
        try:
            pitch = _finite(req.rootPitch)
        except ValueError:
            raise HTTPException(422, "rootPitch must be a finite number")
        try:
            roll = _finite(req.rootRoll)
        except ValueError:
            raise HTTPException(422, "rootRoll must be a finite number")
        try:
            bodies = scratch.solve(np.array(joints), pitch, req.ground, roll)
        except mujoco.FatalError as e:
            # 极端姿势会把接触约束撑爆 mjModel 的预分配（mj_makeConstraint 直接
            # FatalError）。以前这会让整个实验室进程退出 —— 一台机器掉线、全班
            # 的页面同时变成「离线」。现在只把这一次请求判 422，机器人还能继续用。
            raise HTTPException(422, f"这个姿势超出了物理解算器的容量（{e}）—— 把关节角度改小一点") from e
        return {
            "robot": scratch.spec.id,
            "bodies": bodies,
            "joints": joints,       # clamped — the editor snaps its sliders to these
            "rootPitch": round(pitch, 6),
            "rootRoll": round(roll, 6),
            # Read straight after solve, off the same posed mjData.
            "balance": scratch.balance(),
            # Where each draggable point is for THIS pose — the IK handles.
            "effectors": scratch.effector_positions(),
        }

    @app.post("/ik")
    def post_ik(req: IkReq, robot: str = "microduck") -> dict:
        with POSE_LOCK:
            return _post_ik_locked(req, robot)

    def _post_ik_locked(req: IkReq, robot: str) -> dict:
        """Inverse kinematics for a dragged foot or hand: the /pose answer
        for the joints that put every target where it was asked, with the
        other feet held on the spot. Targets are in the frame /pose reports
        bodies in. `ik.residual` says, per effector, how far short the limb
        fell (metres) — an unreachable target is answered with the closest
        pose, never an error."""
        scratch = scratch_for(robot)
        try:
            joints = clean_joints(req.joints, scratch.spec.id)
            pitch = _finite(req.rootPitch)
            roll = _finite(req.rootRoll)
        except ValueError as e:
            raise HTTPException(422, str(e))
        targets = {}
        for eid, t in req.targets.items():
            if eid not in scratch.effectors:
                raise HTTPException(422, f"no effector named {eid!r} on the "
                                         f"{scratch.spec.id} (have "
                                         f"{sorted(scratch.effectors)})")
            if len(t.pos) != 3:
                raise HTTPException(422, f"target {eid!r}: pos must be [x, y, z]")
            try:
                pos = tuple(_finite(v) for v in t.pos)
            except ValueError:
                raise HTTPException(422, f"target {eid!r}: pos must be finite")
            level = (scratch.effectors[eid]["kind"] == "foot"
                     if t.level is None else bool(t.level))
            targets[eid] = IkTarget(pos=pos, level=level,
                                    weight=float(np.clip(t.weight, 0.05, 20.0)))
        if req.pins is None:
            pins = tuple(eid for eid, e in scratch.effectors.items()
                         if e["kind"] == "foot" and eid not in targets)
        else:
            bad = [p for p in req.pins if p not in scratch.effectors]
            if bad:
                raise HTTPException(422, f"no effector named {bad[0]!r}")
            pins = tuple(req.pins)
        try:
            res = scratch.solve_ik(np.array(joints), pitch, targets, pins=pins,
                                   root_roll=roll, ground=req.ground)
            out_joints = [round(float(v), 6) for v in res.joints]
            bodies = scratch.solve(np.array(out_joints), pitch, req.ground)
        except mujoco.FatalError as e:
            # 与 /pose 同样的保护：解算器崩了只判这一次请求，不带走整个实验室。
            raise HTTPException(422, f"这次 IK 超出了物理解算器的容量（{e}）—— 把目标点挪近一点") from e
        return {
            "robot": scratch.spec.id,
            "bodies": bodies,
            "joints": out_joints,
            "rootPitch": round(pitch, 6),
            "balance": scratch.balance(),
            "effectors": scratch.effector_positions(),
            "ik": {"iterations": res.iterations, "converged": res.converged,
                   "residual": res.residual, "pins": list(pins)},
        }

    @app.get("/clips")
    def get_clips() -> dict:
        return {"clips": load_clips()}

    @app.get("/clips/{name}")
    def get_clip(name: str) -> dict:
        try:
            path = clip_path(name)
        except ValueError as e:
            raise HTTPException(422, str(e))
        if not path.exists():
            raise HTTPException(404, f"no clip named “{name}”")
        try:
            return json.loads(path.read_text())
        except ValueError as e:
            raise HTTPException(500, f"clip “{name}” is unreadable: {e}")

    @app.put("/clips/{name}")
    def put_clip(name: str, body: dict, request: Request) -> dict:
        try:
            path = clip_path(name)             # name validity first…
            clip = clean_clip(name, body)      # …then the contract itself
        except ValueError as e:
            raise HTTPException(422, str(e))
        # Whose clip is it? An existing one belongs to whoever saved it; only
        # that seat and a teacher may overwrite it. A NEW name belongs to the
        # caller — that is how "另存为" works (change the name, save).
        existed = path.exists()
        if existed:
            refuse = clip_write_error(name, request_seat(request))
            if refuse:
                raise HTTPException(403, refuse)
        save_clip(name, clip)
        seat = request_seat(request)
        # A teacher editing somebody's clip edits THAT clip — it does not
        # become the teacher's. Only a brand-new name takes the caller's seat.
        keep = existed and clip_meta(name).get("owner") is not None
        if seat is not None:
            set_clip_meta(name, seat, source="editor", keep_owner=keep)
        elif not existed:
            set_clip_meta(name, None, source="editor")
        clip = dict(clip)
        clip["modified"] = round(path.stat().st_mtime, 3)
        meta = clip_meta(name)
        clip["owner"] = meta.get("owner")
        clip["ownerTag"] = seat_tag(meta.get("owner")) or "公共"
        clip["from"] = meta.get("from") or "editor"
        return clip

    @app.delete("/clips/{name}")
    def delete_clip(name: str, request: Request) -> dict:
        try:
            path = clip_path(name)
        except ValueError as e:
            raise HTTPException(422, str(e))
        if not path.exists():
            raise HTTPException(404, f"no clip named “{name}”")
        refuse = clip_write_error(name, request_seat(request))
        if refuse:
            raise HTTPException(403, refuse)
        path.unlink()
        drop_clip_meta(name)
        return {"deleted": name}

    # ------------------------------------------------ 🎥 screen captures

    # --- 方法兜底：有些网络按 HTTP 方法拦截 ---------------------------------
    # 校园网/企业网关里出现过「页面能开、POST 也通，但 PUT/DELETE 一律被重置」，
    # 浏览器只能报 failed to fetch，服务端一行日志都收不到。给同一套逻辑再挂
    # 一个 POST 入口，客户端在 PUT/DELETE 网络失败时改走 POST。
    @app.post("/clips/{name}", include_in_schema=False)
    def put_clip_via_post(name: str, body: dict, request: Request) -> dict:
        return put_clip(name, body, request)

    @app.post("/clips/{name}/delete", include_in_schema=False)
    def delete_clip_via_post(name: str, request: Request) -> dict:
        return delete_clip(name, request)

    @app.post("/runs/{name}/delete", include_in_schema=False)
    def delete_run_via_post(name: str, chain: bool = False,
                            request: Request = None) -> dict:
        return delete_run(name, chain, request)

    @app.post("/captures")
    async def post_capture(req: Request, name: str = "duck") -> dict:
        # This is the one route that reads a raw body with no schema, and it
        # writes up to CAPTURE_MAX_BYTES to disk and spawns ffmpeg. With a
        # `Content-Type: text/plain` body it was a CORS-SIMPLE request: sent
        # cross-origin with no preflight at all, so CORSMiddleware never got a
        # veto and the side effect landed — the attacker cannot read the
        # opaque reply, but the disk fills and the process spawns anyway.
        # Two doors, because neither covers the other: Origin catches a
        # typeless blob (also un-preflighted), and the content-type rule holds
        # even if a client somehow suppresses Origin.
        if not origin_allowed(req.headers.get("origin")):
            raise HTTPException(403, "capture uploads are local-only")
        ctype = req.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype in CORS_SIMPLE_CONTENT_TYPES:
            # The viewer posts the MediaRecorder blob itself, so fetch stamps
            # video/webm (Chrome/Firefox) or video/mp4 (Safari); curl and the
            # tests send no Content-Type. Neither shape is refused here.
            raise HTTPException(415, f"upload the recording as a video blob, not {ctype}")
        data = await req.body()
        if not data:
            raise HTTPException(422, "empty capture upload")
        if len(data) > CAPTURE_MAX_BYTES:
            raise HTTPException(413, "capture too large — keep takes under a "
                                     "few minutes")
        d = captures_dir()
        d.mkdir(parents=True, exist_ok=True)
        base = capture_base(name)
        # Extension is cosmetic — ffmpeg sniffs the actual container.
        src = d / f"{base}.upload"
        src.write_bytes(data)
        try:
            return await asyncio.to_thread(convert_capture, src, base)
        except Exception as e:
            raise HTTPException(500, f"capture conversion failed: {e}")
        finally:
            src.unlink(missing_ok=True)

    @app.get("/captures/{fname}")
    def get_capture(fname: str) -> FileResponse:
        if not CAPTURE_FILE_RE.match(fname):
            raise HTTPException(422, "bad capture filename")
        path = captures_dir() / fname
        if not path.exists():
            raise HTTPException(404, f"no capture named “{fname}”")
        # filename= sets Content-Disposition, so the viewer's ⬇ buttons save
        # straight to the user's downloads with a sensible name.
        return FileResponse(path, filename=fname)

    @app.post("/teach")
    async def teach(req: TeachReq, request: Request) -> dict:
        # WHO is asking. The run records it (owner.json) and only that seat —
        # or the host — can stop it later. A request with no seat (a script,
        # the CLI) still trains; it just is not anyone's to stop from the UI.
        seat = request_seat(request)
        # A knob nothing reads, FIRST and before any state changes: the job
        # constructor also checks, but a ValueError out of there surfaces as a
        # bare 500 and the message — which names the knob the caller meant — is
        # the entire point. Same refusal shape as the env-budget one below, so
        # the panel shows it.
        try:
            unknown_env_keys(dict(getattr(req, "env", None) or {}))
        except ValueError as e:
            return {"matched": False, "message": str(e)}
        # CONCURRENCY, not a single slot. The lab used to refuse any second
        # /teach outright; what it refuses now is a job it has no envs for.
        # One 32-env job measured 463% CPU of this machine's 18 usable cores,
        # so the limit that matters is the env budget, not a count of jobs.
        # Clear out finished jobs and their ducks first: their slots are free
        # and their envs are not in use, so the budget below sees the truth.
        reaped = reap_trainee_ducks(st)
        if reaped:
            st.events.append(f"Cleared {len(reaped)} finished trainee(s)")
        live = st.training_jobs()
        free = env_budget() - st.envs_in_use()
        # MEMORY BEFORE ENVS. The env budget says 32, which is what the CPU can
        # step — but nine trainers already filled this box's RAM, and the tenth
        # was killed by the kernel along with the server. Check the resource
        # that actually runs out first.
        if len(live) >= max_jobs():
            return {"matched": False,
                    "message": f"这台机器最多同时跑 {max_jobs()} 个训练任务"
                               f"（已有 {len(live)} 个，每个约占 {JOB_RAM_MB} MB 内存）。"
                               "先停一个，或者等它训练完。",
                    "busy": True}
        available_mb = psutil.virtual_memory().available // (1024 * 1024)
        if live and available_mb < JOB_RAM_MB + RAM_RESERVE_MB:
            return {"matched": False,
                    "message": f"内存不够再开一个：{len(live)} 个任务在跑，"
                               f"只剩 {available_mb} MB（每个任务约需 {JOB_RAM_MB} MB，"
                               f"再留 {RAM_RESERVE_MB} MB 给服务）。先停一个再开。",
                    "busy": True}
        if live and free < MIN_JOB_ENVS:
            busy = ", ".join(f"“{j.display_title()}”" for j in live)
            return {"matched": False,
                    "message": f"No room to train: {busy} already using "
                               f"{st.envs_in_use()} of {env_budget()} envs. "
                               "Stop one first.",
                    "busy": True}
        # Pick up recipe edits without a server restart: the training
        # subprocess always imports behaviors.py fresh, so reloading here keeps
        # the card/sliders in step with what the run will actually train.
        # Reload the modules behaviors.py DEPENDS on first: reloading only
        # behaviors leaves it calling into a stale `motion`, which crashed
        # every preview duck the moment a clip method was added (the trainer
        # subprocess was fine — it imports everything fresh — so training ran
        # while the scene sat empty).
        # reload_self(), not importlib.reload: the latter re-executes in the
        # LIVE dict, so a clip edit that compiles but raises part-way left the
        # lab holding half of each version with no error anywhere. Same
        # all-or-nothing machinery reload_library uses.
        try:
            motion_mod.reload_self()
        except Exception as e:
            # Same contract as reload_library below: an edit to the clip
            # machinery that raises must report itself rather than 500 the
            # panel with no message in the chat.
            return {"matched": False,
                    "message": f"motion.py didn't load: {e}"}
        # behaviors is a PACKAGE now (one module per trick):
        # reload()ing it would only re-run __init__ and keep every
        # submodule stale — reload_library() re-imports them all in
        # registration order and re-flattens the namespace.
        try:
            behaviors_mod.reload_library()
        except Exception as e:
            # A recipe edit that compiles but raises at import: the library
            # rolled itself back, so say what happened in the chat instead of
            # handing the panel a bare 500.
            return {"matched": False,
                    "message": f"behaviors.py didn't load: {e}"}
        _TRICK_DUCK_CACHE.clear()   # verdicts derive from the reloaded recipes
        # WHICH BODY is being taught. The trainee's own robot wins (it is the
        # duck the panel is watching); otherwise the roster decides, so a lab
        # holding only a G1 offers G1 tasks without anyone selecting anything.
        # Duck recipes name duck joints, duck feet and the 61-obs command
        # slots — they are not portable, so the registry is filtered rather
        # than the trainer being asked to cope.
        # The body guess follows the duck of a job that is actually TRAINING,
        # not the one literally called "trainee" — with several jobs running
        # that duck may belong to someone else's run and would offer the
        # wrong body's tasks.
        live_jobs = st.training_jobs()
        trainee = (st.duck(live_jobs[-1].trainee_id) if live_jobs
                   else st.trainee())
        robots = {getattr(d, "robot", "microduck") for d in st.ducks
                  if not is_trainee(d.id)}
        robot = (getattr(trainee, "robot", None)
                 or (robots.pop() if len(robots) == 1 else "microduck"))
        # The panel's robot switch is an explicit choice and beats the guess
        # — a lab holding a duck AND a G1 could otherwise only ever teach
        # whichever body the trainee happened to be.
        if req.robot:
            if not behaviors_mod.for_robot(req.robot):
                return {"matched": False,
                        "message": f"I don't have any recipes for {req.robot!r} yet."}
            robot = req.robot
        # A clip names its own body. "⚡ train this" on a G1 clip is a G1
        # task whatever the roster is standing on — the job rebuilds the
        # trainee onto the clip's body, as it does for any other task.
        if req.clip:
            try:
                if clip_path(req.clip).exists():
                    robot = clip_robot(req.clip)
            except ValueError:
                pass
        b, title_clip = match_teach_text(req.text, robot)
        if b is None:
            what = ("trick" if robot == "microduck" else f"{robot} task")
            return {"matched": False,
                    "message": f"I don't know that {what} yet. I can teach these — "
                               "new ones need a recipe added to the "
                               "behaviors/ package:",
                    "behaviors": [behaviors_mod.behavior_card(x)
                                  for x in behaviors_mod.for_robot(robot)]}
        # The clip rides MICRODUCK_CLIP into the trainer AND (via stage_env)
        # into the preview envs, where motion.load_clip joins it straight onto
        # clips_dir() — so it gets the same restrictive validation every clip
        # endpoint uses, and must actually exist. Unchecked, "../x" read JSON
        # outside clips/, and a typo'd name reported a healthy job whose
        # workers all died at env construction with FileNotFoundError.
        init_from = None
        if req.initFrom:
            try:
                init_from = resolve_init_from(req.initFrom)
            except ValueError as e:
                return {"matched": False, "message": str(e)}
        # Which clip: the request's, else the one its title names, else — for
        # a fine-tune — the one the run being refined actually trained on.
        # The recipe's default clip is the last resort, never a silent swap
        # away from the motion a finished run was built around.
        clip = req.clip or title_clip or (run_clip(init_from) if init_from else None)
        if not clip and b is imitation_behavior(robot) and not getattr(b, "clip_name", None):
            return {"matched": False,
                    "message": f"“{b.title}” needs a clip to copy — open one in "
                               "the 🎬 animate panel and press ⚡ train this."}
        if clip:
            try:
                if not clip_path(clip).exists():
                    return {"matched": False,
                            "message": f"I don't have a clip named “{clip}” — "
                                       "save it in the 🎬 animate panel first."}
            except ValueError as e:
                return {"matched": False, "message": str(e)}
            # The recipe and the clip must pose the same body: a duck recipe
            # resamples 14 joints and would raise inside every worker on a
            # 29-joint clip, with nothing in the panel saying why.
            body = clip_robot(clip)
            if body != getattr(b, "robot", "microduck"):
                return {"matched": False,
                        "message": f"“{clip}” is a {body} clip and “{b.title}” "
                                   f"trains the {getattr(b, 'robot', 'microduck')} "
                                   "— pick the clip's own body in the 🎬 panel."}
        # startStage: begin the chain partway, warm-started from the newest
        # existing prev-stage run. Refused (with the reason) rather than
        # silently reinterpreted when it can't mean anything — the panel
        # surfaces these messages in the chat log.
        start_stage = req.startStage or 1
        stage_init = None
        # initFrom + startStage = run the CHAIN, warm-started from that brain
        # (initFrom alone keeps its fine-tune meaning: one run at the final
        # stage). This is how a trick inherits a skill it needs but never
        # learns on its own — the backflip could not hold a stand after 1M
        # dedicated steps, while the one-leg and crouch policies hold one for
        # a full episode, and they are checkpoints in the same format.
        chain_from = None
        if req.startStage is not None and init_from is not None:
            chain_from, init_from = init_from, None
        if req.startStage is not None:
            if not b.curriculum:
                return {"matched": False,
                        "message": f"“{b.title}” trains as a single run — "
                                   "there are no stages to start from"}
            if not 1 <= start_stage <= len(b.curriculum):
                return {"matched": False,
                        "message": f"startStage must be between 1 and "
                                   f"{len(b.curriculum)} for “{b.title}”"}
        if chain_from is not None:
            stage_init = chain_from
        elif start_stage > 1:
            try:
                stage_init = resolve_stage_init(b.id, start_stage)
            except ValueError as e:
                return {"matched": False, "message": str(e)}
        # Sticky sliders: no weights in the request means "same as I had it",
        # not "back to defaults" — inherit this behavior's last-used settings
        # (both layers: behavior-level and per-stage). Explicit values
        # (retrain, or a scripted call) win and become the new sticky set —
        # except for a fine-tune, whose base is the run it continues.
        sticky = load_teach_weights()
        prev_sticky = sticky.get(b.id, empty_sticky())
        if init_from is not None:
            # A fine-tune continues THAT run's brain, so its recipe is the
            # base and the request's weights layer over it (per key) — not
            # the sticky set, and not a replacement. Before this the panel's
            # "touched sliders only" dict replaced everything: a run seated
            # from /teach/load with rotation_match at 6.05 was fine-tuned
            # after adding one catalog term, and rotation_match silently
            # dropped back to the recipe's 4.00 with no message.
            weights = {**run_trained_weights(init_from),
                       **(req.weights or {})} or None
        else:
            weights = (req.weights if req.weights is not None
                       else prev_sticky["weights"] or None)
        stage_weights = (req.stageWeights if req.stageWeights is not None
                         else prev_sticky["stageWeights"] or None)
        job_env = teach_env_knobs(req.env)
        # Same "same as I had it" rule for the practice budget — but the first
        # run of a trick now defaults to 100 万步 (the recipes' own 200–300 万
        # made a classroom wait ~1 小时 before anything was worth watching).
        budget = (req.steps if req.steps is not None
                  else prev_sticky["steps"] or DEFAULT_STEP_BUDGET)
        stage_budgets = (req.stageSteps if req.stageSteps is not None
                         else prev_sticky["stageSteps"] or None)
        # TEACH_STEPS_OVERRIDE / TEACH_SNAP_OVERRIDE: testing knobs so probes
        # can run tiny jobs without touching the behavior library's budgets.
        steps = os.environ.get("TEACH_STEPS_OVERRIDE")
        snap = os.environ.get("TEACH_SNAP_OVERRIDE")
        st.job = TrainingJob(
            b.id,
            # What is left of the budget, capped at a full-size job, and
            # divided by the number of seats we assume will want one. FAIR_DIV
            # of 1 keeps the old first-come-takes-all behaviour.
            envs=max(MIN_JOB_ENVS, min(BASE_ENVS, free // FAIR_DIV)),
            trainee_id=next_trainee_slot(st.ducks, st.jobs),  # after the reap
            # Helpers already on the lab pitch in from step one.
            helpers=len(helper_ducks(st.ducks)),
            steps=int(steps) if steps else None,
            snap_steps=int(snap) if snap else None,
            weights=weights,
            init_from=init_from,
            stage_weights=stage_weights,
            start_stage=start_stage,
            stage_init_from=stage_init,
            extra_env={**({"MICRODUCK_CLIP": clip} if clip else {}),
                       **job_env},
            budget=budget,
            stage_budgets=stage_budgets,
            owner=seat,
        )
        snapshot_skipped.clear()   # a new run, a new set of bodies to refuse
        entry = {"weights": st.job.weights,
                 "stageWeights": prev_sticky["stageWeights"],
                 # job.budget is None while TEACH_STEPS_OVERRIDE shrinks the
                 # job — a probe's 1k must never become the user's saved
                 # budget, so the previous choice stands.
                 "steps": st.job.budget or prev_sticky["steps"],
                 "stageSteps": prev_sticky["stageSteps"]}
        if st.job.stages:
            # Only staged jobs own the stage layer — a fine-tune (single run)
            # must not wipe the user's per-stage settings just because the
            # job ignored them.
            entry["stageWeights"] = {str(i): dict(w) for i, w in
                                     sorted(st.job.stage_weights.items())}
            entry["stageSteps"] = {str(i): v for i, v in
                                   sorted(st.job.stage_budgets.items())}
        if entry != prev_sticky:
            sticky[b.id] = entry
            save_teach_weights(sticky)
        live = str(st.job.dir / "live.onnx")
        label = f"🎓 {st.job.display_title()} (untrained)"
        # The trainee previews what training practices: the behavior env with
        # the ACTIVE stage's spawn knobs (see requirement A / _spawn_knob).
        ekw = trainee_env_kwargs(b, st.job.stage_env())
        zero = _zero_infer_for(b.robot)
        # THIS job's duck, not `st.trainee()`. That helper answers the duck
        # literally called "trainee", so a second concurrent job — whose own
        # duck is "trainee2" — reconfigured the FIRST job's window instead:
        # set_robot, rebuild_env and swap_policy all landed on another run's
        # preview, which is how you get one duck showing another job's body
        # and brain while its own run is invisible.
        mine = st.duck(st.job.trainee_id)
        if mine is None:
            st.ducks.append(Duck(st.job.trainee_id, label, zero, seed=97,
                                 onnx_path=live, env_kwargs=ekw, robot=b.robot))
        else:
            mine.set_robot(b.robot)
            mine.rebuild_env(ekw)
            mine.swap_policy(label, zero, onnx_path=live)
        # Helpers are clones of the trainee, so they follow it to the job's
        # BODY exactly as it does — set_robot, rebuild, re-brain. This used
        # to skip every helper unless the job was a duck's ("rebuilding a
        # duck helper into a G1 env would step its 14-action brain in a
        # 29-joint robot"), which is true of a rebuild ALONE; swapping the
        # brain in the same breath is what makes it safe. Skipping left a
        # 61-obs helper on the roster of a 99-obs run — stepping the previous
        # job's ONNX, and first in line for that run's snapshots.
        for h in helper_ducks(st.ducks):
            h.set_robot(b.robot)
            h.rebuild_env(ekw)  # helpers mirror the stage from step one too
            # ...and the BRAIN too, like the trainee above. Rebuilding only
            # the env left every helper stepping the PREVIOUS job's ONNX
            # inside the new behavior's sim (out of distribution — they fall
            # repeatedly beside a correctly-zeroed trainee), and lab-state
            # persisted them pointing at the old run's live.onnx.
            # h.label, not the trainee's: apply_snapshot preserves a helper's
            # label forever, so passing the trainee's would rename every helper
            # to "🎓 <trick> (untrained)" permanently and erase the 🤝 identity
            # that tells them apart in the roster.
            h.swap_policy(h.label, zero, onnx_path=live)
        st.events.append(f"Training started: {b.emoji} {b.title}")
        sp = st.job.stage_payload()
        if sp:  # curriculum chain: name the opening stage right away
            st.events.append(
                f"Training stage {sp['idx']}/{sp['count']} — {sp['label']}")
        save_lab_state(st.ducks)
        return {"matched": True, "job": st.job.payload()}

    @app.get("/teach/status")
    def teach_status() -> dict:
        """Is a job running, and how far along? The AUTHORITATIVE answer.

        The lab owns the trainer subprocess, so it is the only thing that
        knows — `TrainingJob._poll` reads `proc.poll()`. Anything outside had
        no way to ask, so scripts (and agents) fell back to grepping the
        process table, which is unreliable in a way that bites silently: a
        `pgrep -f "microduck_local.train "` matches the very shell running the
        pgrep, and `pgrep -f "Python.*microduck_local"` matches THIS server,
        whose venv path contains the string. Both report "a trainer is
        running" forever, and a wait loop built on either never ends.

        Poll this instead: `running` is the one field a waiter needs.
        """
        def payload(j) -> dict:
            prog = j.progress or {}
            return {
                "behavior": j.behavior.id,
                "title": j.display_title(),
                "runName": j.run_name,
                "stage": j.stage_idx + 1 if j.stages else None,
                "stages": len(j.stages) or None,
                "steps": prog.get("steps"),
                "total": prog.get("total"),
                "status": j.status,
                "envs": j.envs,
                "trainee": j.trainee_id,
                # Same seat fields the WS stream carries (TrainingJob.payload):
                # a REST poller must be able to say "that is U07's run" too.
                "seat": j.owner,
                "seatTag": seat_tag(j.owner),
                "seatColor": seat_color(j.owner),
                # Additive, for the restart guard: the pids this job owns, so a
                # caller reading the process table can say which trainers are
                # the LAB's. Empty for a finished or adopted job. See
                # TrainingJob.owned_pids.
                "pids": j.owned_pids(),
            }

        live = st.training_jobs()
        budget = {"used": st.envs_in_use(), "total": env_budget()}
        j = st.job
        if j is None:
            return {"running": False, "status": "idle", "job": None,
                    "jobs": [], "envBudget": budget}
        # `running` and `job` keep their old single-job meaning — a waiter
        # written against them still works — and `jobs` is every live job,
        # because the lab can now train several at once.
        return {
            "running": bool(live),
            "status": j.status,          # training | done | stopped | failed
            "job": payload(j),
            "jobs": [payload(x) for x in st.jobs],
            "envBudget": budget,
        }

    @app.post("/teach/stop")
    async def teach_stop(req: dict | None = None, request: Request = None) -> dict:
        """Stop training. Every job by default, or one named by `run`.

        Stopping everything is what this did when the lab held a single job,
        and a caller that has not heard of concurrency still means that.
        """
        seat = request_seat(request) if request is not None else None
        want = (req or {}).get("run")
        every = bool((req or {}).get("all"))
        live = st.training_jobs()
        # An UNNAMED stop with several jobs training refuses rather than
        # guessing. It used to mean "stop the one job", and when the lab
        # gained concurrency that silently became "stop everything": the
        # viewer's stop button sends no name, so one click on one card
        # killed all three live runs, one of them another session's work.
        if want is None and not every and len(live) > 1:
            names = ", ".join(f"{j.run_name} (“{j.display_title()}”)"
                              for j in live)
            return {"ok": False, "stopped": [],
                    "message": f"{len(live)} jobs are training: {names}. "
                               'Name one with {"run": ...}, or pass '
                               '{"all": true} to stop every one.'}
        hit = [j for j in st.jobs if want is None or j.run_name == want]
        if want is not None and not hit:
            return {"ok": False, "message": f"no job named {want!r}"}
        # OWNERSHIP: a seat stops its own training, not someone else's. The
        # row's ■ sends the run name, so this is the check that makes two
        # seats sharing a lab safe. Host (0) may stop anything.
        refused = [j for j in hit if job_write_error(j, seat) is not None]
        hit = [j for j in hit if job_write_error(j, seat) is None]
        if refused and not hit:
            return {"ok": False, "stopped": [],
                    "message": job_write_error(refused[0], seat)}
        for j in hit:
            j.stop()
        # RECLAIM THE STAGE NOW. `reap_trainee_ducks` deliberately keeps the
        # newest job's duck so its card can still be inspected — which is right
        # for a run that FINISHED and wrong for one a seat just dismissed: a
        # trainee duck left ticking steps its own MuJoCo env at 50 Hz forever.
        # Measured 2026-12-18: six stopped jobs left six ducks, 2.5 of the
        # box's 4 cores went to them and the classroom dropped to 0.7 fps with
        # a roster that showed nothing training. An explicit stop is the user
        # saying "done", so the ducks and their job entries go with it.
        doomed = {j.trainee_id for j in hit if getattr(j, "trainee_id", None)}
        if doomed:
            st.ducks[:] = [d for d in st.ducks if d.id not in doomed]
            st.jobs = [j for j in st.jobs if j not in hit]
            if st.job in hit:
                st.job = st.jobs[-1] if st.jobs else None
            save_lab_state(st.ducks)
            st.events.append(f"Cleared {len(doomed)} trainee(s) from the stage")
        else:
            reap_trainee_ducks(st)
        if hit:
            st.events.append(
                "Training stopped" if want is None
                else f"Stopped “{hit[0].display_title()}”")
        return {"ok": True, "stopped": [j.run_name for j in hit]}

    @app.post("/teach/clear")
    async def teach_clear() -> dict:
        """Dismiss a FINISHED (or stopped/failed) training card.

        The teach panel's 🗑 cleared only the chat; the finished-run card kept
        coming back because every frame carries the job payload for as long as
        st.job exists ("when I hit the trash can it should clear out the
        spin"). A running job is deliberately NOT cleared — stop it first.
        """
        if st.job is None:
            # Deliberately does NOT sweep trainee/helper ducks here: after a
            # lab restart st.job is always None while restore_ducks has legit-
            # imately brought those ducks back, and 🗑 is always rendered — so
            # purging on this path silently deleted a restored roster. The
            # genuine orphan case (DELETE /runs clearing a seated card) is
            # handled where it happens, in the delete route.
            return {"ok": True, "cleared": False}
        if st.job.status in ("training", "restarting"):
            return {"ok": False, "cleared": False,
                    "message": "still training — stop it first"}
        owned = st.job.owns_preview_ducks
        st.job = None
        if owned:
            # The trainee/helper ducks are this job's artifacts; they go with
            # it. A merely SEATED run (teach/load, which the panel fires on
            # duck selection) owns nothing and leaves the roster alone.
            st.ducks = [d for d in st.ducks
                        if not is_trainee(d.id) and not d.id.startswith("helper")]
            # Persist, like every other roster mutation (assign/spawn/remove).
            save_lab_state(st.ducks)
        st.events.append("Training card cleared")
        return {"ok": True, "cleared": True}

    @app.post("/teach/load")
    async def teach_load(req: LoadRunReq) -> dict:
        """Pull a finished run's recipe up in the teach panel (see LoadRunReq).
        The viewer calls this when a duck running a teach-run policy is
        selected, or a policy chip is dropped on the teach panel."""
        if st.job and st.job.status == "training":
            return {"ok": False,
                    "message": f"Already teaching “{st.job.display_title()}” — "
                               "stop it first."}
        # "run:<name>" / "ckpt:<name>@123k" / bare name → the run dir name.
        name = req.policy.split(":", 1)[-1].split("@", 1)[0]
        # run_dir() is the ONE run-name validator (RUN_NAME_RE), shared with
        # DELETE /runs and the .onnx download — this used to hand-roll a looser
        # check of its own.
        try:
            run = run_dir(name)
        except ValueError:
            run = None
        if run is None or not run.is_dir():
            return {"ok": False,
                    "message": f"{name or req.policy!r} isn't a training run — "
                               "only runs under runs/ have a recipe to refine"}
        if not (run / "behavior.json").exists():
            return {"ok": False,
                    "message": f"{name} predates recipe records "
                               "(no behavior.json) — it can't be loaded"}
        # Same freshness rule as /teach: the card must reflect behaviors.py
        # as it is NOW, since retrain/fine-tune will train under it.
        # reload_self(), not importlib.reload — see the note in POST /teach.
        try:
            motion_mod.reload_self()
        except Exception as e:
            return {"ok": False, "message": f"motion.py didn't load: {e}"}
        # behaviors is a PACKAGE now (one module per trick):
        # reload()ing it would only re-run __init__ and keep every
        # submodule stale — reload_library() re-imports them all in
        # registration order and re-flattens the namespace.
        try:
            behaviors_mod.reload_library()
        except Exception as e:
            return {"ok": False, "message": f"behaviors.py didn't load: {e}"}
        _TRICK_DUCK_CACHE.clear()
        # Carry ownership across the swap: the OUTGOING job may have created
        # the trainee/helpers still on the roster, and seating a different run
        # (which the panel does on mere duck selection) must not orphan them
        # beyond the reach of 🗑.
        inherited = st.job is not None and st.job.owns_preview_ducks
        try:
            st.job = TrainingJob.adopt(name)
            if inherited:
                st.job.owns_preview_ducks = True
        except ValueError as e:
            return {"ok": False, "message": str(e)}
        except OSError:
            # adopt re-reads behavior.json; the run can be deleted between the
            # exists() check above and that read (a 500 before this).
            return {"ok": False,
                    "message": f"{name} disappeared while loading it"}
        st.events.append(
            f"📋 {name} loaded in the teach panel — tweak the recipe, "
            "then fine-tune or retrain")
        return {"ok": True, "job": st.job.payload()}

    @app.post("/teach/weights")
    async def teach_stage_weights(req: StageWeightsReq) -> dict:
        """Live per-stage weight edits. Future stages just record (their
        launch re-reads the map at handoff); a change to the ACTIVE stage's
        merged weights warm-restarts it — scale() with the unchanged helper
        count is exactly that restart (terminate, relaunch --init-from the
        stage's own snapshot, or its inherited warm start before the first
        snapshot lands)."""
        job = st.job
        if job is None or not job.stages:
            return {"ok": False,
                    "message": "no staged training job to set stage weights on"}
        if st.scaling:
            return {"ok": False,
                    "message": "trainer is mid-restart — try again in a moment"}
        changed = job.set_stage_weights(req.stageWeights)
        sticky = load_teach_weights()
        entry = sticky.get(job.behavior.id, empty_sticky())
        entry["weights"] = job.weights
        entry["stageWeights"] = {str(i): dict(w) for i, w in
                                 sorted(job.stage_weights.items())}
        sticky[job.behavior.id] = entry
        save_teach_weights(sticky)
        restarted = False
        if changed and job.status == "training":
            st.scaling = True
            try:
                await asyncio.to_thread(job.scale, job.helpers)
            finally:
                st.scaling = False
            restarted = True
            sp = job.stage_payload()
            st.events.append(
                f"Training stage {sp['idx']} restarted warm with new weights")
        elif job.status == "training":
            st.events.append(
                "Training stage weights recorded — future stages launch with them")
        return {"ok": True, "restarted": restarted, "job": job.payload()}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        # A WebSocket handshake is NOT a CORS request: no preflight is sent,
        # CORSMiddleware never sees it, and same-origin policy does not apply.
        # So the allowlist above bought this socket nothing, while the socket
        # itself takes `assign`, `spawn_duck`, `remove_duck` and `reset` — any
        # page the user happened to be browsing while the lab runs could open
        # ws://127.0.0.1:8788/ws and wipe the roster. Close BEFORE accept()
        # (Starlette turns that into a rejected handshake, not a live socket).
        if not origin_allowed(sock.headers.get("origin")):
            await sock.close(code=1008)   # 1008 = policy violation
            return
        await sock.accept()
        # WHICH SEAT is driving this socket. The page appends `?seat=N`; a
        # socket without one is a script, and it may not make ducks (a duck
        # without an owner is nobody's to remove or count).
        me = seat_of(sock.query_params.get("seat"))
        # 账号互斥：同一个座位同一时间只允许一条活着的连接。别人正以同名账号
        # 登录时，后来的这条直接告诉他 "seat_taken" 然后关掉 —— 不登记进
        # clients，也不占座。
        if me is not None and seat_socket_taken(st, me):
            try:
                await sock.send_text(json.dumps(
                    {"seat_taken": True, "seat": me, "seatTag": seat_tag(me)}))
                await sock.close(code=4009)
            except Exception:
                pass
            return
        st.clients.add(sock)
        st.ws_seen[sock] = time.monotonic()
        cid = sock.query_params.get("cid")
        if cid:
            st.sock_cid[sock] = str(cid)
        if me is not None:
            st.seat_socks[me] = sock
        try:
            while True:
                msg = json.loads(await sock.receive_text())
                st.ws_seen[sock] = time.monotonic()
                if os.environ.get("MICRODUCK_DEBUG_WS"):
                    print(f"[ws seat={me}] {list(msg)[:4]}", flush=True)
                if "cmd" in msg:
                    # vx clamp follows the RUN curriculum ceiling (0.9), not
                    # the walk range (0.4) — the run policy trains to 0.9.
                    st.override = np.clip(np.array(msg["cmd"], np.float32),
                                          [-0.9, -0.3, -1.0], [0.9, 0.3, 1.0])
                    st.override_until = time.monotonic() + OVERRIDE_HOLD_S
                if "reset" in msg:
                    for d in st.ducks:
                        # A duck under the sticks is somebody's hand on it: a
                        # reset would snap it back to its spawn and jerk the
                        # walk out from under them.
                        if d.id in st.remotes:
                            continue
                        d.reset()
                        d.falls = 0
                        d.wins = 0
                if "drive" in msg:
                    dr = msg["drive"] if isinstance(msg["drive"], dict) else {}
                    duck_id = str(dr.get("duck") or "")
                    d = st.duck(duck_id)
                    if d is None:
                        st.events.append(f"drive ignored: no duck {duck_id}")
                    elif dr.get("on") is False:
                        was = st.remotes.pop(duck_id, None)
                        d.drive_end()
                        st.events.append(
                            f"🎮 {seat_tag((was or {}).get('seat')) or '有人'} 放开了 {d.label}")
                    else:
                        why = drive_error(st, duck_id, me)
                        if why:
                            # NOT a room-wide event: being turned down is the
                            # one thing a child does not need the whole class
                            # to see in the feed. Their own page says it.
                            print(f"[lab] drive refused (seat {me}): {why}")
                        else:
                            cur = st.remotes.get(duck_id)
                            if dr.get("on"):
                                # 一个人同时只能握一只鸭子的遥控：接过新的，
                                # 先把上一只交还（否则两只鸭子一起动、两套
                                # 摇杆互相打架，人也说不清是谁在开）。
                                for other_id, other in list(st.remotes.items()):
                                    if other_id == duck_id or other.get("seat") != me:
                                        continue
                                    st.remotes.pop(other_id, None)
                                    od = st.duck(other_id)
                                    if od is not None:
                                        od.drive_end()
                                        st.events.append(
                                            f"🎮 {seat_tag(me) or '脚本'} 先放开了 {od.label}")
                            if cur is None:
                                err = d.drive_begin(place=_slot_place(st, duck_id))
                                if err:
                                    st.events.append(f"drive ignored: {err}")
                                else:
                                    cur = st.remotes[duck_id] = {
                                        "cmd": np.zeros(3, np.float32),
                                        # 摇杆还没动过也算"刚碰过"：写 0.0 会让
                                        # 50 Hz 循环在第一帧就判定"10 秒没人碰"，
                                        # 鸭子刚接手就被收回去（实测：点开始遥控
                                        # 立刻弹"断开了"）。
                                        "until": time.monotonic() + DRIVE_HOLD_S,
                                        "seat": me}
                                    st.events.append(
                                        f"🎮 {seat_tag(me) or '脚本'} 接过了 {d.label}")
                            elif dr.get("on") and cur.get("seat") != me:
                                # TAKEOVER. The last hand wins, and the room is
                                # told: a teacher pulling rank on a student's
                                # duck is the feature, not an accident, but it
                                # has to be visible or the student thinks the
                                # page broke.
                                prev = cur.get("seat")
                                cur["seat"] = me
                                cur["cmd"] = np.zeros(3, np.float32)
                                cur["until"] = time.monotonic() + DRIVE_HOLD_S
                                st.events.append(
                                    f"🎮 {seat_tag(me) or '脚本'} 从 "
                                    f"{seat_tag(prev) or '别人'} 手里接过了 {d.label}")
                            if cur is not None and "cmd" in dr:
                                cur["cmd"] = np.clip(
                                    np.array(dr["cmd"], np.float32),
                                    [-0.8, -0.3, -1.2], [0.8, 0.3, 1.2])
                                cur["until"] = time.monotonic() + DRIVE_HOLD_S
                            if cur is not None and dr.get("play"):
                                # 动作槽（页面上的 1–5）：只有正拿着这只鸭子的人
                                # 能放动作，否则同学正在开、别人按个 1 就把它掀翻。
                                if cur.get("seat") != me:
                                    print(f"[lab] play refused (seat {me}): "
                                          f"{duck_id} is in {cur.get('seat')}'s hands")
                                else:
                                    why = d.play_action(str(dr["play"]))
                                    if why:
                                        st.events.append(f"动作没放上：{why}")
                if "bow" in msg:
                    # 闭环动作的触发键（页面按住 B）。单独一条消息，不走 drive：
                    # drive 是"接管摇杆"，会把这具身体从大脑上摘下来，而磕头
                    # 恰恰需要大脑继续跑，只把姿态指令翻成 1。
                    bw = msg["bow"] if isinstance(msg["bow"], dict) else {}
                    duck_id = str(bw.get("duck") or "")
                    d = st.duck(duck_id)
                    if d is None:
                        st.events.append(f"bow ignored: no duck {duck_id}")
                    elif not getattr(d, "bow_mode", False):
                        # 一只跑走路的鸭子按住 B 不该被"静默忽略"——那正是
                        # 用户报的"没反应"。同一只鸭 10 秒内只提示一次。
                        now_warn = time.monotonic()
                        if now_warn - getattr(d, "bow_warned_at", 0.0) > 10.0:
                            d.bow_warned_at = now_warn
                            st.events.append(
                                f"「{d.label}」现在跑的不是闭环动作（磕头）——"
                                f"先把「磕头（闭环）」拖到它身上，再按住 B")
                    elif bw.get("on"):
                        d.bow_hold_until = time.monotonic() + BOW_HOLD_S
                    else:
                        d.bow_hold_until = 0.0
                if "assign" in msg:
                    a = msg["assign"]
                    why = duck_write_error(st, str(a.get("duck")), me)
                    if why:
                        st.events.append(f"assign ignored: {why}")
                    else:
                        asyncio.create_task(do_assign(
                            str(a.get("duck")), str(a.get("policy")),
                            showcase=bool(a.get("showcase"))))
                if msg.get("spawn_helper"):
                    sh = msg["spawn_helper"]
                    # `true` still means the newest job, which is what a
                    # viewer written before concurrency means by it.
                    _run = sh.get("run") if isinstance(sh, dict) else None
                    asyncio.create_task(do_spawn_helper(
                        str(_run) if _run else None))
                if "remove_duck" in msg:
                    rd = msg["remove_duck"]
                    duck_id = rd.get("duck") if isinstance(rd, dict) else rd
                    why = duck_write_error(st, str(duck_id), me)
                    if why:
                        st.events.append(f"remove_duck ignored: {why}")
                    else:
                        asyncio.create_task(do_remove_duck(str(duck_id)))
                if "spawn_duck" in msg:
                    sd = msg["spawn_duck"]
                    pid = sd.get("policy") if isinstance(sd, dict) else sd
                    sc = bool(sd.get("showcase")) if isinstance(sd, dict) else False
                    # defaults TRUE: a spawn that says nothing about the
                    # handoff keeps the behaviour it has always had.
                    hd = bool(sd.get("handoff", True)) if isinstance(sd, dict) else True
                    sh = float(sd.get("shove", 0.0) or 0.0) if isinstance(sd, dict) else 0.0
                    asyncio.create_task(do_spawn_duck(str(pid) if pid else "",
                                                      showcase=sc, handoff=hd,
                                                      shove=sh, seat=me))
                if "spawn_robot" in msg:
                    sr = msg["spawn_robot"]
                    rid = sr.get("robot") if isinstance(sr, dict) else sr
                    pose = sr.get("pose") if isinstance(sr, dict) else None
                    asyncio.create_task(
                        do_spawn_robot(str(rid) if rid else "",
                                       str(pose) if pose else None, seat=me))
        except WebSocketDisconnect:
            pass
        finally:
            drop_client(st, sock)
            if me is not None and st.seat_socks.get(me) is sock:
                st.seat_socks.pop(me, None)

    async def do_assign(duck_id: str, policy_id: str,
                        showcase: bool = False) -> None:
        started = time.monotonic()
        duck = st.duck(duck_id)
        if duck is None:
            st.events.append(f"assign failed: no duck {duck_id}")
            return
        try:
            infer = await asyncio.to_thread(load_policy_infer, policy_id)
        except Exception as e:
            st.events.append(f"assign failed: {policy_id} ({type(e).__name__})")
            return
        entry = next((p for p in discover_policies() if p["id"] == policy_id), None)
        path = entry["path"] if entry else None
        want_robot = (entry or {}).get("robot") or policy_robot(path)
        if want_robot != duck.robot:
            duck.set_robot(want_robot)
            st.events.append(f"{duck_id} is now a {want_robot}")
        # Showcase = the "whole trick" assign: rehearse spawns across the
        # whole trick arc (final-stage knobs). Quietly a plain assign when
        # the policy has no curriculum behind it — the flag can't mean
        # anything there, and refusing would make the chip feel broken.
        skw = showcase_env_kwargs(path) if showcase else None
        run_name = policy_id.split(":", 1)[-1]
        # ONE POLICY THAT CANNOT BUILD ITS ENV MUST NOT TAKE THE ASSIGN WITH
        # IT. This raise is silent by construction: do_assign runs as its own
        # asyncio task, so nothing awaits it and the exception only ever
        # reached stderr ("Task exception was never retrieved"). Measured
        # 2026-12-16: dragging a just-trained "copy the animation" run onto a
        # duck died here — BehaviorEnv resolved `clip_name` to the imitate
        # recipe's default ("backflip"), which this copy of the repo does not
        # ship — so the drag looked like a dead chip: no toast, no change, the
        # duck kept its old brain. The old brain is the right thing to fall
        # back to, but the reason has to be SAID.
        try:
            if skw is None:
                # What the ROSTER ROW reads: the run's own title when it has
                # one (run_record.py). That column was a list of
                # `teach-…-<hash>-sN` strings, which is where "which one of
                # these is the good one?" started — and the answer was on
                # disk. The identifier is unchanged (`policy_id`), and the
                # event line below still names it, so the log stays greppable.
                label = (entry or {}).get("title") or run_name
                duck.rebuild_env(env_kwargs_for_policy_path(path))
            else:
                label = showcase_label(policy_id, bool(skw.get("spotter")))
                duck.rebuild_env(skw)
        except Exception as e:                    # noqa: BLE001
            traceback.print_exc()
            st.events.append(
                f"assign failed: 「{(entry or {}).get('title') or policy_id}」"
                f"在这个身体上建不起环境（{type(e).__name__}: {e}）"
                f"— 鸭子保持原来的动作")
            return
        duck.showcase = skw is not None
        # Does this policy speak this body? The policy's own CONTRACT when
        # the file (or its run) records one, and the graph's width as the
        # last-ditch check on a file that says nothing — one call now, where
        # this was four copies of a width compare (docs/mars-roadmap.md
        # §6.3). A 99-d G1 brain in a 61-d duck env used to load, run and
        # emit nonsense; two bodies of the SAME width would still have
        # crossed silently, which is what the contract id fixes.
        why = lab_robots.policy_refusal(
            path, duck.robot, getattr(infer, "obs_dim", None),
            int(duck.env.observation_space.shape[0]))
        if why:
            st.events.append(
                f"assign failed: {policy_id} {why} ({duck_id})")
            return
        if duck.mannequin:
            # A brain handed to a reference figure would be a duck that never
            # moves: assigning a policy IS the request to animate this body,
            # so the frozen posture is released here rather than silently
            # winning over the policy on every tick.
            duck.mannequin = None
            duck._m_qpos = None
        duck.swap_policy(label, infer, policy_id=policy_id)
        # 换了脑，触发方式也跟着换：拖上来的若是闭环磕头，它的 twist[0] 现在
        # 是"磕/别磕"，不是前进速度。
        duck.bow_mode = bow_trigger_declared(path)
        duck.bow_hold_until = 0.0
        # 磕头权重只能"磕一会儿"：实测（bow_stand_stability.py, 2026-12-17）
        # 在 cmd=0 下第 16 秒自己低头、第 21 秒趴在地上再也起不来（躯干
        # 0.048 米、重力 z 0）。所以它不能当"默认大脑"用——默认让身体的
        # 站姿/行走大脑（alpha_walking，实测 60 秒躯干 0.116 稳如钉子）托着，
        # 只在按住 B 的那几秒把动作权交给它。见 50 Hz 循环里的 bow 分支。
        duck.bow_infer = infer if duck.bow_mode else None
        ho = handoff_for(path) if skw is not None else None
        duck.handoff_infer, duck.handoff_label = ho if ho else (None, None)
        duck.handoff_fn = handoff_fn_for(path) if ho else None
        duck.handoff_recenter = handoff_recenter_for(path) if ho else None
        duck.handed = False
        took = (time.monotonic() - started) * 1000.0
        st.events.append(f"{duck_id} now runs {label}"
                         + (f" ({run_name})" if label != run_name else "")
                         + (f" — {took/1000:.1f}s" if took > SLOW_REQUEST_MS else ""))
        save_lab_state(st.ducks)

    async def do_spawn_helper(run: str | None = None) -> None:
        err = spawn_helper_error(st, run)
        if err:
            st.events.append(f"spawn_helper ignored: {err}")
            return
        st.scaling = True
        n = next_helper_slot(st.ducks)
        try:
            # The job the click NAMED, not `st.job` — see `spawn_helper_job`.
            job = spawn_helper_job(st, run)
            if job is None:          # raced with that run ending
                st.events.append("helper not spawned: that run just ended")
                return
            # WHICH BODY — the job's, same as the 🎓 trainee's. A helper is a
            # clone of the trainee, and without this it was built as a duck
            # whatever was being taught: for a G1 task `trainee_env_kwargs`
            # returns the env's `task=`, which only `_make_env`'s non-duck
            # branch pops, so MicroduckWalkEnv got an unexpected keyword and
            # raised — inside an asyncio task nobody awaits. The + button did
            # nothing at all and said nothing, which is how it was reported.
            robot = getattr(job.behavior, "robot", "microduck") or "microduck"
            live = job.dir / "live.onnx"
            try:
                infer = await asyncio.to_thread(_onnx_infer, live)
                onnx_path = str(live)
            except Exception:
                # The guard saw model.zip so live.onnx should exist; if a write
                # races us, the helper idles until the next snapshot lands.
                # _zero_infer_for, not _zero_infer: the latter emits 14 floats
                # for every body and a 29-joint env rejects that outright.
                infer, onnx_path = _zero_infer_for(robot), None
            # Same stage-mirrored preview env as the trainee: helpers rehearse
            # the same run, and a helper standing calmly next to a trainee
            # dropped mid-roll reads as "the helpers didn't get the fixes"
            # (it did to the user who spotted exactly that).
            helper = Duck(f"helper{n}", f"🤝 helper {n}", infer,
                          seed=100 + n, onnx_path=onnx_path, robot=robot,
                          env_kwargs=trainee_env_kwargs(
                              job.behavior, job.stage_env()))
            # The same contract check do_assign/do_spawn_duck carry: a
            # mismatch is a message, not an ONNX raise inside the 50 Hz loop
            # — which stops the loop for every duck, not just this one.
            why = lab_robots.policy_refusal(
                onnx_path, robot, getattr(infer, "obs_dim", None),
                int(helper.env.observation_space.shape[0]))
            if why:
                st.events.append(
                    f"helper {n} not spawned: the run's brain {why}")
                return
            st.ducks.append(helper)
            save_lab_state(st.ducks)
            # Visual only — do NOT job.scale(). A warm restart would stall
            # training for seconds and, with ENVS_PER_HELPER=0, would not
            # even change --envs. job.helpers tracks the roster for the HUD.
            job.helpers = len(helper_ducks(st.ducks))
            st.events.append(
                f"helper {n} joined — watching the same brain "
                f"({job.envs} train envs)")
        except Exception as e:
            # LOUD, always. This coroutine runs under create_task with nobody
            # awaiting it, so anything raised here used to vanish: the user
            # pressed + and the lab did nothing and reported nothing.
            st.events.append(f"helper {n} not spawned: {type(e).__name__}: {e}")
        finally:
            st.scaling = False

    async def do_remove_duck(duck_id: str) -> None:
        err = remove_duck_error(st, duck_id)
        if err:
            st.events.append(f"remove_duck ignored: {err}")
            return
        was_helper = duck_id.startswith("helper")
        if not was_helper:
            # Plain roster duck: no trainer involvement, just drop and persist.
            st.ducks.remove(st.duck(duck_id))
            save_lab_state(st.ducks)
            st.events.append(f"{duck_id} left the lab")
            return
        st.ducks.remove(st.duck(duck_id))
        save_lab_state(st.ducks)
        if st.job and st.job.status == "training":
            st.job.helpers = len(helper_ducks(st.ducks))
        st.events.append(f"{duck_id} left the lab")

    async def do_spawn_duck(policy_id: str, showcase: bool = False,
                            handoff: bool = True, shove: float = 0.0,
                            seat: int | None = None) -> None:
        err = spawn_duck_error(st, policy_id, seat)
        if err:
            st.events.append(f"spawn ignored: {err}")
            return
        try:
            infer = await asyncio.to_thread(load_policy_infer, policy_id)
        except Exception as e:
            st.events.append(f"spawn failed: {policy_id} ({type(e).__name__})")
            return
        n = next_duck_slot(st.ducks)
        entry = next((p for p in discover_policies() if p["id"] == policy_id), None)
        path = entry["path"] if entry else None
        # The "whole trick" chip drops on empty floor like any other chip —
        # the spawned duck showcases too (same no-op fallback as do_assign).
        skw = showcase_env_kwargs(path) if showcase else None
        # THE RUN'S OWN TITLE when it has one, exactly as `do_assign` does.
        # This used to be the bare run name, so a stage full of
        # `teach-asimov_getup_…-<hash>` chips said nothing about which was
        # which — and the comment directly below ("two identical-looking
        # Asimovs is how a demo misleads") was written about a stage holding
        # TWO. It now routinely holds three. `describe-run --title` is the
        # repo's answer to exactly this and the spawn path was the one seat
        # that ignored it.
        label = (showcase_label(policy_id, bool(skw.get("spotter")))
                 if skw is not None
                 else ((entry or {}).get("title")
                       or policy_id.split(":", 1)[-1]))
        # `handoff=False` is the CONTROL body: the same env as the showcase
        # beside it, with the hand-over switched off. Until this existed the
        # only way to stage a no-handoff body was to drop showcase mode too,
        # which also rebuilt the env — so the one comparison the handoff
        # needed to justify itself changed two things at once. The label says
        # so, because two identical-looking Asimovs is how a demo misleads.
        if not handoff:
            label = f"{label} — no handoff"
        # WATCH IT RECOVER: shove the robot once it is up, and switch OFF the
        # fall cut so the episode does not end the moment it goes down. Both
        # are needed: without the shove there is nothing to recover from, and
        # with the cut on, `Duck.step` resets on `terminated` so a viewer
        # would see a fresh episode that looks exactly like a recovery.
        if shove > 0.0 and skw is not None:
            duck_shove = float(shove)
            skw["push_bw"] = float(shove)
            skw["fell_cut"] = False
            # A SETTLE WINDOW between shoves, measured in time spent
            # STANDING. The training cadence is 0.8-1.8 s of wall clock, and
            # since a rise takes ~3.4 s the next shove was always overdue by
            # the moment the robot was up — it got hit again instantly, which
            # reads as flailing rather than recovery. The direction stays
            # random; only the timing is made legible.
            skw["push_every"] = PUSH_EVERY_DEMO_S
            # A LONGER EPISODE, or the reset cycle hides the thing on show:
            # at the training horizon of 8 s a shoved body reset about as
            # often as it recovered (10 hand-backs against 15 resets over
            # 110 s), and a reset looks exactly like a recovery on screen.
            # ASSIGN, not setdefault: the recipe already sets
            # `max_episode_s` (8 s, the training horizon), so a setdefault
            # was a silent no-op and the demo still reset every 8 s. `max`
            # so a recipe asking for longer is never shortened.
            skw["max_episode_s"] = max(30.0,
                                       float(skw.get("max_episode_s") or 0.0))
            label = f"{label} — shoved {shove:g}bw"
        # WHICH BODY. Without this a 99-obs G1 brain landed in a 61-obs duck
        # env and the ONNX session raised inside the 50 Hz loop — which is
        # FATAL: the loop stops and the lab streams no frames at all (the
        # viewer goes blank, not "one bad duck").
        robot = (entry or {}).get("robot") or policy_robot(path)
        try:
            duck = Duck(f"d{n}", label, infer, seed=37 + n,
                        policy_id=policy_id, robot=robot,
                        owner=seat,
                        env_kwargs=(skw if skw is not None
                                    else env_kwargs_for_policy_path(path)))
        except Exception as e:                    # noqa: BLE001
            # Same silent-death shape as do_assign: the env build raises inside
            # this task, nothing awaits it, and the chip "does nothing".
            traceback.print_exc()
            st.events.append(
                f"spawn failed: 「{(entry or {}).get('title') or policy_id}」"
                f"建不起环境（{type(e).__name__}: {e}）")
            return
        why = lab_robots.policy_refusal(
            path, robot, getattr(infer, "obs_dim", None),
            int(duck.env.observation_space.shape[0]))
        if why:
            st.events.append(f"spawn failed: {policy_id} {why}")
            return
        duck.showcase = skw is not None
        duck.shove = locals().get("duck_shove", 0.0)
        ho = handoff_for(path) if (skw is not None and handoff) else None
        duck.handoff_infer, duck.handoff_label = ho if ho else (None, None)
        duck.handoff_fn = handoff_fn_for(path) if ho else None
        duck.handoff_recenter = handoff_recenter_for(path) if ho else None
        st.ducks.append(duck)
        # WHOSE DUCK, ON ITS FACE. A stage full of "shake · 摇头" told nobody
        # anything: the classroom reads names, not the policy column. A spawned
        # duck is named after the seat that made it — "07 的 microduck" — and
        # the viewer paints that name in the same colour as the seat badge.
        # Nothing is renamed for a script (seat None): there is no owner to
        # name it after, so the policy title stands.
        if seat is not None:
            duck.label = seat_duck_name(st, seat)
        save_lab_state(st.ducks)
        st.events.append(f"spawned d{n} running {duck.label}")

    # The roster mutations the WebSocket drives, reachable without a socket:
    # the same handlers, so a test exercises what the viewer actually calls
    # (see app.state.lab above).
    async def do_spawn_robot(robot: str, pose: str | None = None,
                             seat: int | None = None) -> None:
        """Put one `robot` on the stage with NO policy — it idles.

        The palette's ＋ for a body that has nothing to assign yet: MARS
        before anyone has trained it, and every Menagerie model. Without it
        the only way onto the stage was a policy chip, so the two bodies most
        worth LOOKING at first were the two that could not be shown at all.

        `pose` makes it a MANNEQUIN instead: the duck in a fixed reference
        posture (趴/躺/站/坐/侧躺) with no brain and no physics, so a trained
        model can be compared against it side by side, and so "get up from
        THIS" can be seen before anything is trained.
        """
        err = spawn_mannequin_error(st, robot, pose) if pose else spawn_robot_error(st, robot)
        if err:
            st.events.append(f"spawn_robot ignored: {err}")
            return
        # OWNED, like every other duck a seat puts on the stage. This path used
        # to build the duck with no `owner`, so the palette's ＋ produced a duck
        # nobody owned — "shared" by the letter of duck_write_error — and the
        # student who had just clicked it could not remove it: only seat 0
        # could. It also spent none of the seat's three, so a class could pile
        # up unremovable ducks without limit.
        if seat is not None and len(seat_ducks(st, seat)) >= DUCKS_PER_SEAT:
            st.events.append(f"spawn_robot ignored: {seat_tag(seat)} 已经有 "
                             f"{DUCKS_PER_SEAT} 只鸭子了（每人两只）")
            return
        n = next_duck_slot(st.ducks)
        label = (f"{lab_robots.robot_title(robot)} · {MANNEQUIN_POSES[pose]['cn']}"
                 if pose else f"{lab_robots.robot_title(robot)}")
        try:
            duck = Duck(f"d{n}", label, _zero_infer_for(robot), seed=37 + n,
                        robot=robot, mannequin=pose, owner=seat)
        except Exception as e:
            # Assets gone, an MJCF that will not compile: LOUD, because this
            # coroutine runs under create_task with nobody awaiting it and a
            # silent raise is a button that does nothing and says nothing.
            st.events.append(
                f"{robot} not spawned: {type(e).__name__}: {e}")
            return
        # Named after its seat, pose kept in the name ("06 的 microduck · 站"):
        # the palette's ＋ is the button people press most, and it was the one
        # that produced a nameless, ownerless duck.
        if seat is not None:
            tail = f" · {MANNEQUIN_POSES[pose]['cn']}" if pose else ""
            # Lowercase "microduck", the way the room says it — the palette's
            # title is "Microduck" and "02 的 Microduck · 站" read like a
            # different animal from "02 的 microduck".
            what = ("microduck" if robot == "microduck"
                    else lab_robots.robot_title(robot))
            duck.label = seat_duck_name(st, seat, what=what, suffix=tail)
        st.ducks.append(duck)
        save_lab_state(st.ducks)
        if pose:
            st.events.append(f"spawned d{n} — {duck.label} "
                             f"(a {lab_robots.robot_noun(robot)} posed "
                             f"{MANNEQUIN_POSES[pose]['en']}, no brain, "
                             "held still as a reference)")
        else:
            st.events.append(f"spawned d{n} — {duck.label} "
                             f"(a {lab_robots.robot_noun(robot)} "
                             "with no brain yet)")

    app.state.do_assign = do_assign
    app.state.do_spawn_duck = do_spawn_duck
    app.state.do_spawn_robot = do_spawn_robot
    app.state.do_spawn_helper = do_spawn_helper

    async def apply_snapshot(job: "TrainingJob | None" = None) -> None:
        job = job or st.job
        if not job:
            return
        # THIS job's own preview duck, plus the helpers. It used to take the
        # newest job and fan its snapshot onto every duck whose id looked
        # like a trainee — so with two jobs training, one run's brain was
        # loaded into the other run's window and a stow trainee would be
        # seen practising the approach policy. The helpers still follow the
        # job that owns them (they are clones of its trainee); with several
        # jobs only the newest has any, because `/teach` re-mirrors them.
        targets = snapshot_targets(st, job)
        if not targets:
            return
        try:
            infer = await asyncio.to_thread(_onnx_infer, job.dir / "live.onnx")
        except Exception:
            return  # snapshot mid-write; the next one will land
        # Overall steps across a curriculum chain — a per-stage counter here
        # would make the trainee's label appear to rewind at each handoff.
        steps, _ = job.overall_progress()
        live = str(job.dir / "live.onnx")
        want_obs = getattr(infer, "obs_dim", None)
        for d in targets:
            # WIDTH FIRST. This fanned the run's brain onto every id starting
            # with "helper" unconditionally; a 99-obs snapshot handed to a
            # 61-obs duck raises inside the 50 Hz loop, which is FATAL — the
            # lab streams nothing and the viewer goes blank with no error
            # anywhere. Helpers follow the job's body now (see /teach), so
            # this should never fire; it costs one compare and it is the
            # difference between one parked duck and a dead lab.
            #
            # `live.onnx` IS stamped with its contract (`export()` writes the
            # metadata props, and the trainer's snapshot goes through the
            # same exporter), so the first rung of `policy_refusal` does the
            # work here and the width is the backstop.
            why = lab_robots.policy_refusal(
                live, d.robot, want_obs,
                int(d.env.observation_space.shape[0]))
            if why:
                if d.id not in snapshot_skipped:
                    # Once per duck per job: this runs at every snapshot, and
                    # a line per snapshot would bury the rest of the chat.
                    snapshot_skipped.add(d.id)
                    st.events.append(
                        f"{d.id} ({d.robot}) is not following this run — "
                        f"the brain {why}")
                continue
            # display_title(), not behavior.title: an imitation run is about a
            # SPECIFIC authored clip, and the launch label already says so —
            # rebuilding from the generic recipe name here quietly renamed the
            # duck back to "Copy the animation" at the first snapshot.
            label = (f"🎓 {job.display_title()} @{steps // 1000}k"
                     if is_trainee(d.id) else d.label)
            d.swap_policy(label, infer, onnx_path=live)
        st.events.append(f"Trainee updated to {steps // 1000}k steps")

    # Driven by the lab loop rather than the socket, but exposed for the same
    # reason: a test has to be able to run the real snapshot fan-out.
    app.state.apply_snapshot = apply_snapshot

    def current_cmd(now: float) -> tuple[np.ndarray, str]:
        if st.override is not None and now < st.override_until:
            return st.override, "manual"
        total = sum(s for s, _ in DEMO_SCRIPT)
        t = st.script_t % total
        for dur, cmd in DEMO_SCRIPT:
            if t < dur:
                return np.array(cmd, np.float32), "auto"
            t -= dur
        return np.zeros(3, np.float32), "auto"

    async def push_frame(sock: WebSocket, payload: str) -> None:
        """Send one frame to one client, off the tick loop's critical path."""
        try:
            await asyncio.wait_for(sock.send_text(payload),
                                   timeout=FRAME_SEND_TIMEOUT_S)
            st.ws_seen[sock] = time.monotonic()
        except Exception:                # dead socket, or five frames behind
            drop_client(st, sock)
        finally:
            st.sending.discard(sock)

    async def lab_loop():
        tick = 0
        next_t = time.monotonic()
        last_regroup = next_t
        while True:
            now = time.monotonic()
            cmd, mode = current_cmd(now)
            st.script_t += 1.0 / TICK_HZ
            if now - last_regroup > EPISODE_RESET_S:
                last_regroup = now
                # Restart the drive SCRIPT with the episode. Its clock was
                # global, so a reset dropped ducks into whatever phase was
                # playing — mid-sprint (spawn already running), mid-stop
                # (stand and shuffle), mid-sidestep (wanders off) — which
                # read as "some bug when it resets". Now every episode tells
                # the same story from the top: walk, turn, sprint, ...
                st.script_t = 0.0
                stopped: list[Duck] = []
                for d in st.ducks:
                    if d.id in st.remotes:   # somebody's hand is on it
                        continue
                    # d.reset() can BUILD the env (`_make_env`: ONNX load, a
                    # behaviour's clip), so it raises exactly like a bad tick
                    # does — and here that raise used to escape the loop and
                    # take the whole lab with it. Same policy as tick(): park
                    # the duck that cannot restart and keep the room alive.
                    try:
                        d.reset()
                    except Exception as e:
                        st.events.append(
                            f"{d.id} 复位失败: {type(e).__name__}: {e}"[:200])
                        print(f"[lab] {d.id} raised in reset(), removing it: {e}")
                        stopped.append(d)
                for d in stopped:
                    if d in st.ducks:
                        st.ducks.remove(d)
                if stopped:
                    save_lab_state(st.ducks)
            training = bool(st.job and st.job.status == "training")
            doomed: list[Duck] = []
            now = time.monotonic()
            duck_slots = len(st.ducks)
            for _slot, d in enumerate(st.ducks):
                remote = st.remotes.get(d.id)
                if remote is not None and now - remote["until"] > DRIVE_LOST_S:
                    # Nobody has touched this pad for ten seconds: the page is
                    # gone, not thinking. Hand the duck back so the room sees
                    # it live again and a `reset` can reach it.
                    st.remotes.pop(d.id, None)
                    d.drive_end()
                    st.events.append(
                        f"🎮 {seat_tag(remote.get('seat')) or '有人'} 断开了，"
                        f"{d.label} 回自己的大脑")
                    remote = None
                if remote is not None:
                    # 遥控: no brain this tick, no reward, no episode — the base
                    # is driven at the commanded velocity and the gait follows
                    # it (see Duck.drive_step). A released stick (no refresh
                    # for DRIVE_HOLD_S) keeps the duck under control but
                    # standing, so it cannot wander off the moment a key is let
                    # go; only `{"drive": {on: false}}` hands it back.
                    stick = remote["cmd"] if now < remote["until"] else None
                    if os.environ.get("MICRODUCK_DEBUG_DRIVE") and tick % 25 == 0:
                        print(f"[drive] t={tick} clients={len(st.clients)} seat={remote.get('seat')} "
                              f"stick={None if stick is None else np.round(stick,2)} "
                              f"twist={np.round(d.env.twist_cmd,2)} step={d.env.step_count}", flush=True)
                    try:
                        d.drive_step(stick if stick is not None
                                     else np.zeros(3, np.float32))
                    except Exception as e:
                        st.remotes.pop(d.id, None)
                        st.events.append(
                            f"{d.id} 遥控停了: {type(e).__name__}: {e}"[:200])
                        print(f"[lab] {d.id} raised in drive_step, released: {e}")
                    continue
                # Trick policies (trainee/helpers, and anything assigned from a
                # teach-* run) trained on zero twist commands — drive commands
                # are out-of-distribution noise to them and cause the "why does
                # this trick policy keep falling in the lab" report.
                # Zero commands are right for TRICKS (they trained on zero
                # twist) but wrong for locomotion behaviors (forward_cmd set):
                # zeroing those commanded the run trainee to STAND in the
                # preview while the real trainer practiced running — the exact
                # viewer-vs-reality split the user kept catching.
                b = getattr(d.env, "behavior", None)
                locomotion = bool(getattr(b, "forward_cmd", 0.0))
                if getattr(d, "bow_mode", False):
                    # CLOSED-LOOP BOW，两个大脑一具身体：
                    #   · 平时：身体交给站姿/行走大脑（alpha_walking），站得稳、
                    #     W/A/S/D 照常是前进——不是"按住 W 一边磕一边走出画面"。
                    #   · 按住 B：动作权交给磕头权重，cmd=1 让它低头→贴地→抬起；
                    #     松手立刻把动作权还回去（BOW_HOLD_S 只是掉线保护）。
                    # 为什么必须两个大脑：磕头权重在 cmd=0 下第 16 秒会自己低头、
                    # 第 21 秒趴地不起（bow_stand_stability.py 实测），单独用它在
                    # 教室里就是"进来一只四脚朝天的鸭子"。
                    now_b = time.monotonic()
                    live = now_b < getattr(d, "bow_hold_until", 0.0)
                    if live and not getattr(d, "bow_since", 0.0):
                        d.bow_since = now_b
                    if live and now_b - getattr(d, "bow_since", now_b) > BOW_MAX_S:
                        # 一次别磕太久：超过 BOW_MAX_S 就自己停，姿势一定还在
                        # 能站回来的范围里；想再磕就再按一次 B。
                        d.bow_hold_until = 0.0
                        d.bow_since = 0.0
                        live = False
                        st.events.append(
                            f"「{d.label}」磕够了——再按住 B 可以再磕一下"
                            if d.label else "磕够了——再按住 B 可以再磕一下")
                    bow_brain = getattr(d, "bow_infer", None)
                    stance = stance_infer()
                    if live and bow_brain is not None:
                        if d.infer is not bow_brain:
                            d.infer = bow_brain
                        tw = getattr(d.env, "twist_cmd", None)
                        if tw is not None:
                            # 每一帧都重写：env 每 5 秒会自己 resample 一次指令。
                            tw[:] = (1.0, 0.0, 0.0)
                    else:
                        if not live:
                            d.bow_since = 0.0
                        if stance is not None and d.infer is not stance:
                            d.infer = stance
                        # 磕头鸭子的"平时"就是普通走路鸭子：**人**按 W/A/S/D
                        # 它照收，但机房的 DEMO_SCRIPT（无人时自动演示走路）
                        # 不推它 —— 实测无人半小时它顺着演示脚本走到 4.6 米外，
                        # 老师一进来看到的是空舞台（"登入进来无法渲染出任何鸭子"）。
                        d.set_cmd((cmd if mode == "manual"
                                   else np.zeros(3, np.float32))
                                  if stance is not None
                                  else np.zeros(3, np.float32))
                else:
                    d.set_cmd(cmd if (locomotion or not is_trick_duck(d))
                              else np.zeros(3, np.float32))
                # Helpers are visual clones. While a trainer is running they
                # step at 25 Hz (every other 50 Hz tick) so the lab's BAM
                # loop gives those cores back to the 16 training workers.
                # Broadcast is already 25 Hz, so the viewer sees every pose.
                if (training and d.id.startswith("helper")
                        and (tick & 1)):
                    continue
                # 扩容后真正的瓶颈不是核数，是这一轮 **同步** 的 tick：d.tick() 里每只
                # 鸭子在 lab 自己的线程上跑 ONNX 推理 + MuJoCo 步进，再拼 pose/ghosts/
                # JSON（几乎全是 Python，受 GIL 限制）。鸭子多于 4 只时按序号错峰：
                # 每 tick 只步进一半，每只仍是 25 Hz（广播本来就是 25 Hz），单轮同步
                # 耗时减半，循环能一直跑下去。
                if duck_slots > 4 and ((tick + _slot) & 1):
                    continue
                try:
                    d.tick()
                except Exception as e:
                    # ONE duck must never take the lab down. A brain whose
                    # observation width does not match its body raises here
                    # (ONNX: "Got: 61 Expected: 99"), and before this the
                    # exception propagated out of the 50 Hz loop: the loop
                    # stopped, the socket went quiet and the viewer showed an
                    # empty stage with no explanation anywhere. Park the duck
                    # instead and say so.
                    st.events.append(
                        f"{d.id} stopped: {type(e).__name__}: {e}"[:200])
                    print(f"[lab] {d.id} raised in tick(), removing it: {e}")
                    doomed.append(d)
            for d in doomed:
                if d in st.ducks:
                    st.ducks.remove(d)
                    if d._arena is not None:
                        try:
                            d._arena.leave(d.id)
                        except Exception:
                            pass
                        d._arena = None
                        d._arena_slot = None
            if doomed:
                save_lab_state(st.ducks)
                doomed.clear()
            # 一场一步：所有进入遥控模式的鸭子都在同一个模型里，这一步只算一次，
            # 撞不撞得上由 MuJoCo 自己决定。单鸭的 d.tick() 一点没变。
            if ARENA is not None and ARENA.occupants():
                try:
                    ARENA.step()
                except Exception as e:
                    print(f"[arena] step 出错，全部退回单鸭仿真：{e}")
                    for d in st.ducks:
                        if d._arena is not None:
                            d._arena = None
                            d._arena_slot = None
                    st.events.append(f"竞技场停了，鸭子各走各的: {e}"[:160])
            tick += 1
            if tick % 50 == 0:  # ~1 Hz: training poll + system stats
                # EVERY job, not just the newest. `TrainingJob.poll()` is
                # what launches a chain's next stage, so polling only
                # `st.job` left every other job stranded the moment its
                # current stage finished: a stow chain sat at "training"
                # with no trainer alive, stage 1 complete and stage 2 never
                # started, because a later job had taken over `st.job`.
                # EVERY job's snapshot goes to ITS OWN duck: gating this on
                # `j is st.job` meant a second job's preview never updated at
                # all, and the snapshot it did get belonged to another run.
                poll_all(st, on_snapshot=lambda j: asyncio.create_task(
                    apply_snapshot(j)))
                # The stats strip reports ONE job's steps/s, and it has to be
                # one that is actually TRAINING. Reporting the newest said
                # "train ✔ done" while another job was mid-chain — a user
                # reasonably read that as nothing running and asked whether
                # training was broken. Prefer a live job; fall back to the
                # newest so a finished run still shows its result.
                live = st.training_jobs()
                st.stats = stats.sample(live[0] if live else st.job)
            # 25 Hz idle, 12.5 Hz while a job trains: a training frame carries
            # the job payload (~5 KB) on top of the ducks, and sixteen seats at
            # 25 Hz turned that into 32 Mbps — more than the classroom relay's
            # link. The animation is a duck standing or walking; halving the
            # frame rate costs nothing visible and halves the bill.
            send_every = SEND_EVERY * (2 if st.training_jobs() else 1)
            if tick % send_every == 0 and st.clients:
                # Stage layout, once per frame — every slot pitched by its own
                # robot. The viewer draws what this says and only falls back to
                # its own duck-pitched grid for a server that predates it.
                slots = lab_slot_offsets(
                    [getattr(d, "robot", "microduck") for d in st.ducks])
                frame = json.dumps({
                    "cmd": [round(float(v), 3) for v in cmd],
                    "mode": mode,
                    "stats": st.stats,
                    # `training` stays the NEWEST job, so a viewer written
                    # when the lab held one keeps working unchanged;
                    # `trainings` is every live job, for one that knows the
                    # lab can now train several at once.
                    "training": st.job.payload() if st.job else None,
                    "trainings": [j.payload() for j in st.jobs],
                    # A spawn/remove scale is in flight. GLOBAL, because
                    # `remove_duck_error`'s helper guard is global: without
                    # it the viewer had to guess from the newest job's own
                    # `restarting`, and disabled a helper's ✕ because some
                    # OTHER job was restarting.
                    "scaling": st.scaling,
                    "events": list(st.events)[-5:],
                    "ducks": [{
                        "id": d.id,
                        "name": d.label,
                        # WHOSE it is. `seat` is the number (null for the
                        # shipped roster); the tag and colour are resolved
                        # here so thirteen viewers agree on who is who
                        # without duplicating the palette in the frontend.
                        "seat": getattr(d, "owner", None),
                        "seatTag": seat_tag(getattr(d, "owner", None)),
                        "seatColor": seat_color(getattr(d, "owner", None)),
                        # WHOSE HAND IS ON THE STICKS — the seat number driving
                        # this duck right now, or null. Every viewer sees it, so
                        # a classroom knows 老师2 is walking 学生5's duck, and the
                        # owner's own pad says "被 老师2 接管了" instead of just
                        # not responding.
                        "drive": (st.remotes.get(d.id) or {}).get("seat"),
                        "driveTag": seat_tag((st.remotes.get(d.id) or {}).get("seat")),
                        # Where this slot stands on the floor, MuJoCo XY m.
                        # A duck in the shared arena already lives in ONE
                        # coordinate system with the others, so it is drawn at
                        # its own pose and must NOT be shifted again.
                        "offset": ([0.0, 0.0] if d._arena is not None
                                   else [round(v, 4) for v in slots[i]]),
                        # Which body the viewer should draw for this row
                        # (any registry id); the meshes come from
                        # GET /scene?robot=<id>.
                        "robot": getattr(d, "robot", "microduck"),
                        # Brain provenance ("run:<name>", "ckpt:…", "pollen:…",
                        # or null) — lets the viewer load a selected duck's
                        # run into the teach panel (POST /teach/load).
                        "policy": d.policy_id,
                        "falls": ((d._arena.drives(d.id).falls
                                   if d._arena.drives(d.id) is not None else 0)
                                  if d._arena is not None else d.falls),
                        "wins": d.wins,
                        # `steers()` FIRST: a trick policy is one a duck
                        # ignores commands on, but an arm env and a
                        # kinematic idle have no command channel at all, so
                        # the honest answer for them is the same "no" for a
                        # different reason — and asking the id instead of the
                        # env is what would put `twist_cmd` on a MARS.
                        # …and a MANNEQUIN takes no command either: it is a
                        # reference figure held still, so a speed box on its
                        # row would be a control that cannot do anything.
                        "steerable": (bool(d.steers()) and not is_trick_duck(d)
                                      and not getattr(d, "mannequin", None)),
                        "step": d.env.step_count,
                        "rew": round(d.reward_ema, 2),
                        "speed": d.forward_speed(),
                        # What the duck is being ASKED for, to read the
                        # achieved figure against — both our policies and
                        # shipped alpha_walking deliver about HALF their
                        # command, which is the most informative thing on
                        # the row. None for trick ducks: they run a pinned-
                        # zero twist, so "0.00 asked for" under a backflip
                        # is noise, not information.
                        "cmdSpeed": (round(float(d.env.twist_cmd[0]), 3)
                                     if d.steers() and not is_trick_duck(d)
                                     and not getattr(d, "mannequin", None)
                                     else None),
                        # 遥控时正在放的动作槽（policy id），不做动作时 null ——
                        # 页面上 1–5 的按钮据此高亮"正在做"。
                        "act": (d.acting() if getattr(d, "_physics_drive", False)
                                else None),
                        "spawn": getattr(d.env, "last_spawn", None),
                        # A reference figure, not a policy: the pose id it is
                        # held in (null for every ordinary duck). The stage can
                        # then say WHY this duck never moves and never falls,
                        # and the roster can show it as a sample.
                        "pose": getattr(d, "mannequin", None),
                        # WHICH ACTUATOR this body's physics is running, so
                        # the stage says what it is showing instead of the
                        # roster row's label being the only claim. It is on
                        # the frame because the one time these disagreed —
                        # `Duck._make_env` forcing "xml" over a palette
                        # entry's "dc" — nothing on the stage could have
                        # revealed it. "dc" is the published speed-torque
                        # envelope; "xml" is the flat per-group clamp.
                        "actuator": getattr(d.env, "actuator_model", None),
                        "assist": bool(getattr(d.env, "spotter_active", False)),
                        # THE SHOVE, so a viewer can SEE why the robot went
                        # down instead of inferring it. Read off
                        # `xfrc_applied` rather than kept in a parallel copy:
                        # that array IS what MuJoCo integrates, so the arrow
                        # cannot drift from the force, and a push applied by
                        # any other route (a world scenario, a future knob)
                        # draws itself for free. Horizontal row only —
                        # `[trunk, 2]` is the demo assist's channel and
                        # belongs to the "spotting" chip, not to this.
                        "push": _push_payload(d),
                        "handed": bool(getattr(d, "handed", False)),
                        "handoff": getattr(d, "handoff_label", None),
                        # Task objects that live in the env, not the
                        # physics: the find_ball ball as [x, y, z, r] so
                        # the viewer can draw what the duck is looking for.
                        # An env may answer for its OWN object: a MOSS
                        # trainee is practising on a can, not a ball, and the
                        # viewer's field is the same either way ([x, y, z, r]
                        # in the trainee's world frame). Asked of the env
                        # rather than branched on the body here, so a fifth
                        # robot's object needs no edit in this file.
                        "ball": (d.env.marker_payload()
                                 if hasattr(d.env, "marker_payload")
                                 else behaviors_mod.ball_marker_payload(d.env)),
                        # ...and WHERE THE POLICY THINKS IT IS, as
                        # [x, y, z, conf, seen] — the four head slots' own
                        # belief, so the lab draws truth and belief together
                        # while the thing is still training. A sensed recipe
                        # acts on the belief and never on the ball, and the
                        # gap between them is the only thing that explains a
                        # policy walking confidently at nothing. None for a
                        # recipe with no such slots (the blind kicks, every
                        # trick), which is the honest answer rather than a
                        # ghost sitting on the truth.
                        "ballGhost": (d.env.ghost_payload()
                                      if hasattr(d.env, "ghost_payload")
                                      else behaviors_mod.ball_ghost_payload(d.env)),
                        # ...and THE LONG GOAL: where the ball is being
                        # taken — [x, y, z, reach radius, targets reached so
                        # far]. Without it the page shows a duck pushing a
                        # ball at nothing, which is exactly what a DIRECTION
                        # command looks like when it has no destination. The
                        # count is the task's real score: outcomes reached,
                        # not a ratio of distances.
                        # EVERY belief this body wants drawn, self-describing
                        # (behaviors/ball.ghosts_payload). `ballGhost` above
                        # is the single-object form and stays for one release
                        # so nothing breaks mid-refactor; this is what a page
                        # should read. A scene now holds a duck on a ball AND
                        # a MOSS on a can, and one robot may track several
                        # things at once — a tidy brain has a toy and a
                        # basket, a pitch has a ball and four posts.
                        "ghosts": behaviors_mod.ghosts_payload(d.env),
                        "dribbleTarget": behaviors_mod.dribble_target_payload(d.env),
                        "bodies": d.pose_payload(),
                    } for i, d in enumerate(st.ducks)],
                })
                st.events.clear()  # one-shot toasts: deliver once, then drop
                # NEVER AWAIT A CLIENT IN THIS LOOP. The send used to be inline
                # and unconditional, which made the slowest last mile in the
                # room the pace of the whole class: `await c.send_text()`
                # blocks on TCP backpressure, so one student on a trans-Pacific
                # link froze every other seat until their buffer drained — and
                # the loop then sprinted to catch up, which is the "it moved
                # twenty seconds later" report. Frames are latest-wins state,
                # so a client that cannot keep up misses intermediate ones and
                # the next frame it takes is current.
                #
                # The list snapshot still matters for the other reason it was
                # written: a browser connecting or dropping mutates st.clients,
                # and iterating the live set killed lab_loop outright.
                for c in list(st.clients):
                    if c in st.sending:      # previous frame still draining
                        continue
                    st.sending.add(c)
                    asyncio.create_task(push_frame(c, frame))
            next_t += 1.0 / TICK_HZ
            # 落后超过一整帧就丢掉欠账、从现在重新起算。原来只有 sleep(max(0, ...))：
            # 某轮一旦超时，next_t 就永远落在 now 之后，sleep 变成 0 —— 空转追帧，
            # CPU 打满而画面更慢，任务停了也停不下来。帧是最新一帧覆盖的状态量，
            # 丢帧不丢信息。
            _now_t = time.monotonic()
            if next_t < _now_t - 1.0 / TICK_HZ:
                next_t = _now_t
            await asyncio.sleep(max(0.0, next_t - time.monotonic()))

    # ---------------------------------------------------------------- the page
    # THE LAB SERVES ITS OWN PAGE. The viewer is a static export; it used to be
    # handed out by the training studio (8094 /lab, with /labapi proxied here),
    # which made the classroom depend on a second server that the lab's own
    # training never needed — a class could not start because an unrelated
    # workbench was down. One port now: page + API + trainer, all here.
    #
    # `/labapi/...` stays working as an ALIAS of `/...`: the exported page asks
    # for exactly that when its path starts with /lab (it was written for the
    # studio's proxy), and the studio, if it is running, proxies to the bare
    # paths. Both keep working without a rebuild.
    web = Path(os.environ.get("DUCK_LAB_WEB")
               or Path(__file__).resolve().parents[3] / "duck-viewer" / "out")
    if (web / "index.html").exists():
        app.mount("/lab", StaticFiles(directory=str(web), html=True),
                  name="lab-web")

        @app.get("/", include_in_schema=False)
        def _root() -> RedirectResponse:
            return RedirectResponse("/lab/")
    else:
        print(f"[lab] no viewer build at {web} — serving the API only "
              "(npm run build in duck-viewer, or set DUCK_LAB_WEB)")

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("policies", nargs="*", help="run dirs and/or .onnx paths")
    ap.add_argument("--checkpoints", default=None,
                    help="run dir: add one duck per training checkpoint")
    ap.add_argument("--port", type=int, default=DEFAULT_LAB_PORT)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address; 0.0.0.0 for a classroom LAN (the page "
                         "is served by the lab itself at http://<ip>:<port>/lab/)")
    ap.add_argument("--world", default=None, metavar="SCENARIO",
                    help="preload a /sim world (a built-in or scenarios/<name>.json); "
                         "with --world the roster may be empty")
    ap.add_argument("--fresh", action="store_true",
                    help="delete lab-state.json and seed the roster from the "
                         "CLI args instead of restoring it")
    ap.add_argument("--idle-exit", type=float, default=None, metavar="MIN",
                    help="exit after MIN minutes with no viewer on /lab or /sim "
                         f"and no training (0 = never). Default: never on "
                         f"{DEFAULT_LAB_PORT}, {SCRATCH_IDLE_EXIT_MIN:g} on any "
                         "other port, so a scratch lab cannot outlive its session")
    args = ap.parse_args()

    scratch = scratch_state_path(args.port)
    if scratch is not None:
        os.environ["LAB_STATE_PATH"] = str(scratch)
        print(f"[lab] scratch port {args.port}: roster file {scratch.name} "
              "(the main lab's lab-state.json is not touched)")
    idle_min = idle_exit_minutes(args.port, args.idle_exit)
    if idle_min > 0:
        print(f"[lab] exits after {idle_min:g} min with no viewer and no "
              "training (--idle-exit 0 to keep it up)")

    state_path = lab_state_path()
    if args.fresh:
        state_path.unlink(missing_ok=True)
    ducks: list[Duck] = []
    if state_path.exists():
        ducks = restore_ducks(state_path)
        if ducks:
            print(f"[lab] restored {len(ducks)} ducks from {state_path} "
                  "(CLI duck args ignored — --fresh to reseed)")
    if not ducks:
        ducks = build_ducks(args)
    print(f"[lab] {len(ducks)} ducks: {', '.join(d.label for d in ducks)}")

    import uvicorn
    app = make_app(ducks, idle_exit_s=60.0 * idle_min)
    if args.world:
        app.state.world.preload(args.world)
    print(f"[lab] page: http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}"
          f":{args.port}/lab/   (page + API on one port; /labapi is an alias)",
          flush=True)
    # Bound to 0.0.0.0 the page above is only the teacher's own shortcut; the
    # address students need is this machine's LAN IP, and guessing it wrong is
    # the #1 "打不开 / Failed to fetch" call. Print it.
    if args.host in ("0.0.0.0", "::"):
        try:
            import socket
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(("8.8.8.8", 80))     # routing lookup only, no packet
                lan = s.getsockname()[0]
            finally:
                s.close()
        except OSError:
            lan = ""
        if lan and not lan.startswith(("127.", "169.254.")):
            print(f"[lab] class: http://{lan}:{args.port}/lab/   "
                  "(学生打开这个；两台机器要在同一个局域网)", flush=True)
    # A loopback-only bind on the classroom port looks exactly like a working
    # lab from this machine while every student's http://<ip>:8788 is refused —
    # and, worse, an already-open tab on http://<ip>:8788 keeps rendering the
    # last frames it had and then fails every NEW request with the browser's
    # bare "Failed to fetch" (the ✨ AI 编排 panel says 连不上 AI, which reads
    # like a DeepSeek/key problem and is not). Say it out loud at startup.
    if args.host in ("127.0.0.1", "localhost", "::1") and args.port == DEFAULT_LAB_PORT:
        print("[lab] ⚠ 只听本机（--host 127.0.0.1）：学生用 http://<本机IP>:8788/lab/ "
              "打不开，页面里的请求会报 Failed to fetch。要开教室，用\n"
              "      scripts\\win\\start-lab.ps1（默认 --host 0.0.0.0），"
              "或加 --host 0.0.0.0", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
