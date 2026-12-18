"""Headless MuJoCo session for the editor: real physics, no policy required.

Runs inside the training venv (needs `mujoco`), listens on 127.0.0.1:8095 and is
proxied by the studio under /api/sim/*. State is a single shared session, which
matches the single-operator model of the studio.
"""
import argparse
import os
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mujoco
import numpy as np

JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll",
          "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]

SEATED = {"left_hip_roll": 0.0, "left_hip_pitch": -0.4079, "left_knee": 1.35, "left_ankle": 0.0,
          "right_hip_roll": 0.0, "right_hip_pitch": 0.4079, "right_knee": -1.35, "right_ankle": 0.0}


class Session:
    def __init__(self, xml_path):
        self.lock = threading.Lock()
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        if self.root < 0:
            self.root = 1
        self.joint_qpos = {}
        self.joint_dof = {}
        self.actuators = {}
        for name in JOINTS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self.joint_qpos[name] = int(self.model.jnt_qposadr[jid])
                self.joint_dof[name] = int(self.model.jnt_dofadr[jid])
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid >= 0:
                self.actuators[name] = int(aid)
        self.base_friction = self.model.geom_friction.copy()
        self.reset("standing")

    def reset(self, pose="standing"):
        with self.lock:
            mujoco.mj_resetData(self.model, self.data)
            for name, addr in self.joint_qpos.items():
                self.data.qpos[addr] = SEATED.get(name, 0.0) if pose == "seated" else 0.0
            if pose in ("prone", "supine"):
                height = 0.075 if pose == "prone" else 0.048
                self.data.qpos[0:3] = [0.0, 0.0, height]
                angle = math.pi / 2 if pose == "prone" else -math.pi / 2
                self.data.qpos[3:7] = [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]
            else:
                self.data.qpos[0:3] = [0.0, 0.0, 0.12]
                self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            for name, aid in self.actuators.items():
                self.data.ctrl[aid] = SEATED.get(name, 0.0) if pose == "seated" else 0.0
            mujoco.mj_forward(self.model, self.data)
            return self.state()

    def scene(self, payload):
        with self.lock:
            if "gravity_z" in payload:
                value = float(payload["gravity_z"])
                self.model.opt.gravity[2] = max(-30.0, min(0.0, value))
            if "friction" in payload:
                scale = max(0.1, min(4.0, float(payload["friction"])))
                self.model.geom_friction[:] = self.base_friction * scale
            mujoco.mj_forward(self.model, self.data)
            return {"gravity": [float(v) for v in self.model.opt.gravity]}

    def targets(self, joints):
        with self.lock:
            applied = {}
            for name, value in joints.items():
                aid = self.actuators.get(name)
                if aid is None:
                    continue
                number = max(-2.6, min(2.6, float(value)))
                self.data.ctrl[aid] = number
                applied[name] = number
            return applied

    def step(self, steps=30):
        with self.lock:
            count = max(1, min(600, int(steps)))
            for _ in range(count):
                mujoco.mj_step(self.model, self.data)
            return self.state()

    def state(self):
        qpos = {name: float(self.data.qpos[addr]) for name, addr in self.joint_qpos.items()}
        rot = self.data.xmat[self.root].reshape(3, 3)
        gravity = rot.T @ np.array([0.0, 0.0, -1.0])
        com = self.data.subtree_com[self.root]
        return {
            "joints": qpos,
            "trunk": {"position": [float(v) for v in self.data.xpos[self.root]],
                      "quaternion": [float(v) for v in self.data.xquat[self.root]]},
            "gravity_body": [float(v) for v in gravity],
            "tilt_deg": float(math.degrees(math.acos(max(-1.0, min(1.0, -gravity[2]))))),
            "com": [float(v) for v in com],
            "contacts": int(self.data.ncon),
            "time": float(self.data.time),
            "gravity": [float(v) for v in self.model.opt.gravity],
        }


class Handler(BaseHTTPRequestHandler):
    session = None

    def log_message(self, *args):
        pass

    def _reply(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _payload(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return None

    def do_GET(self):
        if self.path == "/state":
            return self._reply(200, {"state": self.session.state()})
        if self.path == "/health":
            return self._reply(200, {"ok": True, "joints": len(self.session.joint_qpos),
                                     "actuators": len(self.session.actuators)})
        self._reply(404, {"error": "not found"})

    def do_POST(self):
        payload = self._payload()
        if payload is None:
            return self._reply(400, {"error": "invalid json"})
        try:
            if self.path == "/reset":
                return self._reply(200, {"state": self.session.reset(payload.get("pose", "standing"))})
            if self.path == "/scene":
                return self._reply(200, {"scene": self.session.scene(payload), "state": self.session.state()})
            if self.path == "/targets":
                applied = self.session.targets(payload.get("joints") or {})
                state = self.session.step(payload.get("steps", 30))
                return self._reply(200, {"applied": applied, "state": state})
            if self.path == "/step":
                return self._reply(200, {"state": self.session.step(payload.get("steps", 10))})
        except (TypeError, ValueError) as exc:
            return self._reply(400, {"error": str(exc)})
        self._reply(404, {"error": "not found"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    default_scene = Path(os.environ.get(
        "STUDIO_SIM_SCENE",
        Path(__file__).resolve().parents[2] / "training" / "src" / "mjlab_microduck"
        / "robot" / "microduck" / "scene_backlash.xml"))
    parser.add_argument("--xml", default=str(default_scene))
    args = parser.parse_args()
    Handler.session = Session(Path(args.xml))
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"sim session ready on {args.host}:{args.port} ({len(Handler.session.actuators)} actuators)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()