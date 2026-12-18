"""多鸭竞技场：**一个** MjModel 里放 N 只鸭子，真解鸭子之间的接触。

为什么要有这个文件：lab 里每只鸭子各有自己的 `MjModel/MjData`，舞台上的
`offset` 只是渲染偏移 —— 两只鸭子视觉上叠在一起也没有任何接触，8 个人同时
遥控就是 8 个互不相干的单鸭仿真。想把"撞鸭子"做成真的，物理上只有一个正确
做法：把 N 只鸭子放进同一个模型，让 MuJoCo 去解 dof-dof 接触。

实现方式（不重训任何策略）：

1. `build_arena_xml()` 把 `robot_walk.xml` 里的鸭子子树复制 N 份写进一个
   场景：每份的名字加 `_k` 后缀（body / joint / geom / site），传感器
   （`imu_ang_vel_k` 等）和执行器（`joint="left_hip_pitch_k"`）同步复制。
   网格/材质按名字共享，所以内存不会变成 N 倍。
2. 每只鸭子仍是 `freejoint` + 14 个铰链（21 qpos / 20 dof / 14 ctrl），
   地址按 `21*k / 20*k / 14*k` 切开。
3. 观测**不重写**：每只鸭子挂一个 `MicroduckWalkEnv.__new__` 出来的"视图"
   对象，只把各种地址换成自己那一段，`_get_obs()` 直接用原类的方法 ——
   61 维观测与单鸭环境逐位一致（步态脑只认这个布局）。
4. 一步 = 每只鸭子各自出动作 → 写自己那 14 个 ctrl → 整体 `mj_step` 4 子步
   （50 Hz），接触、推挤、被撞倒全部由 MuJoCo 解出来。

只在**遥控**时用（`viz_server` 里进入遥控的鸭子搬进来，交还时搬回单鸭环境）。
"""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import contract as C

#: 关节位置：左腿 0-4、颈/头 5-8、右腿 9-13（14 个）。
MAX_DUCKS = 8

#: 场地半边长（米）。只是给前端/摆放用的软边界，物理上地板是无限平面。
ARENA_HALF = 2.0


# --------------------------------------------------------------------- XML


def _rename(tree_el: ET.Element, suffix: str) -> None:
    """给子树里所有 name 加后缀（body / joint / geom / site / 子元素都算）。"""
    for el in tree_el.iter():
        name = el.get("name")
        if name:
            el.set("name", f"{name}{suffix}")


def _rename_refs(tree_el: ET.Element, suffix: str, attrs: tuple[str, ...]) -> None:
    for el in tree_el.iter():
        for a in attrs:
            v = el.get(a)
            if v:
                el.set(a, f"{v}{suffix}")


def _v3(xyz) -> str:
    return " ".join(f"{float(v):.6g}" for v in xyz)


def build_arena_xml(n: int, out_path: Path, robot_xml: Path | None = None) -> Path:
    """写出一个含 `n` 只鸭子的场景 XML，返回路径。"""
    robot_xml = Path(robot_xml or (
        C.MICRODUCK_RL_DIR / "src/mjlab_microduck/robot/microduck/robot_walk.xml"))
    src = ET.parse(robot_xml).getroot()
    assets_dir = (robot_xml.parent / src.find("compiler").get("meshdir", "assets")).resolve()

    duck = src.find("worldbody").find("body")
    if duck is None:
        raise RuntimeError(f"{robot_xml} 里没有 worldbody/body")
    sensors = src.find("sensor")
    actuators = src.find("actuator")
    if sensors is None or actuators is None:
        raise RuntimeError(f"{robot_xml} 缺 sensor / actuator")

    root = ET.Element("mujoco", {"model": "duck_arena"})
    ET.SubElement(root, "compiler", {
        "angle": "radian", "autolimits": "true", "meshdir": str(assets_dir),
    })
    for d in src.findall("default"):
        root.append(copy.deepcopy(d))
    for a in src.findall("asset"):
        root.append(copy.deepcopy(a))

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", {"pos": "0 0 3.5", "dir": "0 0 -1",
                                   "directional": "true"})
    ET.SubElement(world, "geom", {"name": "floor", "type": "plane",
                                  "size": "0 0 0.05", "pos": "0 0 0",
                                  "rgba": "0.35 0.38 0.42 1",
                                  "condim": "3", "friction": "1 0.005 0.0001"})
    for k in range(n):
        body = copy.deepcopy(duck)
        _rename(body, f"_{k}")
        # "身体"碰撞体：walk 场景把躯干/头的接触全剥掉了，只剩脚和腿碰地面，
        # 两只鸭子擦身而过时中心相距 0.2 m 都不算撞（实测）。给它加一个只和
        # **别的鸭子的 bumper** 相碰的胶囊（contype=conaffinity=4：地板是 1、
        # 鸭子自己的碰撞体是 2，位与全是 0），于是撞的是身体、不是脚尖，同时
        # 不改变原来踩地的接触集合。
        ET.SubElement(body, "geom", {
            "name": f"bumper_{k}", "type": "capsule",
            "fromto": "0 0 -0.03 0 0 0.06", "size": "0.095",
            "contype": "4", "conaffinity": "4", "condim": "3",
            "rgba": "0.2 0.9 0.9 0.12", "group": "3",
        })
        world.append(body)

    act = ET.SubElement(root, "actuator")
    for k in range(n):
        for a in actuators:
            el = copy.deepcopy(a)
            _rename_refs(el, f"_{k}", ("joint", "name"))
            act.append(el)

    sen = ET.SubElement(root, "sensor")
    for k in range(n):
        for s in sensors:
            el = copy.deepcopy(s)
            _rename_refs(el, f"_{k}", ("site", "objname", "body", "joint", "name"))
            sen.append(el)

    # 一个 STAND 关键帧搞定 N 只：每只摆在自己的格位上，关节用 STAND2。
    # STAND 关键帧在**场景** XML 里（robot_walk.xml 只有机器人，没有 keyframe）。
    scene = ET.parse(C.SCENE_WALK_XML).getroot()
    stand = next(k for k in scene.find("keyframe").findall("key")
                 if k.get("name") == "STAND")
    q, c = stand.get("qpos").split(), stand.get("ctrl").split()
    q_j = q[7:]                      # 14 个关节角
    qpos, ctrl = [], []
    for k in range(n):
        x, y = _grid_xy(k, n)
        qpos.extend([f"{x:.4f}", f"{y:.4f}"] + q[2:7] + q_j)
        ctrl.extend(c)
    ET.SubElement(root, "keyframe").append(ET.Element("key", {
        "name": "STAND", "qpos": " ".join(qpos), "ctrl": " ".join(ctrl)}))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def _grid_xy(k: int, n: int) -> tuple[float, float]:
    """第 k 只鸭子的出生格位：横排铺开，避免一出生就叠在一起。"""
    cols = min(n, 4)
    row, col = divmod(k, cols)
    span = 0.9
    return ((col - (cols - 1) / 2) * span, (row - 0.5) * span)


# --------------------------------------------------------------------- env


@dataclass
class Occupant:
    """一个槽位里的鸭子：一个策略脑 + 它自己的那份现状。"""
    duck_id: str
    infer: object
    label: str = ""
    view: object | None = None
    falls: int = 0
    speed_hist: list = field(default_factory=list)
    hold_yaw: float | None = None
    #: 步态脑（进场时那个），动作槽放完动作要还给它
    walker: object = None
    #: 正在放的动作 (infer, 还剩几步)，没在放就是 None
    play: tuple | None = None
    #: 正在放的动作 id（帧里的 `act` 用它高亮槽位）
    play_id: str | None = None
    #: 放动作前的"站住"窗口（步），和单鸭那条路一样：边走边切动作脑会摔
    play_wait: int = 0

    @property
    def speed(self) -> float:
        return float(np.mean(self.speed_hist)) if self.speed_hist else 0.0


class ArenaEnv:
    """N 只鸭子共处一个模型，真接触。"""

    def __init__(self, n: int = MAX_DUCKS, seed: int = 0,
                 xml_path: Path | None = None):
        import mujoco

        self.nj = C.NUM_JOINTS
        self.n = n
        #: 每只鸭子在共享模型里占多少格：freejoint 7 + 14 个铰链
        self.nq = 7 + self.nj
        self.nv = 6 + self.nj
        self.nu = self.nj
        here = Path(__file__).resolve().parent
        self.xml_path = Path(xml_path) if xml_path else build_arena_xml(
            n, here / "_generated" / f"duck_arena_{n}.xml")
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.model.opt.timestep = C.PHYSICS_DT
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.model.opt.iterations = 10
        self.model.opt.ls_iterations = 20
        self.data = mujoco.MjData(self.model)
        self._seed = seed

        m = self.model
        if (m.nq != self.nq * n or m.nu != self.nu * n
                or m.nv != self.nv * n):
            raise RuntimeError(
                f"竞技场模型不对：nq={m.nq}（应为 {self.nq*n}）、"
                f"nv={m.nv}（应为 {self.nv*n}）、nu={m.nu}（应为 {self.nu*n}）")

        # ---- 逐鸭地址表
        self.base_qpos = [self.nq * k for k in range(n)]
        self.base_qvel = [self.nv * k for k in range(n)]
        self.ctrl_adr = [np.arange(self.nu * k, self.nu * k + self.nj)
                         for k in range(n)]
        self.trunk = [m.body(f"trunk_base_{k}").id for k in range(n)]
        self.jq = [np.array([m.joint(f"{j}_{k}").qposadr[0] for j in C.JOINT_NAMES])
                   for k in range(n)]
        self.jv = [np.array([m.joint(f"{j}_{k}").dofadr[0] for j in C.JOINT_NAMES])
                   for k in range(n)]
        self.gyro = [slice(m.sensor(f"imu_ang_vel_{k}").adr[0],
                           m.sensor(f"imu_ang_vel_{k}").adr[0] + 3)
                     for k in range(n)]
        # geom -> 第几只鸭子（碰撞统计用；地板是 -1）
        self.geom_duck = np.full(m.ngeom, -1, dtype=int)
        for k in range(n):
            bid = self.trunk[k]
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == bid or self._under(m, m.geom_bodyid[g], bid):
                    self.geom_duck[g] = k

        self.slots: list[Occupant | None] = [None] * n
        self._apply_fall_limits()
        self.reset()

    # -- 小工具 ---------------------------------------------------------
    @staticmethod
    def _under(m, body: int, root: int) -> bool:
        b = int(body)
        while b > 0:
            if b == root:
                return True
            b = int(m.body_parentid[b])
        return False

    def _apply_fall_limits(self) -> None:
        spec = C.MICRODUCK
        self._fall_gz = float(getattr(spec, "fall_gravity_z", 0.5))
        self._fall_h = float(getattr(spec, "fall_height", 0.05))

    def stand_qpos(self, k: int) -> np.ndarray:
        q = self.model.key("STAND").qpos
        return q[self.nq * k:self.nq * k + self.nq].copy()

    def reset(self) -> None:
        import mujoco

        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("STAND").id)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for occ in self.slots:
            if occ is not None:
                occ.falls = 0
                occ.speed_hist.clear()
                occ.view = self._make_view(self.slots.index(occ))

    # -- 视图：复用 walk_env 的观测数学 ---------------------------------
    def _make_view(self, k: int):
        from .walk_env import MicroduckWalkEnv

        e = MicroduckWalkEnv.__new__(MicroduckWalkEnv)   # 不跑 __init__
        d, m = self.data, self.model
        e.model, e.data = m, d
        e.robot = C.MICRODUCK
        e.nj = self.nj
        e.default_pose = C.DEFAULT_POSE
        e.obs_noise = False
        e._cache_active = False
        e._step_cache = {}
        e.trunk_body_id = self.trunk[k]
        e.joint_qpos_adr = self.jq[k]
        e.joint_qvel_adr = self.jv[k]
        qa, va = self.jq[k], self.jv[k]
        e._qpos_j = d.qpos[qa[0]:qa[0] + self.nj] if np.array_equal(
            qa, np.arange(qa[0], qa[0] + self.nj)) else None
        e._qvel_j = d.qvel[va[0]:va[0] + self.nj] if np.array_equal(
            va, np.arange(va[0], va[0] + self.nj)) else None
        e.gyro_adr = self.gyro[k]
        e._gyro = d.sensordata[e.gyro_adr]
        e._act_force = d.actuator_force
        e._trunk_xpos = d.xpos[self.trunk[k]]
        e._trunk_xquat = d.xquat[self.trunk[k]]
        e._trunk_xmat = d.xmat[self.trunk[k]]
        e._root_qpos = self.base_qpos[k]
        e._root_qvel = self.base_qvel[k]
        e._qvel_base = d.qvel[self.base_qvel[k]:self.base_qvel[k] + 3]
        e.last_action = np.zeros(self.nj, np.float32)
        e.prev_action = np.zeros(self.nj, np.float32)
        e.prev_joint_vel = np.zeros(self.nj, np.float32)
        e.twist_cmd = np.zeros(3, np.float32)
        e.head_cmd = np.zeros(4, np.float32)
        e.body_cmd = np.zeros(6, np.float32)
        e._act_clip = float(getattr(C.MICRODUCK, "action_clip", None) or 4.0)
        return e

    # -- 进出场 ---------------------------------------------------------
    def join(self, duck_id: str, infer, x: float, y: float, yaw: float,
             label: str = "") -> int:
        """把一只鸭子放进竞技场（占一个空槽），返回槽号。"""
        import mujoco

        for k, occ in enumerate(self.slots):
            if occ is not None and occ.duck_id == duck_id:
                occ.infer = infer
                occ.walker = infer
                return k
        k = next((i for i, o in enumerate(self.slots) if o is None), None)
        if k is None:
            raise RuntimeError(f"竞技场满了（{self.n} 只）")
        occ = Occupant(duck_id=duck_id, infer=infer, label=label, walker=infer)
        self.slots[k] = occ
        occ.view = self._make_view(k)
        self.place(k, x, y, yaw)
        return k

    def leave(self, duck_id: str) -> tuple[float, float, float] | None:
        """搬出去（槽位清空），返回它最后的 (x, y, yaw) 好让单鸭环境接着用。"""
        k = self.slot_of(duck_id)
        if k is None:
            return None
        here = self.pose(k)
        self.slots[k] = None
        return here

    def slot_of(self, duck_id: str) -> int | None:
        for k, occ in enumerate(self.slots):
            if occ is not None and occ.duck_id == duck_id:
                return k
        return None

    def occupants(self) -> list[tuple[int, Occupant]]:
        return [(k, o) for k, o in enumerate(self.slots) if o is not None]

    def place(self, k: int, x: float, y: float, yaw: float) -> None:
        """把第 k 只原地摆成站立姿态（xy/朝向按给定）。"""
        import mujoco

        q = self.stand_qpos(k)
        q[0], q[1] = float(x), float(y)
        q[3], q[4], q[5], q[6] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        self.data.qpos[self.nq * k:self.nq * k + self.nq] = q
        self.data.qvel[self.nv * k:self.nv * k + self.nv] = 0.0
        # qpos 的 7: 是 14 个关节角，和 ctrl 一一对应。
        self.data.ctrl[self.ctrl_adr[k]] = q[7:]
        mujoco.mj_forward(self.model, self.data)
        occ = self.slots[k]
        if occ is not None and occ.view is not None:
            occ.view.last_action[:] = 0.0
            occ.view.prev_joint_vel[:] = 0.0

    def pose(self, k: int) -> tuple[float, float, float]:
        q = self.data.qpos[self.nq * k:self.nq * k + 7]
        yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                               1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        return float(q[0]), float(q[1]), yaw

    # -- 一步 -----------------------------------------------------------
    def drives(self, duck_id: str) -> Occupant | None:
        k = self.slot_of(duck_id)
        return self.slots[k] if k is not None else None

    def _hold_heading(self, k: int, occ: Occupant) -> None:
        """和 lab 的 set_cmd 同一条航向保持：直行时闭环测得的偏航。"""
        tw = occ.view.twist_cmd
        if tw[0] > 0.05 and abs(float(tw[2])) < 1e-6:
            yaw = self.pose(k)[2]
            if occ.hold_yaw is None:
                occ.hold_yaw = yaw
            err = float(np.arctan2(np.sin(yaw - occ.hold_yaw),
                                   np.cos(yaw - occ.hold_yaw)))
            tw[2] = float(np.clip(-4.0 * err, -1.0, 1.0))

    def set_cmd(self, duck_id: str, cmd) -> bool:
        """把摇杆写进竞技场里的那只鸭子（语义与 lab 的 set_cmd 一致）。"""
        occ = self.drives(duck_id)
        if occ is None:
            return False
        tw = np.asarray(cmd, np.float32).copy()
        if not (tw[0] > 0.05 and abs(float(tw[2])) < 1e-6):
            occ.hold_yaw = None      # 转弯/横移松开航向锚
        occ.view.twist_cmd[:] = tw
        occ.view.head_cmd[:] = 0.0
        occ.view.body_cmd[:] = 0.0
        return True

    def play(self, duck_id: str, infer, steps: int = 125,
             policy_id: str | None = None, settle: int = 0) -> bool:
        """动作槽：这一小段换成 `infer`，`steps` 步后自动还给步态脑。

        `settle` 是交接前先让步态脑站住的步数：边走边把关节交给动作脑，
        实测 0.4 s 就摔 —— 单鸭那条路也是先站 30 步再换脑。
        """
        occ = self.drives(duck_id)
        if occ is None:
            return False
        occ.play = (infer, int(steps))
        occ.play_id = policy_id
        occ.play_wait = int(settle)
        return True

    def acting(self, duck_id: str) -> str | None:
        occ = self.drives(duck_id)
        return occ.play_id if occ is not None else None

    # -- 嘴 -------------------------------------------------------------
    def step(self) -> None:
        import mujoco

        for k, occ in self.occupants():
            if occ.play is not None:
                # 动作脑这几秒接管：摇杆清零，航向锚松开，做完还给步态脑。
                infer, left = occ.play
                occ.view.twist_cmd[:] = 0.0
                if occ.play_wait > 0:
                    # 先让**步态脑**原地站住，再把关节交给动作脑：交接那一刻
                    # 摆回训练起点姿态（xy/朝向不动，速度清零），否则动作
                    # 从"半跑"的关节角接手，0.4 s 就摔。
                    occ.play_wait -= 1
                    occ.infer = occ.walker
                    if occ.play_wait == 0:
                        self.place(k, *self.pose(k))
                        occ.infer = infer
                elif left > 1:
                    occ.play = (infer, left - 1)
                else:
                    occ.play = None
                    occ.play_id = None
                    occ.infer = occ.walker
                    occ.hold_yaw = None
            else:
                self._hold_heading(k, occ)
            view = occ.view
            obs = view._get_obs()
            act = np.asarray(occ.infer(obs), np.float32)
            view.last_action = act.copy()
            a = np.clip(act, -view._act_clip, view._act_clip)
            self.data.ctrl[self.ctrl_adr[k]] = C.MICRODUCK.scale_action(a)
        for _ in range(C.DECIMATION):
            mujoco.mj_step(self.model, self.data)
        # 与 walk_env 一样：让 xpos/xquat/sensordata 描述积分后的状态
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        mujoco.mj_sensorVel(self.model, self.data)

        for k, occ in self.occupants():
            v = occ.view
            fwd, lat, _z = v.heading_lin_vel()
            occ.speed_hist.append(fwd)
            if len(occ.speed_hist) > 25:
                occ.speed_hist.pop(0)
            fell = (v._projected_gravity()[2] > self._fall_gz
                    or float(v._trunk_xpos[2]) < self._fall_h)
            if fell:
                occ.falls += 1
                x, y, yaw = self.pose(k)
                self.place(k, x, y, yaw)

    # -- 读出来给前端 ---------------------------------------------------
    def speed(self, k: int) -> float:
        occ = self.slots[k]
        return occ.speed if occ else 0.0

    def duck_contacts(self) -> set[tuple[int, int]]:
        """这一帧里"不同鸭子之间"的接触对（(小, 大) 槽号），碰撞证据。"""
        out: set[tuple[int, int]] = set()
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = self.geom_duck[c.geom1], self.geom_duck[c.geom2]
            if a >= 0 and b >= 0 and a != b:
                out.add((min(a, b), max(a, b)))
        return out

    def base_bodies(self, k: int) -> np.ndarray:
        """第 k 只鸭子的 16 个 body 位姿（pid, x, y, z, qw, qx, qy, qz）给前端。"""
        m = self.model
        rows = []
        root = self.trunk[k]
        for b in range(m.nbody):
            if b == root or self._under(m, b, root):
                x, y, z = self.data.xpos[b]
                w, qx, qy, qz = self.data.xquat[b]
                rows.append((int(m.body_parentid[b]), float(x), float(y), float(z),
                             float(w), float(qx), float(qy), float(qz)))
        return rows
