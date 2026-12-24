"""The Microduck's half of the lab's `Body` contract — the reference plugin.

`contract.MICRODUCK` is a `MicroduckBody`, and this file holds everything that
answer NAMES A DUCK ASSET: the viewer's mesh dump, Pollen's shipped policies,
`MicroduckWalkEnv`, the `compose()` attach sequence, the BAM servo default.

It lives here rather than on `RobotSpec` because `RobotSpec` is "a body the
walking env can walk", not "the duck". Those answers sat on it for one draft,
guarded by an id check, and that is the shape of the mistake this whole split
exists to avoid: a second walker would have inherited the duck's meshes and
the duck's env, and the failure would have arrived as a wrong picture and a
wrong policy rather than as an error. `robots/g1.G1Body` is the sibling.

The duck stays the reference body and is not an abstraction to generalise
(`docs/mars-roadmap.md` §7.3): the 61-obs deployment contract, BAM, the beak
and the colorways are its own, and hollowing them out would cost the one
sim2real-honest path in the repo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .policy_contract import PolicyContract, Slot, declare
from .spec import RobotSpec

#: The duck's policy contract id (`robots/policy_contract.py`). `v1` is the
#: 61-float layout the robot itself runs and every shipped alpha policy
#: speaks; it is what a hot swap on hardware means, so the `v` bumps only if
#: upstream's deployment contract does — and then the robot's own software
#: bumps with it.
CONTRACT_ID = "microduck-61-v1"


def _obs_slots(num_joints: int) -> tuple[Slot, ...]:
    """The 61-float layout, as `walk_env.MicroduckWalkEnv._get_obs` writes it.

    Read off the slice assignments in that method, not off the docstring that
    describes them, and derived from `num_joints` rather than spelled as
    literals so the table cannot drift from the joint count that produced it:

        obs[0:3]   gyro          obs[34:48] last_action
        obs[3:6]   gravity       obs[48:51] twist_cmd
        obs[6:20]  joint_pos     obs[51:55] head_cmd
        obs[20:34] joint_vel     obs[55:61] body_cmd

    The NAMES are the deployment contract's (`contract.py`'s module
    docstring, which mirrors `microduck_rl`'s obs terms) rather than the
    method's local variables, because the table is read by someone holding
    the file and comparing it against upstream — `base_ang_vel` is what
    `infer_policy.py` calls the first three floats.

    `tests/test_policy_contract.py` pins every boundary here against a live
    env: it builds one, takes an observation, and reads each slot back
    against the state the env holds. A layout change without a contract
    change fails there, which is the whole point of the id.
    """
    n = int(num_joints)
    return (
        Slot("base_ang_vel", 0, 3),
        Slot("projected_gravity", 3, 6),
        Slot("joint_pos_rel", 6, 6 + n),
        Slot("joint_vel", 6 + n, 6 + 2 * n),
        Slot("last_action", 6 + 2 * n, 6 + 3 * n),
        Slot("twist_cmd", 6 + 3 * n, 9 + 3 * n),
        Slot("head_pose_cmd", 9 + 3 * n, 13 + 3 * n),
        Slot("body_pose_cmd", 13 + 3 * n, 19 + 3 * n),
    )


class MicroduckBody(RobotSpec):
    """Pollen's Microduck: 14 joints, 61-obs, the deployment contract.

    Not a dataclass of its own — it adds no fields, only answers. Declaring
    `@dataclass` again would re-emit `__init__` for no reason and invite a
    field to be added here instead of on the contract it belongs to.
    """

    def contract(self) -> PolicyContract:
        """The DEPLOYMENT contract: what the robot itself runs.

        Alone among the three bodies, this one is not a lab convention — the
        61 floats, the 14 actions and the 50 Hz are the shapes the Microduck's
        onboard software hot-swaps behind, so `deploy` says drop-in and names
        the one thing that still has to be true of the file (the normaliser
        baked in, which only `export-walk` does — `AGENTS.md`: never hand
        someone a raw checkpoint).

        Built from `contract.py`'s constants, imported here rather than at
        module scope because `contract.py` imports THIS module to construct
        `MICRODUCK`. Same lazy-import reason as `visual_scene` below.
        """
        from .. import contract as C

        return declare(
            self,
            id=CONTRACT_ID,
            # 1 / (PHYSICS_DT * DECIMATION) — upstream's infer_policy.py
            # clock, and the rate every shipped alpha policy was trained at.
            rate_hz=round(1.0 / C.CTRL_DT, 6),
            slots=_obs_slots(self.num_joints),
            deploy="drop-in: the robot's own 61-obs/14-action contract "
                   "(export-walk bakes the normaliser)")

    def fetch(self) -> Path:
        """A no-op that returns the directory the MJCF lives in.

        The duck's model comes from the pinned `microduck_rl` checkout that
        `scripts/setup.sh` clones, so there is nothing to download —
        `fetch-robot microduck` is legal and does nothing, and the palette's
        one download path needs no special case for a body whose assets
        arrive with the checkout.
        """
        return Path(self.scene_fn()).parent

    def setup_hint(self) -> str:
        """Nothing to run. `ready()` can still be False (a missing
        MICRODUCK_RL_DIR), which is a broken checkout rather than a download
        someone forgot, so inventing a `fetch-robot microduck` here would
        point at the wrong problem."""
        return ""

    def look(self) -> str:
        """The viewer's material set. "duck", not the id: the viewer has
        painted `duck` since before a second body existed."""
        return "duck"

    def visual_scene(self) -> dict:
        """The duck's mesh dump for the viewer.

        Re-exported, not reimplemented: `lab.robots.extract_scene` builds it
        from `world.compose.scene_model()` — which carries the hinged mouth
        body the plain walk scene does not, and the world stream indexes that
        body list positionally. Two copies of that would be a silently
        mis-indexed duck.

        The import used to point at `viz_server`, which was the wrong
        direction (a body reaching into the 4,500-line lab server) and was
        marked PHASE 1B. `lab/robots.py` exists now, and the two answers that
        name a duck ASSET live there — `docs/mars-roadmap.md` §6.4.
        """
        from ..lab.robots import extract_scene
        return extract_scene()

    def shipped_policies(self) -> tuple[dict, ...]:
        """Pollen's reference policies, as palette entries.

        The group key is `pollen`, NOT this body's id, because a shipped
        group is named for whoever shipped it: these are Pollen's reference
        policies for the Microduck (the Hub drop `scripts/setup.sh` fetches),
        and "Microduck (shipped)" would claim them for this repo. The section
        HEADING rides along on each entry so the palette needs no table of
        its own — `lab/robots.shipped_groups` reads it.
        """
        from ..lab.robots import POLICIES_DIR
        if not POLICIES_DIR.exists():
            return ()
        out: list[dict] = [{"id": f"pollen:{p.stem}", "label": p.stem,
                            "group": "pollen", "groupTitle": "Pollen（出厂）",
                            "path": str(p), "robot": self.id}
                           for p in sorted(POLICIES_DIR.glob("*.onnx"))]
        out.extend(self.official_policies(POLICIES_DIR))
        out.extend(self.trained_policies(POLICIES_DIR))
        return tuple(out)

    #: The 15-servo duck's published skills, as they sit in kissqy's
    #: `microduck-hd1910/firmware/policies/<slot>/policy.onnx`. Each one is a
    #: 61-obs -> 14-action graph, i.e. exactly the contract this lab steps, so
    #: they run here untouched. The label is the Chinese name students see;
    #: `walk` is left out because it is byte-identical in behaviour to the
    #: Pollen `alpha_walking` chip that is already in the palette — two chips
    #: that do the same thing read as a bug to a classroom.
    #: 2026-12-18 用户要求：官方动作只保留「左脚踢」「低头捡物」两项，
    #: 其余（roulade / sitstand / stand）不再上策略库（文件留在磁盘上，只是
    #: 不进库；想恢复把对应名字加回这张表即可）。
    OFFICIAL = {
        "kick_left": ("左脚踢", "左脚把球闷出去，另一只脚撑住。球不在视野里也不影响——"
                              "它按时间表出脚。"),
        "ground_pick": ("低头捡物", "蹲下去用嘴把地上的东西叼起来。地上没东西时它也会"
                                   "低头啄一下。"),
    }

    def official_policies(self, policies_dir) -> tuple[dict, ...]:
        """kissqy 项目的官方动作，作为单独一组进策略库。

        只列出 `OFFICIAL` 表里点名的那几个（左脚踢 / 低头捡物）；磁盘上有但
        没在表里的 onnx 一律跳过，不上策略库。
        """
        d = policies_dir / "official"
        if not d.is_dir():
            return ()
        out = []
        for p in sorted(d.glob("*.onnx")):
            hit = self.OFFICIAL.get(p.stem)
            if hit is None:
                continue
            cn, note = hit
            out.append({"id": f"official:{p.stem}", "label": cn,
                        "group": "official", "groupTitle": "官方动作（kissqy 项目）",
                        "path": str(p), "robot": self.id, "note": note,
                        "official": True})
        return tuple(out)


    #: 我们自己训练的动作：`policies/trained/<name>.onnx`，由 mjlab 训练后导出。
    #: 和 pollen / official 分开放，是因为课堂要能一眼分清"出厂给的"和"我们练的"。
    #: 每个都是 61 obs → 14 act 的同一契约，所以实验室不用为它改一行代码。
    TRAINED = {
        "bow_kowtow": (
            "磕头（闭环）",
            "拖到鸭子身上，再按住 B 它就磕：低头→喙贴地→抬起，低头多深、停多久、"
            "什么时候起都由策略自己决定，不是按时间播放的动画；松开 B 就站回去。"
            "平时它就是普通走路的鸭子（W/A/S/D 照常），磕头只在按住 B 的几秒里接管。"),
    }

    #: 这些模型在实验室里必须跑在"完整碰撞场景"下，并关掉两个摔倒终止。
    #: 量出来的理由：磕头的正确姿态里躯干会压到 0.068 m（低于 FALL_HEIGHT=0.07），
    #: 而且喙要碰地——走路的场景为了行走稳定把躯干/头的碰撞几何剥掉了，喙会直接
    #: 穿进地板，策略用本体感觉看不到这次"接触"，于是每一帧都把头再压低一点，
    #: 400 步内整只鸭钻进地面（实测躯干 −0.09 m、8/8 个种子全趴）。换成
    #: SCENE_ALL_XML 后同一份权重立刻恢复：站 0.117、磕到喙 0.077、松手回到 0.114。
    #: 这两个开关是"训练时的物理"，不是宽容——训练侧的 Flat 场景本来就有这些碰撞。
    TRAINED_ENV_KWARGS = {
        "bow_kowtow": {
            "scene_xml": "ALL",          # 解析成 contract.SCENE_ALL_XML
            "terminate_on_fall": False,
            "height_termination": False,
            "max_episode_s": 60.0,       # 一次给足：3 个"站-磕-起"周期不被重置打断
        },
    }

    #: 2026-12-18 用户要求：磕头（`bow_kowtow`）不再进策略库。ONNX 和它的
    #: `.bow.json` 都留在 `policies/trained/` 磁盘上（继续可训练、可回放），
    #: 只是不上策略库——和 `OFFICIAL` 同样的做法："文件在磁盘上，库由这张表
    #: 说了算"。想恢复就把名字从这里删掉。
    TRAINED_HIDDEN = {"bow_kowtow"}

    def trained_policies(self, policies_dir) -> tuple[dict, ...]:
        """`policies/trained/` 里的自有模型，作为单独一组进策略库。

        这一组存在的原因是"练完的东西必须有地方出现"：训练仓（mjlab）把检查点
        写在 `training/logs/rsl_rl/...`，实验室的 runs/ 目录根本不扫那里，所以
        导出后的 ONNX 若不落到这里，页面上就永远看不到——用户会合理地认为
        "训练白做了"。
        """
        from .. import contract as C
        d = policies_dir / "trained"
        if not d.is_dir():
            return ()
        out = []
        for p in sorted(d.glob("*.onnx")):
            if p.stem in self.TRAINED_HIDDEN:
                continue
            cn, note = self.TRAINED.get(p.stem, (p.stem, ""))
            entry = {"id": f"trained:{p.stem}", "label": cn,
                     "group": "trained", "groupTitle": "自己训练的（闭环动作）",
                     "path": str(p), "robot": self.id, "note": note,
                     # 花名册那一行读的是 title（run_record 的约定），没有就退回
                     # 文件名 "bow_kowtow"——课堂上没人认得这个名字。
                     "title": cn}
            kw = dict(self.TRAINED_ENV_KWARGS.get(p.stem) or {})
            if kw.get("scene_xml") == "ALL":
                kw["scene_xml"] = str(C.SCENE_ALL_XML)
            if kw:
                entry["envKwargs"] = kw
            out.append(entry)
        return tuple(out)

    def env_class(self, task: str = "walk") -> type:
        """The duck trains through recipes, so it has exactly one env.

        A `--task` for the duck is a category error worth saying out loud:
        its tricks are reward recipes in `behaviors/`, evaluated inside one
        env, not env subclasses.
        """
        if task not in (None, "", "walk"):
            raise SystemExit(
                f"--task {task!r} is a G1 env; the duck's tasks are reward "
                "recipes — use `train-behavior <name>`")
        from ..walk_env import MicroduckWalkEnv
        return MicroduckWalkEnv

    def train_env_kwargs(self, args: Any) -> dict:
        """`train-walk`'s actuator choice for the duck.

        An explicit flag is a per-run decision and beats the process env
        (MICRODUCK_ACTUATOR hard-overrides `actuator=`, not `actuator_force=`).
        """
        from ..train import DEFAULT_ACTUATOR
        actuator = getattr(args, "actuator", None)
        if actuator:
            return {"actuator_force": actuator}
        return {"actuator": DEFAULT_ACTUATOR}

    def attach(self, spec: Any, prefix: str, frame: Any,
               collision: str = "walk") -> None:
        """Attach one duck into a `/sim` world model.

        The `collision` variant is the duck's own knob: a variant is the walk
        robot PLUS collision meshes, and its mass properties are pinned back
        to the walk robot's to the bit (`compose._pin_mass_properties_to_walk`
        — the shipped walker's joints drifted 0.2-0.4 rad over 10 s without
        it).

        PHASE 3: `world/compose.compose()` still holds this sequence inline;
        it calls this method once `WorldDuck` takes its driver from the body
        (`docs/mars-roadmap.md` §6.5). Both paths are the same three calls
        today, and `tests/test_arena.py` locks the composed duck step for step
        against the walk env.
        """
        import mujoco

        from ..world.compose import (
            ROBOT_XML,
            _pin_mass_properties_to_walk,
        )
        robot = mujoco.MjSpec.from_file(str(ROBOT_XML[collision]))
        if collision != "walk":
            _pin_mass_properties_to_walk(robot)
        spec.attach(robot, prefix=prefix, frame=frame)

    def make_sensors(self, model: Any, prefix: str, *, presets: Any,
                     targets: Any, seed: Any) -> dict:
        """The duck's two sense channels: the head ToF and the head camera.

        This is `world/arena.World.__init__`'s own code, moved to the body
        that owns the site names (`docs/mars-roadmap.md` §6.5). It is a MOVE
        and not a rewrite, and that matters to the bit: the two seeds are
        drawn in the same order off the same callable, the ToF is still
        stamped against `trunk_base` (the frame a brain's odometry lives in),
        the detector still takes `DetectorSpec.from_env()` so a battery's
        `MICRODUCK_CAMERA` variant still reaches it, and a duck whose MJCF has
        no `tof` site still gets no ToF. `tests/test_arena.py`'s step-for-step
        lock against the walk env and the golden-bit tests are what say the
        move changed nothing.

        The base body is resolved HERE, by name, rather than passed in: it is
        the duck's own `trunk_base` and no caller should have to know that.
        """
        import mujoco

        from ..sensors import (
            Detector,
            DetectorNoise,
            DetectorSpec,
            TofNoise,
            TofSensor,
        )
        out: dict = {}
        tof_preset = presets.get("tof")
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, prefix + "tof")
        if tof_preset is not None and site >= 0:
            out["tof"] = TofSensor(
                model, site=prefix + "tof", noise=TofNoise.preset(tof_preset),
                seed=seed(),
                base_body=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                            prefix + "trunk_base"))
        det_preset = presets.get("detector")
        if det_preset is not None:
            out["detector"] = Detector(
                model, site=prefix + "head_camera",
                spec=DetectorSpec.from_env(),   # MICRODUCK_CAMERA, a battery's sensor variant
                noise=DetectorNoise.preset(det_preset), targets=targets,
                seed=seed())
        return out


__all__ = ["MicroduckBody"]
