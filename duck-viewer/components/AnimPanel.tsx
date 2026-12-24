"use client";

// 🎬 animate (bottom-center): a keyframe animation editor for the robot.
//
// Pose the robot (sliders, rig controls, IK handles, or by dragging body
// parts in the 3D scene), key the poses on a timeline, scrub/play them back,
// save the clip. The saved JSON is the handoff to the imitation-RL side,
// which resamples it at 50 Hz and rewards a policy for tracking it — so the
// editor never invents a pose the contract can't express: joints are clamped
// to the MJCF servo limits, key times ascend from t = 0, and interpolation is
// linear in joint space (what the resampler does).
//
// Every pose shown here is forward kinematics from POST /pose on the server's
// scratch model — the lab ducks and their WS stream are untouched. IK handles
// go through POST /ik, whose answer IS a /pose answer for the solved joints.
//
// Two bodies: the Microduck (14 joints) and the Unitree G1 (29). The robot
// switch re-fetches /joints for that body, and a clip carries its robot so a
// saved G1 clip opens as the G1. The panel's own layout never assumes a joint
// count or a section name — both come from the metadata.

import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import {
  type Balance,
  animStore,
  animVersion,
  balanceColor,
  balanceLabel,
  clampJoint,
  clipProblem,
  clipRobot,
  defaultPose,
  fetchJoints,
  fetchRobots,
  isIkResult,
  isUntouched,
  keyAt,
  listClips,
  loadClip,
  newClip,
  PoseStreamer,
  putClip,
  removeClip,
  ROOT_SEL,
  round3,
  sameBalance,
  sampleClip,
  setAnimMeta,
  setAnimMode,
  setAnimVisible,
  setSelected,
  setSelectedEffector,
  setSelectedRig,
  setShowBalance,
  subscribeAnim,
  type AnimMode,
  withKey,
  zeroPose,
  type Clip,
  type JointsMeta,
  type Pose,
  type RobotId,
  type RobotInfo,
  type StoredClip,
} from "@/lib/anim";
import { robotChipLabel, setActiveRobot, useActiveRobot } from "@/lib/activeRobot";
import { robotEmoji } from "@/lib/robots";
import { isTeacherSeat, LAB_HTTP, LAB_SEAT } from "@/lib/lab";
import { loadJSON, saveJSON } from "@/lib/persist";
import {
  rigApply,
  rigBodies,
  rigBodyMap,
  rigControlsFor,
  rigMeasure,
  rigRange,
  rigVector,
  type RigVector,
} from "@/lib/rig";
import { pushToast } from "./Toasts";
import { setAnimOpen } from "@/lib/ui";

const mono = "ui-monospace, SFMono-Regular, Menlo, monospace";
const TRACK_PAD = 10; // px inset of the timeline track inside its box

/** "left_hip_pitch" and "left_hip_pitch_joint" both read as "hip pitch" in
 *  a section that already says which leg. */
const jointLabel = (name: string) => name.replace(/^(left|right)_/, "").replace(/_joint$/, "");

/** A residual the eye should know about: past the millimetre the solver
 *  calls converged, as centimetres. Null below that. */
export function residualLabel(metres: number | undefined): string | null {
  if (metres == null || metres <= 0.001) return null;
  return `${(metres * 100).toFixed(1)} cm short`;
}

/** True when the 🎯 rows would read the same, so an /ik answer that changes
 *  no readout costs no render of its own. */
function sameResidual(a: Record<string, number>, b: Record<string, number>): boolean {
  const ka = Object.keys(a);
  const kb = Object.keys(b);
  return ka.length === kb.length && ka.every((k) => residualLabel(a[k]) === residualLabel(b[k]));
}

const btn: React.CSSProperties = {
  background: "#1c2230",
  color: "#9fb4d8",
  border: "1px solid rgba(255,255,255,0.10)",
  borderRadius: 7,
  padding: "3px 8px",
  fontFamily: mono,
  fontSize: 11,
  cursor: "pointer",
  whiteSpace: "nowrap",
};

const field: React.CSSProperties = {
  background: "#12161e",
  color: "#e8e6e1",
  border: "1px solid rgba(255,255,255,0.10)",
  borderRadius: 6,
  padding: "3px 6px",
  fontFamily: mono,
  fontSize: 11,
};

/** 四个老师账号（0/13/14/15）—— 他们能删/改任何人的动作，和自己的一样。 */
const LAB_TEACHER = isTeacherSeat(LAB_SEAT);

export function AnimPanel() {
  const [open, setOpen] = useState(() => loadJSON("animOpen", false));
  // The HUD sits beside this panel only while it is on screen.
  useEffect(() => {
    setAnimOpen(open);
    return () => setAnimOpen(false);
  }, [open]);
  // Which body is being posed. Persisted; a loaded clip can switch it.
  const [robot, setRobot] = useState<RobotId>(() => loadJSON<RobotId>("animRobot", "microduck"));
  const [robots, setRobots] = useState<RobotInfo[]>([]);
  const [meta, setMeta] = useState<JointsMeta | null>(null);
  const [metaErr, setMetaErr] = useState<string | null>(null);
  // Unsaved work survives a refresh — an authored pose is expensive to redo.
  const [clip, setClip] = useState<Clip>(() => loadJSON<Clip | null>("animClip", null) ?? newClip(null));
  const [pose, setPose] = useState<Pose>(() => zeroPose());
  // The solver's last word per effector, for the 🎯 rows. Only moves when
  // an /ik answer lands, so a slider drag never re-renders for it.
  const [ikResidual, setIkResidual] = useState<Record<string, number>>({});
  const [playhead, setPlayhead] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [clips, setClips] = useState<StoredClip[]>([]);
  // The action list is the panel's front door, not a hidden drawer: a teacher
  // who just saved with ✨ AI 编排 needs to SEE it land.
  const [browsing, setBrowsing] = useState(true);
  const [filter, setFilter] = useState<"all" | "mine" | "ai">("all");
  const [search, setSearch] = useState("");
  const [saving, setSaving] = useState(false);
  const [poseErr, setPoseErr] = useState<string | null>(null);
  // CoM vs the soles for the pose on screen, for the readout row. The 3D
  // marker reads the store per-frame instead; this state only moves while
  // the readout is showing, and only when what it says would change. It
  // starts from the store's last read so a panel that opens with the marker
  // already on has a row to show before the first pose comes back.
  const [balance, setBalance] = useState<Balance | null>(() => animStore.balance);

  // 3D selection lives in the shared store (PoseDuck writes it on click).
  useSyncExternalStore(subscribeAnim, animVersion, () => 0);
  const selected = animStore.selected;

  // Latest-value mirrors for the callbacks that outlive a render: the rAF
  // playback loop, the timeline drag, and the 3D pose drag all need "the clip
  // as it is now", not as it was when their closure was made.
  const clipRef = useRef(clip);
  const poseRef = useRef(pose);
  const playheadRef = useRef(playhead);
  useEffect(() => {
    clipRef.current = clip;
    poseRef.current = pose;
    playheadRef.current = playhead;
  });

  // --- which bodies this lab can pose --------------------------------------
  useEffect(() => {
    if (!open) return;
    let stale = false;
    fetchRobots()
      .then((rs) => !stale && setRobots(rs))
      .catch(() => !stale && setRobots([])); // an older lab: the duck alone, no switch
    return () => {
      stale = true;
    };
  }, [open]);
  useEffect(() => saveJSON("animRobot", robot), [robot]);

  /** Pose a different body. The metadata is dropped first so nothing is
   *  sent for a pose the wrong length; the effect below fetches the new one
   *  and settles the clip against it. */
  const switchRobot = useCallback((id: RobotId) => {
    setRobot(id);
    setMeta(null);
    setPlaying(false);
    // A body chosen HERE — the switch, or a clip loaded for another body — is
    // the robot the person is working with: the 🧠 palette and 🎓 teach follow.
    setActiveRobot(id);
  }, []);

  // …and this editor follows a robot chosen THERE (palette, teach, a click on
  // the stage), but only with nothing to lose: switching bodies starts a
  // fresh clip, so an authored pose pins the editor to its own body.
  const activeRobot = useActiveRobot();
  useEffect(() => {
    if (!open || activeRobot === robot || meta?.robot !== robot) return;
    // …and only onto a body this editor can actually pose: a MARS selected
    // in the 🧠 palette must not drag the 🎬 editor onto a body with no
    // effectors and no soles, which is a panel of empty sliders.
    if (!robots.some((r) => r.id === activeRobot && r.ready && r.animate !== false)) return;
    if (!isUntouched(clipRef.current, poseRef.current, meta)) return;
    switchRobot(activeRobot as RobotId);
  }, [open, activeRobot, robot, robots, meta, switchRobot]);

  // --- joint metadata (limits, defaults, body map) -------------------------
  // Fetched for the current robot whenever it is not the one the metadata
  // in hand describes. Once it lands the clip is settled against it: a clip
  // for another body (or one restored from before we knew the limits, still
  // all zeros) becomes a fresh clip on this one; a clip already for this
  // body is kept. Either way the ghost lands on the clip's first pose.
  useEffect(() => {
    if (!open || meta?.robot === robot) return;
    let stale = false;
    fetchJoints(robot)
      .then((m) => {
        if (stale) return;
        setMeta(m);
        setAnimMeta(m);
        streamerRef.current?.setRobot(m.robot);
        setMetaErr(null);
        const cur = clipRef.current;
        const fits =
          clipRobot(cur) === m.robot && cur.keys.every((k) => k.joints.length === m.numJoints);
        const blank = cur.keys.length === 1 && cur.keys[0].joints.every((v) => v === 0);
        const next = !fits || blank ? newClip(m, cur.name) : cur;
        if (next !== cur) {
          setClip(next);
          clipRef.current = next;
        }
        setPlayhead(0);
        setPose(sampleClip(next, 0, m.numJoints));
      })
      .catch((e) => !stale && setMetaErr(String(e?.message ?? e)));
    return () => {
      stale = true;
    };
  }, [open, robot, meta]);

  useEffect(() => saveJSON("animOpen", open), [open]);
  useEffect(() => saveJSON("animClip", clip), [clip]);
  // The ghost only exists once we know the joint layout — with an
  // unreachable /joints (a lab older than these endpoints) the panel shows
  // its error and the scene stays exactly as it was.
  useEffect(() => {
    setAnimVisible(open && !!meta);
    return () => setAnimVisible(false);
  }, [open, meta]);

  // --- editing -------------------------------------------------------------

  /** Set the working pose — and, when the playhead is parked on a key, update
   *  that key with it (auto-key, the behaviour an animator expects). The ref
   *  is written here too, not only after the render: a 3D drag fires several
   *  times between renders and each step must build on the last. */
  const applyPose = useCallback((next: Pose) => {
    poseRef.current = next;
    setPose(next);
    const t = playheadRef.current;
    setClip((c) => (keyAt(c, t) >= 0 ? withKey(c, t, next) : c));
  }, []);

  // --- preview: every pose change goes to POST /pose -----------------------
  const streamerRef = useRef<PoseStreamer | null>(null);
  useEffect(() => {
    const s = new PoseStreamer(
      (r) => {
        animStore.bodies = r.bodies; // read per-frame by PoseDuck, no re-render
        animStore.effectors = r.effectors ?? null;
        const bal = r.balance ?? null;
        animStore.balance = bal;
        // A slider drag must not re-render the panel per step (setPoseErr
        // below bails on identity; a fresh object here would not).
        if (animStore.showBalance) setBalance((prev) => (sameBalance(prev, bal) ? prev : bal));
        setPoseErr(null);
        // An /ik answer carries the SOLVED joints: adopt them as an edit
        // (auto-keyed like any other). The pose effect below then re-sends
        // that pose to /pose once — a round trip, not a loop, because a
        // /pose answer never comes back through here as an edit.
        if (isIkResult(r)) {
          animStore.ikResidual = r.ik.residual;
          setIkResidual((prev) => (sameResidual(prev, r.ik.residual) ? prev : r.ik.residual));
          applyPose({ joints: r.joints, rootPitch: poseRef.current.rootPitch });
        }
      },
      (e) => setPoseErr(e)
    );
    streamerRef.current = s;
    return () => {
      s.close();
      streamerRef.current = null;
    };
  }, [applyPose]);
  useEffect(() => {
    // The length guard covers the moment between a robot switch and its
    // metadata: a 14-joint pose must never be sent for a 29-joint body.
    if (!open || !meta || pose.joints.length !== meta.numJoints) return;
    streamerRef.current?.request(pose);
  }, [pose, open, meta]);

  // A 🎯 handle drag (PoseDuck) asks the solver for one effector's position,
  // pointer-speed, from the pose as it is now; the answer lands above.
  useEffect(() => {
    animStore.applyIkDrag = (id, pos) => {
      streamerRef.current?.requestIk(poseRef.current, { [id]: { pos } });
    };
    return () => {
      animStore.applyIkDrag = null;
    };
  }, []);

  const setJoint = useCallback(
    (idx: number, value: number) => {
      const p = poseRef.current;
      if (idx === ROOT_SEL) {
        const lo = meta?.rootPitchRange[0] ?? -Math.PI;
        const hi = meta?.rootPitchRange[1] ?? Math.PI;
        applyPose({ ...p, rootPitch: Math.min(hi, Math.max(lo, value)) });
      } else {
        const v = clampJoint(meta, idx, value);
        applyPose({ ...p, joints: p.joints.map((x, k) => (k === idx ? v : x)) });
      }
    },
    [meta, applyPose]
  );

  // The 3D drag calls in here; a ref keeps the registered function stable
  // while it always sees the current pose/clip.
  const [aiPrompt, setAiPrompt] = useState("");
  const [aiBusy, setAiBusy] = useState(false);
  // 🛠 连续改帧：每次把当前时间轴整段喂回去，模型返回改过的整段，替换上来
  // （未保存）。历史上的每一轮都留在对话里，方便回看是哪一句改了什么。
  const [aiEditBusy, setAiEditBusy] = useState(false);
  const [aiChat, setAiChat] = useState<{ role: "you" | "ai"; text: string }[]>([]);

  /** ✨ 把 AI 生成的关键帧直接灌进这条时间轴：未保存，先预览，满意再 💾。 */
  const aiGenerate = useCallback(async () => {
    const text = aiPrompt.trim();
    if (!text) return;
    setAiBusy(true);
    try {
      const res = await fetch(`${LAB_HTTP}/ai/plan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await res.json().catch(() => null);
      const planClip = data?.plan?.clip;
      if (!res.ok || !planClip?.keys?.length) {
        throw new Error(data?.message || data?.error || "AI 没有给出可用的关键帧");
      }
      const keys = planClip.keys.map((k: Record<string, unknown>) => ({
        t: Number(k.t) || 0,
        joints: (k.joints as number[]) ?? [],
        rootPitch: Number(k.rootPitch) || 0,
        rootRoll: Number(k.rootRoll) || 0,
      }));
      setClip((c) => ({
        ...c,
        name: String(data.plan.name || "AI 生成").slice(0, 40),
        duration: Number(planClip.duration) || c.duration,
        loop: Boolean(planClip.loop),
        keys,
      }));
      pushToast(`✨ 已生成 ${keys.length} 帧关键帧 —— 拖时间轴预览，满意再 💾 保存`);
    } catch (e) {
      pushToast(`⚠ AI 生成失败：${String((e as Error)?.message ?? e)}`);
    } finally {
      setAiBusy(false);
    }
  }, [aiPrompt]);

  /** 在当前时间轴上继续改：把整段 clip 发给模型，拿回改过的整段替换上来。 */
  const aiRevise = useCallback(async () => {
    const text = aiPrompt.trim();
    if (!text || aiEditBusy) return;
    setAiPrompt("");
    setAiChat((c) => [...c, { role: "you", text }]);
    setAiEditBusy(true);
    try {
      const res = await fetch(`${LAB_HTTP}/ai/revise-clip`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clip, feedback: text }),
      });
      const d = await res.json().catch(() => null);
      if (!d?.ok || !d.clip) throw new Error(d?.message || `HTTP ${res.status}`);
      setClip({ ...(d.clip as Clip) });
      setAiChat((c) => [
        ...c,
        { role: "ai", text: `${d.message}（${(d.clip as Clip).keys?.length ?? 0} 帧，未保存）` },
      ]);
    } catch (e) {
      setAiChat((c) => [...c, { role: "ai", text: `没改成：${String((e as Error)?.message ?? e)}` }]);
    } finally {
      setAiEditBusy(false);
    }
  }, [aiPrompt, clip, aiEditBusy]);

  const setJointRef = useRef(setJoint);
  useEffect(() => {
    setJointRef.current = setJoint;
  }, [setJoint]);
  useEffect(() => {
    animStore.applyJointDelta = (idx, delta) => {
      const p = poseRef.current;
      const cur = idx === ROOT_SEL ? p.rootPitch : p.joints[idx];
      setJointRef.current(idx, cur + delta);
    };
    return () => {
      animStore.applyJointDelta = null;
    };
  }, []);

  // --- rig: macro controls over coupled joints (lib/rig.ts) ----------------
  // Directions only depend on the joint metadata, so resolve them once per
  // meta; measure/range are re-read from the live pose every render.
  const rigVectors = useMemo<RigVector[]>(
    () =>
      meta ? rigControlsFor(meta).map((c) => rigVector(meta, c)).filter((v): v is RigVector => !!v) : [],
    [meta]
  );

  // What a 3D click edits: one servo (joints) or the mapped rig control.
  // Persisted like the other panel toggles; PoseDuck reads it off the store.
  const [mode, setMode] = useState<AnimMode>(() => loadJSON<AnimMode>("animMode", "joints"));
  useEffect(() => {
    saveJSON("animMode", mode);
    setAnimMode(mode);
  }, [mode]);

  // The ⊕ CoM marker in the scene. Persisted like `mode`, and off by default:
  // the balance read is a question you ask of a pose, not scene furniture.
  const [showBalance, setShowMarker] = useState(() => loadJSON("animBalance", false));
  useEffect(() => {
    saveJSON("animBalance", showBalance);
    setShowBalance(showBalance);
    // The readout ignores pose responses while hidden, so ask for the pose
    // again whenever it becomes visible: the store's last read seeds the row
    // (at mount above, at the toggle below) and this replaces it with a
    // current one.
    if (showBalance && open && meta) streamerRef.current?.request(poseRef.current);
  }, [showBalance, open, meta]);
  // body → rig-control map for rig-mode picking in the scene.
  useEffect(() => {
    animStore.rigForBody = meta ? rigBodyMap(meta, rigVectors) : [];
  }, [meta, rigVectors]);

  /** Select a rig control (row click or 3D pick lands here via the store):
   *  highlights its bodies on the robot and flips the scene to rig mode, so
   *  the next 3D drag drives THIS control. */
  const selectRig = useCallback(
    (v: RigVector) => {
      if (!meta) return;
      setMode("rig");
      setSelectedRig({ id: v.ctrl.id, label: v.ctrl.label, bodies: rigBodies(meta, v) });
    },
    [meta]
  );
  const rigVectorsRef = useRef(rigVectors);
  useEffect(() => {
    rigVectorsRef.current = rigVectors;
  }, [rigVectors]);

  const setRig = useCallback(
    (v: RigVector, value: number) => {
      applyPose(rigApply(v, poseRef.current, value));
    },
    [applyPose]
  );
  const setRigRef = useRef(setRig);
  useEffect(() => {
    setRigRef.current = setRig;
  }, [setRig]);
  // The 3D ⇕ handle drags a rig control by id, pointer-speed, via the store.
  useEffect(() => {
    animStore.applyRigDelta = (rigId, delta) => {
      const v = rigVectorsRef.current.find((x) => x.ctrl.id === rigId);
      if (!v) return;
      setRigRef.current(v, rigMeasure(v, poseRef.current) + delta);
    };
    return () => {
      animStore.applyRigDelta = null;
    };
  }, []);

  const seek = useCallback((t: number) => {
    const c = clipRef.current;
    const clamped = Math.max(0, Math.min(c.duration, t));
    setPlayhead(clamped);
    setPose(sampleClip(c, clamped));
  }, []);

  // --- playback ------------------------------------------------------------
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      const c = clipRef.current;
      let t = playheadRef.current + dt;
      if (t >= c.duration) {
        if (c.loop) t = c.duration > 0 ? t % c.duration : 0;
        else {
          t = c.duration;
          setPlaying(false);
        }
      }
      seek(t);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, seek]);

  // --- keys ----------------------------------------------------------------
  const keyIdx = keyAt(clip, playhead);

  const addKey = () => {
    setClip((c) => withKey(c, playhead, poseRef.current));
    pushToast(`◆ key at ${playhead.toFixed(2)}s`);
  };

  const deleteKey = () => {
    if (keyIdx <= 0) return; // key 0 anchors t = 0 (contract)
    setClip((c) => ({ ...c, keys: c.keys.filter((_, i) => i !== keyIdx) }));
  };

  const setDuration = (d: number) => {
    const last = clip.keys[clip.keys.length - 1]?.t ?? 0;
    const dur = round3(Math.max(0.1, Math.min(120, d)));
    if (dur < last) return; // would cut off the last key — the server rejects it
    setClip((c) => ({ ...c, duration: dur }));
    if (playheadRef.current > dur) seek(dur);
  };

  // --- clip storage --------------------------------------------------------
  const refreshClips = useCallback(() => {
    listClips()
      .then(setClips)
      .catch(() => setClips([]));
  }, []);
  useEffect(() => {
    if (browsing) refreshClips();
  }, [browsing, refreshClips]);

  // ✨ AI 编排 saves into the same clips/ directory — pick that up live so the
  //  list the user is staring at actually grows when the AI commits.
  useEffect(() => {
    const onChanged = () => refreshClips();
    window.addEventListener("lab-clips-changed", onChanged);
    return () => window.removeEventListener("lab-clips-changed", onChanged);
  }, [refreshClips]);

  const problem = clipProblem(clip);

  /** The list as the teacher sees it: filter chips + a name search. */
  const shown = useMemo(() => {
    const q = search.trim().toLowerCase();
    return clips.filter((c) => {
      if (filter === "mine" && !(LAB_SEAT !== null && c.owner === LAB_SEAT)) return false;
      if (filter === "ai" && c.from !== "ai") return false;
      if (q && !c.name.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [clips, filter, search]);

  const save = async (announce = true) => {
    if (problem) {
      pushToast(`⚠ ${problem}`);
      return false;
    }
    setSaving(true);
    try {
      await putClip(clip);
      if (announce) pushToast(`💾 已保存「${clip.name}」（${clip.keys.length} 帧）—— 在上面 🎬 动作列表里`);
      refreshClips();
      return true;
    } catch (e) {
      pushToast(`⚠ 保存失败：${String((e as Error)?.message ?? e)}`);
      return false;
    } finally {
      setSaving(false);
    }
  };

  /** Hand a SAVED clip to the 🎓 training panel instead of POSTing /teach
   *  ourselves. Starting a run is a decision with a price tag (hundreds of
   *  thousands of steps), so it belongs in that panel: 调奖惩 → 开始训练 →
   *  确认. The clip must be on disk — the trainer subprocess loads it from
   *  clips/, so it must be saved first. */
  const trainClip = (name: string) => {
    window.dispatchEvent(new CustomEvent("lab-train-clip", { detail: { clip: name } }));
    pushToast(`🎓 「${name}」交给训练窗了 —— 调好奖惩再按「开始训练」`);
  };

  const trainThis = async () => {
    // Save first: an unsaved edit would train the previous version of it.
    if (await save(false)) trainClip(clip.name);
  };

  /** Load a saved clip into the editor. `preview` also starts it playing, so
   *  one click on a row in the list is "看这个动作" without hunting for ▶. */
  const openClip = async (name: string, preview = false) => {
    try {
      const c = await loadClip(name);
      setClip(c);
      clipRef.current = c;
      setPlayhead(0);
      setPlaying(preview);
      setPlayhead(0);
      // A clip for another body switches the editor to it first; the
      // metadata effect then lands on this clip's first pose (it keeps a
      // clip that already fits). For the current body, land on it now.
      if (clipRobot(c) !== robot) switchRobot(clipRobot(c));
      else setPose(sampleClip(c, 0, meta?.numJoints));
      pushToast(`📂 ${preview ? "预览" : "打开"} “${name}”${clipRobot(c) !== robot ? ` (${robotEmoji(clipRobot(c))} ${clipRobot(c)})` : ""}`);
    } catch (e) {
      pushToast(`⚠ ${String((e as Error)?.message ?? e)}`);
    }
  };

  const dropClip = async (c: StoredClip) => {
    if (!confirm(`删除动作「${c.name}」？\n\n文件 clips/${c.name}.json 会被删掉，训练过的策略不受影响。`)) return;
    try {
      await removeClip(c.name);
      refreshClips();
      pushToast(`🗑 已删除「${c.name}」`);
    } catch (e) {
      pushToast(`⚠ ${String((e as Error)?.message ?? e)}`);
    }
  };

  /** 另存为：名字加「 副本」存成新文件 —— 学生的"练一版不同的"、老师的"从
   *  别人的动作改一版"都走这一条，原文件不动。 */
  const saveAsCopy = async () => {
    const src = clip.name;
    const base = src.replace(/\s*副本\d*$/, "");
    let name = `${base} 副本`;
    for (let i = 2; i < 50 && clips.some((c) => c.name === name); i += 1) name = `${base} 副本${i}`;
    const copy: Clip = { ...clip, name };
    const problem = clipProblem(copy);
    if (problem) {
      pushToast(`⚠ ${problem}`);
      return;
    }
    setSaving(true);
    try {
      await putClip(copy);
      setClip(copy);
      clipRef.current = copy;
      refreshClips();
      pushToast(`⧉ 另存为「${name}」`);
    } catch (e) {
      pushToast(`⚠ ${String((e as Error)?.message ?? e)}`);
    } finally {
      setSaving(false);
    }
  };

  // --- timeline gestures ---------------------------------------------------
  const trackRef = useRef<HTMLDivElement | null>(null);
  const dragKey = useRef<number | null>(null);

  const timeAtX = (clientX: number) => {
    const el = trackRef.current;
    if (!el) return 0;
    const r = el.getBoundingClientRect();
    const usable = Math.max(1, r.width - 2 * TRACK_PAD);
    const u = (clientX - r.left - TRACK_PAD) / usable;
    return round3(Math.max(0, Math.min(1, u)) * clip.duration);
  };

  /** Pointer capture keeps a drag alive outside the element — but a synthetic
   *  or already-released pointer id throws, and that must not abort the
   *  gesture (same guard as PolicyPanel's chip drags). */
  const capture = (e: React.PointerEvent<HTMLDivElement>) => {
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // no capture — the gesture still works through normal bubbling
    }
  };

  const scrub = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragKey.current !== null) return;
    setPlaying(false);
    capture(e);
    seek(timeAtX(e.clientX));
  };

  const scrubMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragKey.current !== null || e.buttons === 0) return;
    seek(timeAtX(e.clientX));
  };

  const keyDown = (i: number) => (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    setPlaying(false);
    seek(clip.keys[i].t);
    if (i === 0) return; // pinned: the contract wants a key at exactly t = 0
    dragKey.current = i;
    capture(e);
  };

  const keyMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const i = dragKey.current;
    if (i === null) return;
    e.stopPropagation();
    const c = clipRef.current;
    // Clamp strictly between neighbours: retiming must never reorder keys or
    // collide two times (both are contract violations downstream).
    const lo = (c.keys[i - 1]?.t ?? 0) + 0.01;
    const hi = (c.keys[i + 1]?.t ?? c.duration) - (c.keys[i + 1] ? 0.01 : 0);
    const t = round3(Math.max(lo, Math.min(hi, timeAtX(e.clientX))));
    setClip((cc) => ({
      ...cc,
      keys: cc.keys.map((k, n) => (n === i ? { ...k, t } : k)),
    }));
    setPlayhead(t);
  };

  const keyUp = () => {
    dragKey.current = null;
  };

  // --- render --------------------------------------------------------------

  if (!open)
    return (
      <button
        onClick={() => setOpen(true)}
        title="关键帧动作编辑器 —— 摆姿势、打关键帧、存成动作片段"
        style={{
          position: "absolute",
          // 编辑类的东西让到左下角；正中留给 🎮 遥控（每节课按得最多的那个）。
          bottom: 14,
          left: 14,
          background: "rgba(14,16,20,0.86)",
          color: "#e8e6e1",
          border: "1px solid rgba(255,255,255,0.12)",
          borderRadius: 10,
          padding: "8px 12px",
          fontFamily: mono,
          fontSize: 12,
          cursor: "pointer",
          backdropFilter: "blur(6px)",
          zIndex: 20,
        }}
      >
        🎬 动作
      </button>
    );

  const jointRows = (group: string) =>
    (meta?.joints ?? []).filter((j) => j.group === group);
  // The switch shows every body this editor can POSE — `animate`, which the
  // lab answers by asking the body (a `PoseScratch` needs effectors, soles
  // and a base link, and `pose_scratch("mars")` died on the last of those
  // the moment a wheeled body was registered). A lab too old to send the
  // flag listed only posable bodies anyway, so an absent one means yes.
  // A lab without /robots lists none and the editor is the duck's, as it
  // always was.
  const robotChips = robots.filter((r) => r.animate !== false);
  const effectors = meta?.effectors ?? [];
  const selectedEffector = animStore.selectedEffector;

  return (
    <div
      ref={(el) => {
        // ◎ focus frames the robot above this panel — it needs the real rect.
        animStore.panelEl = el;
      }}
      // Armed-chip guard: nearestDuck projects screen positions with an 80px
      // radius, so a click in this panel would otherwise assign to a duck
      // behind it.
      data-policy-ui
      style={{
        position: "absolute",
        // 左侧栏 + 竖到底：老师要一边摆姿势一边看关节条，面板做成一条通高的
        // 侧栏，3D 舞台右侧整块留出来给鸭子。四周各留 16px，别贴着屏幕边。
        left: 16,
        top: 62,
        bottom: 62,
        width: "min(480px, max(300px, calc(100vw - 430px)))",
        display: "flex",
        flexDirection: "column",
        background: "rgba(14, 16, 20, 0.88)",
        border: "1px solid rgba(255,255,255,0.09)",
        borderRadius: 10,
        color: "#e8e6e1",
        fontFamily: mono,
        fontSize: 12,
        lineHeight: 1.5,
        backdropFilter: "blur(6px)",
        zIndex: 20,
        overflow: "hidden",
      }}
    >
      {/* ---- header ---- */}
      <div
        style={{
          padding: "7px 12px",
          fontWeight: 700,
          fontSize: 13,
          borderBottom: "1px solid rgba(255,255,255,0.08)",
          display: "flex",
          alignItems: "center",
          gap: 8,
          flexShrink: 0,
        }}
      >
        <span style={{ flex: 1 }}>🎬 animate</span>
        {/* the robot switch: one chip per body the lab can pose */}
        {robotChips.map((r) => {
          const active = r.id === robot;
          return (
            <button
              key={r.id}
              style={{
                ...btn,
                padding: "2px 7px",
                opacity: r.ready ? 1 : 0.45,
                cursor: r.ready ? "pointer" : "not-allowed",
                ...(active
                  ? { color: "#8ee6d6", border: "1px solid rgba(95,208,189,0.55)", background: "#0e2a26" }
                  : {}),
              }}
              disabled={!r.ready}
              title={
                r.ready
                  ? `pose the ${r.title} (${r.numJoints} joints)`
                  : `uv run fetch-robot ${r.id}`
              }
              onClick={() => {
                if (r.id !== robot) switchRobot(r.id);
              }}
            >
              {robotChipLabel(r)}
            </button>
          );
        })}
        <button
          style={btn}
          title="frame the preview robot"
          onClick={() => {
            animStore.focusRequest = 1;
          }}
        >
          ◎ focus
        </button>
        <button
          onClick={() => setOpen(false)}
          title="collapse"
          style={{
            background: "none",
            border: "none",
            color: "#8b93a3",
            cursor: "pointer",
            fontFamily: mono,
            fontSize: 12,
            padding: "0 4px",
          }}
        >
          —
        </button>
      </div>

      {metaErr && (
        <div style={{ color: "#e07a5f", padding: "6px 12px" }}>
          ⚠ can&apos;t reach the lab&apos;s /joints{robot !== "microduck" ? `?robot=${robot}` : ""} on :8788 — {metaErr}
        </div>
      )}

      {/* ---- clip bar：名字/时长一行，动作按钮单独一行并居中 ---- */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: 6,
          padding: "7px 12px",
          borderBottom: "1px solid rgba(255,255,255,0.06)",
          flexShrink: 0,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <input
            value={clip.name}
            onChange={(e) => setClip((c) => ({ ...c, name: e.target.value }))}
            placeholder="片段名称"
            title="已保存为 clips/<name>.json"
            style={{ ...field, flex: 1, minWidth: 90, width: "auto" }}
          />
          <label style={{ color: "#8b93a3", fontSize: 10, display: "flex", alignItems: "center", gap: 4 }}>
            时长
            <input
              type="number"
              min={0.1}
              max={120}
              step={0.05}
              value={clip.duration}
              onChange={(e) => setDuration(Number(e.target.value))}
              style={{ ...field, width: 52 }}
            />
            秒
          </label>
          <label
            style={{ color: "#8b93a3", fontSize: 10, display: "flex", alignItems: "center", gap: 3 }}
            title="循环播放片段（RL 侧会读取这个标记）"
          >
            <input
              type="checkbox"
              checked={clip.loop}
              onChange={(e) => setClip((c) => ({ ...c, loop: e.target.checked }))}
            />
            循环
          </label>
        </div>
        <div style={{ margin: "8px 0 2px" }}>
          {aiChat.slice(-6).map((m, i) => (
            <div key={i} style={{ fontSize: 11, lineHeight: 1.5,
                                  color: m.role === "you" ? "#8b93a3" : "#9fb4d8" }}>
              {m.role === "you" ? "你：" : "✨ "}{m.text}
            </div>
          ))}
          <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 4 }}>
            <input
              value={aiPrompt}
              onChange={(e) => setAiPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") (clip.keys.length ? aiRevise() : aiGenerate());
              }}
              placeholder={clip.keys.length ? "接着说想改哪儿，例如：张开再慢一点、中间加个停顿" : "一句话描述动作，例如：慢慢抬头、向右歪头再站直"}
              title="回车：有动作时=继续改，空动作时=从零生成"
              style={{ flex: 1, minWidth: 0, background: "#111520", color: "#dfe5f0",
                       border: "1px solid #2a3140", borderRadius: 6, padding: "4px 8px", fontSize: 12 }}
            />
            <button style={btn} onClick={aiGenerate} disabled={aiBusy || aiEditBusy || !aiPrompt.trim()}
                    title="从这句话生成一段新动作（替换整条时间轴）">
              {aiBusy ? "…" : "✨ 生成"}
            </button>
            <button style={btn} onClick={aiRevise} disabled={aiEditBusy || aiBusy || !aiPrompt.trim() || !clip.keys.length}
                    title="在当前时间轴上继续改（可反复对话）">
              {aiEditBusy ? "…" : "🛠 改"}
            </button>
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6, justifyContent: "center", flexWrap: "wrap" }}>
          <button style={btn} onClick={() => save()} disabled={saving} title="保存到 clips/（同名覆盖）">
            {saving ? "…" : "💾 保存"}
          </button>
          <button style={btn} onClick={saveAsCopy} disabled={saving} title="另存为一个新名字，原文件不动">
            ⧉ 另存
          </button>
          <button style={btn} onClick={() => setBrowsing((b) => !b)} title="动作列表">
            📂 {clips.length}
          </button>
          <button
            style={{ ...btn, color: "#e8c87d", borderColor: "rgba(216,198,125,0.4)" }}
            onClick={trainThis}
            title="保存后用这个片段训练一个策略"
          >
            ⚡ 训练这个
          </button>
        </div>
      </div>

      {problem && (
        <div style={{ color: "#e8b24a", padding: "4px 12px", fontSize: 10, flexShrink: 0 }}>
          ⚠ {problem}
        </div>
      )}

      {browsing && (
        <div
          style={{
            borderBottom: "1px solid rgba(255,255,255,0.06)",
            padding: "5px 12px 7px",
            flexShrink: 0,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 5, marginBottom: 5 }}>
            <span style={{ color: "#a5adbb", fontSize: 10, fontWeight: 600 }}>
              🎬 动作列表
            </span>
            <span style={{ color: "#5f6878", fontSize: 10 }}>
              {shown.length}/{clips.length}
            </span>
            {(
              [
                ["all", "全部"],
                ["mine", "我的"],
                ["ai", "🤖 AI"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                style={{
                  ...btn,
                  fontSize: 10,
                  padding: "2px 6px",
                  color: filter === k ? "#12161e" : "#9fb4d8",
                  background: filter === k ? "#9fb4d8" : "#1c2230",
                }}
                onClick={() => setFilter(k)}
              >
                {label}
              </button>
            ))}
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="搜名字"
              style={{ ...field, flex: 1, minWidth: 40, fontSize: 10, padding: "2px 5px" }}
            />
          </div>

          {/* 列表只占一小段：它上面是筛选、下面是关节滑条，滑条才是干活的地方 */}
          <div style={{ maxHeight: 112, overflowY: "auto" }}>
            {!shown.length && (
              <div style={{ color: "#8b93a3", fontSize: 10 }}>
                {clips.length ? "没有符合筛选的动作" : "还没有保存过动作 —— 摆好姿势按 💾 保存"}
              </div>
            )}
            {shown.map((c) => {
              const isMine = LAB_SEAT !== null && c.owner === LAB_SEAT;
              // 公共片段（owner 为空）学生不能覆盖，只能「⧉ 另存」成自己的名字
              // —— 服务端一直是这个口径，前端以前把按钮点亮了，点了才吃 403。
              const may = LAB_SEAT === null || isMine || LAB_TEACHER;
              const mayDelete = LAB_SEAT === null || isMine || LAB_TEACHER;
              return (
                <div
                  key={c.name}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 5,
                    margin: "2px 0",
                    opacity: may ? 1 : 0.72,
                  }}
                >
                  <button
                    style={{ ...btn, flex: 1, minWidth: 0, textAlign: "left", overflow: "hidden", textOverflow: "ellipsis" }}
                    onClick={() => openClip(c.name)}
                    title={`装进编辑器：${c.name}`}
                  >
                    {c.from === "ai" ? "🤖 " : "🎬 "}
                    {c.name}
                  </button>
                  <span
                    style={{
                      fontSize: 9,
                      color: c.owner == null ? "#8b93a3" : isMine ? "#8fd18b" : "#c9a6e8",
                      flexShrink: 0,
                      maxWidth: 62,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                    title={c.owner == null ? "公共动作（只读）" : `${c.ownerTag} 的动作`}
                  >
                    {c.ownerTag ?? "公共"}
                  </span>
                  <span style={{ color: "#8b93a3", fontSize: 9, flexShrink: 0 }}>
                    {c.keys?.length ?? 0}帧·{round3(c.duration)}s
                  </span>
                  <button
                    style={{ ...btn, padding: "2px 5px" }}
                    title="在 3D 里播放预览"
                    onClick={() => openClip(c.name, true)}
                  >
                    ▶
                  </button>
                  <button
                    style={{ ...btn, color: "#e8c87d", padding: "2px 5px" }}
                    title={`用「${c.name}」训练一个策略`}
                    onClick={() => trainClip(c.name)}
                  >
                    ⚡
                  </button>
                  <button
                    style={{
                      ...btn,
                      color: mayDelete ? "#e07a5f" : "#4b5361",
                      padding: "2px 5px",
                    }}
                    title={
                      mayDelete
                        ? `删除「${c.name}」`
                        : `「${c.name}」是 ${c.ownerTag} 的，只有本人和老师能删`
                    }
                    onClick={() => (mayDelete ? dropClip(c) : pushToast(`⚠ 「${c.name}」是 ${c.ownerTag} 的，只有本人和老师能删`))}
                  >
                    🗑
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ---- timeline ---- */}
      <div style={{ padding: "8px 12px", flexShrink: 0 }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 6,
            marginBottom: 5,
            flexWrap: "wrap",
            rowGap: 4,
          }}
        >
          <button style={btn} title="back to start" onClick={() => { setPlaying(false); seek(0); }}>
            ⏮
          </button>
          <button style={btn} onClick={() => setPlaying((p) => !p)} title="play / pause">
            {playing ? "⏸" : "▶"}
          </button>
          <button style={btn} onClick={addKey} title="key the current pose at the playhead">
            ◆ key
          </button>
          <button
            style={{ ...btn, opacity: keyIdx > 0 ? 1 : 0.4 }}
            onClick={deleteKey}
            disabled={keyIdx <= 0}
            title={
              keyIdx > 0
                ? "delete the key under the playhead"
                : keyIdx === 0
                  ? "the first key anchors t = 0 and can't be deleted"
                  : "no key under the playhead"
            }
          >
            ✕ key
          </button>
          <div style={{ flex: 1 }} />
          <span style={{ color: keyIdx >= 0 ? "#ffd166" : "#8b93a3", fontSize: 10, whiteSpace: "nowrap" }}>
            {keyIdx >= 0 ? `● on key ${keyIdx + 1} — edits auto-key` : "○ unkeyed pose"}
          </span>
          <span style={{ color: "#a5adbb", fontSize: 11, whiteSpace: "nowrap" }}>
            {playhead.toFixed(2)} / {clip.duration.toFixed(2)}s
          </span>
        </div>

        <div
          ref={trackRef}
          onPointerDown={scrub}
          onPointerMove={(e) => {
            scrubMove(e);
            keyMove(e);
          }}
          onPointerUp={keyUp}
          style={{
            position: "relative",
            height: 44,
            background: "#12161e",
            border: "1px solid rgba(255,255,255,0.08)",
            borderRadius: 7,
            cursor: "ew-resize",
            touchAction: "none",
            userSelect: "none",
          }}
        >
          {/* second gridlines */}
          {Array.from({ length: Math.floor(clip.duration * 4) + 1 }, (_, i) => i / 4)
            .filter((t) => t > 0 && t < clip.duration)
            .map((t) => (
              <div
                key={t}
                style={{
                  position: "absolute",
                  left: `calc(${TRACK_PAD}px + ${(t / clip.duration) * 100}% - ${
                    (TRACK_PAD * 2 * t) / clip.duration
                  }px)`,
                  top: 6,
                  bottom: 6,
                  width: 1,
                  background:
                    Math.abs(t % 1) < 1e-6 ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.06)",
                }}
              />
            ))}

          {/* key markers */}
          {clip.keys.map((k, i) => {
            const u = clip.duration > 0 ? k.t / clip.duration : 0;
            const isHere = i === keyIdx;
            return (
              <div
                key={i}
                onPointerDown={keyDown(i)}
                onPointerMove={keyMove}
                onPointerUp={keyUp}
                title={
                  i === 0
                    ? "t = 0 — the clip's anchor key (fixed)"
                    : `key ${i + 1} at ${k.t.toFixed(2)}s — drag to retime`
                }
                style={{
                  position: "absolute",
                  left: `calc(${TRACK_PAD}px + ${u * 100}% - ${TRACK_PAD * 2 * u}px)`,
                  top: 7,
                  width: 13,
                  height: 13,
                  marginLeft: -6.5,
                  transform: "rotate(45deg)",
                  background: isHere ? "#ffd166" : "#7db8d8",
                  border: `1px solid ${isHere ? "#fff0c2" : "rgba(255,255,255,0.35)"}`,
                  borderRadius: 2,
                  cursor: i === 0 ? "not-allowed" : "grab",
                  touchAction: "none",
                  zIndex: 3,
                }}
              />
            );
          })}
          {clip.keys.map((k, i) => {
            const u = clip.duration > 0 ? k.t / clip.duration : 0;
            return (
              <div
                key={`t${i}`}
                style={{
                  position: "absolute",
                  left: `calc(${TRACK_PAD}px + ${u * 100}% - ${TRACK_PAD * 2 * u}px)`,
                  bottom: 4,
                  transform: "translateX(-50%)",
                  color: i === keyIdx ? "#ffd166" : "#7f8798",
                  fontSize: 9,
                  pointerEvents: "none",
                  whiteSpace: "nowrap",
                }}
              >
                {k.t.toFixed(2)}
              </div>
            );
          })}

          {/* playhead */}
          <div
            style={{
              position: "absolute",
              left: `calc(${TRACK_PAD}px + ${
                (clip.duration > 0 ? playhead / clip.duration : 0) * 100
              }% - ${(TRACK_PAD * 2 * (clip.duration > 0 ? playhead / clip.duration : 0))}px)`,
              top: 2,
              bottom: 2,
              width: 2,
              marginLeft: -1,
              background: "#7dd87d",
              boxShadow: "0 0 6px rgba(125,216,125,0.6)",
              pointerEvents: "none",
              zIndex: 4,
            }}
          />
        </div>
      </div>

      {/* ---- scene-drag mode: what clicking the robot edits ---- */}
      {meta && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 6,
            padding: "0 12px 7px",
            flexShrink: 0,
          }}
        >
          <span style={{ color: "#8b93a3", fontSize: 10 }}>clicking the robot edits</span>
          <button
            style={{
              ...btn,
              // Full `border` shorthand, not borderColor: toggling a partial
              // override on and off makes React warn about conflicting styles.
              ...(mode === "joints"
                ? { color: "#ffd166", border: "1px solid rgba(255,209,102,0.55)", background: "#2a2612" }
                : {}),
            }}
            title="a click selects one servo; dragging rotates just that hinge"
            onClick={() => setMode("joints")}
          >
            🦴 joints
          </button>
          <button
            style={{
              ...btn,
              ...(mode === "rig"
                ? { color: "#8ee6d6", border: "1px solid rgba(95,208,189,0.55)", background: "#0e2a26" }
                : {}),
            }}
            title="a click selects the rig control for that part (feet → toes, thigh → swing, shin → squat, trunk → lean, head → look, hip sides → sway/twist); dragging drives the whole coupling"
            onClick={() => setMode("rig")}
          >
            🎮 rig
          </button>
          <button
            style={{
              ...btn,
              ...(mode === "ik"
                ? { color: "#ffd166", border: "1px solid rgba(255,209,102,0.55)", background: "#2a2612" }
                : {}),
              opacity: effectors.length ? 1 : 0.45,
            }}
            disabled={!effectors.length}
            title={
              effectors.length
                ? "a click selects the IK handle for that limb (a foot, a hand, the head); dragging a handle asks the solver for the joints that put it there, the other feet held where they are"
                : "this lab's /joints lists no IK handles"
            }
            onClick={() => setMode("ik")}
          >
            🎯 ik
          </button>
          <div style={{ flex: 1 }} />
          <button
            style={{
              ...btn,
              ...(showBalance
                ? { color: "#7dd87d", border: "1px solid rgba(125,216,125,0.5)", background: "#11241a" }
                : {}),
            }}
            title="show where the centre of mass falls: a ball at the CoM, a plumb line, and a crosshair on the floor with the soles outlined under it — green inside a sole, blue inside the two-foot stance, amber outside"
            onClick={() => {
              const next = !showBalance;
              setShowMarker(next);
              // Seed the row from the store's last read, so turning the
              // marker on says something before the pose round-trip lands.
              if (next) setBalance(animStore.balance);
            }}
          >
            ⊕ balance
          </button>
        </div>
      )}

      {/* ---- balance: where the CoM lands relative to the soles ---- */}
      {meta && showBalance && (
        <div
          style={{ padding: "0 12px 7px", fontSize: 10, flexShrink: 0 }}
          title={
            balance
              ? `signed distance from the CoM's ground projection to each sole's footprint (positive = inside): left ${balance.feet.left.marginMm} mm${balance.feet.left.grounded ? "" : " (in the air)"}, right ${balance.feet.right.marginMm} mm${balance.feet.right.grounded ? "" : " (in the air)"}; to the stance (the hull of the grounded soles): ${balance.support.marginMm} mm.\nA STATIC check: no velocity, no momentum, no ankle torque. It says how hard this pose is to hold, not whether the robot stands.`
              : undefined
          }
        >
          {balance ? (
            <span style={{ color: balanceColor(balance) }}>
              ⊕ CoM {balanceLabel(balance)}
              <span style={{ color: "#566072" }}> · static, no momentum</span>
            </span>
          ) : (
            <span style={{ color: "#8b93a3" }}>
              {animStore.bodies ? "⊕ this lab's /pose doesn't report balance" : "⊕ …"}
            </span>
          )}
        </div>
      )}

      {/* ---- joints ---- */}
      {/* flex:1 + minHeight:0 —— 面板现在是通高侧栏，关节条吃掉剩下的高度自己滚，
          以前它是按内容撑开的，一撑就顶到面板外面（"看不到拖动条"就是这个） */}
      <div style={{ overflowY: "auto", padding: "0 12px 8px", flex: 1, minHeight: 0 }}>
        {!meta && !metaErr && (
          <div style={{ color: "#8b93a3", padding: "8px 0" }}>loading joint limits…</div>
        )}
        {meta && (
          <>
            {rigVectors.length > 0 && (
              <>
                <div
                  style={{ color: "#8b93a3", fontSize: 10, margin: "6px 0 2px" }}
                  title="each control drives several servos in a fixed coupling; its range ends where the first servo hits its MJCF limit"
                >
                  🎮 rig
                </div>
                {rigVectors.map((v) => (
                  <RigRow
                    key={v.ctrl.id}
                    v={v}
                    pose={pose}
                    selected={animStore.selectedRig?.id === v.ctrl.id}
                    onSelect={() => selectRig(v)}
                    onChange={(x) => setRig(v, x)}
                  />
                ))}
              </>
            )}
            {mode === "ik" && effectors.length > 0 && (
              <>
                <div
                  style={{ color: "#8b93a3", fontSize: 10, margin: "6px 0 2px" }}
                  title="each handle is a point the solver can be asked to put somewhere: drag it in the scene, and the joints on that limb follow. The readout is how far short the last solve fell."
                >
                  🎯 ik handles
                </div>
                {effectors.map((e) => {
                  const sel = selectedEffector === e.id;
                  const short = residualLabel(ikResidual[e.id]);
                  return (
                    <div
                      key={e.id}
                      onPointerDown={() => {
                        setMode("ik");
                        setSelectedEffector(e.id);
                      }}
                      title={`${e.label} — ${e.kind} on ${e.bodyName}; the solver may move ${e.chain.length} joint${e.chain.length === 1 ? "" : "s"}`}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 6,
                        height: 21,
                        padding: "0 4px",
                        margin: "0 -4px",
                        borderRadius: 5,
                        background: sel ? "rgba(255,209,102,0.12)" : "transparent",
                        cursor: "pointer",
                      }}
                    >
                      <span style={{ width: 74, flexShrink: 0, fontSize: 10, color: sel ? "#ffd166" : "#a5adbb" }}>
                        {e.kind === "foot" ? "🦶" : e.kind === "hand" ? "✋" : "👤"} {e.label}
                      </span>
                      <span style={{ flex: 1, fontSize: 9, color: short ? "#e8b24a" : "#566072" }}>
                        {short ?? (sel ? "drag the handle in the scene" : "")}
                      </span>
                    </div>
                  );
                })}
              </>
            )}
            <div style={{ color: "#8b93a3", fontSize: 10, margin: "6px 0 2px" }}>trunk</div>
            <JointRow
              label="root pitch"
              hint="− lean back"
              min={meta.rootPitchRange[0]}
              max={meta.rootPitchRange[1]}
              value={pose.rootPitch}
              def={0}
              selected={selected === ROOT_SEL}
              onSelect={() => {
                setMode("joints"); // symmetric with rig rows: row click sets the scene mode
                setSelected(ROOT_SEL);
              }}
              onChange={(v) => setJoint(ROOT_SEL, v)}
            />
            {meta.groups.map((g) => (
              <div key={g}>
                <div style={{ color: "#8b93a3", fontSize: 10, margin: "6px 0 2px" }}>{g}</div>
                {jointRows(g).map((j) => (
                  <JointRow
                    key={j.name}
                    label={jointLabel(j.name)}
                    min={j.min}
                    max={j.max}
                    value={pose.joints[j.index] ?? 0}
                    def={j.default}
                    selected={selected === j.index}
                    onSelect={() => {
                      setMode("joints");
                      setSelected(j.index);
                    }}
                    onChange={(v) => setJoint(j.index, v)}
                  />
                ))}
              </div>
            ))}
            <div style={{ display: "flex", gap: 6, marginTop: 8 }}>
              <button
                style={btn}
                title="every joint back to DEFAULT_POSE"
                onClick={() => applyPose(defaultPose(meta))}
              >
                ↺ default pose
              </button>
              <button
                style={btn}
                title="start over: one key at t = 0, standing"
                onClick={() => {
                  const c = newClip(meta, clip.name);
                  setClip(c);
                  clipRef.current = c;
                  setPlaying(false);
                  setPlayhead(0);
                  setPose(sampleClip(c, 0, meta.numJoints));
                }}
              >
                ✧ new clip
              </button>
            </div>
          </>
        )}
        <div style={{ color: "#566072", fontSize: 9, marginTop: 8, lineHeight: 1.45 }}>
          click a body part to edit it — 🦴 drags one servo, 🎮 drags that
          part&apos;s rig control (feet→toes, thigh→swing, shin→squat,
          trunk→lean, head→look, shift = fine), 🎯 drags that limb&apos;s
          IK handle in the view plane and the solver finds the joints (the
          other feet stay planted; an amber handle is a point the limb
          can&apos;t reach) · the ⇕ handle drags the selected rig control
          (squat when none) and parks on the part it moves ·
          rig sliders end where a servo hits its limit — hover one to see
          which · keys interpolate linearly and the RL side resamples the
          saved clip at 50 Hz
          {poseErr && <span style={{ color: "#e07a5f" }}> · preview: {poseErr}</span>}
        </div>
      </div>
    </div>
  );
}

/** Typed exact-value entry, shared by joint and rig rows: exact values (0
 *  above all) are what an animator reaches for, and nudging a slider onto one
 *  is a fight. Local draft while focused so a half-typed "-" or "0." isn't
 *  parsed and snapped out from under the cursor; commit on Enter or blur,
 *  Escape reverts, and the value is clamped into [min, max] on the way in. */
function ValueField({
  value,
  min,
  max,
  color,
  title,
  onChange,
}: {
  value: number;
  min: number;
  max: number;
  color: string;
  title?: string;
  onChange: (v: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const commitDraft = () => {
    if (draft == null) return;
    const n = Number(draft.trim());
    if (draft.trim() !== "" && Number.isFinite(n))
      onChange(round3(Math.max(min, Math.min(max, n))));
  };
  return (
    <input
      value={draft ?? value.toFixed(3)}
      onClick={(e) => e.stopPropagation()}
      onFocus={(e) => {
        setDraft(value.toFixed(3));
        e.currentTarget.select();
      }}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => {
        commitDraft();
        setDraft(null);
      }}
      onKeyDown={(e) => {
        e.stopPropagation();   // R restarts the sim; don't while typing
        if (e.key === "Enter") {
          commitDraft();
          e.currentTarget.blur();
        } else if (e.key === "Escape") {
          setDraft(null);
          e.currentTarget.blur();
        }
      }}
      title={title ?? `type an exact value (${min.toFixed(2)} … ${max.toFixed(2)} rad)`}
      style={{
        width: 52,
        flexShrink: 0,
        textAlign: "right",
        fontSize: 10,
        fontFamily: mono,
        color,
        background: draft != null ? "rgba(255,255,255,0.08)" : "transparent",
        border: "1px solid",
        borderColor: draft != null ? "rgba(255,209,102,0.5)" : "transparent",
        borderRadius: 4,
        padding: "1px 3px",
        outline: "none",
      }}
    />
  );
}

/** One rig control: a macro slider over coupled joints. The range is computed
 *  from the CURRENT pose — it is exactly how far this control can go before
 *  some servo hits its MJCF limit, and the tooltip names that servo, because
 *  "why won't it squat lower" deserves a real answer. */
function RigRow({
  v,
  pose,
  selected,
  onSelect,
  onChange,
}: {
  v: RigVector;
  pose: Pose;
  selected: boolean;
  onSelect: () => void;
  onChange: (value: number) => void;
}) {
  const value = rigMeasure(v, pose);
  // round3(…) || 0 folds the projection's float dust (and −0) into true zero
  // so the readout never says “−0.000”.
  const shown = round3(value) || 0;
  const r = rigRange(v, pose);
  // A degenerate range (some servo already pinned by a raw-joint edit) still
  // renders — the slider just has nowhere to go, which is itself the answer.
  const min = Math.min(r.min, value);
  const max = Math.max(r.max, value);
  const atLimit = value <= r.min + 1e-4 || value >= r.max - 1e-4;
  const joints = v.parts
    .map((p) => p.name.replace(/_joint$/, "").replace(/^(left|right)_/, (m) => (m[0] === "l" ? "L " : "R ")))
    .join(", ");
  return (
    <div
      onPointerDown={onSelect}
      style={{
        display: "flex",
        alignItems: "center",
        gap: 6,
        height: 21,
        padding: "0 4px",
        margin: "0 -4px",
        borderRadius: 5,
        background: selected ? "rgba(95,208,189,0.13)" : "transparent",
        cursor: "pointer",
      }}
    >
      <span
        style={{ width: 74, flexShrink: 0, fontSize: 10, color: selected ? "#8ee6d6" : "#6fbfae", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
        title={`${v.ctrl.title}\ndrives: ${joints}`}
      >
        {v.ctrl.label}
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={0.005}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        title={`${shown.toFixed(3)} rad · − end: ${r.minBy} at its limit · + end: ${r.maxBy} at its limit`}
        style={{ flex: 1, minWidth: 60, height: 12, accentColor: selected ? "#8ee6d6" : "#5fd0bd" }}
      />
      <ValueField
        value={shown}
        min={r.min}
        max={r.max}
        color={atLimit ? "#e8b24a" : "#e8e6e1"}
        title={
          atLimit
            ? `at the rig limit — ${value <= r.min + 1e-4 ? r.minBy : r.maxBy} has no travel left`
            : undefined
        }
        onChange={onChange}
      />
      <span
        style={{ width: 78, flexShrink: 0, textAlign: "right", fontSize: 9, color: "#566072" }}
        title={`travel from here: ${r.min.toFixed(2)} … ${r.max.toFixed(2)} rad (ends at ${r.minBy} / ${r.maxBy})`}
      >
        {v.ctrl.hint}
      </span>
      <button
        onClick={() => onChange(0)}
        title="back to the default pose along this control"
        style={{ background: "none", border: "none", color: "#8b93a3", cursor: "pointer", fontFamily: mono, fontSize: 11, padding: "0 2px", flexShrink: 0 }}
      >
        ↺
      </button>
    </div>
  );
}

/** One joint: name, limit-clamped slider, readout, reset. The limits are the
 *  MJCF's own (`model.jnt_range`, served by /joints) — shown, not just
 *  enforced, because "why won't this bend further" is the first question an
 *  animator asks. */
function JointRow({
  label,
  hint,
  min,
  max,
  value,
  def,
  selected,
  onSelect,
  onChange,
}: {
  label: string;
  hint?: string;
  min: number;
  max: number;
  value: number;
  def: number;
  selected: boolean;
  onSelect: () => void;
  onChange: (v: number) => void;
}) {
  const atLimit = value <= min + 1e-4 || value >= max - 1e-4;
  return (
    <div
      onPointerDown={onSelect}
      style={{
        display: "flex",
        alignItems: "center",
        gap: 6,
        height: 21,
        padding: "0 4px",
        margin: "0 -4px",
        borderRadius: 5,
        background: selected ? "rgba(255,209,102,0.12)" : "transparent",
        cursor: "pointer",
      }}
    >
      <span
        style={{
          width: 74,
          flexShrink: 0,
          fontSize: 10,
          color: selected ? "#ffd166" : "#a5adbb",
          overflow: "hidden",
          textOverflow: "ellipsis",
          whiteSpace: "nowrap",
        }}
      >
        {label}
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={0.005}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        title={`${label}: ${min.toFixed(3)} … ${max.toFixed(3)} rad`}
        style={{
          flex: 1,
          minWidth: 60,
          height: 12,
          accentColor: selected ? "#ffd166" : "#7db8d8",
        }}
      />
      <ValueField
        value={value}
        min={min}
        max={max}
        color={atLimit ? "#e8b24a" : "#e8e6e1"}
        onChange={onChange}
      />
      <span
        style={{ width: 78, flexShrink: 0, textAlign: "right", fontSize: 9, color: "#566072" }}
        title="joint limits from the MJCF"
      >
        {hint ?? `${min.toFixed(2)}…${max.toFixed(2)}`}
      </span>
      <button
        onClick={(e) => {
          e.stopPropagation();
          onChange(def);
        }}
        title={`reset to ${def.toFixed(3)}`}
        style={{
          background: "none",
          border: "none",
          color: "#8b93a3",
          cursor: "pointer",
          fontFamily: mono,
          fontSize: 11,
          padding: "0 2px",
          flexShrink: 0,
        }}
      >
        ↺
      </button>
    </div>
  );
}
