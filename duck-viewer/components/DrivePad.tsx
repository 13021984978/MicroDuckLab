"use client";

// 🎮 遥控 — one duck per seat, one pair of hands per duck.
//
// Select a duck (click it on the stage or its row), press 遥控, and WASD walks
// it. The server decides who may hold the sticks: the duck's owner, or either
// teacher (seat 0 / seat 13) — a student pressing 遥控 on someone else's duck
// gets one plain sentence back instead of a control that does nothing.
//
// 从 2026-12-03 起这是真物理：服务端把鸭子放进 MicroduckWalkEnv，摇杆写进
// `twist_cmd`，policies/alpha_walking.onnx（61 维观测 → 14 维关节目标）出步态，
// MuJoCo 积分，脚是踩在地上推的 —— 打滑、重心、摔倒都算真的。没有步态脑的机器
// 会明确报错，而不是偷偷退回"贴图式"的步态回放。
//
// 键盘归遥控所有：面板打开时 lib/camera 的相机键被挂起（`setCameraKeysSuspended`），
// 否则按住 W 走路，相机同时一路 dolly 到贴脸，按 A/D 转身画面却横移。

import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchPolicies,
  isTeacherSeat,
  LAB_SEAT,
  type LabClient,
  type DuckFrame,
  type Policy,
} from "@/lib/lab";
import { setCameraKeysSuspended } from "@/lib/camera";
import { assignDrag } from "@/lib/assign";
import { useSelectedDuck } from "@/lib/select";
import {
  clearSlot,
  clearSlotRects,
  getSlots,
  onSlotsChange,
  slotAt,
  slotPolicy,
  slotRects,
  SLOT_COUNT,
  type ActionSlot,
} from "@/lib/slots";
import { pushToast } from "./Toasts";

const mono = "ui-monospace, SFMono-Regular, Menlo, monospace";
// 摇杆刻度是标定出来的，不是拍脑袋：命令 0.6 m/s → 实测 0.33 m/s（这只步态脑
// 大概是"走"不是"跑"，跟得上但对 0.6 只兑现 55%），0.8 时 0.43 m/s 也稳。
// 转身命令 1.0 rad/s → 实测 ~29°/s，两只脚不打架、5 s 连转 145° 不摔。
const SPEED = 0.6;   // m/s commanded at full stick (~0.33 m/s actual)
const TURN = 1.0;    // rad/s commanded (~29 deg/s actual)
const SEND_MS = 110; // command refresh; the server's dead-man switch is 1.2 s

const TEACHER = isTeacherSeat(LAB_SEAT);

const KEYS: Record<string, [string, [number, number, number]]> = {
  w: ["w", [SPEED, 0, 0]],
  s: ["s", [-SPEED * 0.7, 0, 0]],
  a: ["a", [0, 0, TURN]],
  d: ["d", [0, 0, -TURN]],
  q: ["q", [0, SPEED * 0.6, 0]],
  e: ["e", [0, -SPEED * 0.6, 0]],
  arrowup: ["↑", [SPEED, 0, 0]],
  arrowdown: ["↓", [-SPEED * 0.7, 0, 0]],
  arrowleft: ["←", [0, 0, TURN]],
  arrowright: ["→", [0, 0, -TURN]],
};

function twistOf(held: Set<string>): [number, number, number] {
  let vx = 0;
  let vy = 0;
  let wz = 0;
  for (const k of held) {
    const row = KEYS[k];
    if (!row) continue;
    vx += row[1][0];
    vy += row[1][1];
    wz += row[1][2];
  }
  const clamp = (v: number, m: number) => Math.max(-m, Math.min(m, v));
  return [clamp(vx, SPEED), clamp(vy, SPEED * 0.6), clamp(wz, TURN)];
}

export function DrivePad({ clientRef }: { clientRef: React.RefObject<LabClient | null> }) {
  const selected = useSelectedDuck();
  const [duck, setDuck] = useState<DuckFrame | null>(null);
  const [open, setOpen] = useState(false);
  const [armed, setArmed] = useState(false);
  const [held, setHeld] = useState<string[]>([]);
  const heldRef = useRef<Set<string>>(new Set());
  const armedRef = useRef(false);
  const duckRef = useRef<string | null>(null);
  // 动作槽（1–5）：槽位是这台浏览器上的配置（lib/slots），动作脑列表来自服务端。
  const [slots, setSlots] = useState<ActionSlot[]>(() => getSlots());
  const [policies, setPolicies] = useState<Policy[]>([]);
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const slotRowRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => onSlotsChange(setSlots), []);

  // 动作脑列表：进面板时拿一次，装遥控时再拿一次（刚训完的动作要能被拖上来）。
  const refreshPolicies = useCallback(() => {
    fetchPolicies()
      .then((list) => setPolicies(list))
      .catch(() => setPolicies([]));
  }, []);
  useEffect(() => {
    if (!open) return;
    refreshPolicies();
  }, [open, refreshPolicies]);
  useEffect(() => {
    if (armed) refreshPolicies();
  }, [armed, refreshPolicies]);

  // 落点几何：policy chip 的拖拽是 pointer 事件（没有 HTML5 dragover），所以
  // 槽必须自己把矩形登记出去，PolicyPanel 在 pointerup 那一刻来问。
  useEffect(() => {
    const row = slotRowRef.current;
    if (!row) return;
    const measure = () => {
      clearSlotRects();
      const kids = Array.from(row.children) as HTMLElement[];
      kids.forEach((el, i) => {
        const r = el.getBoundingClientRect();
        slotRects.set(i + 1, { x: r.left, y: r.top, w: r.width, h: r.height });
      });
    };
    measure();
    window.addEventListener("resize", measure);
    window.addEventListener("scroll", measure, true);
    return () => {
      window.removeEventListener("resize", measure);
      window.removeEventListener("scroll", measure, true);
      clearSlotRects();
    };
  }, [open, armed]);

  // 拖动时把"鼠标正在哪个槽上"点亮（120 ms 一次，够手指看）。
  useEffect(() => {
    if (!armed) return;
    const id = window.setInterval(() => {
      setHoverSlot(assignDrag.mode === "drag" ? slotAt(assignDrag.px, assignDrag.py) : null);
    }, 120);
    return () => window.clearInterval(id);
  }, [armed]);

  // The frame is a 20-25 Hz WebSocket stream; polling it at 4 Hz is enough for
  // "whose duck is this / who is driving it" and costs nothing.
  useEffect(() => {
    const id = window.setInterval(() => {
      const f = clientRef.current?.frame;
      const d = selected ? (f?.ducks ?? []).find((x) => x.id === selected) ?? null : null;
      setDuck(d ? { ...d } : null);
    }, 250);
    return () => window.clearInterval(id);
  }, [clientRef, selected]);

  const release = useCallback(() => {
    const id = duckRef.current;
    if (id && armedRef.current) clientRef.current?.sendDrive(id, { on: false });
    armedRef.current = false;
    duckRef.current = null;
    heldRef.current.clear();
    setHeld([]);
    setArmed(false);
  }, [clientRef]);

  // Arm / disarm. A selection change disarms: the sticks belong to the duck
  // they were taken for, never to whatever happens to be selected next.
  useEffect(() => {
    if (!armed) return;
    if (!duck || duck.id !== duckRef.current) {
      release();
      return;
    }
  }, [armed, duck, release]);

  useEffect(() => () => release(), [release]);

  // 遥控拿着键盘的时候，WASD/QE/方向键不许再驱动相机 —— 否则按住 W 走路，相机
  // 同时 dolly 到贴脸；按 A/D 转身，画面却左右横移。松开遥控（或收起面板）即
  // 解锁。Viewer 的 keydown 是 capture 阶段注册的，所以这个开关必须在它之前
  // 生效，这就是把状态放在 lib/camera 里、而不是靠 stopPropagation 的原因。
  useEffect(() => {
    setCameraKeysSuspended(armed);
    return () => setCameraKeysSuspended(false);
  }, [armed]);

  useEffect(() => {
    if (!armed) return;
    const id = duckRef.current;
    if (!id) return;
    const timer = window.setInterval(() => {
      clientRef.current?.sendDrive(id, twistOf(heldRef.current));
    }, SEND_MS);
    return () => window.clearInterval(timer);
  }, [armed, clientRef]);

  /** 放一个动作槽：这段交给出那只动作脑，做完自动回到摇杆（走路不用停手）。 */
  const playSlot = useCallback(
    (n: number) => {
      const id = duckRef.current;
      if (!id) return;
      const slot = slots.find((s) => s.n === n);
      if (!slot) return;
      const p = slotPolicy(slot, policies);
      if (!p) {
        pushToast(
          slot.label
            ? `「${slot.label}」还没有训练好的动作 —— 去 🎓 教学 按 ${slot.recipe ?? "这个配方"} 练一个，或者从策略库拖别的动作到这个槽`
            : `第 ${n} 个槽还是空的：从左上策略库拖一个动作到这儿`
        );
        return;
      }
      clientRef.current?.sendDrive(id, { play: p.id });
    },
    [slots, policies, clientRef]
  );

  useEffect(() => {
    if (!armed) return;
    const isTyping = (t: EventTarget | null) => {
      const el = t as HTMLElement | null;
      return !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable);
    };
    const down = (e: KeyboardEvent) => {
      if (isTyping(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key.toLowerCase();
      // 1–5 = 动作槽。和 WASD 一样归遥控所有：按住不放只放一次（e.repeat）。
      if (/^[1-5]$/.test(k)) {
        e.preventDefault();
        if (!e.repeat) playSlot(Number(k));
        return;
      }
      if (!KEYS[k]) return;
      e.preventDefault();
      if (e.repeat) return;
      heldRef.current.add(k);
      setHeld([...heldRef.current]);
    };
    const up = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase();
      if (!KEYS[k]) return;
      heldRef.current.delete(k);
      setHeld([...heldRef.current]);
      if (heldRef.current.size === 0) {
        const id = duckRef.current;
        if (id) clientRef.current?.sendDrive(id, [0, 0, 0]);
      }
    };
    const blur = () => {
      heldRef.current.clear();
      setHeld([]);
      const id = duckRef.current;
      if (id) clientRef.current?.sendDrive(id, [0, 0, 0]);
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
    };
  }, [armed, clientRef, playSlot]);

  // 闭环动作的触发键：选中鸭子后按住 B 就磕（松手站回去）。
  // 不走"开始遥控"：遥控会把这只鸭子从它自己的大脑上摘下来交给摇杆，而磕头
  // 要的正好相反——大脑继续跑，只把姿态指令 twist[0] 翻成 1。W 仍是前进，
  // 这只鸭子不再把方向键当指令（服务端 bow_mode 见 policies/*.bow.json）。
  useEffect(() => {
    if (!selected) return;
    const isTyping = (t: EventTarget | null) => {
      const el = t as HTMLElement | null;
      return !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable);
    };
    let holding = false;
    let timer = 0;
    const stop = () => {
      if (!holding) return;
      holding = false;
      window.clearInterval(timer);
      clientRef.current?.sendBow(selected, false);
    };
    const down = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() !== "b") return;
      if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target)) return;
      e.preventDefault();
      if (holding) return;
      holding = true;
      clientRef.current?.sendBow(selected, true);
      // 服务端的持有窗口是 1.6 s（一次磕约 2 s）：每 1 s 续一次，手不松就一直磕。
      timer = window.setInterval(() => clientRef.current?.sendBow(selected, true), 1000);
    };
    const up = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() === "b") stop();
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", stop);
    return () => {
      stop();
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", stop);
    };
  }, [selected, clientRef]);

  if (!selected) return null;
  const mine = duck !== null && duck.seat != null && duck.seat === LAB_SEAT;
  const allowed = duck !== null && (mine || TEACHER);
  const takenByOther = !!duck?.driveTag && duck.drive !== LAB_SEAT;

  function arm() {
    if (!duck) return;
    const id = duck.id;
    duckRef.current = id;
    armedRef.current = true;
    clientRef.current?.sendDrive(id, { on: true });
    setArmed(true);
    setOpen(true);
  }

  const btn = (label: string, k: string, wide = false): React.ReactNode => (
    <button
      key={k}
      onMouseDown={() => {
        heldRef.current.add(k);
        setHeld([...heldRef.current]);
      }}
      onMouseUp={() => {
        heldRef.current.delete(k);
        setHeld([...heldRef.current]);
        const id = duckRef.current;
        if (id) clientRef.current?.sendDrive(id, [0, 0, 0]);
      }}
      onMouseLeave={() => heldRef.current.delete(k)}
      onTouchStart={(e) => {
        e.preventDefault();
        heldRef.current.add(k);
        setHeld([...heldRef.current]);
      }}
      onTouchEnd={() => {
        heldRef.current.delete(k);
        setHeld([...heldRef.current]);
        const id = duckRef.current;
        if (id) clientRef.current?.sendDrive(id, [0, 0, 0]);
      }}
      style={{
        width: wide ? 46 : 38,
        height: 34,
        borderRadius: 7,
        border: `1px solid ${held.includes(k) ? "#9fe0c4" : "rgba(255,255,255,0.16)"}`,
        background: held.includes(k) ? "rgba(80,180,140,0.25)" : "rgba(255,255,255,0.06)",
        color: "#e8e6e1",
        fontFamily: mono,
        fontSize: 13,
        cursor: "pointer",
        userSelect: "none",
      }}
    >
      {label}
    </button>
  );

  if (!open)
    return (
      <button
        onClick={() => {
          if (duck && !allowed) {
            pushToast(
              mine
                ? "这只鸭子还不能遥控"
                : `那是 ${duck.seatTag ?? "别人"} 的鸭子，只有老师能遥控`
            );
            return;
          }
          setOpen(true);
        }}
        title={allowed ? "WASD 遥控这只鸭子走路" : "只有主人和老师能遥控"}
        style={{
          position: "absolute",
          // 控制按钮在正下方 —— 它是每节课按得最多的一个，手往中间伸；编辑类的
          // 🎬 动作 让到左下角。
          left: "50%",
          transform: "translateX(-50%)",
          bottom: 14,
          background: allowed ? "rgba(14,16,20,0.86)" : "rgba(14,16,20,0.6)",
          color: allowed ? "#e8e6e1" : "#77808c",
          border: "1px solid rgba(255,255,255,0.12)",
          borderRadius: 10,
          padding: "7px 11px",
          fontFamily: mono,
          fontSize: 12,
          cursor: "pointer",
          backdropFilter: "blur(6px)",
          zIndex: 20,
        }}
      >
        🎮 遥控
      </button>
    );

  return (
    <div
      data-policy-ui
      style={{
        position: "absolute",
        // 面板开在触发按钮正上方（都是居中），不再落到左下角 —— 左下角现在是
        // 🎬 动作 的通高侧栏，压在那儿会被整块盖住。也别贴着屏幕底边，抬起来
        // 一点，鸭子不至于被整块挡住。
        left: "50%",
        transform: "translateX(-50%)",
        bottom: 76,
        width: 252,
        background: "rgba(14,16,20,0.9)",
        border: "1px solid rgba(255,255,255,0.12)",
        borderRadius: 10,
        padding: "9px 11px",
        color: "#e8e6e1",
        fontFamily: mono,
        fontSize: 12,
        backdropFilter: "blur(8px)",
        zIndex: 21,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <b>🎮 遥控</b>
        <span style={{ color: "#8b96a3", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {duck?.name ?? selected}
        </span>
        <button
          onClick={() => {
            release();
            setOpen(false);
          }}
          style={{
            marginLeft: "auto",
            background: "none",
            border: "none",
            color: "#8b96a3",
            cursor: "pointer",
            fontSize: 13,
          }}
          title="收起"
        >
          — 
        </button>
      </div>

      {!allowed && (
        <div style={{ marginTop: 6, color: "#f0a6a0", lineHeight: 1.5 }}>
          那是 {duck?.seatTag ?? "别人"} 的鸭子 —— 只有主人和老师能遥控。
        </div>
      )}

      {/* 嘴不在这个面板里：它在 🎬 动作页，和头关节同一组（见 AnimPanel）。 */}

      {allowed && !armed && (
        <>
          <div style={{ marginTop: 6, color: "#8b96a3", lineHeight: 1.5 }}>
            按下面的按钮开始。键盘交给鸭子：W/S 前后、A/D 转身、Q/E 横移。
          </div>
          <div style={{ marginTop: 4, color: "#6f7a87", lineHeight: 1.5 }}>
            真物理仿真 + 步态脑（不是步态回放）；面板开着时相机快捷键让位。
          </div>
          <button
            onClick={arm}
            style={{
              marginTop: 8,
              width: "100%",
              padding: "7px 0",
              borderRadius: 7,
              border: "1px solid #3f6f5f",
              background: "rgba(60,140,110,0.22)",
              color: "#9fe0c4",
              fontFamily: mono,
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            {takenByOther ? `${duck?.driveTag} 正在遥控 · 抢过来` : "开始遥控"}
          </button>
        </>
      )}

      {allowed && armed && (
        <>
          <div style={{ marginTop: 6, color: takenByOther ? "#f0d29a" : "#8b96a3", lineHeight: 1.5 }}>
            {takenByOther ? `${duck?.driveTag} 也在遥控这只鸭子` : "W/S 前后，A/D 转身，Q/E 横移 · 真物理步态"}
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6, alignItems: "center", marginTop: 8 }}>
            <div style={{ display: "flex", gap: 6 }}>{btn("W", "w")}</div>
            <div style={{ display: "flex", gap: 6 }}>
              {btn("A", "a")}
              {btn("S", "s")}
              {btn("D", "d")}
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              {btn("Q", "q")}
              {btn("E", "e")}
            </div>
          </div>

          {/* 动作槽：1–5。名字预置（前滚翻 / 捡东西 / 踢腿），4/5 空着等拖。
              拖动作上来 = 这个槽以后按数字就跑它；右键清空。 */}
          <div style={{ marginTop: 9, color: "#6f7a87", lineHeight: 1.4 }}>
            按 <b style={{ color: "#8b96a3" }}>1–5</b> 放一个动作（做完自动回到摇杆）
          </div>
          <div
            ref={slotRowRef}
            style={{
              display: "grid",
              gridTemplateColumns: `repeat(${SLOT_COUNT}, 1fr)`,
              gap: 5,
              marginTop: 5,
            }}
          >
            {slots.map((s) => {
              const p = slotPolicy(s, policies);
              const playing = !!p && duck?.act === p.id;
              // 显式拖上来的槽，名字以动作本身为准（旧 localStorage 里的陈旧
              // 预置名不必迁移，这里直接纠正）；配方位仍用预置名。
              const name = s.policy && p
                ? (p.title || p.label || s.label)
                : (s.label || (p ? p.title || p.label : ""));
              const hot = hoverSlot === s.n;
              return (
                <div
                  key={s.n}
                  data-slot={s.n}
                  onClick={() => playSlot(s.n)}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    clearSlot(s.n);
                    pushToast(`第 ${s.n} 个槽已清空`);
                  }}
                  title={
                    p
                      ? `${s.n} · ${name || p.title || p.label}\n${p.id}\n右键清空`
                      : s.label
                        ? `${s.n} · ${s.label}\n还没有训练好的动作（配方 ${s.recipe ?? "?"}）\n也可以从策略库拖别的动作到这个槽`
                        : `${s.n} · 空槽\n从策略库拖一个动作到这儿`
                  }
                  style={{
                    height: 46,
                    borderRadius: 7,
                    border: `1px solid ${
                      hot ? "#9fe0c4" : playing ? "#3f6f5f" : "rgba(255,255,255,0.14)"
                    }`,
                    background: hot
                      ? "rgba(80,180,140,0.3)"
                      : playing
                        ? "rgba(60,140,110,0.28)"
                        : "rgba(255,255,255,0.05)",
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: 1,
                    cursor: p ? "pointer" : "default",
                    userSelect: "none",
                    padding: "0 3px",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      fontFamily: mono,
                      fontSize: 11,
                      color: playing ? "#9fe0c4" : p ? "#d8dee8" : "#6f7a87",
                    }}
                  >
                    {s.n}
                  </div>
                  <div
                    style={{
                      fontSize: 9.5,
                      lineHeight: 1.2,
                      maxWidth: "100%",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                      color: p ? (playing ? "#9fe0c4" : "#8b96a3") : "#5d6672",
                    }}
                  >
                    {name || (p ? p.label : "拖动作")}
                  </div>
                </div>
              );
            })}
          </div>

          <button
            onClick={release}
            style={{
              marginTop: 9,
              width: "100%",
              padding: "6px 0",
              borderRadius: 7,
              border: "1px solid rgba(255,255,255,0.18)",
              background: "rgba(255,255,255,0.06)",
              color: "#d8dee8",
              fontFamily: mono,
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            交还（鸭子回自己的大脑）
          </button>
        </>
      )}
    </div>
  );
}

