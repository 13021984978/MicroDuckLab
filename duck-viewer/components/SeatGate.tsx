"use client";

// 登录门（2026-12-18 起）：
//   · 学生：12 个学生座位（学生1–学生12）直接点按钮进，每次新开页面都要选一次；
//   · 老师：4 个老师账号（老师1–老师4）不在按钮里出现，只能在输入框里输入管理员
//     密码（moonshot0–3，由服务器 /login/teacher 验证）登录；
//   · 同一个账号（同名学生座位 / 同名老师账号）同一时间只允许一个人在线 —— 有人
//     正在用时，别人点这个座位或输这个密码都进不去（服务器按 WS 占座把关）。
//
// The page cannot load without a seat: the lab needs one to know whose duck a
// spawn belongs to, and a duck with no owner is nobody's to remove.

import { useCallback, useEffect, useState, type ReactNode } from "react";

import {
  LAB_HTTP,
  LAB_SEAT,
  STUDENT_SEATS,
  readSeat,
  seatName,
  writeSeat,
} from "@/lib/lab";

interface SeatInfo {
  seat: number;
  tag: string;
  color: string;
  teacher?: boolean;
  online?: boolean;
  ducks: number;
  live: number;
}

// Must match SEAT_COLORS in viz_server.py（16 个座位各一色）。
const COLORS = [
  "#e0574f", "#e08a3c", "#d8b53c", "#7cb342", "#3fa66b", "#2fa3a3",
  "#3d8fd1", "#5a6fd1", "#8a63c9", "#c2589f", "#d1607a", "#a1793f",
  "#6b8f9c", "#9b8ec4", "#b5651d", "#8c4f6e",
];

/** "this tab has already picked" — sessionStorage, not localStorage, so the
 *  seat dies with the tab and the next visit asks again. */
const LIVE_KEY = "lab.seat.live";

export default function SeatGate({ children }: { children: ReactNode }) {
  // Read on mount, not at render: this component renders on the server too.
  const [seat, setSeat] = useState<number | null | undefined>(undefined);
  const [seats, setSeats] = useState<SeatInfo[] | null>(null);
  const [pw, setPw] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  // The number this TAB is using, if it already picked one.
  const [last, setLast] = useState<number | null>(null);

  useEffect(() => {
    const stored = LAB_SEAT ?? readSeat();
    let live = false;
    try {
      live = window.sessionStorage.getItem(LIVE_KEY) === "1";
    } catch {
      /* private mode: nothing is stored, so nothing is remembered either */
    }
    setLast(stored);
    setSeat(live && stored !== null ? stored : null);
  }, []);

  // 有人用同名账号在别处登录了：服务器拒了本页的 WS，LabClient 发来这个事件。
  // 本页退出登录，回到登录门并说明原因。
  useEffect(() => {
    const onTaken = (ev: Event) => {
      const d = (ev as CustomEvent).detail || {};
      const who = d.tag || (d.seat != null ? seatName(Number(d.seat)) : "这个账号");
      writeSeat(null);
      try {
        window.sessionStorage.removeItem(LIVE_KEY);
      } catch {
        /* nothing stored to clear */
      }
      setSeat(null);
      setNotice(`${who} 已经在别的页面登录了，本页已退出。请换一个账号或座位。`);
    };
    window.addEventListener("lab-seat-taken", onTaken);
    return () => window.removeEventListener("lab-seat-taken", onTaken);
  }, []);

  const loadSeats = useCallback(() => {
    fetch(`${LAB_HTTP}/seats`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.seats) setSeats(d.seats as SeatInfo[]);
      })
      .catch(() => {});
  }, []);

  // 登录门显示期间轮询座位在线状态（有人正在用的座位按钮要变灰）。
  useEffect(() => {
    if (seat !== null && seat !== undefined) return;
    loadSeats();
    const t = window.setInterval(loadSeats, 2500);
    return () => window.clearInterval(t);
  }, [seat, loadSeats]);

  const enter = (n: number) => {
    writeSeat(n);
    try {
      window.sessionStorage.setItem(LIVE_KEY, "1");
    } catch {
      /* private mode: the seat lasts this one page load, which is fine */
    }
    window.location.reload();
  };

  const pickStudent = async (n: number) => {
    if (busy) return;
    setBusy(true);
    try {
      // 先问服务器这个座位现在有没有人在线
      const r = await fetch(`${LAB_HTTP}/seats`);
      if (r.ok) {
        const d = await r.json();
        const list = (d?.seats ?? []) as SeatInfo[];
        setSeats(list);
        const info = list.find((s) => s.seat === n);
        if (info?.online) {
          setNotice(`${seatName(n)} 已经有人在用了，换一个座位吧。`);
          return;
        }
      }
    } catch {
      /* 网络不好就交给 WS 那边把关 */
    } finally {
      setBusy(false);
    }
    enter(n);
  };

  const adminLogin = async () => {
    const password = pw.trim();
    if (!password || busy) return;
    setBusy(true);
    setNotice(null);
    try {
      const r = await fetch(`${LAB_HTTP}/login/teacher`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      const d = await r.json().catch(() => null);
      if (!r.ok || !d?.ok) {
        setNotice(
          typeof d?.detail === "string"
            ? d.detail
            : "管理员密码不对，或这个老师账号正在被使用"
        );
        return;
      }
      setPw("");
      enter(Number(d.seat));
    } catch {
      setNotice("连不上实验室服务，请确认服务已经启动");
    } finally {
      setBusy(false);
    }
  };

  const forget = () => {
    writeSeat(null);
    try {
      window.sessionStorage.removeItem(LIVE_KEY);
    } catch {
      /* nothing stored to clear */
    }
    window.location.reload();
  };

  if (seat === undefined) {
    // One frame of nothing rather than a flash of the gate on a page that
    // already has a seat in storage.
    return null;
  }

  if (seat !== null) {
    const color = COLORS[seat % COLORS.length];
    return (
      <>
        {children}
        <div
          title={`你现在是 ${seatName(seat)}（编号 ${seat}）· 点这里退出登录，换人用`}
          onClick={forget}
          style={{
            position: "fixed",
            right: 10,
            bottom: 10,
            zIndex: 60,
            display: "flex",
            alignItems: "center",
            gap: 7,
            padding: "4px 6px 4px 9px",
            borderRadius: 999,
            background: "rgba(16,18,22,.82)",
            border: `1px solid ${color}`,
            color,
            font: "600 11px/1.4 ui-sans-serif,system-ui,sans-serif",
            cursor: "pointer",
            userSelect: "none",
            letterSpacing: ".04em",
          }}
        >
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: 999,
              background: color,
            }}
          />
          {seatName(seat)}
          {/* EXIT, spelled out. The badge used to be the only way out and it
              said "U07" — nobody reads a seat label as a logout button, so a
              class left the room still logged in as the last kid. */}
          <span
            style={{
              marginLeft: 2,
              padding: "2px 8px",
              borderRadius: 999,
              background: `${color}22`,
              border: `1px solid ${color}66`,
              color,
              font: "600 11px/1.4 ui-sans-serif,system-ui,sans-serif",
              whiteSpace: "nowrap",
            }}
          >
            退出登录
          </span>
        </div>
      </>
    );
  }

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "radial-gradient(circle at 50% 30%, #1b1f27 0%, #0d0f13 70%)",
        color: "#e7e9ee",
        font: "14px/1.5 ui-sans-serif,system-ui,sans-serif",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        gap: 18,
        padding: 24,
        overflowY: "auto",
      }}
    >
      <div style={{ fontSize: 26, fontWeight: 700, letterSpacing: ".02em" }}>
        🦆 鸭子实验室 · 登录
      </div>
      <div style={{ opacity: 0.62, fontSize: 13, textAlign: "center", maxWidth: 560 }}>
        学生：点下面的座位进入（学生1–学生12）。老师：在上面的输入框里输入管理员密码（4 个老师账号）。
        老师账号能删任何人的鸭子、改任何人的训练、遥控任何一只；学生每人最多两只，但一次只能遥控一只。
      </div>
      <div style={{ opacity: 0.42, fontSize: 12, textAlign: "center" }}>
        每次新开页面都要登录一次；同一个账号同一时间只能一个人在线。
        {last !== null ? `上次这个浏览器用的是 ${seatName(last)}。` : ""}
      </div>

      {notice ? (
        <div
          style={{
            padding: "8px 14px",
            borderRadius: 8,
            border: "1px solid #8a4a3f",
            background: "#2a1a18",
            color: "#f0a79a",
            fontSize: 13,
            maxWidth: 520,
            textAlign: "center",
          }}
        >
          {notice}
        </div>
      ) : null}

      <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <input
          type="password"
          autoFocus
          value={pw}
          onChange={(e) => setPw(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && pw.trim() && !busy) adminLogin();
          }}
          placeholder="管理员密码"
          style={{
            width: 190,
            padding: "10px 12px",
            borderRadius: 8,
            border: "1px solid #333a45",
            background: "#12151a",
            color: "#e7e9ee",
            fontSize: 16,
            textAlign: "center",
            letterSpacing: ".06em",
            outline: "none",
          }}
        />
        <button
          disabled={!pw.trim() || busy}
          onClick={() => adminLogin()}
          style={{
            padding: "11px 20px",
            borderRadius: 8,
            border: "1px solid #5a4a2a",
            background: pw.trim() && !busy ? "#35291a" : "#161a1f",
            color: pw.trim() && !busy ? "#e6c07a" : "#4b5563",
            fontSize: 14,
            fontWeight: 600,
            cursor: pw.trim() && !busy ? "pointer" : "default",
          }}
        >
          {busy ? "登录中…" : "老师登录"}
        </button>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(6, 84px)",
          gap: 8,
          marginTop: 4,
        }}
      >
        {STUDENT_SEATS.map((i) => {
          const info = seats?.find((s) => s.seat === i);
          const color = info?.color ?? COLORS[i % COLORS.length];
          const online = !!info?.online;
          return (
            <button
              key={i}
              onClick={() => pickStudent(i)}
              disabled={busy}
              title={
                `${seatName(i)}` +
                (online
                  ? " · 有人正在使用"
                  : info
                  ? ` · ${info.ducks}/2 只鸭子${info.live ? ` · ${info.live} 个训练中` : ""}`
                  : "")
              }
              style={{
                height: 44,
                borderRadius: 8,
                border: `1px solid ${online ? "#333a45" : `${color}55`}`,
                background: online ? "#15181d" : `${color}18`,
                color: online ? "#5b6470" : color,
                font: "600 12px/1 ui-sans-serif,system-ui,sans-serif",
                cursor: online ? "not-allowed" : "pointer",
                position: "relative",
                opacity: online ? 0.75 : 1,
              }}
            >
              {seatName(i)}
              {online ? (
                <span
                  style={{
                    display: "block",
                    marginTop: 3,
                    fontSize: 9,
                    fontWeight: 500,
                    letterSpacing: ".02em",
                  }}
                >
                  使用中
                </span>
              ) : info && info.live > 0 ? (
                <span
                  style={{
                    position: "absolute",
                    top: 3,
                    right: 4,
                    width: 5,
                    height: 5,
                    borderRadius: 999,
                    background: "#e8b24a",
                  }}
                />
              ) : null}
            </button>
          );
        })}
      </div>

      <div style={{ opacity: 0.42, fontSize: 12, maxWidth: 560, textAlign: "center" }}>
        座位按钮只是学生编号 —— 谁都能坐空着的学生座位。你创建的那只鸭子、你发起的训练只有你能改；鸭子可以用 WASD 遥控（老师能遥控任何一只），别人的模型随时可以看、可以导出、也可以装到你自己的鸭子上。遥控中的鸭子进了同一个共享仿真：两只被遥控的鸭子会真的撞在一起、互相顶开。
      </div>
    </div>
  );
}