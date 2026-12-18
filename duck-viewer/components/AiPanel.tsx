"use client";

// ✨ 一句话编排 panel — the DeepSeek side of the lab.
//
// The server does the talking (POST /ai/plan → one model round trip) and the
// contract work (normalize + clean_clip); this panel only renders the answer
// and, on 「保存并开始训练」, hands the same plan back to /ai/commit and then
// to /teach. Nothing here can invent a reward function: the weights are
// sliders on the chosen recipe's existing terms, and the clip goes in through
// the same validator the 🎬 editor uses.

import { useEffect, useState } from "react";
import { LAB_HTTP } from "@/lib/lab";
import { TERM_CN } from "@/lib/terms";
import { pushToast } from "./Toasts";

const mono = "ui-monospace, SFMono-Regular, Menlo, monospace";

// DeepSeek 一轮要 4–30 s，长方案有时 60 s+；浏览器默认不设上限，但企业代理
// 常在 30 s 处掐断，那时 fetch 只会甩一句 "Failed to fetch"，看着像是 AI 挂了。
const PLAN_TIMEOUT_MS = 180_000;

/** 把 fetch 的英文异常翻成「到底谁没连上」——八成不是 DeepSeek，是 8788 在重启。 */
function explainPlanError(e: unknown): string {
  const m = e instanceof Error ? e.message : String(e);
  if (e instanceof DOMException && e.name === "TimeoutError") {
    return `等了 ${Math.round(PLAN_TIMEOUT_MS / 1000)} 秒还没回音，再点一次试试`;
  }
  if (/Failed to fetch|NetworkError|load failed|network connection lost/i.test(m)) {
    return "没连上实验后端（8788 没开、或正在重启、或只听了本机）——刷新页面再点一次。这不是 DeepSeek 的问题";
  }
  return `连不上 AI：${m}`;
}

type Term = {
  key: string;
  weight: number;
  default: number;
  penalty: boolean;
  what: string;
};

type AiPlan = {
  name: string;
  summary: string;
  behavior: string;
  behaviorTitle: string;
  clip: { duration: number; loop: boolean; keys: { t: number }[] } | null;
  weights: Record<string, number>;
  terms: Term[];
  steps: number;
  defaultSteps?: number;
  why: Record<string, string>;
  risks: string[];
};

type PlanReply = {
  ok: boolean;
  message?: string;
  plan?: AiPlan;
  clipName?: string | null;
  model?: string;
};

type CommitReply = {
  ok: boolean;
  message?: string;
  clip?: string;
  duration?: number;
  keys?: number;
  teach?: { text: string; clip: string; weights: Record<string, number>; steps: number | null };
};

const chip: React.CSSProperties = {
  background: "rgba(255,255,255,0.06)",
  border: "1px solid rgba(255,255,255,0.14)",
  borderRadius: 6,
  color: "#d8dee8",
  fontFamily: mono,
  fontSize: 12,
  padding: "4px 10px",
  cursor: "pointer",
};

const EXAMPLES = [
  "站着左右各摇两次头，像在打招呼",
  "先蹲下再站起来，最后原地转一圈",
  "慢慢走到前面再回头，像在找我",
];

const fmtSteps = (n: number) =>
  n >= 10_000 ? `${(n / 10_000).toFixed(0)} 万步` : `${n} 步`;

// Term keys in plain Chinese live in lib/terms.ts — the 🎓 训练 window reads the
// same table, so one term never reads two ways in one lesson.

export function AiPanel() {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState<"plan" | "train" | "save" | null>(null);
  const [plan, setPlan] = useState<AiPlan | null>(null);
  const [clipName, setClipName] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  // 第二轮：拿着当页方案跟 AI 说"哪里不对"，它改这一版而不是重想。
  const [feedback, setFeedback] = useState("");
  const [round, setRound] = useState(1);
  const [showAllTerms, setShowAllTerms] = useState(false);
  const [cfg, setCfg] = useState<{ enabled: boolean; model: string; key: string } | null>(null);

  // One GET on mount: the panel says which model it is talking to rather than
  // making the teacher guess whether the key is wired.
  useEffect(() => {
    let alive = true;
    fetch(`${LAB_HTTP}/ai/config`)
      .then((r) => r.json())
      .then((d) => alive && setCfg(d))
      .catch(() => alive && setCfg(null));
    return () => {
      alive = false;
    };
  }, []);

  async function ask(prev?: AiPlan, note?: string) {
    const t = text.trim();
    if (!t) return;
    setBusy("plan");
    setErr(null);
    if (!prev) {
      setPlan(null);
      setSaved(null);
      setRound(1);
    }
    try {
      const res = await fetch(`${LAB_HTTP}/ai/plan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: t,
          robot: "microduck",
          ...(prev ? { previous: prev, feedback: note ?? "" } : {}),
        }),
        signal: AbortSignal.timeout(PLAN_TIMEOUT_MS),
      });
      const raw = await res.text();
      let data: PlanReply;
      try {
        data = JSON.parse(raw) as PlanReply;
      } catch {
        throw new Error(`实验后端回了 HTTP ${res.status}，内容不是 JSON`);
      }
      if (!data.ok || !data.plan) {
        setErr(data.message || "AI 没有给出方案");
      } else {
        setPlan(data.plan);
        setClipName(data.clipName ?? null);
        setSaved(null);
        if (prev) setRound((r) => r + 1);
      }
    } catch (e) {
      setErr(explainPlanError(e));
    } finally {
      setBusy(null);
    }
  }

  async function commit(thenTrain: boolean) {
    if (!plan) return;
    setBusy(thenTrain ? "train" : "save");
    setErr(null);
    try {
      const res = await fetch(`${LAB_HTTP}/ai/commit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ plan }),
        signal: AbortSignal.timeout(60_000),
      });
      const data = (await res.json()) as CommitReply;
      if (!data.ok || !data.clip) {
        setErr(data.message || "保存失败");
        return;
      }
      setSaved(data.clip);
      // The 🎬 panel owns the list; tell it a clip just landed so it does not
      // sit there showing yesterday's actions.
      if (typeof window !== "undefined") window.dispatchEvent(new Event("lab-clips-changed"));
      pushToast(`✅ 已存「${data.clip}」—— 🎬 动作列表里能 ▶ 预览、🗑 删`);
      if (thenTrain && data.teach) {
        const tr = await fetch(`${LAB_HTTP}/teach`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: data.teach.text,
            clip: data.teach.clip,
            weights: data.teach.weights,
            ...(data.teach.steps ? { steps: data.teach.steps } : {}),
            robot: "microduck",
          }),
        });
        const job = await tr.json();
        if (job.matched) {
          pushToast(`🏋️ 开练：${data.teach.text} · ${fmtSteps(data.teach.steps ?? plan.steps)}`);
        } else {
          setErr(job.message || "训练没有启动");
        }
      }
    } catch (e) {
      const m = e instanceof Error ? e.message : String(e);
      setErr(
        /Failed to fetch|NetworkError|load failed/i.test(m)
          ? "没连上实验后端（8788 没开、或正在重启、或只听了本机）——刷新页面再点一次"
          : `提交失败：${m}`,
      );
    } finally {
      setBusy(null);
    }
  }

  if (!open)
    return (
      <button
        onClick={() => setOpen(true)}
        title="说一句话，AI 帮你排动作 + 配奖惩 + 定训练步数"
        style={{
          position: "absolute",
          bottom: 14,
          left: "calc(50% + 62px)",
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
        ✨ AI 编排
      </button>
    );

  const usedTerms = plan ? plan.terms.filter((t) => t.weight !== t.default) : [];

  return (
    <div
      data-policy-ui
      style={{
        position: "absolute",
        bottom: 56,
        left: "50%",
        transform: "translateX(-50%)",
        width: 430,
        maxHeight: "72vh",
        overflowY: "auto",
        background: "rgba(14,16,20,0.9)",
        border: "1px solid rgba(255,255,255,0.12)",
        borderRadius: 10,
        padding: "10px 12px",
        color: "#e8e6e1",
        fontFamily: mono,
        fontSize: 12,
        backdropFilter: "blur(8px)",
        zIndex: 21,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
        <b style={{ fontSize: 13 }}>✨ AI 编排</b>
        <span style={{ color: "#8b96a3", fontSize: 11 }}>
          {cfg ? (cfg.enabled ? `${cfg.model} · ${cfg.key}` : "未配置 key") : "…"}
        </span>
        <button
          onClick={() => setOpen(false)}
          style={{ ...chip, marginLeft: "auto", padding: "2px 8px" }}
          title="收起"
        >
          — 
        </button>
      </div>

      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void ask();
        }}
        placeholder="一句话说清想要的动作，例如：站着左右各摇两次头，像在打招呼"
        rows={2}
        style={{
          width: "100%",
          boxSizing: "border-box",
          background: "rgba(255,255,255,0.05)",
          border: "1px solid rgba(255,255,255,0.14)",
          borderRadius: 6,
          color: "#e8e6e1",
          fontFamily: mono,
          fontSize: 12,
          padding: "6px 8px",
          resize: "vertical",
        }}
      />

      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, margin: "8px 0" }}>
        {EXAMPLES.map((ex) => (
          <button key={ex} onClick={() => setText(ex)} style={{ ...chip, padding: "2px 8px", fontSize: 11 }}>
            {ex}
          </button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <button
          onClick={() => void ask()}
          disabled={busy !== null || !text.trim()}
          style={{ ...chip, borderColor: "#3f6f5f", color: busy ? "#8b96a3" : "#9fe0c4" }}
        >
          {busy === "plan" ? "AI 正在想…" : "✨ 生成方案"}
        </button>
        {plan && (
          <>
            <button onClick={() => void commit(false)} disabled={busy !== null} style={chip}>
              {busy === "save" ? "保存中…" : "保存动作组"}
            </button>
            <button
              onClick={() => void commit(true)}
              disabled={busy !== null}
              style={{ ...chip, borderColor: "#7a5f2f", color: "#f0d29a" }}
            >
              {busy === "train" ? "启动训练…" : "保存并开始训练"}
            </button>
          </>
        )}
      </div>

      {err && (
        <div style={{ marginTop: 8, color: "#f0a6a0", lineHeight: 1.5, whiteSpace: "pre-wrap" }}>{err}</div>
      )}

      {plan && (
        <div style={{ marginTop: 10, lineHeight: 1.55 }}>
          <div style={{ color: "#cfe6ff", marginBottom: 2 }}>
            {plan.name} · <span style={{ color: "#8b96a3" }}>{plan.behaviorTitle}</span>
          </div>
          {plan.summary && <div style={{ color: "#a9b4c0" }}>{plan.summary}</div>}

          <div style={{ marginTop: 8, color: "#8b96a3" }}>① 动作组（关键帧）</div>
          {plan.clip ? (
            <div>
              {plan.clip.keys.length} 帧 · {plan.clip.duration}s
              {plan.clip.loop ? " · 循环" : ""}
              <span style={{ color: "#6f7a86" }}>
                {" "}
                · t = {plan.clip.keys.map((k) => k.t.toFixed(1)).join(", ")}
              </span>
              <div style={{ color: "#6f7a86" }}>
                将命名为 {clipName ?? "AI-…"}
                {saved ? ` · 已保存为 ${saved}` : ""}
              </div>
            </div>
          ) : (
            <div style={{ color: "#8b96a3" }}>这个需求不需要新关键帧，直接练既有配方。</div>
          )}

          <div style={{ marginTop: 8, color: "#8b96a3" }}>
            ② 训练奖惩
            <span style={{ color: "#6f7a86" }}>
              {" "}
              · 改 {usedTerms.length} 项 / 共 {plan.terms.length} 项
            </span>
            <button
              onClick={() => setShowAllTerms((v) => !v)}
              style={{ ...chip, marginLeft: 6, padding: "1px 6px", fontSize: 10 }}
              title="权重每一项都是配方里真实存在的奖励项；AI 只能调大小，不能自造"
            >
              {showAllTerms ? "只看改动" : "显示全部"}
            </button>
          </div>
          {plan.terms.length ? (
            <div style={{ marginTop: 2 }}>
              {(showAllTerms ? plan.terms : usedTerms).map((t) => {
                const changed = t.weight !== t.default;
                return (
                  <div
                    key={t.key}
                    style={{
                      display: "flex",
                      alignItems: "baseline",
                      gap: 6,
                      lineHeight: 1.45,
                      color: changed ? (t.penalty ? "#f0b6a0" : "#a9d9b8") : "#7d8794",
                    }}
                  >
                    <span style={{ flex: 1 }}>
                      {TERM_CN[t.key] ?? t.key}
                      {t.penalty ? "（扣分）" : ""}
                    </span>
                    <span style={{ fontFamily: mono, fontSize: 11, color: "#6f7a86" }}>
                      {t.default}
                    </span>
                    <span style={{ color: "#4b5361" }}>→</span>
                    <span style={{ fontFamily: mono, fontSize: 11 }}>
                      {changed ? <b>{t.weight}</b> : t.weight}
                    </span>
                  </div>
                );
              })}
              {!showAllTerms && !usedTerms.length && (
                <div style={{ color: "#6f7a86" }}>
                  这一版没动任何权重 —— 点「显示全部」能看到它按原样保留的{" "}
                  {plan.terms.length} 项（左＝配方默认，右＝AI 采用值）。
                </div>
              )}
            </div>
          ) : (
            <div style={{ color: "#6f7a86" }}>这个配方没有可调的奖惩项。</div>
          )}

          <div style={{ marginTop: 8, color: "#8b96a3" }}>③ 训练参数</div>
          <div>
            {fmtSteps(plan.steps)}
            {plan.defaultSteps && plan.defaultSteps !== plan.steps ? (
              <span style={{ color: "#e0c48a" }}>
                {" "}
                （配方默认 {fmtSteps(plan.defaultSteps)}，AI 改了）
              </span>
            ) : (
              <span style={{ color: "#6f7a86" }}>（与配方默认一致）</span>
            )}
            {" · 配方 "}
            <code>{plan.behavior}</code>
          </div>

          {(plan.why.keyframes || plan.why.reward || plan.why.params) && (
            <div style={{ marginTop: 8, color: "#a9b4c0" }}>
              {plan.why.keyframes && <div>为什么这样分帧：{plan.why.keyframes}</div>}
              {plan.why.reward && <div>为什么这样配奖惩：{plan.why.reward}</div>}
              {plan.why.params && <div>为什么练这么多步：{plan.why.params}</div>}
            </div>
          )}

          {plan.risks.length > 0 && (
            <div style={{ marginTop: 6, color: "#e0c48a" }}>
              可能翻车：{plan.risks.join("；")}
            </div>
          )}

          {saved && (
            <div style={{ marginTop: 6, color: "#9fe0c4" }}>
              ✓ 已存进 clips/「{saved}」—— 在 🎬 动作 → 🎬 动作列表（🤖 标）里能看到、▶ 预览、🗑 删
            </div>
          )}

          {/* 第二轮：AI 是不是"能听反馈"的唯一可靠证据，就是让它改一版。 */}
          <div style={{ marginTop: 10, borderTop: "1px solid rgba(255,255,255,0.08)", paddingTop: 8 }}>
            <div style={{ color: "#8b96a3", marginBottom: 4 }}>
              不满意？说一句让 AI 改一版（第 {round + 1} 版，保留这一版骨架）
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              <input
                value={feedback}
                onChange={(e) => setFeedback(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && plan) void ask(plan, feedback);
                }}
                placeholder="例如：摇头再慢一点；别张嘴太大；步数少一点"
                style={{
                  flex: 1,
                  minWidth: 0,
                  background: "rgba(255,255,255,0.05)",
                  border: "1px solid rgba(255,255,255,0.14)",
                  borderRadius: 6,
                  color: "#e8e6e1",
                  fontFamily: mono,
                  fontSize: 11,
                  padding: "4px 7px",
                }}
              />
              <button
                onClick={() => void ask(plan, feedback)}
                disabled={busy !== null}
                style={{ ...chip, fontSize: 11, padding: "3px 8px" }}
                title="把这一版和你的意见一起发给 AI，它改这一版"
              >
                {busy === "plan" ? "改…" : "🔁 改一版"}
              </button>
            </div>
            <div style={{ color: "#6f7a86", marginTop: 3 }}>
              它改的是 ①②③ 三项（关键帧 / 权重 / 步数）；每次都是完整一轮，10–40 秒。
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
