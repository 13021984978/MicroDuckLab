"use client";

// Language switch for the whole lab: a 中文 / EN segmented pill in the top-right
// corner, and the DOM pass in lib/i18n-dom translates every page (viewer, /sim,
// /train). Both labels stay visible so the control reads as a switch, not as a
// mystery "EN" badge.

import { useEffect, useState } from "react";
import {
  applyLang,
  getLang,
  setLang,
  subscribeLang,
  watchLang,
  type Lang,
} from "@/lib/i18n-dom";

const WRAP = {
  position: "fixed" as const,
  top: 12,
  right: 12,
  zIndex: 60,
  display: "flex" as const,
  gap: 2,
  padding: 2,
  borderRadius: 999,
  border: "1px solid rgba(255,255,255,.18)",
  background: "rgba(18,21,28,.86)",
  backdropFilter: "blur(6px)",
  font: "600 12px/1.4 ui-sans-serif, system-ui, sans-serif",
  letterSpacing: ".02em",
};

const SEGMENT = {
  padding: "5px 10px",
  borderRadius: 999,
  border: "none",
  cursor: "pointer",
  font: "inherit",
  letterSpacing: "inherit",
  transition: "background .15s, color .15s",
};

const LABELS: Record<Lang, string> = { zh: "中文", en: "EN" };

export function I18n() {
  const [lang, setLangState] = useState<Lang>("zh");

  useEffect(() => {
    const current = getLang();
    setLangState(current);
    applyLang(current);
    watchLang();
    const stop = subscribeLang(() => setLangState(getLang()));
    // React's first paint lands after this effect on slow routes (the 3D stage
    // streams in), so re-apply when the tree settles.
    const id = window.setTimeout(() => applyLang(getLang()), 1200);
    return () => {
      stop();
      window.clearTimeout(id);
    };
  }, []);

  const choose = (next: Lang) => {
    setLang(next);
    applyLang(next);
    setLangState(next);
  };

  return (
    <div style={WRAP} role="group" aria-label="语言切换 / Language">
      {(["zh", "en"] as Lang[]).map((value) => {
        const active = lang === value;
        return (
          <button
            key={value}
            type="button"
            aria-pressed={active}
            aria-label={value === "zh" ? "切换到中文" : "Switch to English"}
            title={value === "zh" ? "切换到中文" : "Switch to English"}
            style={{
              ...SEGMENT,
              background: active ? "#e6e8ee" : "transparent",
              color: active ? "#12151c" : "#c3c7d1",
            }}
            onClick={() => choose(value)}
          >
            {LABELS[value]}
          </button>
        );
      })}
    </div>
  );
}
