"use client";

// A blank stage used to be indistinguishable from a broken one: without a
// WebGL context the Canvas throws inside render, React unmounts the whole
// subtree, and the page goes black — panels, HUD and all — with nothing on
// screen to explain it. Say it instead of blanking.

import { Component, type ReactNode } from "react";

export function hasWebGL(): boolean {
  if (typeof document === "undefined") return true; // client-only tree, be permissive
  try {
    const probe = document.createElement("canvas");
    return Boolean(probe.getContext("webgl2") || probe.getContext("webgl"));
  } catch {
    return false;
  }
}

const BOX = {
  position: "absolute" as const,
  inset: 0,
  display: "grid",
  placeContent: "center",
  gap: 8,
  padding: 24,
  textAlign: "center" as const,
  color: "#cfd3da",
  background: "#0f1116",
  fontSize: 14,
  lineHeight: 1.6,
};

export class StageBoundary extends Component<{ children: ReactNode }, { error: string | null }> {
  state: { error: string | null } = { error: null };

  static getDerivedStateFromError(error: unknown) {
    return { error: error instanceof Error ? error.message : String(error) };
  }

  render() {
    if (this.state.error) {
      return (
        <div style={BOX} role="alert">
          <strong>3D 舞台没能启动</strong>
          <span>{this.state.error}</span>
          <span>打开浏览器控制台（F12）可看到完整堆栈；无显示时可改用带 GPU 的浏览器。</span>
        </div>
      );
    }
    return this.props.children;
  }
}

export function NoWebGL() {
  return (
    <div style={BOX} role="alert">
      <strong>这个浏览器没有可用的 WebGL</strong>
      <span>three.js 无法创建绘图上下文，所以舞台是空的（页面其余部分仍然可用）。</span>
      <span>在浏览器设置里打开“使用硬件加速”，或换 Chrome / Edge 再打开本页。</span>
    </div>
  );
}