import type { NextConfig } from "next";

// A tunnel serves the page from a host that changes every run, so the same
// three 403s come back and paint the canvas black. Opt those hosts in per run
// (comma separated, wildcards allowed) instead of hand-editing this list.
const devOrigins = (process.env.DUCK_VIEWER_DEV_ORIGINS || "*.trycloudflare.com")
  .split(",")
  .map((origin) => origin.trim())
  .filter(Boolean);

const nextConfig: NextConfig = {
  // The dev server is started on localhost and the smoke path (and every
  // curl in .claude/skills/sim-smoke) reaches it on 127.0.0.1, which Next
  // treats as a different host and blocks from /_next/* — so the page loads,
  // bails out to client rendering, and paints black with three 403s and no
  // explanation on screen. Both spellings of this machine are the same
  // machine; say so.
  allowedDevOrigins: ["127.0.0.1", "localhost", ...devOrigins],
  // STUDIO BUILD: the training studio serves this viewer from its own origin
  // (http://127.0.0.1:8094/lab/) so the 🦆 鸭子实验室 page can frame it and the
  // lab's HTTP + WebSocket ride the studio's proxy (/labapi/*). That needs a
  // static export living under a base path — no Node server of its own.
  basePath: process.env.DUCK_VIEWER_BASE_PATH || "",
  output: process.env.DUCK_VIEWER_BASE_PATH ? "export" : undefined,
  trailingSlash: Boolean(process.env.DUCK_VIEWER_BASE_PATH),
  images: { unoptimized: true },
};

export default nextConfig;
