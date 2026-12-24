"use client";

// 遥控面板上的 5 个「动作槽」（键 1–5）。
//
// 一个槽就两件事：叫什么、放哪个动作脑。三种状态值得区分：
//   1. 显式绑定 —— 有人从策略库把某个动作拖上来了，`policy` 就是它的 id；
//   2. 配方位 —— 只有 `recipe`（behaviors id，例如 "kick_right"）。库里一旦
//      有按这个配方训出来的 run，就自动绑到**最新的那一个**（有 measured pick
//      的优先，和「Our runs」里的挑选规则一致）。这就是 1/2/3 预置成
//      前滚翻/捡东西/踢腿 的做法：名字先摆好，训出来自己接上；
//   3. 空槽 —— 4/5 一开始就是这样，拖一个动作上来即可。
//
// 存在 localStorage（这台机器的一个浏览器 = 一间教室的一台机器）；槽位不写进
// 服务端，因为它是"这台电脑上这个老师怎么摆键盘"，不是班级共享状态。
//
// 拖拽是 pointer 事件（见 PolicyPanel），不是 HTML5 DnD，所以"落到哪个槽"只能
// 靠几何：DrivePad 每次布局把自己的矩形登记进 `slotRects`，PolicyPanel 在
// pointerup 那一刻用 `slotAt(x, y)` 问。

import type { Policy } from "./lab";
import { loadJSON, saveJSON } from "./persist";

export interface ActionSlot {
  /** 1–5，就是键盘上的那个数字。 */
  n: number;
  /** 槽上显示的名字（预置是动作名，拖动绑定后默认跟动作标题）。 */
  label: string;
  /** behaviors id：这个槽"想"要的配方，库里出现就自动绑。 */
  recipe?: string;
  /** 显式绑定的策略 id（拖动放上来的）。null/undefined = 没显式绑。 */
  policy?: string | null;
}

export const SLOT_COUNT = 5;
const KEY = "lab.drive.slots.v1";

/** 出厂状态：1–3 是三个动作名 + 配方，4/5 空着等人拖。 */
export const DEFAULT_SLOTS: ActionSlot[] = [
  { n: 1, label: "前滚翻", recipe: "headstand" },
  { n: 2, label: "捡东西", recipe: "find_ball" },
  { n: 3, label: "踢腿", recipe: "kick_right" },
  { n: 4, label: "" },
  { n: 5, label: "" },
];

function normalize(raw: unknown): ActionSlot[] {
  const list = Array.isArray(raw) ? (raw as ActionSlot[]) : [];
  const out: ActionSlot[] = [];
  for (let n = 1; n <= SLOT_COUNT; n++) {
    const hit = list.find((s) => Number(s?.n) === n);
    const def = DEFAULT_SLOTS[n - 1];
    out.push({
      n,
      label: typeof hit?.label === "string" ? hit.label : def.label,
      recipe: typeof hit?.recipe === "string" ? hit.recipe : def.recipe,
      policy: typeof hit?.policy === "string" ? hit.policy : null,
    });
  }
  return out;
}

let slots: ActionSlot[] = normalize(loadJSON<unknown>(KEY, DEFAULT_SLOTS));
const listeners = new Set<(s: ActionSlot[]) => void>();

function commit(next: ActionSlot[]) {
  slots = normalize(next);
  saveJSON(KEY, slots);
  for (const fn of listeners) fn(slots);
}

export function getSlots(): ActionSlot[] {
  return slots;
}

export function onSlotsChange(fn: (s: ActionSlot[]) => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** 拖上来的动作：显式绑定，槽位名字**始终**跟着这个动作走。
 *
 *  以前只在名字为空时才写 —— 于是拖到 1–3 号（预置写着「前滚翻/捡东西/踢腿」）
 *  会一直显示旧名字，看起来像没换成。现在拖进来的是什么就叫什么；配方位一起
 *  清掉，免得「配方位」和「显式绑定」两种语义混在同一个槽上。 */
export function bindSlot(n: number, p: Policy) {
  const title = (p.title || p.label || p.id || "").trim();
  commit(
    slots.map((s) =>
      s.n === n ? { n: s.n, label: title, policy: p.id } : s
    )
  );
}

/** 右键清空：回到出厂预置（预置名 + 配方位），4/5 就是空槽。 */
export function clearSlot(n: number) {
  const def = DEFAULT_SLOTS[n - 1];
  commit(
    slots.map((s) =>
      s.n === n
        ? { n: s.n, label: def?.label ?? "", recipe: def?.recipe, policy: null }
        : s
    )
  );
}

/** 槽里到底跑哪个策略：显式绑定优先，否则按配方找库里最新的训练成果。 */
export function slotPolicy(slot: ActionSlot, policies: Policy[]): Policy | undefined {
  if (slot.policy) {
    const hit = policies.find((p) => p.id === slot.policy);
    if (hit) return hit;
  }
  if (!slot.recipe) return undefined;
  // policies 由服务端按新→旧给，所以第一个命中的就是最新的；有 measured pick
  // 的排它前面（和「Our runs」同一套挑法）。
  const same = policies.filter((p) => p.group === "runs" && p.trick === slot.recipe);
  return same.find((p) => p.pick) ?? same[0];
}

// ---------------------------------------------------------------- 落点几何

/** 每个槽在视口里的矩形，DrivePad 每次布局时写。 */
export const slotRects = new Map<number, { x: number; y: number; w: number; h: number }>();

/** (x, y) 落在哪个槽上，没落在任何槽上就是 null。 */
export function slotAt(x: number, y: number): number | null {
  for (const [n, r] of slotRects) {
    if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) return n;
  }
  return null;
}

export function clearSlotRects() {
  slotRects.clear();
}
