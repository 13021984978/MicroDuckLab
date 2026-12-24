// Types + client for the duck-lab server (microduck_local viz_server.py).

// `?lab=host:port` points the page at a different lab (a scratch server, a
// lab on another machine). The module only loads client-side (the viewer is
// ssr:false), but guard anyway so an SSR import can't crash the build.
//
// Embedded in the training studio (`/lab/…`) the lab is reached through the
// studio's own origin — `http://127.0.0.1:8094/labapi` — because the studio
// tunnels both the HTTP API and the /ws upgrade to duck-lab. Same origin means
// the studio's `connect-src 'self'` holds and no CORS is involved, and it also
// survives navigation to /lab/sim/ where the `?lab=` query is gone.
const EMBEDDED =
  typeof window !== "undefined" && /^\/lab($|\/)/.test(window.location.pathname);
const LAB_HOST =
  (typeof window !== "undefined" &&
    new URLSearchParams(window.location.search).get("lab")) ||
  (EMBEDDED ? `${window.location.host}/labapi` : "127.0.0.1:8788");
const SECURE =
  typeof window !== "undefined" && window.location.protocol === "https:";
export const LAB_HTTP = `${SECURE ? "https" : "http"}://${LAB_HOST}`;
export const LAB_WS = `${SECURE ? "wss" : "ws"}://${LAB_HOST}/ws`;

// ------------------------------------------------------------------ seats
// 14 fixed seats (0-13): type your number, that is your identity. The lab
// scopes WRITES to a seat (your ducks, your runs) and leaves READS global
// (everyone's roster, runs and live jobs) — a classroom, not a locker room.
// Must match LAB_SEATS in viz_server.py; the gate draws its buttons from the
// server's own GET /seats, this number is only the "is this id plausible"
// check for what is already in localStorage.
const SEAT_KEY = "lab.seat";
const SEAT_COUNT = 16;

/** 老师账号座位：老师1–4 = 0 / 13 / 14 / 15（密码 moonshot0–3，服务器验）。
 *  选座按钮里不画老师座位，只能输密码登录。必须与 viz_server.py 的
 *  TEACHER_SEATS / TEACHER_NAMES 一致。 */
const TEACHER_NAMES: Record<number, string> = {
  0: "老师1",
  13: "老师2",
  14: "老师3",
  15: "老师4",
};
export const TEACHER_SEATS: readonly number[] = Object.keys(TEACHER_NAMES).map(Number);
export const STUDENT_SEATS: readonly number[] = Array.from(
  { length: SEAT_COUNT },
  (_, i) => i
).filter((i) => !TEACHER_SEATS.includes(i));

export function isTeacherSeat(seat: number | null | undefined): boolean {
  return seat !== null && seat !== undefined && seat in TEACHER_NAMES;
}
export function studentSeats(): number[] {
  return [...STUDENT_SEATS];
}

export function readSeat(): number | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(SEAT_KEY);
    if (raw === null) return null;
    const n = Number(raw);
    return Number.isInteger(n) && n >= 0 && n < SEAT_COUNT ? n : null;
  } catch {
    return null;
  }
}

/** What the room calls a seat: 老师1–4 (0/13/14/15) / 学生1–12 (1–12).
 *
 *  The NUMBER stays the identity — it is what localStorage holds and what
 *  `X-Lab-Seat` carries — the NAME is only what people read. Must match
 *  `seat_name()` in viz_server.py, or the badge and the server's own "学生5 的
 *  microduck" labels would disagree. */
export function seatName(seat: number | null | undefined): string {
  if (seat === null || seat === undefined) return "未选座位";
  return TEACHER_NAMES[seat] ?? `学生${seat}`;
}

export function writeSeat(seat: number | null): void {
  if (typeof window === "undefined") return;
  try {
    if (seat === null) window.localStorage.removeItem(SEAT_KEY);
    else window.localStorage.setItem(SEAT_KEY, String(seat));
  } catch {
    /* private mode: the seat then lasts one page load */
  }
}

/** The seat this page is driving, fixed at module load. Changing it reloads. */
export const LAB_SEAT: number | null = readSeat();
export const LAB_SEAT_TAG = LAB_SEAT === null ? null : seatName(LAB_SEAT);
export const LAB_SEAT_COUNT = SEAT_COUNT;

/** 本页实例的随机 id：页面关闭时 sendBeacon(/logout?seat=&cid=) 认它，
 *  以免刷新时旧页面的"退座"通知误踢新页面刚占上的座位。 */
const PAGE_CID = Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

/** The /ws URL WITH the seat, so the server can tell whose socket this is. */
export function labWsUrl(extra?: Record<string, string>): string {
  const q = new URLSearchParams(extra);
  if (LAB_SEAT !== null) {
    q.set("seat", String(LAB_SEAT));
    q.set("cid", PAGE_CID);
  }
  const s = q.toString();
  return s ? `${LAB_WS}?${s}` : LAB_WS;
}

// Every fetch the viewer makes carries the seat. Done once, here, instead of
// at ~60 call sites: the lab is the only origin these pages talk to
// (/labapi/* embedded, or 127.0.0.1:8788), and both spell LAB_HTTP.
if (typeof window !== "undefined" && LAB_SEAT !== null) {
  const raw = window.fetch.bind(window);
  window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (url.startsWith(LAB_HTTP) || url.startsWith("/labapi")) {
      const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
      headers.set("X-Lab-Seat", String(LAB_SEAT));
      return raw(input, { ...init, headers });
    }
    return raw(input, init);
  };

  // 关掉页面 / 刷新 / 跳走时主动退座：不等服务器发现 WS 断了，立刻把账号腾
  // 出来（sendBeacon 在页面卸载时也能发出去）。服务器只认同一页面实例的
  // cid，所以刷新时旧页面的通知晚到也不会误伤新页面。
  const leave = () => {
    try {
      navigator.sendBeacon(
        `${LAB_HTTP}/logout?seat=${encodeURIComponent(String(LAB_SEAT))}&cid=${encodeURIComponent(PAGE_CID)}`
      );
    } catch {
      /* ignore */
    }
  };
  window.addEventListener("pagehide", leave);
  window.addEventListener("beforeunload", leave);
}

export interface SceneMesh {
  v: number[]; // flat xyz, MuJoCo frame (Z-up)
  f: number[]; // flat triangle indices
  /** The model's OWN vertex normals, one per `v` vertex, as ints on
   *  `Scene.normalScale`. Present only when the body ships them (every
   *  `MjcfBody` does); absent on the duck, the G1 and MARS, whose looks were
   *  tuned against normals the viewer welds and averages for itself. Shipped
   *  normals are used VERBATIM — no weld, no crease guess — because they are
   *  what MuJoCo draws and the guess was off by more than 15 deg on 14 % of
   *  the Go2's face corners and 55 % of the SO-ARM100's. */
  n?: number[];
}
export interface SceneGeom {
  mesh: number;
  body: number;
  pos: [number, number, number];
  quat: [number, number, number, number]; // MuJoCo wxyz
  /** MJCF material name ("" = none) — key for client-side color fixes. */
  mat?: string;
  /** Material rgba from the compiled model, sRGB floats. Absent on servers
   *  that predate color streaming — the viewer then falls back to its old
   *  per-body palette. */
  rgba?: [number, number, number, number];
  /** MJCF mesh asset name (e.g. head_link) — G1 visor vs body materials. */
  name?: string;
}
export interface Scene {
  bodies: string[];
  meshes: SceneMesh[];
  geoms: SceneGeom[];
  /** Multiply mesh vertices by this to get metres. The duck's scene streams
   *  metres and omits it; the G1's streams MILLIMETRE ints (its mesh dump is
   *  ~21 MB that way instead of ~78 MB of floats) and sets 0.001. */
  vertScale?: number;
  /** Multiply `SceneMesh.n` by this to get a unit vector. Set only when some
   *  mesh ships normals. Independent of `vertScale`: scaling vertices into
   *  metres (`sim.scaleSceneToMetres`) leaves normals alone. */
  normalScale?: number;
  /** Every body's world transform at the REST keyframe, body-indexed like
   *  `bodies` — what draws this robot standing still with no frame stream.
   *  The /sim page's duck figurine (`scenario.Prop.look`) is what needs it. */
  home?: { pos: [number, number, number]; quat: [number, number, number, number] }[];
  /** The posed robot's extent: `origin` is [centre x, centre y, FLOOR z] and
   *  `height` its standing height, metres. A figurine is seated and scaled by
   *  these, measured lab-side so the browser and `world/compose.py
   *  _duck_figurine` put it in the same place. */
  bbox?: { origin: [number, number, number]; height: number };
  /** How big this robot IS, metres: standing height and widest horizontal
   *  extent, measured from the whole body's geom AABBs at its own stand
   *  keyframe (`lab/robots.measured_size`). NOT `bbox`, which is the VISUAL
   *  meshes and 5 % shorter / 28 % narrower on the duck — one quantity, one
   *  definition, so a camera frames every body the same way.
   *
   *  What wants it is the 🎥 record shot (`lib/camera.recordShot`), whose
   *  metres were tuned on a 25 cm duck and put the lens inside a 1.3 m
   *  Asimov. Absent on a lab that predates the field, and on a body whose
   *  model would not compile; the shot then frames at the duck's size. */
  size?: { height: number; width: number };
}

export interface LabGhost {
  id: string;
  cls: string;
  /** the BELIEF, world frame */
  pos: [number, number, number];
  /** ...and where it actually is; null when the env has no truth to offer */
  truth: [number, number, number] | null;
  /** the memory's own decay, 1.0 on a fresh sighting */
  conf: number;
  /** 1 while the last report had it in frame */
  seen: number;
  shape: "sphere" | "cylinder";
  r: number;
  halfH: number | null;
}

export interface DuckFrame {
  id: string; // stable identity ("d0".."dN", "trainee", "helper1"…) — survives renames
  name: string; // mutable display label (tracks the assigned policy)
  /** Which seat OWNS this duck (0-12), null for the shipped roster. Resolved
   *  server-side along with its tag and colour so all thirteen viewers agree
   *  on who is who; only the owner may remove or re-brain it. */
  seat?: number | null;
  seatTag?: string | null;
  seatColor?: string | null;
  /** WHOSE HAND IS ON THE STICKS: the seat number currently 遥控-ing this duck,
   *  or null/absent. Every viewer sees it — the classroom should know 老师2 is
   *  walking 学生5's duck, and the owner's pad says who took it. */
  drive?: number | null;
  driveTag?: string | null;
  /** Brain provenance — the palette id this duck runs ("run:<name>",
   *  "ckpt:<name>@Nk", "pollen:<name>") or null (a zero-infer trainee before
   *  its first snapshot, or a server predating the field). Lets selection
   *  load the duck's run into the teach panel. */
  policy?: string | null;
  /** Which body to draw for this row — any registry id ("microduck", "g1",
   *  "mars", "menagerie:unitree_go2"); the meshes come from
   *  GET /scene?robot=<id>. Absent on servers that predate robot selection
   *  — those rosters are all ducks. */
  robot?: RobotId;
  falls: number;
  /** Episodes that ended by SUCCEEDING, which a task env does as readily as
   *  it does by failing: MOSS's pick env terminates on `knocked or picked`,
   *  so counting every termination as a fall showed a policy measured at 20
   *  picks out of 20 as a red 921. Absent on a lab that predates the field
   *  and on any env that does not report `info["success"]` — the row then
   *  shows `falls` alone, exactly as before. */
  wins?: number;
  step: number;
  rew: number;
  /** Forward speed in m/s, in the duck's HEADING frame, averaged over the
   *  last ~0.5 s of control steps (server: Duck.forward_speed). null for the
   *  one frame after an episode reset, before the window has a sample. */
  speed?: number | null;
  /** The forward speed the duck is being ASKED for (twist_cmd[0]), so the
   *  achieved figure can be read against it — policies here deliver about
   *  half what they are commanded. null for trick policies, which run a
   *  pinned-zero command and have nothing to compare against. */
  cmdSpeed?: number | null;
  /** 遥控中正在放的动作槽（policy id），平时 null —— 页面上 1–5 的按钮据此
   *  显示"正在做"。只在这只鸭子被遥控（`drive` 非空）时有值。 */
  act?: string | null;
  steerable?: boolean; // false = trick policy, ignores drive commands
  // How the current practice episode STARTED ("standing", "mid-roll 265°",
  // "landed", "inverted"…) — only trick-behavior envs report it. Shown under
  // the duck's label so rehearsal spawns that look like ordinary standing
  // are still legible.
  spawn?: string | null;
  /** True while a showcase duck's demo spotter is assisting (see the server's
   *  spotter_fn) — shown in-scene so an assisted stretch is never mistaken
   *  for the policy doing it unaided. */
  assist?: boolean;
  /** The external SHOVE on this body's trunk, while one is being applied:
   *  `{at: [x,y,z], vec: [fx,fy,0], n}` in newtons, read off MuJoCo's
   *  `xfrc_applied` so the drawn arrow cannot drift from the force actually
   *  integrated. Horizontal only — the vertical channel is the demo assist,
   *  which `assist` above already reports. Drawn by `lib/push.pushArrow`. */
  push?: { at: number[]; vec: number[]; n: number } | null;
  /** A showcase duck hot-swaps to a standing brain once the trick finishes
   *  (the robot's own pattern) — `handed` is true once control moved over,
   *  `handoff` names the brain taking it. */
  handed?: boolean;
  handoff?: string | null;
  /** The ball this trainee is working on — [x, y, z, radius] in the duck's
   *  own world frame, like `bodies`. TWO kinds answer here: find_ball's is
   *  VIRTUAL (it lives in the env, not the physics), and every ball-scene
   *  recipe (kick_*, dribble) has a real free body. null for a recipe with
   *  no ball at all.
   *
   *  A FIFTH number means the prop is not a ball: it is the cylinder's
   *  half-height, and the viewer draws a cylinder of `[r, halfHeight]`
   *  instead of a sphere of `r`. A MOSS trainee practises on a 66 x 115 mm
   *  can, and drawn as a sphere you cannot see it topple. Four numbers is
   *  the duck's ball, unchanged. (A TENTH makes it a box — `Duck.tsx` reads
   *  `length >= 10` as [x, y, z, sx, sy, sz, qw, qx, qy, qz].) */
  ball?: number[] | null;
  /** WHERE THE POLICY THINKS THE BALL IS — [x, y, z, conf, seen].
   *
   *  A sensed recipe acts on this and never on `ball`: it is the four head
   *  slots' own belief, a camera projection held and dead-reckoned by
   *  odometry while nothing is reported. `conf` is that memory's decay (1.0
   *  on a fresh sighting, fading) and `seen` is 1 while the last report had
   *  the ball in frame. Drawn beside the truth because the GAP is the thing
   *  — a trainee walking confidently at nothing is explained by nothing else.
   *  null for a recipe that writes no such slots (the blind kicks, tricks).
   *
   *  A SIXTH number, like `ball`'s fifth: the prop's half-height, so the
   *  belief is drawn as the same shape as the thing it is a belief about.
   *  Five numbers is the duck's ball ghost, unchanged. */
  ballGhost?: number[] | null;
  /** THE LONG GOAL — [x, y, z, reachRadius, reachedCount].
   *
   *  Where the ball is being taken, in the duck's own world frame. A dribble
   *  commanded only as a DIRECTION has no destination and so nothing to draw;
   *  this is the destination, the radius that counts as arrived, and how many
   *  have been reached this episode (the task's real score — a count of
   *  outcomes rather than a ratio of distances). null for every recipe
   *  without one. */
  dribbleTarget?: number[] | null;
  /** Where this slot stands on the lab floor, MuJoCo XY metres. The SERVER
   *  lays the grid out (viz_server.lab_slot_offsets) because the pitch is a
   *  property of the robot — RobotSpec.lab_spacing_m, 0.65 m for a 25 cm duck
   *  and 1.88 m for a 1.3 m G1 — and a roster can hold both. Absent on a
   *  server that predates it; the viewer then falls back to its own
   *  duck-pitched grid. */
  offset?: [number, number];
  bodies: number[][]; // per body: [x, y, z, qw, qx, qy, qz]
}

/** ~1 Hz psutil sample the server folds into every frame. */
export interface ProcStats {
  cpu: number; // % of one core (can exceed 100 for multi-process trees)
  memMb: number;
}
export interface SystemStats {
  cpu: number; // machine-wide, 0-100
  mem: number; // machine-wide, 0-100
  lab: ProcStats;
  trainer: ProcStats | null; // null when no trainer subprocess is alive
  trainFps: number | null; // training steps/s from progress.jsonl, null right after a restart
  /** First GPU's live utilization + VRAM, from nvidia-smi. Absent on a lab
   *  that predates the field and null on a machine with no GPU — the HUD
   *  omits the chip in both cases rather than showing a misleading 0%. */
  gpu?: {
    util: number; // 0-100, whole-GPU
    memUsedMb: number;
    memTotalMb: number;
    name: string;
  } | null;
}

/** One term of a behavior's reward recipe (weights are the DEFAULTS). */
export interface TermCard {
  key: string;
  friendly: string;
  weight: number;
  isPenalty: boolean;
}
export interface BehaviorCard {
  id: string;
  emoji: string;
  title: string;
  /** Authored motion clip used by imitation runs. The server includes this
   *  when the display title is specialized to `Perform “…”`. */
  clip?: string;
  description: string;
  howItLearns: string;
  successMetric: string;
  defaultSteps: number;
  /** Staged curriculum in training order — each stage a separate run
   *  fine-tuned from the previous. Empty/absent = one single run.
   *  `detail` is the stage's plain-English story (what it rehearses). */
  curriculum?: { label: string; steps: number; detail?: string }[];
  terms: TermCard[];
  /** Catalog terms NOT in this recipe (weights are their defaults). Adding
   *  one = POSTing its key in the /teach weights dict; the next run then
   *  owns it (moves into `terms`, drops out of here). */
  availableTerms?: TermCard[];
}
export interface TrainingProgress {
  steps?: number;
  total?: number;
  ep_rew?: number;
  ep_len?: number;
  terms?: Record<string, number>;
  snapshots?: number;
  elapsed_s?: number;
  done?: boolean;
  /** Cumulative across a staged curriculum (== steps/total for single-run
   *  jobs) — what long-lived counters should show, so progress never appears
   *  to reset when a stage hands off. */
  overallSteps?: number;
  overallTotal?: number;
  /** Wall-clock seconds the JOB has been training — spans stage handoffs
   *  and warm restarts, where elapsed_s starts over with each subprocess.
   *  Frozen at finish; null for adopted (already-finished) runs. */
  overallElapsed?: number | null;
}
/** Active stage of a staged-curriculum teach job (1-based idx). */
export interface TrainingStage {
  idx: number;
  count: number;
  label: string;
  /** Plain-English story of what the stage rehearses (the inspector text). */
  detail?: string;
  /** 1-based stage the chain actually began at (startStage) — stages before
   *  it were skipped, warm-started from an earlier run. Absent = 1. */
  start?: number;
}
export interface TrainingPayload {
  runName: string;
  status: "training" | "done" | "stopped" | "failed";
  /** Which duck id on stage is the one practising. Jobs are handed the next
   *  FREE slot (trainee, trainee2, trainee3, ...), so this is not always
   *  "trainee" — reading that literal decorated an idle leftover instead of
   *  the body being trained. Optional: labs older than this field send none,
   *  and the caller falls back to "trainee". */
  trainee?: string | null;
  /** Which SEAT started this job (server: TrainingJob.payload). Only that seat
   *  — or the host, seat 0 — may stop it; everyone else watches the progress
   *  bar. Absent on a lab from before seats existed, and null for a job a
   *  script started: nobody's to stop from the UI. */
  seat?: number | null;
  seatTag?: string | null;
  seatColor?: string | null;
  /** Runs whose `policy.onnx` is being written right now, if any. A run does
   *  not exist for the palette until that file lands (the lab lists a run
   *  only `if (run / "policy.onnx").exists()`), and `status` reaches "done"
   *  BEFORE the export does — so a panel that refetches on the done
   *  transition alone still misses the run the user just watched train.
   *  Absent on a lab that predates the field. */
  exporting?: string[];
  behavior: BehaviorCard;
  progress: TrainingProgress;
  /** null/absent = single-run job; set while a curriculum chain trains. */
  stage?: TrainingStage | null;
  /** termKey → weight the trainer actually uses (defaults + slider overrides). */
  weights: Record<string, number>;
  /** Per-stage OVERRIDES only, keyed by 1-based stage index as a string —
   *  layer them over `weights` (stage wins per key) for a stage's merged
   *  sliders. Empty/absent for single-run jobs. */
  stageWeights?: Record<string, Record<string, number>>;
  /** Practice budget IN FORCE, in steps: per-stage counts in stage order
   *  (a single entry for a single-run job) and their sum. The panel shows
   *  these rather than the recipe's declared numbers, so a run can never
   *  advertise a budget it isn't training under. */
  stageSteps?: number[];
  stepBudget?: number;
  /** The TOTAL the user chose, or null while the recipe's own plan is in
   *  force — stepBudget already has per-stage pins folded in, so previewing
   *  an edit re-splits around THIS. */
  chosenBudget?: number | null;
  /** The explicitly PINNED subset of stageSteps (1-based string keys) — what
   *  the user set by hand; every other stage takes its proportional share. */
  stageBudgets?: Record<string, number>;
  envs: number; // parallel training environments (10 base + 2 per helper)
  helpers: number;
  maxHelpers?: number; // hard cap (server DUCK_MAX_HELPERS; warns past the CPU sweet spot)
  restarting: boolean; // true while a helper spawn/remove warm-restarts the trainer
}

export interface Frame {
  cmd: [number, number, number];
  mode: "auto" | "manual";
  ducks: DuckFrame[];
  events?: string[]; // one-shot toast lines (each appears in a single frame)
  stats?: SystemStats;
  training?: TrainingPayload | null;
  /** A helper spawn/remove is in flight on the server (`LabState.scaling`).
   *  GLOBAL, because the server's own guard is: `remove_duck_error` refuses
   *  a helper while any scale is in flight, whichever job caused it. The
   *  viewer had to guess this from the newest job's `restarting` and so
   *  disabled a helper's ✕ because some OTHER job was restarting. Absent on
   *  a lab that predates the field. */
  scaling?: boolean;
  /** EVERY live teach job, newest last. The lab used to hold exactly one and
   *  refuse a second /teach — a software limit, not a machine one: a 32-env
   *  job measures ~463% CPU, about 4.6 of an 18-core machine, so several fit
   *  side by side and they now share one env budget instead of a slot.
   *  `training` remains the newest of these, so anything reading that alone
   *  behaves as before. Absent on a lab that predates the field. */
  trainings?: TrainingPayload[];
}

export interface Policy {
  id: string; // e.g. "pollen:alpha_stand"
  label: string; // e.g. "alpha_stand"
  /** Which palette section this chip belongs to. "runs" and "checkpoints"
   *  are ours; every other value is a SHIPPED group a body declared
   *  ("pollen", "g1") and is described by `Lab.shipped`. A string, not a
   *  union, for the same reason as `RobotId`. */
  group: string;
  path: string;
  /** Newest-artifact timestamp, epoch SECONDS (run policies only) — the
   *  server sorts the "runs" group newest-first by it; the panel renders it
   *  as a relative "2h ago" label. */
  mtime?: number;
  /** Curriculum-chain grouping (run policies named teach-…-sN): the chain
   *  prefix without the -sN suffix, plus the 1-based stage — the panel folds
   *  a chain's stages into one family row of compact chips. */
  chain?: string;
  stage?: number;
  /** Bytes the run dir occupies (run policies only) — shown in the delete
   *  confirmation so the user can see what a delete actually frees. */
  sizeBytes?: number;
  /** Which body this brain drives (server: run.json). Absent on servers that
   *  predate robot selection — everything there is a duck. */
  robot?: RobotId;
  /** One measured sentence about what this policy does, shown in the chip's
   *  tooltip (server: robots/g1._SHIPPED_NOTES for the shipped G1 brains,
   *  a run's record.json for our own runs). */
  note?: string;
  /** Human name for a run — e.g. "Front kick (G1) · perform “g1-front-kick”"
   *  (server: the run's record.json, written by the trainer and by
   *  `describe-run`). Absent on runs with no record, which is why nothing
   *  reads it directly: every chip goes through `policyTitle`. */
  title?: string;
  /** True on the ONE stage of a curriculum chain that MEASURED best. It is
   *  usually NOT the last stage — later stages are kept for comparison after
   *  an earlier one won — so the chain's chip asks `chainPick` rather than
   *  taking the tail. At most one stage of a chain carries it; a chain whose
   *  stages were never compared carries none. */
  pick?: boolean;
  /** The recipe this run practised, as a behaviors id ("backflip",
   *  "g1_front_kick") — what "Our runs" groups by and what a 🎓 chip looks its
   *  best run up under (lib/tricks.ts). Absent on a run the lab could not
   *  place, and on every run of a lab that predates the field. */
  trick?: string;
  /** WHOSE run this is (server: the run dir's owner.json, see
   *  viz_server.run_owner). A shared palette is the whole point of the 13
   *  seats: U07's model must read as U07's before you drop it on your duck or
   *  export it. Absent on runs trained before seats existed (nobody's, and
   *  only the host may delete them) and on shipped policies. */
  seat?: number;
  seatTag?: string;
  seatColor?: string;
  /** True when that owner is the seat asking (server fills it from
   *  X-Lab-Seat). Undefined on a server that predates seats. */
  mine?: boolean;
  /** Whether DELETE /runs would be allowed for the asking seat: your own run,
   *  or any run when you are the host (seat 0). */
  canDelete?: boolean;
}

/** What a trick id is called in a heading (GET /policies `tricks`). */
export interface TrickName {
  title: string;
  emoji?: string;
}

/** The chip prefix that says a policy is not a duck. Empty for the duck, so
 *  a one-robot lab's palette reads exactly as it always has — and empty
 *  inside a section that is already one robot ("Unitree G1 (shipped)"), where
 *  repeating it on every chip is noise. */
export function robotTag(robot?: RobotId | string, group?: string): string {
  // A SHIPPED section is one body's by construction (a body declares its own
  // group), so the prefix is noise there whichever body it is — this used to
  // name the G1's group, which a third body's section would have missed.
  if (group && !OUR_GROUPS.includes(group)) return "";
  return !robot || robot === "microduck" ? "" : `${robot} · `;
}

/** What a chip SHOWS for a policy: the run's human title when the server has
 *  a record for it, else the directory name — with the trainer's `teach-`
 *  prefix stripped the way the chain header has always stripped it, so a
 *  chip and the header above it can't read differently. The raw `label`/`id`
 *  is untouched by this and stays what travels: it is the identifier
 *  `--init-from` and the docs need, so the chips keep it in their tooltip. */
export function policyTitle(p: Policy): string {
  return (p.title ?? p.label).replace(/^teach-/, "");
}

/** The stage of a curriculum chain that stands for the whole trick: the one
 *  the record marks as measured best, else the last. The tail is only the
 *  default — a chain often keeps its later stages for comparison after an
 *  earlier one measured better, and handing those out silently would assign
 *  a brain nobody picked. */
export function chainPick(stages: Policy[]): Policy {
  return stages.find((s) => s.pick) ?? stages[stages.length - 1];
}

/** Permanently delete a training run's directory — its policy, checkpoints
 *  and progress log. `chain` treats `name` as a curriculum-chain prefix and
 *  deletes every stage of it in one all-or-nothing call. There is no undo:
 *  only call this behind an explicit user confirmation. Throws with the
 *  server's own message (a run of the ACTIVE training job is refused). */
/** ⚙ BYOK Hugging Face settings. The token goes UP once and never comes
 *  back: the lab validates it against whoami(), stores it 0600 beside runs/,
 *  and every read returns only a mask + the username. It unlocks the real
 *  training step — GPU runs of microduck_rl on HF Jobs, on the user's own
 *  account and dime. */
export interface HfSettings {
  configured: boolean;
  username?: string;
  masked?: string;
}

async function hfError(res: Response, fallback: string): Promise<never> {
  const detail = await res
    .json()
    .then((d: { detail?: string }) => d?.detail)
    .catch(() => undefined);
  throw new Error(detail || fallback);
}

export async function fetchHfSettings(): Promise<HfSettings> {
  const res = await fetch(`${LAB_HTTP}/settings/hf`).catch(() => {
    throw new Error(`can't reach the lab at ${LAB_HOST}`);
  });
  if (!res.ok) return hfError(res, `settings failed: ${res.status}`);
  return res.json();
}

export async function saveHfToken(token: string): Promise<HfSettings> {
  const res = await fetch(`${LAB_HTTP}/settings/hf`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token }),
  }).catch(() => {
    throw new Error(`can't reach the lab at ${LAB_HOST} — token not saved`);
  });
  if (!res.ok) return hfError(res, `token rejected: ${res.status}`);
  return res.json();
}

export async function deleteHfToken(): Promise<HfSettings> {
  const res = await fetch(`${LAB_HTTP}/settings/hf`, { method: "DELETE" }).catch(() => {
    throw new Error(`can't reach the lab at ${LAB_HOST}`);
  });
  if (!res.ok) return hfError(res, `disconnect failed: ${res.status}`);
  return res.json();
}

export async function deleteRun(
  name: string,
  chain = false
): Promise<{ deleted: string[]; freedBytes: number }> {
  const q = chain ? "?chain=true" : "";
  const res = await fetch(
    `${LAB_HTTP}/runs/${encodeURIComponent(name)}${q}`,
    { method: "DELETE" }
  ).catch(async () => {
    // 有些网络按方法拦 DELETE（页面和 POST 都通，只有删除报 Failed to fetch）。
    // 服务端给同一套逻辑挂了 POST 入口，这里直接改走它。
    try {
      return await fetch(`${LAB_HTTP}/runs/${encodeURIComponent(name)}/delete${q}`,
        { method: "POST" });
    } catch {
      throw new Error(`can't reach the lab at ${LAB_HOST} — nothing was deleted`);
    }
  });
  if (!res.ok) {
    // FastAPI puts the human-readable reason in `detail`; fall back to the
    // status so a proxy/500 with no JSON body still says something useful.
    const detail = await res
      .json()
      .then((d: { detail?: string }) => d?.detail)
      .catch(() => undefined);
    throw new Error(detail || `delete failed: ${res.status}`);
  }
  return res.json();
}

/** "240 MB" / "1.4 GB" — delete-confirmation sizing, not an exact accounting. */
export function formatBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${Math.round(n / 1e6)} MB`;
  if (n >= 1e3) return `${Math.round(n / 1e3)} KB`;
  return `${n} B`;
}

/** Which body a roster slot (or a palette entry) is — any id the lab's
 *  registry knows (`robots/registry.ids()`): "microduck", "g1", "mars", or a
 *  discovered one like "menagerie:unitree_go2".
 *
 *  A UNION of two literals until Phase 1b, which is what made every third
 *  body a pass over this file and six components. It is a string because the
 *  set lives on the server: a body can arrive from a pip-installed plugin or
 *  from a Menagerie download, and TypeScript cannot know either. Kept as a
 *  named alias rather than inlined so the places that mean "a robot id" still
 *  say so. */
export type RobotId = string;

export async function fetchScene(robot: RobotId = "microduck"): Promise<Scene> {
  const q = robot && robot !== "microduck" ? `?robot=${encodeURIComponent(robot)}` : "";
  const res = await fetch(`${LAB_HTTP}/scene${q}`);
  if (!res.ok) throw new Error(`scene fetch failed: ${res.status}`);
  return res.json();
}

/** Every robot present in a roster frame, deduped. The viewer loads one mesh
 *  set per robot on the stage rather than one per duck. */
export function robotsInFrame(ducks: { robot?: string }[]): RobotId[] {
  const out = new Set<RobotId>();
  for (const d of ducks) out.add(((d.robot as RobotId) || "microduck"));
  return [...out];
}

/** True for palette ids with a training run behind them — the only ones the
 *  teach panel can load (shipped Pollen policies have no recipe to refine). */
export function isRunPolicy(policyId: string | null | undefined): boolean {
  return !!policyId && (policyId.startsWith("run:") || policyId.startsWith("ckpt:"));
}

/** The run-dir name behind a palette id ("run:x" / "ckpt:x@123k" → "x"). */
export function runNameOfPolicy(policyId: string): string {
  return policyId.split(":", 2)[1]?.split("@", 1)[0] ?? policyId;
}

/** POST /teach/load — seat a finished run in the teach panel (no training
 *  started): its recipe streams back in "done" state, sliders unlocked,
 *  fine-tune targeting that run. Refused while a job is actively training. */
export async function loadTeachRun(
  policyId: string
): Promise<{ ok: boolean; message?: string }> {
  const res = await fetch(`${LAB_HTTP}/teach/load`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ policy: policyId }),
  });
  if (!res.ok) throw new Error(`teach/load failed: ${res.status}`);
  return res.json();
}

/** A body the lab can load (GET /policies `robots`). `ready` is false until
 *  its assets are on disk; `setup` is then the command that fetches them. */
export interface LabRobot {
  id: RobotId;
  label: string;
  /** What a sentence — and every robot switch — calls it ("G1", "MARS"). */
  noun?: string;
  /** What SHAPE of robot this is: "legged" | "wheeled" | "generic". Lets the
   *  UI pick an emoji and a verb ("teach the duck a trick" / "teach MARS a
   *  task") without a table of ids. Absent on a lab that predates it. */
  kind?: string;
  ready: boolean;
  setup?: string;
  /** A POST /robots/{id}/fetch download is running / last one failed. */
  fetching?: boolean;
  fetchError?: string;
  /** Can the 🎬 pose editor open this body? A CAPABILITY, not a kind: the
   *  editor is a walker's tool (effectors, soles, a base link), and the
   *  server answers it by asking the body (lab/robots._animates). Absent on
   *  an older lab, where the panel's own list was the filter. */
  animate?: boolean;
}

/** One shipped section of the palette (GET /policies `shipped`): the `group`
 *  key its chips carry, the heading to show, and which body it belongs to.
 *  The viewer used to hold this list itself, so a third body would have been
 *  a fourth literal in this file. */
export interface ShippedGroup {
  key: string;
  title: string;
  robot: RobotId;
}

/** Start downloading a robot's assets on the lab (the G1 ~140 MB, MARS
 *  7.2 MB, a Menagerie model its own size). Returns at once; poll fetchLab()
 *  until the robot reports `ready`. */
export async function fetchRobot(id: RobotId): Promise<void> {
  const res = await fetch(`${LAB_HTTP}/robots/${encodeURIComponent(id)}/fetch`, { method: "POST" });
  if (!res.ok) throw new Error(`robot fetch failed: ${res.status}`);
}

/** The robots an older lab (no `robots` field) implies: the duck only. */
export const DEFAULT_ROBOTS: LabRobot[] = [
  { id: "microduck", label: "Microduck", noun: "duck", kind: "legged", ready: true, animate: true },
];

/** Which robot a policy drives — an entry without `robot` is the duck's. */
export function policyRobotId(p: Pick<Policy, "robot">): string {
  return p.robot || "microduck";
}

export interface Lab {
  policies: Policy[];
  robots: LabRobot[];
  /** The palette's shipped sections, in registry order. Empty from an older
   *  lab, and `shippedGroups` then derives them from the chips themselves. */
  shipped: ShippedGroup[];
  /** Names for the trick ids the policies carry; empty from an older lab. */
  tricks: Record<string, TrickName>;
}

export async function fetchLab(): Promise<Lab> {
  const res = await fetch(`${LAB_HTTP}/policies`);
  if (!res.ok) throw new Error(`policies fetch failed: ${res.status}`);
  const data: {
    policies: Policy[];
    robots?: LabRobot[];
    shipped?: ShippedGroup[];
    tricks?: Record<string, TrickName>;
  } = await res.json();
  const policies = dedupePolicies(data.policies);
  return {
    policies,
    robots: data.robots?.length ? data.robots : DEFAULT_ROBOTS,
    shipped: data.shipped?.length ? data.shipped : shippedGroups(policies),
    tricks: data.tricks ?? {},
  };
}

/** The shipped sections implied by a chip list, for a lab too old to send
 *  them: every group that is neither ours ("runs", "checkpoints") in the
 *  order it first appears. The heading is the group key itself, which is
 *  what those labs' own palettes fell back to for an unknown group. */
export function shippedGroups(policies: Policy[]): ShippedGroup[] {
  const out: ShippedGroup[] = [];
  for (const p of policies) {
    if (OUR_GROUPS.includes(p.group) || out.some((g) => g.key === p.group)) continue;
    out.push({ key: p.group, title: `${p.group} (shipped)`, robot: policyRobotId(p) });
  }
  return out;
}

/** The palette sections that are OURS rather than a body's shipped drop.
 *  Everything else on a chip's `group` names a shipped section. */
export const OUR_GROUPS = ["runs", "checkpoints"];

export async function fetchPolicies(): Promise<Policy[]> {
  return (await fetchLab()).policies;
}

function dedupePolicies(policies: Policy[]): Policy[] {
  // Keep the first of each id: the server can emit duplicates (two checkpoints
  // of one run in the same 1k-step bucket share a "run@Nk" id), and duplicate
  // ids would collide as React keys in the palette. Either chip sends the same
  // assign/spawn message anyway, so dropping repeats loses nothing.
  const seen = new Set<string>();
  return policies.filter((p) => {
    if (seen.has(p.id)) return false;
    seen.add(p.id);
    return true;
  });
}

/** React keys for a duck-roster render, aligned by index. Normally just the
 *  stable duck id — but the stream is not guaranteed duplicate-free (legacy
 *  lab-state.json rosters used policy labels as duck ids, and the server
 *  restores saved ids verbatim), and two rows sharing a key made React log an
 *  error on every HUD poll and free to drop/duplicate rows. Repeats get a
 *  "~n" suffix; server list order is stable, so keys are stable too. */
export function duckRowKeys(ducks: { id: string }[]): string[] {
  const seen = new Map<string, number>();
  return ducks.map((d) => {
    const n = seen.get(d.id) ?? 0;
    seen.set(d.id, n + 1);
    return n === 0 ? d.id : `${d.id}~${n + 1}`;
  });
}

/** The job training `duckId`, or null — the one rule for "is this row the
 *  robot that is practising right now".
 *
 *  Jobs are handed the next FREE roster slot (trainee, trainee2, trainee3,
 *  ...), so the training body is NOT reliably the one called "trainee". Two
 *  separate places in the HUD hardcoded that id and both pointed at whatever
 *  idle leftover happened to hold the first slot: the 🎓 progress label
 *  decorated the wrong robot, and the ＋ (add helper) sat on a finished run
 *  while the one actually training offered a ✕ the server refuses. Both were
 *  reported from the lab, the second only after the first was fixed — because
 *  the fix read the id again instead of this answer.
 *
 *  Falls back to "trainee" only when the payload names nobody, which is a lab
 *  older than the `trainee` field rather than a licence to guess. */
export function trainingForDuck(
  frame: Frame | null | undefined,
  duckId: string,
): TrainingPayload | null {
  if (!frame) return null;
  const live = (frame.trainings ?? (frame.training ? [frame.training] : []))
    .filter((t) => t && t.status === "training");
  return live.find((t) => (t.trainee ?? "trainee") === duckId) ?? null;
}

/** WebSocket with auto-reconnect; latest frame lands in a mutable ref. */
export class LabClient {
  frame: Frame | null = null;
  connected = false;
  /** Date.now() of the last frame received (or of the open, before the first
   *  one). An OPEN socket is not the same as ARRIVING frames: the lab's duck
   *  loop has died with its socket still open, leaving a green "live" badge
   *  over an empty scene for as long as anyone cared to watch. Consumers age
   *  this out to say "stalled" instead. 0 = not connected. */
  lastFrameAt = 0;
  private ws: WebSocket | null = null;
  private closed = false;
  // 服务器回 "seat_taken"（这个账号已经有人在别处在线）的次数：刷新页面的
  // 瞬间旧连接可能还没断干净，所以连拒 3 次才算"真被别人占了"，才退出登录。
  private seatTakenCount = 0;
  // Events live in exactly one 25 Hz frame each, so pollers reading `frame`
  // would miss them — accumulate here and let a consumer drain them.
  private pendingEvents: string[] = [];

  constructor(private onStatus?: (connected: boolean) => void) {
    this.connect();
  }

  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;

  private connect() {
    if (this.closed) return;
    const ws = new WebSocket(labWsUrl());
    this.ws = ws;
    // Every handler ignores sockets that are no longer this.ws: across lab
    // restarts, out-of-order close events used to schedule overlapping
    // connect()s, leaving TWO live sockets — frames arrived on one while
    // sendCmd wrote into the other (a corpse), so buttons/keys silently did
    // nothing even though the page looked live. One socket, one truth.
    ws.onopen = () => {
      if (this.ws !== ws) {
        ws.close();
        return;
      }
      this.seatTakenCount = 0;
      this.connected = true;
      this.lastFrameAt = Date.now();  // start the stall clock at the open, so
      this.onStatus?.(true);          // a socket that never sends is caught
    };
    ws.onmessage = (ev) => {
      if (this.ws !== ws) return;
      const frame = JSON.parse(ev.data);
      // 账号互斥：同一座位已有人在线 → 服务器拒了这条连接。
      if (frame && frame.seat_taken) {
        this.seatTakenCount += 1;
        this.connected = false;
        this.lastFrameAt = 0;
        this.onStatus?.(false);
        if (this.seatTakenCount >= 3) {
          this.closed = true;
          try {
            window.dispatchEvent(
              new CustomEvent("lab-seat-taken", {
                detail: { seat: frame.seat, tag: frame.seatTag },
              })
            );
          } catch {
            /* 老浏览器没有 CustomEvent 构造器：最多停在"未连接"，不至于崩 */
          }
        } else if (this.reconnectTimer === null) {
          // 先等旧连接断干净再试
          this.reconnectTimer = setTimeout(() => {
            this.reconnectTimer = null;
            this.connect();
          }, 800);
        }
        ws.close();
        return;
      }
      this.frame = frame as Frame;
      this.lastFrameAt = Date.now();
      if (this.frame.events?.length) {
        this.pendingEvents.push(...this.frame.events);
        if (this.pendingEvents.length > 50)
          this.pendingEvents = this.pendingEvents.slice(-50);
      }
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.connected = false;
      this.lastFrameAt = 0;
      this.onStatus?.(false);
      if (!this.closed && this.reconnectTimer === null) {
        this.reconnectTimer = setTimeout(() => {
          this.reconnectTimer = null;
          this.connect();
        }, 1500);
      }
    };
    ws.onerror = () => ws.close();
  }

  sendCmd(cmd: [number, number, number]) {
    if (this.ws?.readyState === WebSocket.OPEN)
      this.ws.send(JSON.stringify({ cmd }));
  }
  sendReset() {
    if (this.ws?.readyState === WebSocket.OPEN)
      this.ws.send(JSON.stringify({ reset: true }));
  }
  /** 遥控: take `duckId` off its brain (`on: true`), push a twist command, or
   *  hand it back (`on: false`). The server decides who may hold the sticks —
   *  the owner, or either teacher — and says so as a one-shot toast.
   *  `{ play: policyId }` 是动作槽（1–5）：这一小段交给出那只动作脑，做完
   *  自动回到摇杆，摇杆不用松手。 */
  sendDrive(
    duckId: string,
    arg: [number, number, number] | { on: boolean } | { play: string }
  ) {
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    this.ws.send(
      JSON.stringify({
        drive: Array.isArray(arg) ? { duck: duckId, cmd: arg } : { duck: duckId, ...arg },
      })
    );
  }
  /** 闭环动作的触发键（磕头：按住 B）。单独一条消息，不走 `drive` —— drive 是
   *  “接管摇杆”，会把这具身体从大脑上摘下来；磕头要的正好相反：大脑继续跑，
   *  只把姿态指令 twist[0] 翻成 1。服务器对不是闭环动作的鸭子会回一条中文提示。 */
  sendBow(duckId: string, on: boolean) {
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify({ bow: { duck: duckId, on } }));
  }
  /** Hot-swap `duckId`'s brain to `policyId` (from fetchPolicies).
   *  `showcase` (the chain-level "whole trick" chip) asks the server to
   *  rebuild the duck's env with the behavior's final-stage spawn knobs so
   *  it rehearses the whole trick arc — a no-op for policies without a
   *  curriculum behind them. */
  sendAssign(duckId: string, policyId: string, showcase = false) {
    if (this.ws?.readyState === WebSocket.OPEN)
      this.ws.send(
        JSON.stringify({
          assign: { duck: duckId, policy: policyId, ...(showcase && { showcase: true }) },
        })
      );
  }
  /** Add a helper duck (+2 training envs; warm-restarts the trainer).
   *  Server refusals (no training / cap reached / no snapshot yet / restart
   *  in flight) come back as one-shot event toasts. */
  /** Add a helper to the job named by `run`: another viewer of the same
   *  live.onnx snapshot. Omitting the name means the NEWEST live job, which
   *  is what this meant when the lab could only train one — and what made
   *  it wrong once it could train several, because the ＋ now sits on every
   *  training row and unnamed it joined whichever job happened to be newest
   *  rather than the one whose row was clicked. */
  sendSpawnHelper(run?: string) {
    if (this.ws?.readyState === WebSocket.OPEN)
      this.ws.send(JSON.stringify({ spawn_helper: run ? { run } : true }));
  }
  /** Remove any duck by id. The server guards the edge cases (trainee while
   *  training, helpers during a trainer restart) and refuses via event toasts. */
  sendRemoveDuck(duckId: string) {
    if (this.ws?.readyState === WebSocket.OPEN)
      this.ws.send(JSON.stringify({ remove_duck: { duck: duckId } }));
  }
  /** Spawn a fresh duck running `policyId` (from fetchPolicies). Server caps
   *  the roster at 20; refusals come back as one-shot event toasts.
   *  `showcase` works exactly as in sendAssign. */
  sendSpawnDuck(policyId: string, showcase = false) {
    if (this.ws?.readyState === WebSocket.OPEN)
      this.ws.send(
        JSON.stringify({
          spawn_duck: { policy: policyId, ...(showcase && { showcase: true }) },
        })
      );
  }
  /** Put a BODY on the stage with no policy — it idles (an arm holds HOME
   *  under its zero action, a level-0 body holds its keyframe). The only way
   *  on for a body that ships nothing to assign: MARS before anyone has
   *  trained it, and every Menagerie model. Server refusals (roster full, no
   *  such body) come back as one-shot event toasts. */
  sendSpawnRobot(robot: string) {
    if (this.ws?.readyState === WebSocket.OPEN)
      this.ws.send(JSON.stringify({ spawn_robot: { robot } }));
  }
  /** Plant a brainless duck in a FIXED posture (`stand` | `prone` | `supine`
   *  | `side` | `sit`) as a reference figure to compare a policy against.
   *  Kinematic: it never falls over, never counts an episode, and a restart
   *  brings it back in the same pose. Same command as sendSpawnRobot, one
   *  field longer. */
  sendSpawnMannequin(pose: string) {
    if (this.ws?.readyState === WebSocket.OPEN)
      this.ws.send(
        JSON.stringify({ spawn_robot: { robot: "microduck", pose } })
      );
  }
  /** Drain event lines accumulated since the last call (oldest first). */
  takeEvents(): string[] {
    if (!this.pendingEvents.length) return [];
    const out = this.pendingEvents;
    this.pendingEvents = [];
    return out;
  }
  close() {
    this.closed = true;
    this.ws?.close();
  }
}


// --- practice budget ---------------------------------------------------------
// The teach panel lets the user pick how long a trick practices for. The
// server owns the real arithmetic (viz_server.split_step_budget); these
// mirror it so the panel can PREVIEW a budget — the stage list on screen has
// to be the one that will actually run. Keep the two in step.

/** Bounds the server clamps a chosen budget to (MIN/MAX_STEP_BUDGET). */
export const MIN_STEP_BUDGET = 100_000;
export const MAX_STEP_BUDGET = 40_000_000;

export const clampStepBudget = (steps: number) =>
  Math.min(MAX_STEP_BUDGET, Math.max(MIN_STEP_BUDGET, Math.round(steps)));

/** Scale a curriculum's declared per-stage budgets to a chosen TOTAL, keeping
 *  the stages' ratios. Largest-remainder rounding, so the parts sum to
 *  exactly `total`; every stage keeps at least one step. */
export function splitStepBudget(declared: number[], total: number): number[] {
  const n = declared.length;
  if (n === 0) return [];
  const want = Math.max(Math.round(total), n);
  const base = declared.reduce((s, d) => s + Math.max(0, d), 0);
  const exact = declared.map((d) =>
    base > 0 ? (Math.max(0, d) * want) / base : want / n
  );
  const out = exact.map((x) => Math.max(1, Math.floor(x)));
  const short = want - out.reduce((s, v) => s + v, 0);
  const order = [...out.keys()].sort(
    (a, b) =>
      exact[b] - Math.floor(exact[b]) - (exact[a] - Math.floor(exact[a]))
  );
  for (let i = 0; i < short; i++) out[order[i % n]] += 1;
  let over = short;
  while (over < 0) {
    let j = 0;
    for (let i = 1; i < n; i++) if (out[i] > out[j]) j = i;
    if (out[j] <= 1) break;
    out[j] -= 1;
    over += 1;
  }
  return out;
}

/** The per-stage budgets a launch will actually use: the recipe's declared
 *  steps, scaled to `total` when the user chose one, with explicit per-stage
 *  pins laid on top (mirrors TrainingJob._resolve_stage_steps). */
export function resolveStageSteps(
  declared: number[],
  total: number | null,
  pins: Record<string, number> = {}
): number[] {
  const out = total != null ? splitStepBudget(declared, total) : [...declared];
  for (const [k, v] of Object.entries(pins)) {
    const i = Number(k);
    if (Number.isInteger(i) && i >= 1 && i <= out.length && v > 0) out[i - 1] = v;
  }
  return out;
}

/** Bookkeeping for "one mesh set per robot on the stage, fetched once".
 *
 *  Lifted out of Viewer so it can be tested, because the gate and the store
 *  were updated on DIFFERENT paths and that is a bug you cannot see: a fetch
 *  resolving after its effect had been torn down (React Strict Mode's dev
 *  double-mount, a hot reload) ran
 *
 *      loadedScenes.add(robot);                  // the permanent gate
 *      if (!stopped) setScenes(...);             // ...but drop the scene
 *
 *  so the robot was marked LOADED while its scene went in the bin, and the
 *  `loadedScenes.has(robot)` guard then skipped it on every later tick. That
 *  robot had NO mesh set for the life of the page. The stage still drew its
 *  floor and the HUD still listed the policies with live counters — the only
 *  symptom was bodies that never appeared, which reads as "the lab is
 *  broken", survives removing and re-spawning every duck, and goes away on a
 *  reload only if the next race lands the other way. The sibling of this bug
 *  is already in Viewer's comment: re-keying the effect threw away a 21 MB G1
 *  fetch mid-flight and drew the G1 with the duck's meshes.
 *
 *  The rule the class exists to hold: ONLY the path that actually stores a
 *  scene may close the gate. */
export class SceneLoads {
  private loaded = new Set<RobotId>();
  private pending = new Set<RobotId>();
  private failures = new Map<RobotId, number>();

  /** A lab without that robot's assets answers 404 every time; stop after a
   *  few rather than polling a 404 once a second forever. */
  constructor(private readonly maxFailures = 5) {}

  /** Should this tick start a fetch for `robot`? */
  wants(robot: RobotId): boolean {
    return (
      !this.loaded.has(robot) &&
      !this.pending.has(robot) &&
      (this.failures.get(robot) ?? 0) < this.maxFailures
    );
  }

  begin(robot: RobotId): void {
    this.pending.add(robot);
  }

  /** The scene arrived AND was stored. The only thing that closes the gate. */
  stored(robot: RobotId): void {
    this.loaded.add(robot);
    this.pending.delete(robot);
    this.failures.delete(robot);
  }

  /** The scene arrived and was THROWN AWAY — this effect had been torn down.
   *  It must not count as loaded, or nothing ever fetches it again. Clearing
   *  `pending` is what lets the next mount's tick pick it back up. */
  dropped(robot: RobotId): void {
    this.pending.delete(robot);
  }

  failed(robot: RobotId): void {
    this.failures.set(robot, (this.failures.get(robot) ?? 0) + 1);
    this.pending.delete(robot);
  }

  /** For tests and diagnostics: robots whose scene is in hand. */
  loadedRobots(): RobotId[] {
    return [...this.loaded];
  }

  /** Which state is this robot in? A stage that draws its floor and its HUD
   *  and NO BODIES gives no error, no failed request and nothing in the
   *  console — on 2026-10-06 that cost an hour of guessing at the camera, the
   *  vertex scales and the backend, all of which were fine. The four states
   *  below are the whole decision tree up to the point where a mesh set is in
   *  hand, so a caller can say which one it is instead of inferring.
   *
   *    "waiting"  — nothing has asked for it yet (no roster row carries it)
   *    "fetching" — a request is in flight
   *    "failed"   — N failures; a lab without that robot's assets 404s
   *    "ready"    — the scene is stored, so anything still missing is
   *                 downstream: the geometry build (which logs its own
   *                 error), the material look, or the render itself */
  describe(robot: RobotId): { state: "waiting" | "fetching" | "failed" | "ready"; failures: number } {
    const failures = this.failures.get(robot) ?? 0;
    if (this.loaded.has(robot)) return { state: "ready", failures };
    if (this.pending.has(robot)) return { state: "fetching", failures };
    if (failures > 0) return { state: "failed", failures };
    return { state: "waiting", failures };
  }
}
