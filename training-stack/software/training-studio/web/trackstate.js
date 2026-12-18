export function sortedFrames(track) {
  return [...(track?.keyframes || [])].sort((a, b) => a.t - b.t);
}

export function frameAt(track, t) {
  const frames = sortedFrames(track);
  return frames.find(f => Math.abs(f.t - t) < 1e-9) || frames[0] || null;
}

export function sampleTrack(track, t) {
  const frames = sortedFrames(track);
  if (!frames.length) return {};
  if (t <= frames[0].t) return { ...frames[0].joints };
  const last = frames[frames.length - 1];
  if (t >= last.t) return { ...last.joints };
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1], b = frames[i];
    if (t <= b.t) {
      const w = (t - a.t) / Math.max(1e-9, b.t - a.t), out = {};
      for (const name of new Set([...Object.keys(a.joints), ...Object.keys(b.joints)])) {
        const av = a.joints[name] || 0, bv = b.joints[name] || 0;
        out[name] = av + (bv - av) * w;
      }
      return out;
    }
  }
  return { ...last.joints };
}

function replaceAt(track, t, fn) {
  let touched = false;
  const keyframes = track.keyframes.map(frame => {
    if (Math.abs(frame.t - t) > 1e-9) return frame;
    touched = true;
    return fn(frame);
  });
  return { track: { ...track, keyframes: sortedFrames({ keyframes }) }, touched };
}

export function setJoint(track, t, name, value) {
  return replaceAt(track, t, frame => ({ ...frame, joints: { ...frame.joints, [name]: value } })).track;
}

export function clearJoint(track, t, name) {
  return replaceAt(track, t, frame => {
    const joints = { ...frame.joints };
    delete joints[name];
    return { ...frame, joints };
  }).track;
}

export function clearAllJoints(track, t) {
  return replaceAt(track, t, frame => ({ ...frame, joints: {} })).track;
}

export function upsertFrame(track, t, joints) {
  const rounded = Math.round(t * 1000) / 1000;
  const frames = sortedFrames(track);
  if (frames.some(frame => Math.abs(frame.t - rounded) < 1e-9)) {
    return { track, t: rounded, added: false };
  }
  const keyframes = sortedFrames({ keyframes: [...frames, { t: rounded, joints: { ...joints } }] });
  return { track: { ...track, keyframes }, t: rounded, added: true };
}

export function removeFrame(track, t) {
  const frames = sortedFrames(track);
  if (frames.length <= 2) return { track, removed: false, reason: '至少要保留首尾两个关键帧' };
  const target = frames.find(frame => Math.abs(frame.t - t) < 1e-9);
  if (!target) return { track, removed: false, reason: '没有选中的关键帧' };
  if (target.t === 0 || target.t === 1) return { track, removed: false, reason: '首帧和末帧不能删除' };
  return { track: { ...track, keyframes: frames.filter(frame => frame !== target) }, removed: true };
}