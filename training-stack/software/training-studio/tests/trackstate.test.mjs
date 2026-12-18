import assert from 'node:assert/strict';
import test from 'node:test';

import {sortedFrames,frameAt,sampleTrack,setJoint,clearJoint,clearAllJoints,upsertFrame,removeFrame} from '../web/trackstate.js';

const track=()=>({schema:'microduck-action-track/v1',name:'t',period_s:3,loop:false,
  keyframes:[{t:0,joints:{}},{t:1,joints:{}}]});

test('inserting a middle frame keeps order and edits the right frame', () => {
  let t=track();
  let result=upsertFrame(t,0.4,{head_yaw:0.2});
  assert.equal(result.added,true);
  t=result.track;
  assert.deepEqual(sortedFrames(t).map(f=>f.t),[0,0.4,1]);
  t=setJoint(t,0.4,'left_knee',0.9);
  assert.equal(frameAt(t,0.4).joints.left_knee,0.9);
  assert.equal(frameAt(t,0).joints.left_knee,undefined);
  assert.equal(frameAt(t,1).joints.left_knee,undefined);
});

test('inserting out of order still sorts and selects the new time', () => {
  let t=track();
  t=upsertFrame(t,0.8,{head_pitch:-0.4}).track;
  const result=upsertFrame(t,0.3,{head_pitch:0.4});
  assert.equal(result.t,0.3);
  assert.deepEqual(sortedFrames(result.track).map(f=>f.t),[0,0.3,0.8,1]);
  assert.equal(frameAt(result.track,0.8).joints.head_pitch,-0.4);
});

test('duplicate time is not inserted twice', () => {
  const t=track();
  const result=upsertFrame(t,1,{left_knee:1});
  assert.equal(result.added,false);
  assert.equal(sortedFrames(result.track).length,2);
});

test('joint reset clears only that joint of the selected frame', () => {
  let t=upsertFrame(track(),0.5,{left_knee:0.9,head_yaw:0.3}).track;
  t=clearJoint(t,0.5,'left_knee');
  assert.equal(frameAt(t,0.5).joints.left_knee,undefined);
  assert.equal(frameAt(t,0.5).joints.head_yaw,0.3);
  t=clearAllJoints(t,0.5);
  assert.deepEqual(frameAt(t,0.5).joints,{});
});

test('sampling interpolates between keyframes and clamps at the ends', () => {
  let t=upsertFrame(track(),0.5,{head_yaw:1.0}).track;
  const at=x=>sampleTrack(t,x).head_yaw??0;
  assert.equal(at(-1),0);
  assert.equal(at(0.25),0.5);
  assert.equal(at(0.5),1);
  assert.equal(at(2),0);
});

test('removing a frame keeps the endpoints and protects them', () => {
  let t=upsertFrame(track(),0.5,{head_yaw:1}).track;
  const removed=removeFrame(t,0.5);
  assert.equal(removed.removed,true);
  assert.deepEqual(sortedFrames(removed.track).map(f=>f.t),[0,1]);
  assert.equal(removeFrame(removed.track,0).removed,false);
  assert.equal(removeFrame(removed.track,1).removed,false);
});

test('editing after removal targets the surviving frame by time', () => {
  let t=upsertFrame(track(),0.5,{head_yaw:1}).track;
  t=upsertFrame(t,0.25,{head_yaw:0.4}).track;
  t=removeFrame(t,0.5).track;
  t=setJoint(t,0.25,'head_yaw',0.7);
  assert.equal(frameAt(t,0.25).joints.head_yaw,0.7);
  assert.deepEqual(sortedFrames(t).map(f=>f.t),[0,0.25,1]);
  assert.deepEqual(frameAt(t,1).joints,{});
});