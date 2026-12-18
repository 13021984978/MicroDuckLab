"""渲染侧证据：流里的 mouth body 相对 jaw_soft 到底转了多少度、绕哪根轴。"""
import asyncio
import json

import numpy as np
import websockets

URL = "ws://127.0.0.1:8788/labapi/ws?seat=0"


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def axis_angle(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    ang = 2 * np.arccos(np.clip(q[0], -1, 1))
    s = np.sqrt(max(1e-12, 1 - q[0] ** 2))
    return np.degrees(ang), np.round(q[1:] / s, 2)


def hinge(frame, did):
    d = next(x for x in frame["ducks"] if x["id"] == did)
    b = d["bodies"]
    q_jaw = np.array(b[10][3:])
    q_mouth = np.array(b[11][3:])
    q_rel = qmul(conj(q_jaw), q_mouth)
    ang, ax = axis_angle(q_rel)
    return d, round(float(ang), 1), ax


async def pump(ws, sec):
    end = asyncio.get_event_loop().time() + sec
    last = None
    while asyncio.get_event_loop().time() < end:
        last = json.loads(await ws.recv())
    return last


async def main():
    async with websockets.connect(URL, additional_headers={"Origin": "http://127.0.0.1:8788"}) as ws:
        f = json.loads(await ws.recv())
        did = f["ducks"][0]["id"]
        print("body names 10/11:", f["ducks"][0]["bodies"][10][:3], f["ducks"][0]["bodies"][11][:3])

        for label, open_to in (("闭嘴", 0.0), ("张嘴", 1.0), ("半张", 0.5), ("再闭", 0.0)):
            await ws.send(json.dumps({"mouth": {"duck": did, "open": open_to}}))
            fr = await pump(ws, 1.2)
            d, ang, ax = hinge(fr, did)
            print(f"{label}(目标 {open_to:.1f}): mouth字段={d.get('mouth')} "
                  f"铰链={ang:+.1f}° 轴={ax} trunk_z={round(d['bodies'][1][2],3)}")

asyncio.run(main())
