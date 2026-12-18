"""竞技场里到底走没走：看躯干 x 随时间。"""
import asyncio
import json

import websockets

URL = "ws://127.0.0.1:8788/labapi/ws?seat=0"


async def main():
    async with websockets.connect(URL, additional_headers={"Origin": "http://127.0.0.1:8788"}) as ws:
        f = json.loads(await ws.recv())
        did = f["ducks"][0]["id"]
        await ws.send(json.dumps({"drive": {"duck": did, "on": True}}))
        t = 0.0
        for i in range(8):
            end = asyncio.get_event_loop().time() + 0.75
            last = None
            while asyncio.get_event_loop().time() < end:
                last = json.loads(await ws.recv())
            d = next(x for x in last["ducks"] if x["id"] == did)
            t += 0.75
            print(f"t={t:4.2f}s  x={d['bodies'][1][0]:+.3f} y={d['bodies'][1][1]:+.3f} "
                  f"z={d['bodies'][1][2]:.3f} spd={d['speed']} act={d['act']} falls={d['falls']}")
            if i == 1:
                await ws.send(json.dumps({"drive": {"duck": did, "cmd": [0.6, 0, 0]}}))
                print("   -> cmd 0.6 m/s")
        await ws.send(json.dumps({"drive": {"duck": did, "on": False}}))

asyncio.run(main())
