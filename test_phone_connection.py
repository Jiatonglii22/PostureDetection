
import asyncio
import json
import websockets

async def main():
    uri = "ws://127.0.0.1:8000/sensor"

    async with websockets.connect(uri) as ws:
        message = {
            "type": "brace",
            "time_ms": 12500,
            "sample": {
                "upper_ax": 0.12,
                "upper_ay": 0.34,
                "upper_az": 9.71
            }
        }

        await ws.send(json.dumps(message))
        print("Test message sent!")

asyncio.run(main())
