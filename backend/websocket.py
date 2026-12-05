"""WebSocket endpoints streaming real-time training metrics and live arena state."""

import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.routes import battle_session, training_manager


ws_router = APIRouter()


@ws_router.websocket("/ws/training")
async def training_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()
    msg_queue: asyncio.Queue = asyncio.Queue(maxsize=32)

    def _on_update(payload: dict) -> None:
        def _put() -> None:
            if msg_queue.full():
                try:
                    msg_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            msg_queue.put_nowait(payload)

        loop.call_soon_threadsafe(_put)

    training_manager.subscribe(_on_update)
    try:
        # Send immediate snapshot
        await websocket.send_json({"type": "snapshot", **training_manager.get_status()})
        while True:
            try:
                msg = await asyncio.wait_for(msg_queue.get(), timeout=1.0)
                await websocket.send_json(msg)
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "heartbeat", "status": training_manager.status})
    except WebSocketDisconnect:
        pass
    finally:
        training_manager.unsubscribe(_on_update)


@ws_router.websocket("/ws/battle")
async def battle_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(battle_session.serialize_state())
            await asyncio.sleep(0.04)  # 25 Hz stream for smooth 60 FPS Phaser interpolation
    except WebSocketDisconnect:
        pass
