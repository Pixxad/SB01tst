import argparse
import asyncio
import json
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import sounddevice as sd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


class AudioBroadcaster:
    def __init__(self, sample_rate: int, channels: int, blocksize: int):
        self.sample_rate = sample_rate
        self.channels = channels
        self.blocksize = blocksize
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.stream: sd.InputStream | None = None

    async def start(self) -> None:
        self.loop = asyncio.get_running_loop()

        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"[AUDIO] {status}")

            pcm16 = np.clip(indata, -1.0, 1.0)
            pcm16 = (pcm16 * 32767).astype(np.int16)
            payload = pcm16.tobytes()

            if self.loop is not None:
                asyncio.run_coroutine_threadsafe(self.broadcast_audio(payload), self.loop)

        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.blocksize,
            callback=audio_callback,
        )
        self.stream.start()

    async def stop(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        for client in list(self.clients):
            await client.close(code=1001)
        self.clients.clear()

    async def register(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.clients.add(websocket)
        config_msg = {
            "type": "config",
            "sample_rate": self.sample_rate,
            "channels": self.channels,
        }
        await websocket.send_text(json.dumps(config_msg))

    async def unregister(self, websocket: WebSocket) -> None:
        if websocket in self.clients:
            self.clients.remove(websocket)

    async def broadcast_audio(self, chunk: bytes) -> None:
        if not self.clients:
            return

        stale_clients: list[WebSocket] = []
        for client in self.clients:
            try:
                await client.send_bytes(chunk)
            except Exception:
                stale_clients.append(client)

        for client in stale_clients:
            await self.unregister(client)


def build_app(sample_rate: int, channels: int, blocksize: int) -> FastAPI:
    broadcaster = AudioBroadcaster(sample_rate, channels, blocksize)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await broadcaster.start()
        print("[INFO] Audio stream started")
        try:
            yield
        finally:
            await broadcaster.stop()
            print("[INFO] Audio stream stopped")

    app = FastAPI(lifespan=lifespan)
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.websocket("/ws/listen")
    async def listen(ws: WebSocket):
        await broadcaster.register(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            await broadcaster.unregister(ws)
        except RuntimeError:
            await broadcaster.unregister(ws)

    return app


def get_local_ip() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LAN audio streaming server")
    parser.add_argument("--host", default="0.0.0.0", help="host to bind")
    parser.add_argument("--port", type=int, default=8000, help="port to bind")
    parser.add_argument("--samplerate", type=int, default=48000, help="sample rate")
    parser.add_argument("--channels", type=int, default=1, choices=[1, 2], help="audio channels")
    parser.add_argument("--blocksize", type=int, default=1024, help="audio callback blocksize")
    return parser.parse_args()


if __name__ == "__main__":
    import uvicorn

    args = parse_args()
    app = build_app(args.samplerate, args.channels, args.blocksize)

    local_ip = get_local_ip()
    print(f"[INFO] Open on listener device: http://{local_ip}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
