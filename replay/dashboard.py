"""Serve the replay page and its synchronized joint plots on one local port."""

import asyncio
import json
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import viser
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

WINDOW_TICKS = 750
_WINDOW_STEP = 250
_MAX_SCENE_MESSAGE = 50 * 1024 * 1024


def window_start(index, frame_count):
    return min(max(0, (index // _WINDOW_STEP - 1) * _WINDOW_STEP), max(0, frame_count - WINDOW_TICKS))


def _finite_lists(array):
    return np.where(np.isfinite(array), array.astype(object), None).tolist()


class JointDashboard:
    def __init__(self, trace, measurements, limits, limits_source, scene_port, seek, play):
        self.trace = trace
        self.measurements = measurements
        self.limits = limits
        self.limits_source = limits_source
        self.scene_port = scene_port
        self.seek = seek
        self.play = play
        self.window = None
        static = Path(__file__).with_name("static")
        scene = Path(viser.__file__).parent / "client" / "build" / "index.html"
        self.assets = {
            "/": ("text/html", (static / "index.html").read_bytes()),
            "/joints.css": ("text/css", (static / "joints.css").read_bytes()),
            "/joints.js": ("text/javascript", (static / "joints.js").read_bytes()),
            "/scene": ("text/html", scene.read_bytes()),
        }

    def listen(self):
        return serve(
            self._socket, "0.0.0.0", 8080, process_request=self._request,
            select_subprotocol=self._select_subprotocol, max_size=_MAX_SCENE_MESSAGE, compression=None,
        )

    @staticmethod
    def _select_subprotocol(_socket, offered):
        return next((protocol for protocol in offered if protocol.startswith("viser-v")), None)

    def _request(self, socket, request):
        url = urlsplit(request.path)
        if request.headers.get("Upgrade", "").lower() == "websocket":
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc != request.headers.get("Host"):
                return socket.respond(HTTPStatus.FORBIDDEN, "Origin must match the replay page.")
            if url.path not in ("/", "/scene", "/playhead"):
                return socket.respond(HTTPStatus.NOT_FOUND, "Unknown replay socket.")
            return None
        asset = self.assets.get(url.path)
        if asset is not None:
            content_type, body = asset
        elif url.path == "/joints.json":
            try:
                index = int(parse_qs(url.query).get("frame", ["0"])[0])
            except ValueError:
                return socket.respond(HTTPStatus.BAD_REQUEST, "Expected a frame index.")
            if not 0 <= index < len(self.trace):
                return socket.respond(HTTPStatus.BAD_REQUEST, "Frame index out of range.")
            content_type, body = "application/json", self._joint_window(index)
        else:
            return socket.respond(HTTPStatus.NOT_FOUND, "Unknown replay page.")
        headers = Headers({"Content-Type": f"{content_type}; charset=utf-8", "Cache-Control": "no-cache",
                           "Content-Length": str(len(body))})
        return Response(HTTPStatus.OK, "OK", headers, body)

    def _joint_window(self, index):
        start = window_start(index, len(self.trace))
        if self.window is None or self.window[0] != start:
            frames = slice(start, start + WINDOW_TICKS)
            body = json.dumps({
                "start": start,
                "total": len(self.trace),
                "time": self.trace.seconds[frames].tolist(),
                "joints": self.trace.joints,
                "limits": _finite_lists(self.limits),
                "limitSource": self.limits_source,
                "q": _finite_lists(self.measurements.q[frames].T),
                "target": _finite_lists(self.measurements.target[frames].T),
                "dq": _finite_lists(self.measurements.dq[frames].T),
            }, separators=(",", ":"), allow_nan=False).encode()
            self.window = (start, body)
        return self.window[1]

    async def _socket(self, socket):
        if urlsplit(socket.request.path).path == "/playhead":
            try:
                await self._timeline(socket)
            except ConnectionClosed:
                pass
            return

        protocols = [socket.subprotocol] if socket.subprotocol is not None else None
        async with connect(
            f"ws://127.0.0.1:{self.scene_port}", subprotocols=protocols,
            max_size=_MAX_SCENE_MESSAGE, compression=None, proxy=None,
        ) as scene:
            tasks = [asyncio.create_task(_relay(socket, scene)), asyncio.create_task(_relay(scene, socket))]
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def _timeline(self, socket):
        last = None
        while True:
            index = int(self.seek.value)
            if index != last:
                last = index
                await socket.send(json.dumps({
                    "index": index, "time": self.trace.seconds[index],
                    "window": window_start(index, len(self.trace)), "total": len(self.trace),
                }))
            try:
                message = await asyncio.wait_for(socket.recv(), timeout=0.08)
            except asyncio.TimeoutError:
                continue
            try:
                target = json.loads(message)
            except (ValueError, TypeError):
                continue
            if type(target) is int and 0 <= target < len(self.trace):
                self.play.value = False
                self.seek.value = target


async def _relay(source, destination):
    async for message in source:
        await destination.send(message)
