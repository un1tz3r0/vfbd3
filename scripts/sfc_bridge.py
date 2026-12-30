#!/usr/bin/env python3
"""
The node end of a streamed render (`sfc.py render --stream`): a WebSocket server between
scripts/sfc_stream.py on the user's machine and the folders vfbd3 reads and writes.

	sfc_bridge.py RUN_DIR SOURCE_DIR

Input frames from the client go into SOURCE_DIR, a frame folder (vfbd3/stream.py) that vfbd3
reads as it fills. Finished frames go back as vfbd3 commits them. Everything passes through the
disk, so a client that lost its connection carries on where it was, and a new one can collect
the whole output again. The port it listens on is in RUN_DIR/bridge.json; clients must send the
token in RUN_DIR/token. Needs aiohttp and OpenCV.

Binary messages are a header (kind, frame index, whether more parts follow) and a part of an
image: I is an input frame, O an output frame, P a preview. Text messages are JSON:

	client	{"type": "end", "count": n}      all n input frames have been sent
	node	{"type": "status", ...}          see `Bridge.status`
	node	{"type": "finished", "count": n} the run has ended and all n output frames were sent

With no client for GRACE seconds while vfbd3 waits for a frame, the run is told to stop.
"""

import argparse
import asyncio
import contextlib
import hmac
import json
import os
import pathlib
import signal
import struct
import time

import cv2
import numpy as np
from aiohttp import WSMsgType, web

HEADER = struct.Struct(">cI?")
PART = 1 << 20
GRACE = float(os.environ.get("SFC_STREAM_GRACE", 120))      # how long a run may starve without a client
LINGER = 600     # how long an ended run waits for a client to collect it
TICK = 0.1
PREVIEW_EVERY = 0.5


def parts(kind, index, data):
	''' the messages that carry one image. '''
	for start in range(0, max(len(data), 1), PART):
		yield HEADER.pack(kind, index, start + PART < len(data)) + data[start:start + PART]


class Joiner:
	''' puts the parts back together: `add` returns (kind, index, data) once an image is whole. '''

	def __init__(self):
		self.pieces = []

	def add(self, message):
		kind, index, more = HEADER.unpack_from(message)
		self.pieces.append(message[HEADER.size:])
		if more:
			return None
		data, self.pieces = b"".join(self.pieces), []
		return kind, index, data


def read_json(path):
	try:
		return json.loads(path.read_text())
	except (OSError, ValueError):
		return {}


def read_int(path):
	try:
		return int(path.read_text())
	except (OSError, ValueError):
		return None


def jpeg(image, quality=95):
	options = [cv2.IMWRITE_JPEG_QUALITY, quality]
	if quality >= 95:   # full-resolution colour
		options += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
	return cv2.imencode(".jpg", image, options)[1].tobytes()


class Bridge:
	def __init__(self, run, source, grace=GRACE, linger=LINGER):
		self.run, self.source, self.grace, self.linger = run, source, grace, linger
		self.info = read_json(source / "source.json")
		self.token = (run / "token").read_text().strip()
		self.work = run / f"{read_json(run / 'run.json')['output']}.work"
		self.client, self.last_client = None, time.monotonic()
		self.received = self.deleted = 0
		self.ready = False   # vfbd3 has asked for its frames, so the folders are this run's
		self.stopped = False
		self.closing = asyncio.Event()

	def frame_path(self, index):
		return self.source / f"{index:07d}{self.info['suffix']}"

	def request(self):
		''' what vfbd3 asked for in this run, or None while it has not yet. '''
		request = read_json(self.source / "request.json")
		if request.get("run") != self.info["run"]:
			return None
		if not self.ready:
			while self.frame_path(self.received).exists():   # kept from an earlier run
				self.received += 1
			self.ready = True
		return request

	def status(self):
		request, state = self.request(), read_json(self.work / "state.json")
		done = state.get("done", 0) if request else 0
		read = read_int(self.source / "read") or 0
		return {"type": "status", "request": request, "received": self.received, "read": read,
			"processed": min(read, done), "waiting": (self.source / "waiting").exists(), "done": done,
			"output": state.get("output", {}) if request else {}, "exit": read_int(self.run / "exit"),
			"ended": read_int(self.source / "end") if request else None}

	def clean(self, status):
		''' delete the inputs that are done with, but for the latest, which the preview shows. '''
		if self.info.get("keep"):
			return
		while self.deleted < status["processed"] - 1:
			self.frame_path(self.deleted).unlink(missing_ok=True)
			self.deleted += 1

	def receive(self, index, data):
		if index > self.received or not self.ready:
			raise ValueError(f"got input frame {index}, expected {self.received}")
		if index == self.received:
			path = self.frame_path(index)
			tmp = path.with_name(f".{path.name}.tmp")
			tmp.write_bytes(data)
			tmp.replace(path)
			self.received += 1

	def output(self, folder, index):
		path = self.work / folder / f"{index:07d}.png"
		return path.read_bytes() if self.info["suffix"] == ".png" else jpeg(cv2.imread(str(path), cv2.IMREAD_COLOR))

	def preview(self, index, max_height=720):
		''' the input and output frame `index` side by side, or just the output if the input is gone. '''
		pair = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in (self.frame_path(index), self.work / "frames" / f"{index:07d}.png")]
		pair = [image for image in pair if image is not None]
		if not pair:
			return None
		image = np.hstack(pair) if len({p.shape for p in pair}) == 1 else pair[-1]
		if (scale := max_height / image.shape[0]) < 1:
			image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
		return jpeg(image, 85)

	async def connect(self, request):
		if not hmac.compare_digest(request.headers.get("X-Stream-Token", "").encode(), self.token.encode()):
			raise web.HTTPForbidden()
		ws = web.WebSocketResponse(heartbeat=20, max_msg_size=4 * PART)
		await ws.prepare(request)
		if self.client:
			await self.client.close(message=b"another client took over")
		self.client = ws
		first = int(request.query.get("output", -1))
		sender = asyncio.create_task(self.send(ws, first if first >= 0 else None, "preview" in request.query))
		joiner = Joiner()
		try:
			async for message in ws:
				if message.type == WSMsgType.BINARY:
					if image := joiner.add(message.data):
						await asyncio.to_thread(self.receive, *image[1:])
				elif message.type == WSMsgType.TEXT:
					data = json.loads(message.data)
					if data["type"] == "end" and data["count"] == self.received:
						tmp = self.source / ".end.tmp"
						tmp.write_text(str(self.received))
						tmp.replace(self.source / "end")
		finally:
			sender.cancel()
			with contextlib.suppress(asyncio.CancelledError, ConnectionError):
				await sender
			self.last_client = time.monotonic()
			if self.client is ws:
				self.client = None
		return ws

	async def send(self, ws, following, previews):
		''' status when it changes, previews, and the output frames from `following` on (None: none). '''
		before, shown, shown_at, touched = None, -1, 0.0, 0.0
		try:
			while True:
				status = self.status()
				if status != before:
					await ws.send_json(status)
					before = status
				now = time.monotonic()
				if now - touched > 5:
					(self.run / "attached").touch()   # sfc_node.py leaves the node up while someone is here
					touched = now
				if previews and status["done"] - 1 > shown and now - shown_at > PREVIEW_EVERY:
					shown, shown_at = status["done"] - 1, now
					if image := await asyncio.to_thread(self.preview, shown):
						for part in parts(b"P", shown, image):
							await ws.send_bytes(part)
				ready = status["output"].get("done", 0)
				if following is not None:
					for index in range(following, min(ready, following + 8)):   # a few, then look again
						for part in parts(b"O", index, await asyncio.to_thread(self.output, status["output"]["folder"], index)):
							await ws.send_bytes(part)
						following = index + 1
				if status["exit"] is not None and (following is None or following >= ready):
					await ws.send_json({"type": "finished", "count": ready})
					return
				if following is None or following >= ready:
					await asyncio.sleep(TICK)
		except ConnectionError:
			pass
		except Exception as e:
			print(f"sending failed: {type(e).__name__}: {e}", flush=True)
			await ws.close(code=1011, message=str(e).encode()[:100])

	async def watch(self):
		''' delete used inputs, stop a run that starves with nobody there, and end after the run. '''
		while True:
			await asyncio.sleep(TICK)
			status = self.status()
			self.clean(status)
			alone = time.monotonic() - self.last_client if self.client is None else 0
			if status["exit"] is not None:
				if alone > self.linger:
					self.closing.set()
					return
			elif alone > self.grace and status["waiting"] and status["ended"] is None and not self.stopped:
				print(f"no client for {alone:.0f} s and no frames left: stopping the run", flush=True)
				with contextlib.suppress(OSError, TypeError):
					os.killpg(read_int(self.run / "pid"), signal.SIGINT)
					self.stopped = True


async def serve(run, source, grace, linger):
	bridge = Bridge(run, source, grace, linger)
	app = web.Application()
	app.add_routes([web.get("/stream", bridge.connect)])
	runner = web.AppRunner(app)
	await runner.setup()
	site = web.TCPSite(runner, "0.0.0.0", 0)
	await site.start()
	port = site._server.sockets[0].getsockname()[1]
	tmp = run / ".bridge.tmp"
	tmp.write_text(json.dumps({"port": port, "pid": os.getpid()}))
	tmp.replace(run / "bridge.json")
	print(f"listening on port {port}", flush=True)
	watcher = asyncio.create_task(bridge.watch())
	closing = asyncio.create_task(bridge.closing.wait())
	try:
		await asyncio.wait([watcher, closing], return_when=asyncio.FIRST_COMPLETED)
		if watcher.done():
			watcher.result()   # raises what ended it, if anything did
	finally:
		watcher.cancel()
		await runner.cleanup()


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("run", type=pathlib.Path)
	parser.add_argument("source", type=pathlib.Path)
	parser.add_argument("--grace", type=float, default=GRACE)
	parser.add_argument("--linger", type=float, default=LINGER)
	args = parser.parse_args()
	asyncio.run(serve(args.run, args.source, args.grace, args.linger))


if __name__ == "__main__":
	main()
