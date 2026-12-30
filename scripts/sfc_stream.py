"""
The local end of a streamed render (`sfc.py render --stream`): decodes the input with ffmpeg,
sends the frames to scripts/sfc_bridge.py on the node over a WebSocket, and encodes the frames
that come back, with the input's audio, into the output video. A dropped connection is made
again and carries on from the last frame that arrived.
"""

import asyncio
import collections
import contextlib
import json
import pathlib
import struct
import subprocess
import time

import aiohttp

HEADER = struct.Struct(">cI?")   # as in sfc_bridge.py: kind, frame index, more parts follow
PART = 1 << 20
IN_FLIGHT = 64 << 20   # bytes sent that the node has not confirmed
RETRY_FOR = 600
SUFFIX = {"jpeg": ".jpg", "png": ".png"}


def probe(path):
	return json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
		str(path)], check=True, capture_output=True, text=True).stdout)


def decode_command(source, request, fmt):
	''' ffmpeg writing the frames vfbd3 asked for as images on stdout: video.read_frames, but encoded. '''
	w, h = (int(d) for d in request["size"])
	cmd = ["ffmpeg", "-v", "error", "-nostdin"]
	if request["start"]:
		cmd += ["-ss", str(float(request["start"]))]
	if request["duration"]:
		cmd += ["-t", str(float(request["duration"]))]
	filters = [f"fps={float(request['fps'])}"] if request["fps"] else []
	filters += [f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos", f"crop={w}:{h}", "format=rgb24"]
	if fmt == "jpeg":   # JPEG readers assume BT.601, whatever matrix the video used
		filters.append("scale=out_color_matrix=bt601:out_range=pc:flags=accurate_rnd+full_chroma_int,format=yuvj444p")
	codec = ["-c:v", "mjpeg", "-q:v", "2"] if fmt == "jpeg" else ["-c:v", "png"]
	return [*cmd, "-i", str(source), "-map", "0:v:0", "-vf", ",".join(filters), *codec, "-f", "image2pipe", "-"]


def encode_command(output, rate, fmt, audio_from, start):
	''' ffmpeg reading images on stdin, encoding as video.Encoder does. '''
	seek = ["-ss", str(float(start))] if start else []
	return ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "image2pipe", "-c:v", "mjpeg" if fmt == "jpeg" else "png",
		"-framerate", str(rate), "-i", "-", *seek, "-i", str(audio_from), "-map", "0:v", "-map", "1:a?", "-c:a", "aac",
		"-shortest", "-vf", "format=rgb24,pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
		"-crf", "16", str(output)]


async def read_jpeg(reader):
	''' the next JPEG of a stream of them, or None at its end. '''
	try:
		data = bytearray(await reader.readexactly(2))
	except asyncio.IncompleteReadError:
		return None
	while True:   # the header segments, up to the start of the scan
		marker = await reader.readexactly(4)
		data += marker + await reader.readexactly(int.from_bytes(marker[2:], "big") - 2)
		if marker[1] == 0xDA:
			break
	while True:   # in the scan, FF is only followed by D9 at the end of the image
		data += await reader.readuntil(b"\xff")
		data += (after := await reader.readexactly(1))
		if after == b"\xd9":
			return bytes(data)


async def read_png(reader):
	try:
		data = bytearray(await reader.readexactly(8))
	except asyncio.IncompleteReadError:
		return None
	while True:
		head = await reader.readexactly(8)
		data += head + await reader.readexactly(int.from_bytes(head[:4], "big") + 4)
		if head[4:] == b"IEND":
			return bytes(data)


class Closed(ConnectionError):
	pass


class Stream:
	''' `connect` is a coroutine function returning (url, token) for the bridge. `max_frames` and
	`max_bytes` bound the input frames waiting on the node: past either, sending pauses until
	some have been processed, unless vfbd3 is waiting for more (vace needs a whole window). '''

	def __init__(self, connect, source, output, fmt, emit, max_frames=None, max_bytes=None, previews=True):
		self.connect, self.source, self.output, self.fmt, self.emit = connect, source, output, fmt, emit
		self.max_frames, self.max_bytes, self.previews = max_frames, max_bytes, previews
		self.status = {}
		self.changed = asyncio.Condition()
		self.decoder = self.encoder = None
		self.decoded = 0                   # input frames read from the decoder
		self.unconfirmed = collections.deque()   # (index, image) sent but perhaps not received
		self.sizes = collections.deque()         # (index, bytes) sent but not processed
		self.end = None                    # number of input frames, once the decoder has ended
		self.written = 0
		self.finished = None
		self.ws = None
		self.reported = 0.0

	async def run(self, collect=True):
		''' until the run has ended and its frames are in `output`, which it returns (None if there
		were none). Without `collect`, until all input is on the node. '''
		tmp = self.output.with_name(f".{self.output.stem}.part{self.output.suffix}")
		failing = None
		try:
			while True:
				try:
					if await self.session(collect, tmp):
						break
					raise Closed("the node closed the connection")
				except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError) as e:
					now = time.monotonic()
					if self.ws is not None:   # it had connected: a new failure
						failing, self.ws = None, None
					failing = failing or now
					if now - failing > RETRY_FOR:
						raise
					self.emit("status", f"stream interrupted ({e or type(e).__name__}); connecting again")
					await asyncio.sleep(min(15, 1 + (now - failing) / 4))
			if not collect:
				return None
			if self.encoder is None:
				return None
			self.encoder.stdin.close()
			if code := await self.encoder.wait():
				raise RuntimeError(f"ffmpeg failed writing {self.output} (exit code {code})")
			self.encoder = None
			tmp.replace(self.output)
			self.emit("status", f"wrote {self.written} frames to {self.output}")
			return self.output
		finally:
			for process in (self.decoder, self.encoder):
				if process and process.returncode is None:
					process.kill()
					await process.wait()
			tmp.unlink(missing_ok=True)

	async def session(self, collect, tmp):
		''' one connection; true once there is nothing more to do. '''
		url, token = await self.connect()
		query = f"?output={self.written if collect else -1}" + "&preview=1" * self.previews
		async with aiohttp.ClientSession(trust_env=True) as http:
			async with http.ws_connect(f"{url.rstrip('/')}/stream{query}", headers={"X-Stream-Token": token}, heartbeat=20,
					max_msg_size=4 * PART, timeout=aiohttp.ClientWSTimeout(ws_close=10)) as ws:
				self.ws, self.status = ws, {}
				tasks = [asyncio.create_task(self.receive(ws, tmp)), asyncio.create_task(self.send(ws))]
				receiving, sending = tasks
				try:
					await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
					if sending.done():
						sending.result()
						if not collect:
							return True
					await receiving
					return self.finished is not None
				finally:
					for task in tasks:
						task.cancel()
					await asyncio.gather(*tasks, return_exceptions=True)

	async def until(self, ready):
		async with self.changed:
			await self.changed.wait_for(lambda: self.status and ready(self.status))
			return self.status

	def has_room(self, status):
		while self.sizes and self.sizes[0][0] < status["processed"]:
			self.sizes.popleft()
		while self.unconfirmed and self.unconfirmed[0][0] < status["received"]:
			self.unconfirmed.popleft()
		if status["exit"] is not None:
			return True
		if sum(len(image) for _, image in self.unconfirmed) >= IN_FLIGHT:
			return False
		if status["waiting"] and status["read"] >= self.decoded:
			return True
		return not (self.max_frames and len(self.sizes) >= self.max_frames
			or self.max_bytes and sum(size for _, size in self.sizes) >= self.max_bytes)

	async def send(self, ws):
		status = await self.until(lambda s: s["request"] or s["exit"] is not None)
		if not status["request"]:
			return
		for index, image in list(self.unconfirmed):   # what the last connection may have lost
			if index >= status["received"]:
				await self.send_image(ws, index, image)
		if status["ended"] is not None:   # an earlier client sent everything
			return
		if self.decoder is None:
			self.decoder = await asyncio.create_subprocess_exec(*decode_command(self.source, status["request"], self.fmt),
				stdout=subprocess.PIPE, limit=16 << 20, start_new_session=True)
		read = read_jpeg if self.fmt == "jpeg" else read_png
		while self.end is None:
			status = await self.until(self.has_room)
			if status["exit"] is not None:
				return
			image = await read(self.decoder.stdout)
			if image is None:
				if code := await self.decoder.wait():
					raise RuntimeError(f"ffmpeg failed reading {self.source} (exit code {code})")
				self.end = self.decoded
				break
			index, self.decoded = self.decoded, self.decoded + 1
			if index >= status["processed"]:
				self.sizes.append((index, len(image)))
			if index >= status["received"]:
				self.unconfirmed.append((index, image))
				await self.send_image(ws, index, image)
		await self.until(lambda s: s["received"] >= self.end or s["exit"] is not None)
		await ws.send_json({"type": "end", "count": self.end})
		await self.until(lambda s: s["ended"] is not None or s["exit"] is not None)
		self.emit("status", f"all {self.end} input frames are on the node")

	async def send_image(self, ws, index, image):
		for start in range(0, len(image), PART):
			await ws.send_bytes(HEADER.pack(b"I", index, start + PART < len(image)) + image[start:start + PART])

	async def receive(self, ws, tmp):
		pieces = []
		async for message in ws:
			if message.type == aiohttp.WSMsgType.TEXT:
				data = json.loads(message.data)
				if data["type"] == "finished":
					self.finished = data["count"]
					return
				async with self.changed:
					self.status = data
					self.changed.notify_all()
				self.report()
			elif message.type == aiohttp.WSMsgType.BINARY:
				kind, index, more = HEADER.unpack_from(message.data)
				pieces.append(message.data[HEADER.size:])
				if more:
					continue
				image, pieces = b"".join(pieces), []
				if kind == b"P":
					self.emit("preview", image)
				elif kind == b"O" and index == self.written:
					await self.write(image, tmp)
					self.report()

	async def write(self, image, tmp):
		if self.encoder is None:
			request = self.status["request"]
			self.output.parent.mkdir(parents=True, exist_ok=True)
			self.encoder = await asyncio.create_subprocess_exec(*encode_command(tmp, request["rate"], self.fmt, self.source,
				request["start"]), stdin=subprocess.PIPE, start_new_session=True)
		try:
			self.encoder.stdin.write(image)
			await self.encoder.stdin.drain()
		except ConnectionError as e:   # not the network's: do not connect again over it
			raise RuntimeError(f"ffmpeg stopped writing {self.output}") from e
		self.written += 1

	def report(self):
		''' progress for the terminal and the page, a few times a second at most. '''
		now = time.monotonic()
		if self.status.get("request") and now - self.reported > 0.25:
			self.reported = now
			self.emit("frames", {"total": self.end or self.status["request"]["total"], "sent": self.status["received"],
				"processed": self.status["processed"], "done": self.status["done"], "returned": self.written})
