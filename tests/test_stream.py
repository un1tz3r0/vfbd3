"""
Streamed renders (scripts/sfc.py render --stream), end to end on this machine: the real script,
node helper, bridge, vfbd3 process and ffmpeg, with a stand-in for the node API that runs the
commands here, and for the models.
"""

import asyncio
import http.server
import json
import os
import pathlib
import subprocess
import sys
import threading

import numpy as np
import pytest

from vfbd3 import frame, stream, video

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
pytest.importorskip("aiohttp")
import sfc   # noqa: E402
import sfc_stream   # noqa: E402

# loaded by the vfbd3 process at startup: models that need no download
FAKES = '''
import sys, time, os
if any("vfbd3" in a for a in sys.orig_argv):
	import numpy as np
	from vfbd3 import backends, upscale, vace
	class Backend:
		def generate(self, init, control_image, denoise, params, images=None, noise=None, regen=None):
			time.sleep(float(os.environ.get("FAKE_SECONDS", 0)))
			return 255 - images["input"]
	class Upscaler:
		def __init__(self, *a): pass
		def __call__(self, frame, short_side=None):
			n = short_side // min(frame.shape[:2])
			return frame.repeat(n, 0).repeat(n, 1)
	class Pipe:
		def __call__(self, video, **kw):
			class Result: frames = [1 - np.stack([np.asarray(f) for f in video]) / 255.0]
			return Result
	backends.create = lambda cfg: Backend()
	upscale.Upscaler = Upscaler
	vace.load_pipeline = lambda cfg, device=None: (Pipe(), None, None)
'''


class FakeNode:
	''' answers sfc.Client.call as the API would, for a node whose home is `home` on this machine. '''
	mission = "test"

	def __init__(self, home, seconds=0.0, grace=120, cut_after=None):
		self.home, self.cut_after, self.stops, self.proxies, self.calls = home, cut_after, 0, [], []
		(home / "fakes").mkdir(parents=True)
		(home / "fakes" / "sitecustomize.py").write_text(FAKES)
		(home / ".sfc").mkdir()
		package = sfc.local_package()
		(home / ".sfc" / "installed").write_text(f"local-{sfc.hashlib.sha256(package).hexdigest()[:12]}")
		self.metadata = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self.handler())
		threading.Thread(target=self.metadata.serve_forever, daemon=True).start()
		self.env = dict(os.environ, HOME=str(home), FAKE_SECONDS=str(seconds), SFC_STREAM_GRACE=str(grace),
			PATH=f"{pathlib.Path(sys.executable).parent}:{os.environ['PATH']}",
			PYTHONPATH=f"{home / 'fakes'}:{SCRIPTS.parent}", GMN_METADATA_URL=f"http://127.0.0.1:{self.metadata.server_port}")
		self.children = []

	def handler(self):
		node = self

		class Handler(http.server.BaseHTTPRequestHandler):
			def do_POST(self):
				node.stops += 1
				self.send_response(200)
				self.end_headers()

			def do_GET(self):   # what an export's link downloads
				self.send_response(200)
				self.end_headers()
				self.wfile.write((node.home / self.path.lstrip("/")).read_bytes())

			def log_message(self, *a):
				pass
		return Handler

	async def open_mission(self):
		pass

	async def call(self, method, path, body=None, **_):
		self.calls.append((method, path))
		if path.endswith("/commands"):
			if body.get("detach"):
				self.children.append(subprocess.Popen(["bash", "-c", body["command"]], env={**self.env, **body["env"]}, cwd=self.home,
					stdout=subprocess.DEVNULL, start_new_session=True))
				return {}
			p = await asyncio.create_subprocess_exec("bash", "-c", body["command"], env=self.env, cwd=self.home,
				stdout=subprocess.PIPE, stderr=subprocess.PIPE)
			out, err = await p.communicate()
			return {"exit_code": p.returncode, "stdout": out.decode(), "stderr": err.decode()}
		if path.endswith("/files"):
			target = pathlib.Path(body["path"].replace("~", str(self.home)))
			target.parent.mkdir(parents=True, exist_ok=True)
			target.write_bytes(sfc.base64.b64decode(body["content"]))
			return {"written": True}
		if path.endswith("/endpoints"):
			return {"url": f"http://127.0.0.1:{await self.proxy(body['port'])}"}
		if path.endswith("/exports"):
			return {"state": "ready", "download": {"url": f"{self.env['GMN_METADATA_URL']}/{body['path'][2:]}"}}
		if path.endswith("/stop"):
			self.stops += 1
			return {}
		return {"status": "running"}

	async def proxy(self, port):
		''' what the edge does; with `cut_after`, each of the first two connections is cut after that many bytes. '''
		async def serve(reader, writer):
			up_reader, up_writer = await asyncio.open_connection("127.0.0.1", port)
			budget = [self.cut_after] if self.cut_after and len(self.proxies) <= 2 else [float("inf")]

			async def pump(source, sink):
				try:
					while data := await source.read(4096):
						budget[0] -= len(data)
						if budget[0] < 0:
							break
						sink.write(data)
						await sink.drain()
				except ConnectionError:
					pass
				for w in (writer, up_writer):
					w.transport.abort()
			await asyncio.gather(pump(reader, up_writer), pump(up_reader, writer))
		server = await asyncio.start_server(serve, "127.0.0.1", 0)
		self.proxies.append(server)
		return server.sockets[0].getsockname()[1]

	def close(self):
		self.metadata.shutdown()
		for child in self.children:
			if child.poll() is None:
				os.killpg(child.pid, 9)
			child.wait()


@pytest.fixture
def fake(tmp_path, monkeypatch):
	monkeypatch.setattr(sfc, "POLL", 0.2)
	nodes = []

	def make(name="node", **options):
		nodes.append(FakeNode(tmp_path / name, **options))
		return nodes[-1]
	yield make
	for node in nodes:
		node.close()


ARGS = ["--prompt", "x", "--control", "canny", "--color-fix", "0"]
FRAME = [*ARGS, "--short-side", "48", "--noise", "fixed"]


def render(client, clip, out, engine="frame", args=FRAME, stream=sfc.Streaming(format="png"), control=None, **options):
	events = []
	node = sfc.Node(client, "n", emit=lambda kind, value: events.append((kind, value)))
	job = sfc.Job(engine, clip, out, list(args), stream=stream)
	result = asyncio.run(asyncio.wait_for(sfc.render(node, job, control or sfc.Control(), ref="local", **options), 60))
	return result, events


def frames_of(path):
	info = video.probe(path)
	return np.stack(list(video.read_frames(path, (info.width, info.height)))).astype(int)


@pytest.mark.parametrize("fmt, tolerance", [("png", 0.0), ("jpeg", 3.0)])
def test_sender_decodes_what_the_engine_would_read(clip, fmt, tolerance):
	import cv2
	request = dict(size=[48, 48], fps=8.0, start=0.5, duration=1.0)

	async def images():
		p = await asyncio.create_subprocess_exec(*sfc_stream.decode_command(clip, request, fmt), stdout=subprocess.PIPE)
		read, found = {"png": sfc_stream.read_png, "jpeg": sfc_stream.read_jpeg}[fmt], []
		while image := await read(p.stdout):
			found.append(cv2.cvtColor(cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
		await p.wait()
		return np.stack(found).astype(int)
	sent = asyncio.run(images())
	read = np.stack(list(video.read_frames(clip, (48, 48), fps=8.0, start=0.5, duration=1.0))).astype(int)
	assert sent.shape == read.shape
	assert abs(sent - read).mean() <= tolerance


@pytest.mark.parametrize("cut_after", [None, 60_000])
def test_streamed_render_matches_an_uploaded_one(clip, tmp_path, fake, cut_after):
	client = fake(cut_after=cut_after)
	out, events = render(client, clip, tmp_path / "out.mp4")
	assert video.probe(out).has_audio and client.stops == 1
	assert ("cut" if any("interrupted" in str(v) for _, v in events) else None) == (cut_after and "cut")
	plain, _ = render(fake("other"), clip, tmp_path / "plain.mp4", stream=None)
	assert frames_of(out).shape == frames_of(plain).shape == (24, 48, 64, 3)
	assert abs(frames_of(out) - frames_of(plain)).mean() < 1
	assert any(kind == "preview" for kind, _ in events)
	assert not list(tmp_path.glob(".*part*"))


@pytest.mark.parametrize("engine, args", [("frame", FRAME),
	("vace", [*ARGS, "--fps", "12", "--max-area", "3072", "--chunk-frames", "9", "--overlap", "1"])])
def test_buffer_limit_holds_frames_back_and_deletes_used_ones(clip, tmp_path, fake, engine, args):
	client, waiting = fake(seconds=0.05), []
	real = sfc_stream.Stream.has_room

	def spy(self, status):
		room = real(self, status)
		if status["read"] and not status["waiting"]:
			waiting.append(len(self.sizes))
		return room
	sfc_stream.Stream.has_room = spy
	try:
		out, _ = render(client, clip, tmp_path / "out.mp4", engine, args, sfc.Streaming(max_frames=3))
	finally:
		sfc_stream.Stream.has_room = real
	assert len(frames_of(out)) == 24
	assert max(waiting, default=0) <= (3 if engine == "frame" else 9 + 1)   # vace gets the window it needs
	assert len(list((client.home / "runs" / "out").glob("input-*/0*.jpg"))) <= 2


def test_byte_limit_and_sizes():
	assert sfc.byte_size("500M") == 500 << 20 and sfc.byte_size("1.5g") == 3 << 29 and sfc.byte_size("10") == 10
	with pytest.raises(sfc.argparse.ArgumentTypeError):
		sfc.byte_size("lots")
	link = sfc_stream.Stream(None, "in", pathlib.Path("out"), "jpeg", print, max_bytes=100)
	link.sizes.extend([(0, 60), (1, 60)])
	link.decoded = 2
	status = dict(processed=0, received=2, exit=None, waiting=False, read=1)
	assert not link.has_room(status)
	assert link.has_room({**status, "waiting": True, "read": 2})
	assert link.has_room({**status, "processed": 1})


@pytest.mark.parametrize("flags", [[], ["--defer-upscale"]])
def test_upscaled_frames_are_streamed(clip, tmp_path, fake, flags):
	out, _ = render(fake(), clip, tmp_path / "out.mp4", args=[*FRAME, "--upscale", "96", *flags])
	assert frames_of(out).shape == (24, 96, 128, 3)


def test_detach_then_attach(clip, tmp_path, fake):
	client = fake(seconds=0.1)
	out, events = render(client, clip, tmp_path / "out.mp4", detach=True)
	assert out is None and client.stops == 0 and "detached" in events[-1][1]
	node = sfc.Node(client, "n", emit=lambda *_: None)
	out = asyncio.run(asyncio.wait_for(sfc.attach(node, "out", tmp_path / "out.mp4", sfc.Control()), 60))
	assert len(frames_of(out)) == 24 and video.probe(out).has_audio and client.stops == 1


def test_interrupt_brings_back_what_was_made_and_a_rerun_completes_it(clip, tmp_path, fake):
	client, control = fake(seconds=0.15), sfc.Control()

	async def run(control):
		node = sfc.Node(client, "n", emit=lambda kind, value: control.interrupt()
			if kind == "frames" and value["done"] >= 4 and not control.count else None)
		job = sfc.Job("frame", clip, tmp_path / "out.mp4", list(FRAME), stream=sfc.Streaming())
		return await asyncio.wait_for(sfc.render(node, job, control, ref="local"), 60)
	out = asyncio.run(run(control))
	assert 4 <= len(frames_of(out)) < 24
	client.env["FAKE_SECONDS"] = "0"
	out, _ = render(client, clip, tmp_path / "out.mp4", stream=sfc.Streaming())
	assert len(frames_of(out)) == 24


def test_a_run_nobody_feeds_stops_itself(clip, tmp_path, fake):
	client = fake(seconds=0.02, grace=1)

	async def abandon():
		node = sfc.Node(client, "n", emit=lambda *_: None)
		job = sfc.Job("frame", clip, tmp_path / "out.mp4", list(FRAME), stream=sfc.Streaming(max_frames=2))
		task = asyncio.create_task(sfc.render(node, job, sfc.Control(), ref="local", keep=True))
		state = client.home / "runs/out/out.mp4.work/state.json"
		while not (state.exists() and json.loads(state.read_text())["done"] >= 3):
			await asyncio.sleep(0.02)
		task.cancel()
		await asyncio.gather(task, return_exceptions=True)
		for _ in range(200):
			if (client.home / "runs/out/exit").exists():
				return (client.home / "runs/out/exit").read_text()
			await asyncio.sleep(0.1)
	assert asyncio.run(abandon()) == "0"
	assert "stopping the run" in (client.home / "runs/out/bridge.log").read_text()


def test_the_bridge_refuses_a_wrong_token(clip, tmp_path, fake):
	client = fake()
	render(client, clip, tmp_path / "out.mp4", keep=True)
	port = json.loads((client.home / "runs/out/bridge.json").read_text())["port"]

	async def knock():
		async with sfc.aiohttp.ClientSession() as s, s.get(f"http://127.0.0.1:{port}/stream", headers={"X-Stream-Token": "no"}) as r:
			return r.status
	assert asyncio.run(knock()) == 403


def test_upscaling_settings_can_change_between_runs(clip, tmp_path, monkeypatch):
	''' per-frame and deferred upscaling give the same video, also when a run is resumed with another setting. '''
	from test_engines import RecordingBackend
	made = []

	class Upscaler:
		def __init__(self, *_):
			pass

		def __call__(self, image, short_side=None):
			made.append(short_side)
			n = short_side // min(image.shape[:2])
			return image.repeat(n, 0).repeat(n, 1)
	from vfbd3 import upscale
	monkeypatch.setattr(upscale, "Upscaler", Upscaler)
	settings = dict(prompt="x", control="canny", short_side=48, max_area=64 * 48, seed=1)

	def run(name, **more):
		frame.run(clip, tmp_path / name, frame.FrameConfig(**settings, **more), backend=RecordingBackend())
		return frames_of(tmp_path / name)
	each = run("each.mp4", upscale=96)
	late = run("late.mp4", upscale=96, defer_upscale=True)
	assert each.shape == late.shape == (24, 96, 128, 3) and abs(each - late).mean() < 1
	run("mixed.mp4", duration=1.0)
	made.clear()
	mixed = run("mixed.mp4", upscale=96)
	assert mixed.shape == each.shape and len(made) == 24
	made.clear()
	assert run("mixed.mp4", upscale=192).shape == (24, 192, 256, 3) and len(made) == 24
	assert run("mixed.mp4").shape == (24, 48, 64, 3)


def test_frame_folder_reuses_only_matching_frames(tmp_path, clip):
	folder = tmp_path / "in"
	folder.mkdir()
	(folder / "source.json").write_text(json.dumps(dict(probe=sfc_stream.probe(clip), run="a", keep=True, suffix=".png")))
	info = video.probe(folder)
	assert (info.width, info.height, info.has_audio) == (64, 48, False)
	ask = dict(fps=None, start=None, rate=12, total=24)
	video.request_frames(folder, (64, 48), duration=1, **ask)
	(folder / "0000000.png").write_bytes(b"x")
	video.request_frames(folder, (64, 48), duration=1, **ask)
	assert (folder / "0000000.png").exists()
	video.request_frames(folder, (64, 48), duration=2, **ask)
	assert not (folder / "0000000.png").exists()
	assert list(video.read_frames(folder, (64, 48), stop=lambda: True)) == []
	assert stream.is_stream(folder) and not stream.is_stream(clip)


@pytest.mark.parametrize("stopped", ["stopped", "stopped (disk intact)", "stopped (disk snapshotted)"])
def test_a_stopped_node_is_woken_once(monkeypatch, stopped):
	statuses, wakes = [stopped, stopped, "queued", "starting", "running (idle)"], []

	class Client:
		mission = "test"

		async def call(self, method, path, body=None, **_):
			if method == "GET":
				return {"status": statuses.pop(0) if len(statuses) > 1 else statuses[0]}
			if body.get("detach"):
				wakes.append(body["command"])
			return {"exit_code": 0, "stdout": "/root"}

	async def no_wait(_):
		pass
	monkeypatch.setattr(sfc.asyncio, "sleep", no_wait)
	asyncio.run(sfc.Node(Client(), "n", emit=lambda *_: None).ensure())
	assert wakes == ["true"]
