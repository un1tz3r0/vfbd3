#!/usr/bin/env python3
"""
Render vfbd3 jobs on an SF Compute Autoresearch H100, billed by the minute, from this machine.

	scripts/sfc.py render frame in.mp4 out.mp4 --trial -- --prompt "murakami mural" --fast lightning
	scripts/sfc.py render vace in.mp4 out.mp4 -- --prompt "a colorful mural" --upscale 720
	scripts/sfc.py render frame in.mp4 out.mp4 --stream -- --prompt "a colorful mural"
	scripts/sfc.py attach out          # follow a run started with --detach, or one whose client died
	scripts/sfc.py fetch out           # download a finished run's video (wakes the node)
	scripts/sfc.py status              # the node's state and rate; never wakes it
	scripts/sfc.py stop                # stop the node now
	scripts/sfc.py ui                  # the same from a browser page, with the live preview

Everything after `--` goes to `vfbd3 <engine>`. One persistent node (`--node`, default vfbd3)
does the work: the first run installs vfbd3 at `--ref` (default main) and downloads the models
onto its disk, which keeps them while the node is stopped, so later runs start in a minute or two.
The input is uploaded once (by content hash); the run's log and preview come back as it goes,
the video when it ends, and then the node is stopped. Ctrl-C once stops after the frame in
progress and still downloads what was made, twice stops at once, three times stops waiting.
With `--stream` the frames travel instead of the files: they are sent as vfbd3 needs them and come
back as they are made, for input of any size (see scripts/README-sfc.md).
`--trial` renders the first seconds without --upscale, to judge the settings cheaply; its
output is `<name>.trial.mp4`. Running the same output name again resumes it on the node.

Needs GMN_TOKEN (see scripts/README-sfc.md), and HF_TOKEN for the gated Flux and SD3 models.
Python 3.10+, aiohttp and yarl.
"""

import argparse
import asyncio
import base64
import dataclasses
import gzip
import hashlib
import json
import os
import pathlib
import re
import secrets
import shlex
import shutil
import signal
import sys
import tarfile
import io
import time

import aiohttp
from yarl import URL

import sfc_stream

API = URL(os.environ.get("SFC_API", "https://autoresearch.sfcompute.com/preview"))
REPO = "un1tz3r0/vfbd3"
EXTRAS = "upscale,aux,flux,youtube"
HERE = pathlib.Path(__file__).resolve().parent
PART = 4 << 20   # max_write_file_bytes: one write_file call, or one part of a chunked upload
MAX_UPLOAD = 256 << 20   # max_chunked_write_bytes: the largest file a chunked upload can assemble
POLL = 4.0


class ApiError(RuntimeError):
	def __init__(self, status, code, message):
		super().__init__(f"{status} {code}: {message}")
		self.status, self.code = status, code


class Client:
	''' The Autoresearch HTTP API (the /preview contract), with its retry rules: wait out
	429 and 503 as Retry-After says, and retry dropped connections only for idempotent calls. '''

	def __init__(self, token, workspace=None, mission="vfbd3"):
		self.token, self.workspace, self.mission = token, workspace, mission
		self.session = None

	async def __aenter__(self):
		self.session = aiohttp.ClientSession(headers={"Authorization": f"Bearer {self.token}"}, trust_env=True)
		return self

	async def __aexit__(self, *_):
		await self.session.close()

	async def call(self, method, path, body=None, timeout=90, retry=True):
		url = (API / path).with_query({"workspace": self.workspace} if self.workspace else {})
		for attempt in range(6):
			try:
				async with self.session.request(method, url, json=body,
						timeout=aiohttp.ClientTimeout(total=timeout)) as r:
					data = await r.json(content_type=None) if r.content_length != 0 else {}
					if r.status in (429, 503) and attempt < 5:
						await asyncio.sleep(float(r.headers.get("Retry-After", 3)))
						continue
					if r.status >= 400:
						error = (data or {}).get("error", data)
						error = error if isinstance(error, dict) else {"code": str(error), "message": ""}
						raise ApiError(r.status, error.get("code"), error.get("message", ""))
					return data or {}
			except (aiohttp.ClientConnectionError, asyncio.TimeoutError, json.JSONDecodeError):
				if not retry or attempt == 5:
					raise
				await asyncio.sleep(2 ** attempt)

	async def open_mission(self):
		await self.call("POST", "missions", {"name": self.mission, "title": "vfbd3 renders"})


def rate_per_min(state):
	''' the node's price per minute, from rate.node_per_min ("$0.0594/min" or a number). '''
	value = (state.get("rate") or {}).get("node_per_min")
	match = re.search(r"\d+(?:\.\d+)?", str(value or ""))
	return float(match.group()) if match else None


class Interrupted(RuntimeError):
	pass


class NoNode(RuntimeError):
	pass


class BadInput(RuntimeError):
	pass


class Node:
	def __init__(self, client, name, chip="h100-1", image="pytorch-2.13-cuda12.9", emit=print):
		self.client, self.name, self.chip, self.image, self.emit = client, name, chip, image, emit
		self.control = None
		self.path = f"nodes/{name}"
		self.home = None
		self.ready_at = None
		self.rate = None

	async def state(self):
		try:
			return await self.client.call("GET", self.path)
		except ApiError as e:
			# a missing node is a 422 "refused: no node named ...", like other refusals: match its words
			if e.status == 404 or (e.status == 422 and "no node named" in str(e)):
				return None
			raise

	async def ensure(self, create=False):
		''' wake the node, or with `create` make it if there is none, and wait until it is running. '''
		mission = self.client.mission
		state = await self.state()
		if state is None:
			if not create:
				raise NoNode(f"no node named {self.name}, so it holds no runs; `render` creates it")
			self.emit("status", f"creating {self.chip} node {self.name}")
			state = await self.client.call("POST", "nodes", {"name": self.name, "chip": self.chip,
				"image": self.image, "mission": mission, "max_wait": "2h"})
		woken = None
		while not str((state or {}).get("status", "")).startswith("running"):
			status = str((state or {}).get("status", "starting"))
			if "no restorable" in status or (state or {}).get("disk") == "lost":
				raise RuntimeError(f"node {self.name} cannot start: {status}; delete it and run again")
			if self.control and self.control.count:
				raise Interrupted(f"interrupted while node {self.name} was {status}")
			if status.startswith("stopped"):   # "stopped (disk intact)", "stopped (disk snapshotted)"
				if woken and time.monotonic() - woken < 60:   # it takes a moment to show
					await asyncio.sleep(5)
					state = await self.state()
					continue
				woken = time.monotonic()
				self.emit("status", f"waking {self.name}")
				await self.client.call("POST", f"{self.path}/commands", {"command": "true", "detach": True,
					"mission": mission, "max_wait": "2h"})
			else:
				wait = [f"position {state['position']}" if state.get("position") else "",
					f"ready in ~{int(state['estimated_ready_seconds'])}s" if state.get("estimated_ready_seconds") else ""]
				self.emit("status", " ".join([status, *filter(None, wait)]))
			await asyncio.sleep(5)
			state = await self.state()
		self.rate = rate_per_min(state) or self.rate
		self.ready_at = self.ready_at or time.monotonic()
		self.home = self.home or (await self.sh("printf %s \"$HOME\""))[1]
		self.emit("node", {"status": state.get("status"), "rate": self.rate})
		return state

	async def sh(self, command, timeout=60, env=None, check=False):
		''' run a command synchronously in the home directory; returns (exit_code, stdout, stderr). '''
		for _ in range(2):
			body = await self.client.call("POST", f"{self.path}/commands", {"command": f'cd "$HOME" && {command}',
				"timeout": timeout, "env": env or {}, "mission": self.client.mission}, timeout=timeout + 30)
			if "exit_code" in body:
				code, out, err = body["exit_code"], body.get("stdout", ""), body.get("stderr", "")
				if check and code:
					raise RuntimeError(f"`{command}` failed ({code}): {err or out}")
				return code, out, err
			await self.ensure()   # it had stopped: that call only woke it
		raise RuntimeError(f"node {self.name} did not run `{command}`")

	async def launch(self, command, env=None):
		''' start a detached command; never retried, since a retry could start it twice. '''
		return await self.client.call("POST", f"{self.path}/commands", {"command": command, "detach": True,
			"env": env or {}, "mission": self.client.mission}, retry=False)

	async def write(self, path, data, executable=False):
		''' put bytes in a file on the node: one call up to PART, else parts checked by sha256. '''
		digest = hashlib.sha256(data).hexdigest()
		for _ in range(2):
			if len(data) <= PART:
				body = await self.client.call("POST", f"{self.path}/files", {"path": path,
					"content": base64.b64encode(data).decode(), "encoding": "base64", "executable": executable})
			else:
				upload, parts, limit = digest[:16], range(0, len(data), PART), asyncio.Semaphore(4)
				async def part(index, start):
					async with limit:
						await self.client.call("POST", f"{self.path}/files/parts", {"upload_id": upload,
							"part_index": index, "encoding": "base64",
							"content": base64.b64encode(data[start:start + PART]).decode()}, timeout=180)
						self.emit("status", f"uploaded {min(start + PART, len(data)) >> 20} of {len(data) >> 20} MiB")
				await asyncio.gather(*(part(i, s) for i, s in enumerate(parts)))
				body = await self.client.call("POST", f"{self.path}/files/commit", {"upload_id": upload,
					"path": path, "part_count": len(parts), "sha256": digest, "executable": executable})
			if body.get("written", True):
				return body
			await self.ensure()
		raise RuntimeError(f"could not write {path} on {self.name}")

	async def download(self, path, dest):
		''' export a file from the node and fetch it from its presigned link. '''
		self.emit("status", f"exporting {path}")
		body = await self.client.call("POST", f"{self.path}/exports", {"path": path, "mission": self.client.mission},
			timeout=360)
		while body.get("state") == "pending":
			await asyncio.sleep(3)
			body = await self.client.call("GET", f"artifacts/{body['artifact_id']}")
		if body.get("state") != "ready":
			raise RuntimeError(f"export of {path} failed: {body.get('error_code')} {body.get('error')}")
		dest = pathlib.Path(dest)
		tmp = dest.with_name(f".{dest.name}.part")
		async with aiohttp.ClientSession(trust_env=True) as plain, plain.get(body["download"]["url"]) as r:   # no bearer to the store
			r.raise_for_status()
			with open(tmp, "wb") as f:
				async for chunk in r.content.iter_chunked(1 << 20):
					f.write(chunk)
		tmp.replace(dest)
		self.emit("status", f"downloaded {dest} ({dest.stat().st_size >> 20} MiB)")
		return dest

	async def stop(self):
		state = await self.client.call("POST", f"{self.path}/stop", {"mission": self.client.mission})
		minutes = (time.monotonic() - self.ready_at) / 60 if self.ready_at else 0
		cost = f", about ${minutes * self.rate:.2f} this session" if self.rate and minutes else ""
		self.emit("status", f"stopped {self.name} after {minutes:.1f} min{cost}")
		self.ready_at = None
		return state


class Control:
	''' interrupts counted from Ctrl-C or the page's Stop button: 1 finish the frame, 2 stop now,
	3 stop waiting for the node. '''

	def __init__(self):
		self.count, self.changed = 0, asyncio.Event()

	def interrupt(self):
		self.count += 1
		self.changed.set()


@dataclasses.dataclass
class Streaming:
	''' how to stream the frames; the limits are for the input frames waiting on the node. '''
	format: str = "jpeg"
	max_frames: int | None = None
	max_bytes: int | None = None


def byte_size(text):
	''' "500M" or "2G" as bytes. '''
	match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT]?)(?:i?B)?", text.strip(), re.IGNORECASE)
	if not match or not float(match[1]):
		raise argparse.ArgumentTypeError(f"{text!r} is not a size such as 500M or 2G")
	return int(float(match[1]) * 1024 ** " KMGT".index(match[2].upper() or " "))


def positive(text):
	if not text.isdigit() or not int(text):
		raise argparse.ArgumentTypeError(f"{text!r} is not a number of frames")
	return int(text)


@dataclasses.dataclass
class Job:
	engine: str
	input: str
	output: pathlib.Path
	args: list
	trial: float | None = None
	stream: "Streaming | None" = None

	@property
	def name(self):
		stem = re.sub(r"[^A-Za-z0-9._-]+", "_", self.output.stem)
		return f"{stem}.trial" if self.trial else stem

	@property
	def local_output(self):
		return self.output.with_name(f"{self.name}{self.output.suffix or '.mp4'}")

	def vfbd3_args(self):
		args = list(self.args)
		if self.trial:
			if "--upscale" in args:
				i = args.index("--upscale")
				del args[i:i + 2]
			if "--duration" in args:   # the trial's length wins unless the run is shorter still
				i = args.index("--duration") + 1
				args[i] = f"{min(self.trial, float(args[i])):g}"
			else:
				args += ["--duration", f"{self.trial:g}"]
			args += ["--restart"] * ("--restart" not in args)
		return args


async def resolve_ref(ref):
	''' a branch or tag on GitHub, as the commit it points at now. '''
	headers = {"Accept": "application/vnd.github.sha"}
	try:
		async with aiohttp.ClientSession(trust_env=True) as s, s.get(f"https://api.github.com/repos/{REPO}/commits/{ref}",
				headers=headers, timeout=aiohttp.ClientTimeout(total=20)) as r:
			return (await r.text()).strip() if r.status == 200 else ref
	except aiohttp.ClientError:
		return ref


def local_package():
	''' this checkout's vfbd3 as a source archive, the same bytes for the same files. '''
	root, buffer = HERE.parent, io.BytesIO()
	with tarfile.open(fileobj=buffer, mode="w") as tar:
		for path in [root / "pyproject.toml", root / "README.md", *sorted((root / "vfbd3").glob("*.py"))]:
			entry = tarfile.TarInfo(f"vfbd3-local/{path.relative_to(root)}")
			entry.size = path.stat().st_size
			tar.addfile(entry, io.BytesIO(path.read_bytes()))
	return gzip.compress(buffer.getvalue(), mtime=0)


async def prepare(node, ref):
	''' the node helper, and vfbd3 at `ref` unless that commit is what is installed. '''
	await node.ensure(create=True)
	await node.write("~/.sfc/sfc_node.py", (HERE / "sfc_node.py").read_bytes(), executable=True)
	package = local_package() if ref == "local" else None
	sha = f"local-{hashlib.sha256(package).hexdigest()[:12]}" if package else await resolve_ref(ref)
	if (await node.sh("cat ~/.sfc/installed 2>/dev/null"))[1].strip() == sha:
		return sha
	url = f"https://github.com/{REPO}/archive/{sha}.tar.gz"
	if package:
		await node.write(f"~/.sfc/{sha}.tar.gz", package)
		url = f"file://{node.home}/.sfc/{sha}.tar.gz"
	pip = "python3 -m pip install --break-system-packages --no-warn-script-location"
	script = (f"{pip} 'vfbd3[{EXTRAS}] @ {url}' && {pip} --no-deps --force-reinstall 'vfbd3 @ {url}'"
		f" && echo {sha} > ~/.sfc/installed")
	node.emit("status", f"installing vfbd3 {sha[:12]} (first run, or a new commit)")
	await start(node, "install", ["sh", "-c", script], {}, stop_when_done=False)
	await follow(node, "install", node.control or Control(), max_side=0)
	if (await node.sh("cat ~/.sfc/installed"))[1].strip() != sha:
		raise RuntimeError("installing vfbd3 failed; see the log above")
	return sha


def check_input(source, stream=False):
	''' refuse an input that cannot be used, before the node starts billing. '''
	if stream and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
		raise BadInput("--stream needs ffmpeg and ffprobe on this machine")
	if re.match(r"https?://", source):
		if stream:
			raise BadInput("--stream needs a local file; the node downloads a URL by itself, without --stream")
		return
	if not (path := pathlib.Path(source)).is_file():
		raise BadInput(f"no input file {source}")
	if stream:
		return
	if (size := path.stat().st_size) > MAX_UPLOAD:
		raise BadInput(f"{source} is {size / 2**20:.0f} MiB; uploads stop at {MAX_UPLOAD >> 20} MiB. Use --stream, "
			"re-encode it smaller, or cut the part you want, e.g. ffmpeg -ss START -t SECONDS -i IN -vf scale=-2:720 -crf 18 OUT")


async def upload_input(node, source):
	''' the input on the node, uploaded once per content hash; a URL is fetched by the node. '''
	if re.match(r"https?://", source):
		node.emit("status", f"node is downloading {source}")
		code, out, err = await node.sh(f"python3 -c 'import sys; from vfbd3 import video; "
			f"print(video.download(sys.argv[1], \"inputs\"))' {shlex.quote(source)}", timeout=300)
		if code:
			raise RuntimeError(f"download failed: {err}")
		return f"{node.home}/{out.strip().splitlines()[-1]}"
	data = pathlib.Path(source).read_bytes()
	remote = f"inputs/{hashlib.sha256(data).hexdigest()[:16]}{pathlib.Path(source).suffix}"
	if (await node.sh(f"test -s {remote}"))[0]:
		node.emit("status", f"uploading {source} ({len(data) >> 20} MiB)")
		await node.write(f"~/{remote}", data)
	return f"{node.home}/{remote}"


async def start(node, name, command, env, meta=None, stop_when_done=True):
	''' launch `command` in run directory runs/<name> through the node helper. '''
	folder = f"{node.home}/runs/{name}"
	await node.write(f"{folder}/run.json", json.dumps(meta or {}).encode())
	flags = "--stop-when-done " * stop_when_done
	await node.launch(f"cd {shlex.quote(folder)} && exec python3 -u ~/.sfc/sfc_node.py run {flags}. -- "
		+ shlex.join(command), env)


async def follow(node, name, control, max_side=960):
	''' stream a run's log and previews until its command has ended; returns its exit code. '''
	folder, offset, since, began = f"runs/{name}", 0, 0.0, time.monotonic()
	announced = handled = 0
	helper = "python3 ~/.sfc/sfc_node.py"
	while True:
		if control.count > announced:
			announced = control.count
			if announced >= 3:
				node.emit("status", "no longer waiting for the run")
				return None
			node.emit("status", "stopping after the frame in progress" if announced == 1 else "stopping now")
		if announced > handled and not (await node.sh(f"{helper} stop {folder}" + " --hard" * (announced == 2)))[0]:
			handled = announced   # else it has not started yet: ask again next time round
		code, out, err = await node.sh(f"{helper} peek {folder} --offset {offset} --since {since} --max-side {max_side}")
		if code:
			raise RuntimeError(f"peek failed: {err or out}")
		report = json.loads(out)
		if report["log"]:
			node.emit("log", report["log"])
		if report["preview"]:
			node.emit("preview", base64.b64decode(report["preview"]))
		node.emit("progress", {"done": report["done"], "minutes": (time.monotonic() - node.ready_at) / 60,
			"rate": node.rate})
		drained = report["offset"] == offset
		offset, since = report["offset"], report["preview_time"]
		if report["exit"] is not None and drained:
			return report["exit"]
		if not report["alive"] and report["exit"] is None and drained and time.monotonic() - began > 30:
			raise RuntimeError(f"run {name} is not running and left no exit code")
		if drained:
			control.changed.clear()
			try:
				await asyncio.wait_for(control.changed.wait(), POLL)
			except asyncio.TimeoutError:
				pass


async def finish(node, keep=False):
	''' stop the node, unless asked not to or another run on it is still going. '''
	if keep:
		return
	if node.ready_at is None:   # it never came up: a queued or waking node should not come up later
		try:
			state = await node.state()
			if state and not str(state.get("status", "")).startswith("stopped"):
				await node.stop()
		except ApiError:
			pass
		return
	code, out, _ = await node.sh("python3 ~/.sfc/sfc_node.py busy runs")
	if not code and (others := json.loads(out)):
		node.emit("status", f"leaving {node.name} running for {', '.join(others)}; it stops itself when they end")
		return
	await node.stop()


async def collect(node, name, output, local):
	remote = f"runs/{name}/{output}"
	if (await node.sh(f"touch runs/{name}/claimed && test -s {remote}"))[0]:
		node.emit("status", f"{remote} was not written")
		return None
	return await node.download(f"~/{remote}", local)


async def render(node, job, control, ref="main", keep=False, detach=False, hf_token=None):
	''' the whole round trip for one job; returns the local video, or None. '''
	check_input(job.input, bool(job.stream))
	node.control = control
	await node.client.open_mission()
	try:
		sha = await prepare(node, ref)
		folder = f"{node.home}/runs/{job.name}"
		if job.stream:
			source, streaming = await prepare_stream(node, job, folder)
		else:
			source, streaming = await upload_input(node, job.input), None
		args = job.vfbd3_args()
		preview = None
		if job.engine == "frame":   # its preview image, in the run folder whatever --preview asked for
			if "--preview" not in args and not job.stream:   # a stream shows input and output side by side
				args += ["--preview", "preview.jpg"]
		if "--preview" in args:
			i = args.index("--preview") + 1
			preview = args[i] = f"{folder}/{pathlib.PurePath(args[i]).name}"
		meta = {"engine": job.engine, "input": job.input, "output": job.local_output.name, "args": args,
			"preview": preview, "stream": streaming, "vfbd3": sha, "started": time.time()}
		command = ["python3", "-u", "-m", "vfbd3.cli", job.engine, source, f"{folder}/{job.local_output.name}", *args]
		env = {"TQDM_MININTERVAL": "5", **({"HF_TOKEN": hf_token} if hf_token else {})}
		node.emit("status", f"rendering {job.name}: vfbd3 {job.engine} {shlex.join(args)}")
		if control.count:
			raise Interrupted("interrupted before the render started")
		await start(node, job.name, command, env, meta)
		if job.stream:
			return await stream(node, job.name, meta, job.local_output, control, detach)
		if detach:
			node.emit("status", f"detached; the node stops itself when the run ends. Follow it with: sfc.py attach {job.name}")
			return None
		code = await follow(node, job.name, control)
		if code is None:
			return None
		node.emit("status", f"vfbd3 exited with {code}")
		return await collect(node, job.name, job.local_output.name, job.local_output)
	finally:
		await finish(node, keep or detach)


async def attach(node, name, output, control, keep=False):
	node.control = control
	await node.ensure()
	try:
		meta = json.loads((await node.sh(f"cat runs/{name}/run.json", check=True))[1])
		output = output or pathlib.Path(meta["output"])
		if meta.get("stream"):
			check_input(meta["stream"]["input"], True)
			return await stream(node, name, meta, output, control)
		code = await follow(node, name, control)
		if code is None:
			return None
		return await collect(node, name, meta["output"], output)
	finally:
		await finish(node, keep)


async def prepare_stream(node, job, folder):
	''' the frame folder vfbd3 will read, and what `stream` needs to know. Frames of the same
	input kept from an earlier run are used again; those of another input are deleted. '''
	options, path = job.stream, pathlib.Path(job.input).resolve()
	stat = path.stat()
	with open(path, "rb") as f:
		identity = hashlib.sha256(f.read(1 << 20) + f"{stat.st_size} {options.format}".encode()).hexdigest()[:16]
	source = f"{folder}/input-{identity}"
	quoted = shlex.quote(folder)
	await node.sh(f"mkdir -p {shlex.quote(source)} && rm -f {quoted}/exit {quoted}/claimed {quoted}/bridge.json && "
		f"find {quoted} -maxdepth 1 -name 'input-*' ! -name input-{identity} -exec rm -rf {{}} +", check=True)
	limited = bool(options.max_frames or options.max_bytes)
	await node.write(f"{source}/source.json", json.dumps({"probe": sfc_stream.probe(path), "run": secrets.token_hex(8),
		"keep": not limited, "suffix": sfc_stream.SUFFIX[options.format]}).encode())
	await node.write(f"{folder}/token", secrets.token_urlsafe(32).encode())
	await node.write("~/.sfc/sfc_bridge.py", (HERE / "sfc_bridge.py").read_bytes(), executable=True)
	return source, {"source": source, "input": str(path), **dataclasses.asdict(options)}


async def connect_bridge(node, name):
	''' (url, token) of the run's bridge, started if it is not running. '''
	folder = f"runs/{name}"
	look = f"cat {folder}/bridge.json && kill -0 $(python3 -c 'import json; print(json.load(open(\"{folder}/bridge.json\"))[\"pid\"])')"
	code, out, _ = await node.sh(look)
	if code:
		meta = json.loads((await node.sh(f"cat {folder}/run.json", check=True))[1])
		await node.sh(f"rm -f {folder}/bridge.json; python3 -c 'import aiohttp, cv2' || "
			"python3 -m pip install --break-system-packages -q aiohttp opencv-python-headless", timeout=300, check=True)
		await node.launch(f"cd \"$HOME/{folder}\" && exec python3 -u ~/.sfc/sfc_bridge.py . {shlex.quote(meta['stream']['source'])}"
			" >> bridge.log 2>&1")
		for _ in range(30):
			await asyncio.sleep(1)
			code, out, _ = await node.sh(look)
			if not code:
				break
		else:
			raise RuntimeError(f"the stream bridge did not start: {(await node.sh(f'tail -c 2000 {folder}/bridge.log'))[1]}")
	url = (await node.client.call("POST", f"{node.path}/endpoints", {"port": json.loads(out)["port"]}))["url"]
	return url, (await node.sh(f"cat {folder}/token", check=True))[1].strip()


async def stream(node, name, meta, output, control, detach=False):
	''' send the input and collect the output of a streamed run, following its log meanwhile;
	returns the local video, or None. With `detach`, only until all of the input is sent. '''
	options = meta["stream"]
	link = sfc_stream.Stream(lambda: connect_bridge(node, name), options["input"], pathlib.Path(output), options["format"],
		node.emit, options["max_frames"], options["max_bytes"], previews=not meta.get("preview"))
	frames = asyncio.create_task(link.run(collect=not detach))
	log = asyncio.create_task(follow(node, name, control, max_side=960 if meta.get("preview") else 0))
	try:
		done, _ = await asyncio.wait([frames, log], return_when=asyncio.FIRST_COMPLETED)
		if frames in done and detach:
			frames.result()
			node.emit("status", f"detached; the node stops itself when the run ends. Collect it with: sfc.py attach {name}")
			return None
		if frames in done and frames.exception():
			raise frames.exception()   # vfbd3 is left to finish what it has; `attach` collects it
		if (code := await log) is None:
			return None
		node.emit("status", f"vfbd3 exited with {code}")
		result = await frames
		await node.sh(f"touch runs/{name}/claimed")
		return result
	finally:
		for task in (frames, log):
			task.cancel()
		await asyncio.gather(frames, log, return_exceptions=True)


# ---------------------------------------------------------------- terminal

class Terminal:
	''' events as terminal output: status lines, the log as it comes, previews to a file. '''

	def __init__(self, preview_file=None):
		self.preview_file = preview_file
		self.reported = time.monotonic()

	def __call__(self, kind, value):
		if kind == "status":
			print(f"\x1b[2m[sfc]\x1b[0m {value}", file=sys.stderr, flush=True)
		elif kind == "frames" and time.monotonic() - self.reported > 10:
			self.reported = time.monotonic()
			self("status", "frames: {sent} of {total} sent, {done} rendered, {returned} back".format(**value))
		elif kind == "log":
			sys.stdout.write(value)
			sys.stdout.flush()
		elif kind == "preview" and self.preview_file:
			tmp = self.preview_file.with_name(f".{self.preview_file.name}.tmp")
			tmp.write_bytes(value)
			tmp.replace(self.preview_file)


def token():
	value = os.environ.get("GMN_TOKEN")
	if not value:
		sys.exit("set GMN_TOKEN to an Autoresearch token (see scripts/README-sfc.md)")
	return value


async def cli(args, vfbd3_args):
	emit = Terminal(args.preview_out if args.action in ("render", "attach") else None)
	async with Client(token(), args.workspace) as client:
		node = Node(client, args.node, args.chip, args.image, emit)
		control = Control()
		loop = asyncio.get_running_loop()
		if args.action != "ui":
			try:
				loop.add_signal_handler(signal.SIGINT, control.interrupt)
			except NotImplementedError:
				pass
		if args.action == "render":
			streaming = Streaming(args.frame_format, args.buffer_frames, args.buffer_size) if args.stream else None
			job = Job(args.engine, args.input, pathlib.Path(args.output), vfbd3_args, args.trial, streaming)
			if emit.preview_file is None:
				emit.preview_file = job.local_output.with_name(f"{job.local_output.stem}.preview.jpg")
			result = await render(node, job, control, args.ref, args.keep, args.detach, os.environ.get("HF_TOKEN"))
			return 0 if result or args.detach else 1
		if args.action == "attach":
			if emit.preview_file is None:
				emit.preview_file = pathlib.Path(f"{args.run}.preview.jpg")
			return 0 if await attach(node, args.run, args.output, control, args.keep) else 1
		if args.action == "fetch":
			await node.ensure()
			try:
				meta = json.loads((await node.sh(f"cat runs/{args.run}/run.json", check=True))[1])
				if meta.get("stream"):
					raise BadInput(f"{args.run} was streamed; collect it with: sfc.py attach {args.run}")
				result = await collect(node, args.run, meta["output"], args.output or pathlib.Path(meta["output"]))
			finally:
				await finish(node)
			return 0 if result else 1
		if args.action == "stop":
			await node.stop()
			return 0
		if args.action == "status":
			state = await node.state()
			print(json.dumps(state, indent=2) if state else f"no node named {args.node}")
			return 0
		if args.action == "ui":
			from sfc_ui import serve
			await serve(client, node, args)
			return 0


def main():
	try:
		parse_and_run()
	except (Interrupted, NoNode, BadInput) as e:
		sys.exit(f"[sfc] {e}")


def parse_and_run():
	argv = sys.argv[1:]
	vfbd3_args = argv[argv.index("--") + 1:] if "--" in argv else []
	argv = argv[:argv.index("--")] if "--" in argv else argv
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--node", default=os.environ.get("SFC_NODE", "vfbd3"), help="node name (default vfbd3)")
	parser.add_argument("--chip", default="h100-1", help="node type when the node is created: h100-1 or h100-8")
	parser.add_argument("--image", default="pytorch-2.13-cuda12.9", help="catalog image when the node is created")
	parser.add_argument("--workspace", default=os.environ.get("SFC_WORKSPACE"), help="workspace slug, if the token needs one")
	sub = parser.add_subparsers(dest="action", required=True)
	p = sub.add_parser("render", help="upload, render, download, stop")
	p.add_argument("engine", choices=["frame", "vace"])
	p.add_argument("input", help="video file, or a URL the node downloads (YouTube or direct)")
	p.add_argument("output", help="local file the video is downloaded to")
	p.add_argument("--trial", nargs="?", type=float, const=2.0, default=None, metavar="SECONDS",
		help="render only the first SECONDS (default 2) without --upscale, to <output>.trial.mp4")
	p.add_argument("--ref", default="main", help="vfbd3 branch, tag or commit to install on the node "
		"(default main), or `local` for this checkout as it is")
	p.add_argument("--stream", action="store_true", help="send the input frame by frame and get the output the same way")
	p.add_argument("--buffer-frames", type=positive, metavar="N",
		help="with --stream: pause sending while N input frames wait on the node, and delete them there once used")
	p.add_argument("--buffer-size", type=byte_size, metavar="SIZE", help="the same, for a size such as 500M or 2G; both can be given")
	p.add_argument("--frame-format", choices=["jpeg", "png"], default="jpeg",
		help="with --stream: how frames travel, jpeg (default) or lossless png, several times bigger")
	p.add_argument("--keep", action="store_true", help="leave the node running afterwards (it idles out in 15 min)")
	p.add_argument("--detach", action="store_true", help="start the run and return; the node stops itself when it ends")
	p.add_argument("--preview-out", type=pathlib.Path, help="where the live preview goes (default <output>.preview.jpg)")
	p = sub.add_parser("attach", help="follow a run, then download its video")
	p.add_argument("run", help="run name: the output's stem, plus .trial for a trial")
	p.add_argument("output", nargs="?", type=pathlib.Path)
	p.add_argument("--keep", action="store_true")
	p.add_argument("--preview-out", type=pathlib.Path)
	p = sub.add_parser("fetch", help="download a finished run's video")
	p.add_argument("run")
	p.add_argument("output", nargs="?", type=pathlib.Path)
	sub.add_parser("stop", help="stop the node now")
	sub.add_parser("status", help="the node's state, rate and queue position")
	p = sub.add_parser("ui", help="serve the browser front end on localhost")
	p.add_argument("--port", type=int, default=8765)
	p.add_argument("--ref", default="main")
	args = parser.parse_args(argv)
	if args.action == "render" and not args.stream and (args.buffer_frames or args.buffer_size or args.frame_format != "jpeg"):
		parser.error("--buffer-frames, --buffer-size and --frame-format need --stream")
	sys.exit(asyncio.run(cli(args, vfbd3_args)))


if __name__ == "__main__":
	main()
