"""
The browser front end of sfc.py (`sfc.py ui`): serves sfc_ui.html on localhost and runs one
render at a time with the same code as the command line, pushing its status, log, progress and
previews to the page as server-sent events.
"""

import asyncio
import json
import pathlib
import shlex
import time

from aiohttp import web

import sfc

PAGE = pathlib.Path(__file__).with_name("sfc_ui.html")


class Hub:
	''' the event sink for a render: keeps the latest of everything for a page that connects
	late, and fans each event out to the connected pages. '''

	def __init__(self):
		self.pages = set()
		self.state = {"status": "", "log": "", "progress": {}, "frames": {}, "node": {}, "preview": 0, "running": False}
		self.preview = None
		self.terminal = sfc.Terminal()

	def __call__(self, kind, value):
		if kind == "preview":
			self.preview, value = value, time.time()
		if kind == "log":
			self.state["log"] = (self.state["log"] + value)[-200_000:]
		else:
			self.state[kind] = value
		if kind in ("status", "error"):
			self.terminal("status", value)
		for queue in self.pages:
			queue.put_nowait((kind, value))


async def serve(client, node, args):
	hub = Hub()
	node.emit = hub
	job = {"task": None, "control": None}

	async def run(spec):
		hub("running", True)
		try:
			output = pathlib.Path(spec["output"]).expanduser()
			trial = float(spec["trial"]) if spec.get("trial") else None
			streaming = sfc.Streaming(max_frames=sfc.positive(spec["buffer_frames"]) if spec.get("buffer_frames") else None,
				max_bytes=sfc.byte_size(spec["buffer_size"]) if spec.get("buffer_size") else None) if spec.get("stream") else None
			item = sfc.Job(spec["engine"], spec["input"], output, shlex.split(spec.get("args", "")), trial, streaming)
			result = await sfc.render(node, item, job["control"], spec.get("ref") or args.ref, bool(spec.get("keep")),
				hf_token=sfc.os.environ.get("HF_TOKEN"))
			hub("result", str(result) if result else None)
		except Exception as e:
			hub("error", f"{type(e).__name__}: {e}")
		finally:
			hub("running", False)

	async def page(request):
		return web.FileResponse(PAGE)

	async def events(request):
		response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
		await response.prepare(request)
		queue = asyncio.Queue()
		hub.pages.add(queue)
		try:
			await response.write(f"event: snapshot\ndata: {json.dumps(hub.state)}\n\n".encode())
			while True:
				kind, value = await queue.get()
				await response.write(f"event: {kind}\ndata: {json.dumps(value)}\n\n".encode())
		except (ConnectionResetError, asyncio.CancelledError):
			pass
		finally:
			hub.pages.discard(queue)
		return response

	async def preview(request):
		if hub.preview is None:
			raise web.HTTPNotFound()
		return web.Response(body=hub.preview, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

	async def start(request):
		if job["task"] and not job["task"].done():
			raise web.HTTPConflict(text="a render is already running")
		spec = await request.json()
		hub.state["log"] = ""
		hub.state["frames"] = {}
		job["control"] = sfc.Control()
		job["task"] = asyncio.create_task(run(spec))
		return web.json_response({"started": True})

	async def interrupt(request):
		if job["control"] and job["task"] and not job["task"].done():
			job["control"].interrupt()
			return web.json_response({"interrupts": job["control"].count})
		raise web.HTTPConflict(text="nothing is running")

	async def node_state(request):
		return web.json_response(await node.state() or {})

	async def node_stop(request):
		if job["task"] and not job["task"].done():
			raise web.HTTPConflict(text="stop the render first")
		await node.stop()
		return web.json_response({"stopped": True})

	app = web.Application()
	app.add_routes([web.get("/", page), web.get("/events", events), web.get("/preview.jpg", preview),
		web.post("/render", start), web.post("/interrupt", interrupt),
		web.get("/node", node_state), web.post("/node/stop", node_stop)])
	runner = web.AppRunner(app)
	await runner.setup()
	await web.TCPSite(runner, "127.0.0.1", args.port).start()
	print(f"sfc ui on http://127.0.0.1:{args.port}/ (Ctrl-C to quit; the node is stopped after each render)")
	try:
		await asyncio.Event().wait()
	finally:
		await runner.cleanup()
