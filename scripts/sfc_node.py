#!/usr/bin/env python3
"""
The node side of scripts/sfc.py: runs on the SF Compute node, standard library only (OpenCV
when present, to shrink previews).

	sfc_node.py run [--stop-when-done] DIR -- COMMAND...   run COMMAND, logging to DIR/log
	sfc_node.py peek DIR [--offset N] [--since T] [--max-side PX]
	sfc_node.py stop DIR [--hard]
	sfc_node.py busy ROOT                            the runs under ROOT still running, as JSON

A run directory holds `run.json` (what sfc.py launched), `log`, `pid` (of COMMAND), `exit`
(its exit code, once it has ended) and `attached` (touched by every peek). `run` turns
SIGTERM into SIGINT for COMMAND, which vfbd3 takes as "finish this frame, then write the video".
With --stop-when-done it stops the node once COMMAND has ended and no client has peeked for a
minute and no other run is going, so a run nobody is watching does not keep the node billing.
A client that is collecting the output creates `claimed` and stops the node itself.
"""

import argparse
import base64
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.request

METADATA = os.environ.get("GMN_METADATA_URL", "http://169.254.42.1")
WATCHED = 60


def run(folder, command, stop_when_done):
	folder.mkdir(parents=True, exist_ok=True)
	for stale in ("exit", "claimed"):
		(folder / stale).unlink(missing_ok=True)
	env = dict(os.environ, PYTHONUNBUFFERED="1")
	with open(folder / "log", "wb", buffering=0) as log:
		try:
			child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
		except OSError as e:
			log.write(f"could not start {command[:1]}: {e}\n".encode())
			(folder / "exit").write_text("127")
			return 127
		(folder / "pid").write_text(str(child.pid))
		for sig in (signal.SIGTERM, signal.SIGINT):
			signal.signal(sig, lambda *_: child.send_signal(signal.SIGINT))
		code = child.wait()
	(folder / "exit").write_text(str(code))
	if stop_when_done:
		while time.time() - mtime(folder / "attached") < WATCHED:
			time.sleep(5)
		if not (folder / "claimed").exists() and not live_runs(folder.resolve().parent):
			stop_node()
	return code


def stop_node():
	''' ask the metadata service to stop this node: billing ends, the disk parks. '''
	request = urllib.request.Request(f"{METADATA}/v1/stop", method="POST", headers={"Metadata-Flavor": "givemeanode"})
	direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # the metadata service refuses proxied calls
	for _ in range(5):
		try:
			direct.open(request, timeout=15)
			return
		except OSError as e:
			print(f"stop: {e}", file=sys.stderr)
			time.sleep(3)


def mtime(path):
	try:
		return path.stat().st_mtime
	except OSError:
		return 0.0


def alive(folder):
	try:
		os.kill(int((folder / "pid").read_text()), 0)
		return True
	except (OSError, ValueError):
		return False


def live_runs(root):
	''' the runs under `root` whose command is still running. '''
	return sorted(p.name for p in root.glob("*") if (p / "pid").exists() and alive(p))


def preview_source(folder, meta):
	''' the --preview image if the run writes one, else the newest finished frame. '''
	if meta.get("preview"):
		return pathlib.Path(meta["preview"]).expanduser()
	frames = folder / f"{meta.get('output', '')}.work" / "frames"
	newest = max(frames.glob("*.png"), default=None, key=lambda p: p.name) if frames.is_dir() else None
	return newest


def jpeg(path, max_side):
	try:
		import cv2
	except ImportError:
		return path.read_bytes()
	image = cv2.imread(str(path), cv2.IMREAD_COLOR)
	if image is None:
		return None
	scale = max_side / max(image.shape[:2])
	if scale < 1:
		image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
	ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
	return data.tobytes() if ok else None


def frames_done(folder, meta):
	try:
		return json.loads((folder / f"{meta.get('output', '')}.work" / "state.json").read_text()).get("done", 0)
	except (OSError, ValueError):
		return 0


def peek(folder, offset, since, max_side, max_log=1 << 16):
	(folder / "attached").touch()
	meta = json.loads((folder / "run.json").read_text()) if (folder / "run.json").exists() else {}
	report = {"meta": meta, "alive": alive(folder), "exit": None, "done": frames_done(folder, meta),
		"offset": offset, "log": "", "preview": None, "preview_time": since}
	if (folder / "exit").exists():
		report["exit"] = int((folder / "exit").read_text() or 1)
	try:
		with open(folder / "log", "rb") as log:
			log.seek(offset)
			chunk = log.read(max_log)
		report["log"] = chunk.decode("utf-8", "replace")
		report["offset"] = offset + len(chunk)
	except OSError:
		pass
	source = preview_source(folder, meta)
	if source and max_side and (t := mtime(source)) > since:
		if data := jpeg(source, max_side):
			report["preview"] = base64.b64encode(data).decode()
			report["preview_time"] = t
	return report


def stop(folder, hard):
	try:
		os.killpg(int((folder / "pid").read_text()), signal.SIGKILL if hard else signal.SIGINT)
	except (OSError, ValueError) as e:
		sys.exit(f"not running: {e}")


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = parser.add_subparsers(dest="action", required=True)
	p = sub.add_parser("run")
	p.add_argument("--stop-when-done", action="store_true")
	p.add_argument("folder", type=pathlib.Path)
	p.add_argument("command", nargs=argparse.REMAINDER)
	p = sub.add_parser("peek")
	p.add_argument("folder", type=pathlib.Path)
	p.add_argument("--offset", type=int, default=0)
	p.add_argument("--since", type=float, default=0.0)
	p.add_argument("--max-side", type=int, default=960)
	p = sub.add_parser("stop")
	p.add_argument("folder", type=pathlib.Path)
	p.add_argument("--hard", action="store_true")
	p = sub.add_parser("busy")
	p.add_argument("folder", type=pathlib.Path)
	args = parser.parse_args()
	folder = args.folder.expanduser()
	if args.action == "run":
		command = args.command[1:] if args.command[:1] == ["--"] else args.command
		sys.exit(run(folder, command, args.stop_when_done))
	if args.action == "peek":
		json.dump(peek(folder, args.offset, args.since, args.max_side), sys.stdout)
	elif args.action == "busy":
		json.dump(live_runs(folder), sys.stdout)
	else:
		stop(folder, args.hard)


if __name__ == "__main__":
	main()
