#!/usr/bin/env python3
"""
Encode the frames of unfinished vfbd3 runs into videos, and mount the project folder on Drive.

Each run writes `<output>.work/` next to its output, holding `state.json` and
`frames/0000000.png`, `0000001.png`, and so on. For every run whose output is missing, this
script encodes the committed frames (the first `done` of them) to `<stem>.partial.<ext>`
next to the work directory. The frame rate comes from the run's signature in state.json. The
frame count and settings are stored in the video's comment tag, so a later pass re-encodes the
video only when more frames have arrived or the settings changed.

	scripts/assemble_partials.py                  # encode every run that needs it
	scripts/assemble_partials.py out_c 'out_frame_*' --dry-run
	scripts/assemble_partials.py mount            # make ./drive-vfbd3 point at drive:vfbd3
	scripts/assemble_partials.py unmount

Needs only Python 3 and ffmpeg/ffprobe; mounting needs rclone with a `drive:` remote.
"""

import argparse
import collections
import concurrent.futures
import fnmatch
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO / "drive-vfbd3"
REMOTE = "drive:"
REMOTE_FOLDER = "vfbd3"
OUTPUT_EXTS = (".mp4", ".webm", ".mov", ".mkv")

# codec name -> (container extension, ffmpeg video options); "{crf}" is filled in
CODECS = {
	"x264": (".mp4", ["-c:v", "libx264", "-preset", "slow", "-tune", "film", "-crf", "{crf}",
		"-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
	"x265": (".mp4", ["-c:v", "libx265", "-preset", "slow", "-crf", "{crf}",
		"-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", "-movflags", "+faststart"]),
	"ffv1": (".mkv", ["-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "16", "-slicecrc", "1",
		"-pix_fmt", "rgb24"]),
	"prores": (".mov", ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]),
}
DEFAULT_CRF = {"x264": 14, "x265": 16}

SIGNATURE_RE = re.compile(r"(\d+)x(\d+)@([0-9.]+)\s*$")
TAG = "vfbd3-partial"


# ---------------------------------------------------------------- mounting

def rclone_mounts():
	''' (source, mountpoint) for each rclone FUSE mount, from /proc/mounts. '''
	mounts = []
	try:
		lines = pathlib.Path("/proc/mounts").read_text().splitlines()
	except OSError:
		# not Linux: fall back to `mount` output ("src on /path type ..." or "(...)")
		lines = []
		out = subprocess.run(["mount"], capture_output=True, text=True).stdout
		for line in out.splitlines():
			m = re.match(r"(\S+) on (.+?) (?:type (\S+)|\((\S+?),)", line)
			if m and "rclone" in (m.group(3) or m.group(4) or "") + m.group(1):
				mounts.append((m.group(1), m.group(2)))
		return mounts
	for line in lines:
		parts = line.split()
		if len(parts) >= 3 and parts[2].startswith("fuse.rclone"):
			# /proc/mounts escapes spaces etc. as octal
			point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), parts[1])
			mounts.append((parts[0], point))
	return mounts


def mounted_at(path):
	path = os.path.realpath(path)
	return any(os.path.realpath(p) == path for _, p in rclone_mounts())


def find_existing(remote_path):
	''' a local directory already serving `remote_path` (e.g. "drive:vfbd3") through some
	rclone mount of it or of a parent folder, or None. '''
	remote, _, sub = remote_path.partition(":")
	sub = sub.strip("/")
	for source, point in rclone_mounts():
		src_remote, _, src_sub = source.partition(":")
		src_sub = src_sub.strip("/")
		if src_remote != remote:
			continue
		if src_sub == sub:
			return pathlib.Path(point)
		if src_sub == "" or sub.startswith(src_sub + "/"):
			rest = sub[len(src_sub):].strip("/")
			candidate = pathlib.Path(point) / rest
			if candidate.is_dir():
				return candidate
	return None


def mount(target):
	remote_path = REMOTE + REMOTE_FOLDER
	if target.is_symlink() and target.is_dir():
		print(f"{target} -> {os.readlink(target)} already works; nothing to do")
		return
	if mounted_at(target):
		print(f"{target} is already an rclone mount; nothing to do")
		return

	existing = find_existing(remote_path)
	if target.is_symlink():
		print(f"removing broken symlink {target} -> {os.readlink(target)}")
		target.unlink()
	if existing is not None:
		if target.exists():
			if not target.is_dir() or any(target.iterdir()):
				sys.exit(f"{target} exists and is not an empty directory; not replacing it")
			target.rmdir()
		target.symlink_to(existing)
		print(f"{remote_path} is already mounted; linked {target} -> {existing}")
		return

	if shutil.which("rclone") is None:
		sys.exit("rclone is not installed")
	if target.exists():
		if not target.is_dir() or any(target.iterdir()):
			sys.exit(f"{target} exists and is not an empty directory; not mounting over it")
	else:
		target.mkdir(parents=True)
	cmd = ["rclone", "mount", "--daemon", "--vfs-cache-mode", "full", remote_path, str(target)]
	print("+", " ".join(cmd))
	subprocess.run(cmd, check=True)
	for _ in range(50):
		if mounted_at(target):
			print(f"mounted {remote_path} at {target}")
			return
		time.sleep(0.2)
	sys.exit(f"rclone started but {target} does not show up as mounted")


def unmount(target):
	if target.is_symlink():
		print(f"{target} is a symlink into a mount this script did not make "
			f"({os.readlink(target)}); leaving it alone")
		return
	if not mounted_at(target):
		print(f"{target} is not mounted")
		return
	for cmd in (["fusermount3", "-u"], ["fusermount", "-u"], ["umount"]):
		if shutil.which(cmd[0]):
			print("+", " ".join(cmd + [str(target)]))
			if subprocess.run(cmd + [str(target)]).returncode == 0:
				print(f"unmounted {target}")
				return
	sys.exit(f"could not unmount {target}")


# ---------------------------------------------------------------- encoding

def run_info(work):
	''' (width, height, fps, done) from the work directory's state.json, or None. '''
	try:
		state = json.loads((work / "state.json").read_text())
	except (OSError, ValueError):
		return None
	m = SIGNATURE_RE.search(state.get("signature", ""))
	if not m:
		return None
	return int(m.group(1)), int(m.group(2)), float(m.group(3)), int(state.get("done", 0))


def contiguous_frames(frames_dir):
	''' how many of 0000000.png, 0000001.png, ... exist without a gap. '''
	names = {p.name for p in frames_dir.glob("*.png")}
	n = 0
	while f"{n:07d}.png" in names:
		n += 1
	return n


def stamp(count, args):
	''' what goes in the comment tag: the frame count and every setting that changes the
	output, so a partial is rebuilt when either differs. '''
	crf = args.crf if args.crf is not None else DEFAULT_CRF.get(args.codec)
	return f"{TAG} frames={count} codec={args.codec} crf={crf} audio={args.audio_from or ''}"


def encoded_stamp(path):
	''' the comment tag of an earlier partial, or None. '''
	if not path.exists():
		return None
	out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=comment",
		"-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True).stdout
	return out.strip() or None


def has_output(work):
	''' the run's finished output, under its own name or with another video extension. '''
	output = work.with_suffix("")                  # out_c.mp4.work -> out_c.mp4
	stem = output.with_suffix("")                  # -> out_c
	for p in (output, stem, *(stem.with_suffix(e) for e in OUTPUT_EXTS)):
		if p.is_file():
			return p
	return None


def read_frames(frames_dir, count, jobs):
	''' yield the bytes of frames 0..count-1 in order, reading up to `jobs` ahead in parallel.
	On a network mount most of the time per file is the latency of opening it, so reading
	several at once is several times faster than ffmpeg reading them one by one. '''
	def read(index):
		return (frames_dir / f"{index:07d}.png").read_bytes()
	with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
		pending = collections.deque()
		next_index = 0
		while pending or next_index < count:
			while next_index < count and len(pending) < jobs:
				pending.append(pool.submit(read, next_index))
				next_index += 1
			yield pending.popleft().result()


def encode(work, dest, fps, count, args):
	ext, vopts = CODECS[args.codec]
	crf = args.crf if args.crf is not None else DEFAULT_CRF.get(args.codec)
	vopts = [o.replace("{crf}", str(crf)) for o in vopts]
	# encode on local disk: +faststart rewrites the finished file, which an rclone mount without
	# --vfs-cache-mode writes refuses. The result is then copied over in one sequential write.
	local_dir = tempfile.TemporaryDirectory(prefix="vfbd3-partial-", dir=args.tmp_dir)
	local = pathlib.Path(local_dir.name) / dest.name
	tmp = dest.with_name(dest.stem + ".tmp" + ext)
	# frames are piped in, read by read_frames() several at a time
	cmd = ["ffmpeg", "-v", "error", "-stats", "-nostdin", "-y",
		"-f", "image2pipe", "-c:v", "png", "-framerate", repr(fps), "-i", "-"]
	if args.audio_from:
		cmd += ["-i", args.audio_from, "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-b:a", "192k",
			"-shortest"]
	# 4:2:0 needs even dimensions
	cmd += ["-frames:v", str(count), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *vopts,
		"-metadata", f"comment={stamp(count, args)}", str(local)]
	dest.parent.mkdir(parents=True, exist_ok=True)
	try:
		proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
		try:
			for data in read_frames(work / "frames", count, args.jobs):
				proc.stdin.write(data)
		except BrokenPipeError:
			pass  # ffmpeg quit early; its exit code says why
		finally:
			try:
				proc.stdin.close()
			except BrokenPipeError:
				pass
			code = proc.wait()
		if code != 0:
			raise subprocess.CalledProcessError(code, cmd)
		shutil.copyfile(local, tmp)
		tmp.replace(dest)
	finally:
		tmp.unlink(missing_ok=True)
		local_dir.cleanup()


def assemble(args):
	root = pathlib.Path(args.dir)
	if not root.is_dir():
		sys.exit(f"{root} is not a directory (try the `mount` command first)")
	ext = CODECS[args.codec][0]
	works = sorted(p for p in root.glob("*.work") if p.is_dir())
	if args.runs:
		works = [w for w in works if any(
			fnmatch.fnmatch(w.name, pat) or fnmatch.fnmatch(w.with_suffix("").with_suffix("").name, pat)
			for pat in args.runs)]
		if not works:
			sys.exit(f"no run in {root} matches {' '.join(args.runs)} (use full names or globs, "
				"e.g. out_c or 'out_frame_*')")
	failed = []
	for work in works:
		name = work.with_suffix("").with_suffix("").name
		done_output = has_output(work)
		if done_output:
			print(f"{name}: finished ({done_output.name}), skipping")
			continue
		info = run_info(work)
		if info is None:
			print(f"{name}: no usable state.json, skipping")
			continue
		w, h, fps, done = info
		count = contiguous_frames(work / "frames") if args.all_frames else done
		if not args.all_frames and contiguous_frames(work / "frames") < done:
			print(f"{name}: state.json says {done} frames but some are missing, skipping")
			continue
		if count == 0:
			print(f"{name}: no frames yet, skipping")
			continue
		dest = pathlib.Path(args.out_dir or root) / f"{name}.partial{ext}"
		if not args.force and encoded_stamp(dest) == stamp(count, args):
			print(f"{name}: {dest.name} is up to date ({count} frames), skipping")
			continue
		print(f"{name}: {count} frames, {w}x{h} @ {fps:.3f} fps ({count / fps:.1f} s) -> {dest}",
			flush=True)
		if args.dry_run:
			continue
		started = time.monotonic()
		try:
			encode(work, dest, fps, count, args)
		except (subprocess.CalledProcessError, OSError) as e:
			print(f"{name}: FAILED ({e})", file=sys.stderr, flush=True)
			failed.append(name)
			continue
		print(f"{name}: done in {time.monotonic() - started:.0f} s, "
			f"{dest.stat().st_size / 1e6:.1f} MB", flush=True)
	if failed:
		sys.exit(f"{len(failed)} run(s) failed: {' '.join(failed)}")


def main():
	parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
		formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--dir", default=str(DEFAULT_DIR),
		help="project folder holding the *.work run directories (default: %(default)s)")
	sub = parser.add_subparsers(dest="command")

	sub.add_parser("mount", help=f"make --dir show {REMOTE}{REMOTE_FOLDER}: link into an existing "
		"rclone mount if there is one, otherwise `rclone mount --daemon` it there")
	sub.add_parser("unmount", help="unmount --dir if it is an rclone mount")

	enc = sub.add_parser("assemble", help="encode unfinished runs (the default command)")
	enc.add_argument("runs", nargs="*", help="only these runs (names or globs, with or without "
		"the .mp4.work suffix)")
	enc.add_argument("--codec", choices=CODECS, default="x264",
		help="x264 (default), x265 10-bit, ffv1 lossless .mkv, prores 4444 .mov")
	enc.add_argument("--crf", type=int, help="quality for x264/x265, lower is better "
		f"(defaults: {DEFAULT_CRF})")
	enc.add_argument("--audio-from", metavar="FILE", help="mux this file's audio in, trimmed to "
		"the video")
	enc.add_argument("--out-dir", help="write the videos here instead of next to the runs")
	enc.add_argument("-j", "--jobs", type=int, default=16, help="frames to read in parallel "
		"(default: %(default)s); most of the time per frame on a network mount is latency")
	enc.add_argument("--tmp-dir", help="local folder to encode in before copying to the "
		"destination (default: the system temp folder)")
	enc.add_argument("--all-frames", action="store_true", help="use every contiguous frame on "
		"disk, not just the ones state.json counts as done")
	enc.add_argument("--force", action="store_true", help="re-encode even if up to date")
	enc.add_argument("-n", "--dry-run", action="store_true", help="only say what would be done")

	argv = sys.argv[1:]
	known = {"mount", "unmount", "assemble", "-h", "--help"}
	# `assemble` is the default command: insert it unless another was named
	i = 0
	while i < len(argv) and argv[i].startswith("--dir"):
		i += 1 if "=" in argv[i] else 2
	if i >= len(argv) or argv[i] not in known:
		argv.insert(i, "assemble")
	args = parser.parse_args(argv)

	target = pathlib.Path(args.dir)
	if args.command == "mount":
		mount(target)
	elif args.command == "unmount":
		unmount(target)
	else:
		assemble(args)


if __name__ == "__main__":
	main()
