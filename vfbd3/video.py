"""
Video I/O through the ffmpeg command line (present on Colab and most desktops), plus the
resumable on-disk work directory both engines write their output frames into.

ffmpeg runs in its own session (process group), so a Ctrl-C in a terminal reaches only Python,
which then shuts the encoders down cleanly instead of finding them killed.
"""

import json
import os
import pathlib
import pickle
import secrets
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

import cv2
import numpy as np

from . import stream


@dataclass
class VideoInfo:
	width: int
	height: int
	fps: float
	duration: float
	has_audio: bool


def _fraction(s):
	num, _, den = str(s).partition("/")
	den = float(den) if den else 1.0
	return float(num) / den if den else 0.0


def probe(path):
	''' size (as displayed, i.e. after rotation metadata), fps, duration and audio presence. A
	frame folder (see stream.py) reports its source's, without the audio. '''
	if stream.is_stream(path):
		info = parse_probe(stream.FrameFolder(path).source["probe"], path)
		info.has_audio = False
		return info
	out = subprocess.run(
		["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
		check=True, capture_output=True, text=True).stdout
	return parse_probe(json.loads(out), path)


def parse_probe(data, path):
	''' the VideoInfo in ffprobe's JSON for `path`. '''
	streams = data.get("streams", [])
	video = next((s for s in streams if s.get("codec_type") == "video"), None)
	if video is None:
		raise ValueError(f"no video stream in {path}")
	width, height = int(video["width"]), int(video["height"])
	rotation = 0
	for side in video.get("side_data_list", []):
		rotation = side.get("rotation", rotation)
	rotation = int(float(video.get("tags", {}).get("rotate", rotation)))
	if abs(rotation) % 180 == 90:
		width, height = height, width
	fps = _fraction(video.get("avg_frame_rate", "0")) or _fraction(video.get("r_frame_rate", "0"))
	duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0.0)
	return VideoInfo(width, height, fps, duration, any(s.get("codec_type") == "audio" for s in streams))


def fit_size(width, height, short_side=None, max_area=None, multiple=16):
	''' pick a working size with the input's aspect ratio: scale so the short side is
	`short_side` (if given), shrink further to fit `max_area` pixels (if given), then round
	both dimensions to a multiple of `multiple`. '''
	scale = 1.0
	if short_side:
		scale = short_side / min(width, height)
	if max_area and (width * scale) * (height * scale) > max_area:
		scale = (max_area / (width * height)) ** 0.5
	w = max(multiple, int(round(width * scale / multiple)) * multiple)
	h = max(multiple, int(round(height * scale / multiple)) * multiple)
	if max_area:
		# rounding up may have gone over budget; trim the long side until it fits
		while w * h > max_area and max(w, h) > multiple:
			if w >= h:
				w -= multiple
			else:
				h -= multiple
	return w, h


def request_frames(path, size, fps=None, start=None, duration=None, rate=None, total=None):
	''' tell the sender of a frame folder what `read_frames` will want, so it can start sending
	while the models load. Nothing to do for a video file. '''
	if stream.is_stream(path):
		stream.FrameFolder(path).request(size, fps, start, duration, rate, total)


def read_frames(path, size, fps=None, start=None, duration=None, stop=None):
	''' yield RGB uint8 frames of exactly `size` (w, h): scaled to cover, then centre-cropped.
	`fps` resamples the video to that frame rate. A frame folder has them ready (see
	`request_frames`); waiting for its next frame ends once `stop()` is true. '''
	if stream.is_stream(path):
		yield from stream.FrameFolder(path).frames(size, stop)
		return
	w, h = size
	cmd = ["ffmpeg", "-v", "error", "-nostdin"]
	if start:
		cmd += ["-ss", str(start)]
	if duration:
		cmd += ["-t", str(duration)]
	cmd += ["-i", str(path)]
	filters = []
	if fps:
		filters.append(f"fps={fps}")
	filters.append(f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos")
	filters.append(f"crop={w}:{h}")
	cmd += ["-vf", ",".join(filters), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
	proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, start_new_session=True)
	nbytes = w * h * 3
	try:
		while True:
			buf = proc.stdout.read(nbytes)
			if len(buf) < nbytes:
				break
			yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
	finally:
		# killed, not terminated: on SIGTERM ffmpeg tries to finish its output, and reports the
		# pipe a reader that stopped early has closed as broken
		proc.kill()
		proc.stdout.close()
		proc.wait()


CRF = 16   # h264 quality of every encode; segments must share it to be joined without re-encoding


def _audio_args(audio_from, audio_start):
	''' mux in the audio of `audio_from` (input 1), offset by `audio_start` seconds and cut to the video. '''
	if not audio_from:
		return [], []
	return [*(["-ss", str(audio_start)] if audio_start else []), "-i", str(audio_from)], \
		["-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-shortest"]


class Encoder:
	''' h264 encoder fed one RGB uint8 frame at a time (all the same size); `close` finishes
	the file and returns the number of frames written. With `audio_from`, as `write_video`. '''

	def __init__(self, path, fps, audio_from=None, audio_start=None, crf=CRF):
		self.path, self.fps, self.crf = path, fps, crf
		self.audio = _audio_args(audio_from, audio_start)
		self.proc, self.size, self.count = None, None, 0

	def write(self, frame):
		h, w = frame.shape[:2]
		if self.proc is None:
			self.size = (w, h)
			cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y",
				"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-",
				*self.audio[0], *self.audio[1],
				# yuv420p needs even dimensions
				"-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
				"-crf", str(self.crf), str(self.path)]
			pathlib.Path(self.path).parent.mkdir(parents=True, exist_ok=True)
			self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, start_new_session=True)
		elif (w, h) != self.size:
			raise ValueError(f"frame {self.count} is {w}x{h}, expected {self.size[0]}x{self.size[1]}")
		self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
		self.count += 1

	def close(self, check=True):
		if self.proc is None:
			return self.count
		self.proc.stdin.close()
		code = self.proc.wait()
		self.proc = None
		if check and code != 0:
			raise RuntimeError(f"ffmpeg failed writing {self.path} (exit code {code})")
		return self.count


def write_video(path, frames, fps, audio_from=None, audio_start=None, crf=CRF):
	''' encode an iterable of same-sized RGB uint8 frames to h264. If `audio_from` names a
	file with an audio stream, it is muxed in (offset by `audio_start` seconds) and trimmed
	to the video's length. Returns the number of frames written. '''
	encoder = Encoder(path, fps, audio_from, audio_start, crf)
	try:
		for frame in frames:
			encoder.write(frame)
	except BaseException:
		encoder.close(check=False)
		raise
	if not encoder.close():
		raise ValueError("no frames to write")
	return encoder.count


def concat(paths, output, audio_from=None, audio_start=None):
	''' join h264 files encoded with the same settings into `output` without re-encoding:
	each starts with a keyframe, so the joins don't show. Audio as `write_video`. `output` is
	replaced only once the new file is complete. '''
	output = pathlib.Path(output)
	output.parent.mkdir(parents=True, exist_ok=True)
	tmp = output.with_name(f".{output.stem}.{secrets.token_hex(4)}{output.suffix}")
	with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as listing:
		for path in paths:
			quoted = str(pathlib.Path(path).resolve()).replace("'", "'\\''")
			listing.write(f"file '{quoted}'\n")
	audio_in, audio_out = _audio_args(audio_from, audio_start)
	try:
		subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", listing.name,
			*audio_in, *audio_out, "-c:v", "copy", str(tmp)], check=True, start_new_session=True)
		os.replace(tmp, output)
	finally:
		os.unlink(listing.name)
		tmp.unlink(missing_ok=True)


class Workdir:
	''' Output frames on disk next to the output video (`<output>.work/`), so an interrupted
	run (a Colab disconnect, say) picks up where it stopped. `done` counts the frames that
	are final; frames are only counted once `commit` records them.

	Each run also encodes the frames it adds into an mp4 segment as it goes (`segment`), so
	the video is the segments joined without re-encoding (`segment_files`). A segment counts
	once it is closed cleanly; one cut off by a killed run is deleted and its frames encoded
	again from the saved images.

	With `upscale` (a string naming the size and model) there is a second set of images, the
	upscaled ones; `upscaled` counts them. Normally `add` makes each with `upscaler` along with
	its frame, and the segments hold those. With `defer` they are made after the last frame, and
	the segments hold the working size. state.json's "output" says which folder holds the
	finished frames and how many there are, for whoever is collecting them. '''

	def __init__(self, output, signature, restart=False, upscale=None, defer=False):
		self.path = pathlib.Path(str(output) + ".work")
		self.frames_dir = self.path / "frames"
		self.upscaled_dir = self.path / "upscaled"
		self.segments_dir = self.path / "segments"
		self.state_file = self.path / "state.json"
		if restart and self.path.exists():
			shutil.rmtree(self.path)
		self.frames_dir.mkdir(parents=True, exist_ok=True)
		self.segments_dir.mkdir(exist_ok=True)
		self.upscale, self.defer, self.upscaler = upscale, defer, None
		self.working_size = not upscale   # whether the finished frames are the working-size ones
		self.segments_of = None if defer else upscale
		self.done = self.upscaled = 0
		self.segments = []   # closed segments, as {"start": first frame, "count": frames}
		if self.state_file.exists():
			state = json.loads(self.state_file.read_text())
			if state.get("signature") != signature:
				raise RuntimeError(
					f"{self.path} holds frames from a run with different settings "
					f"({state.get('signature')} vs {signature}). Use restart to discard them, "
					"or choose another output name.")
			self.done = int(state.get("done", 0))
			if state.get("segments_of") == self.segments_of:
				self.segments = state.get("segments", [])
			if state.get("upscale") == upscale:
				self.upscaled = min(state.get("upscaled", 0), self.done)
		if not self.upscaled and self.upscaled_dir.exists():
			shutil.rmtree(self.upscaled_dir)
		self.signature = signature
		closed = {self.segment_path(s["start"]) for s in self.segments}
		for path in self.segments_dir.glob("*.mp4"):
			if path not in closed:
				path.unlink()
		if self.state_file.exists():
			self.commit(self.done)

	def frame_path(self, index):
		return self.frames_dir / f"{index:07d}.png"

	def _save(self, path, frame):
		cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])

	def _load(self, path):
		image = cv2.imread(str(path), cv2.IMREAD_COLOR)
		if image is None:
			raise FileNotFoundError(path)
		return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

	def save(self, index, frame):
		self._save(self.frame_path(index), frame)

	def load(self, index):
		return self._load(self.frame_path(index))

	def upscaled_path(self, index):
		return self.upscaled_dir / f"{index:07d}.png"

	def load_upscaled(self, index):
		return self._load(self.upscaled_path(index))

	def add(self, index, frame):
		''' save a frame, and its upscaled version if there is an `upscaler`; returns the one that
		goes into the video. '''
		self.save(index, frame)
		return self.enlarge(index, frame) if self.upscaler else frame

	def enlarge(self, index, frame):
		large = self.upscaler(frame)
		self.upscaled_dir.mkdir(exist_ok=True)
		self._save(self.upscaled_path(index), large)
		return large

	def commit_added(self, done):
		''' commit frames saved with `add`. '''
		self.commit(done, upscaled=done if self.upscaler else None)

	def catch_up(self):
		''' upscale the finished frames that have not been yet, yielding after each. '''
		for index in range(self.upscaled, self.done):
			self.enlarge(index, self.load(index))
			self.commit(self.done, upscaled=index + 1)
			yield index

	def commit(self, done, upscaled=None):
		self.done = done
		self.upscaled = self.upscaled if upscaled is None else upscaled
		output = {"folder": "frames", "done": done} if self.working_size else {"folder": "upscaled", "done": self.upscaled}
		tmp = self.state_file.with_suffix(".tmp")
		tmp.write_text(json.dumps({"signature": self.signature, "done": done, "segments": self.segments,
			"segments_of": self.segments_of, "upscale": self.upscale, "upscaled": self.upscaled, "output": output}))
		tmp.replace(self.state_file)

	def segment_path(self, start):
		return self.segments_dir / f"{start:07d}.mp4"

	def segment(self, fps):
		''' a Segment for the frames this run adds from `done` on: write each frame to it once
		it is committed, and close it however the run ends. '''
		return Segment(self, fps)

	def segment_files(self, fps):
		''' the segments that together hold frames 0..done, in order. Frames no closed segment
		holds (from a run that was killed, or from before segments) are encoded first. '''
		def fill(start, end):
			encoder = Encoder(self.segment_path(start), fps)
			for index in range(start, end):
				encoder.write(self.load(index) if self.segments_of is None else self.load_upscaled(index))
			return {"start": start, "count": encoder.close()}

		cursor, segments = 0, []
		for s in sorted(self.segments, key=lambda s: s["start"]):
			if s["start"] > cursor:
				segments.append(fill(cursor, s["start"]))
			segments.append(s)
			cursor = s["start"] + s["count"]
		if cursor < self.done:
			segments.append(fill(cursor, self.done))
		if segments != self.segments:
			self.segments = segments
			self.commit(self.done)
		return [self.segment_path(s["start"]) for s in segments]

	def save_pickle(self, name, value):
		tmp = self.path / f".{name}.tmp"
		tmp.write_bytes(pickle.dumps(value))
		tmp.replace(self.path / name)

	def load_pickle(self, name):
		path = self.path / name
		return pickle.loads(path.read_bytes()) if path.exists() else None

	def frames(self):
		for index in range(self.done):
			yield self.load(index)

	def save_image(self, name, frame):
		cv2.imwrite(str(self.path / name), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

	def load_image(self, name):
		image = cv2.imread(str(self.path / name), cv2.IMREAD_COLOR)
		return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class Segment(Encoder):
	''' an Encoder whose file `close` records in its Workdir. '''

	def __init__(self, work, fps):
		super().__init__(work.segment_path(work.done), fps)
		self.work, self.start = work, work.done

	def close(self):
		try:
			count = super().close()
		except RuntimeError:
			count = 0   # left unrecorded: its frames are encoded again from the images
		if count:
			self.work.segments.append({"start": self.start, "count": count})
			self.work.commit(self.work.done)
		return count


def download(url, folder=".", max_height=1080):
	''' fetch a video (YouTube or anything else yt-dlp supports) as mp4 into `folder`, once;
	returns its path. Needs `pip install yt-dlp`. '''
	import yt_dlp
	options = {
		"format": f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/b[height<={max_height}][ext=mp4]/b",
		"merge_output_format": "mp4",
		"outtmpl": str(pathlib.Path(folder) / "%(title).80B [%(id)s].%(ext)s"),
		"noplaylist": True,
		"quiet": True,
		"noprogress": True,
	}
	with yt_dlp.YoutubeDL(options) as ydl:
		info = ydl.extract_info(url, download=True)
		return str(pathlib.Path(ydl.prepare_filename(info)).with_suffix(".mp4"))
