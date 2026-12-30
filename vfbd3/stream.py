"""
A video that arrives frame by frame: a folder that some other process is still filling, which
the engines read in place of a video file. scripts/sfc_bridge.py fills one on a rented node from
frames decoded on the user's machine.

	source.json   written first, by the sender: {"probe": ffprobe's JSON, "run": id, "keep": bool, "suffix": ".jpg"}
	request.json  the engine's answer: which frames it wants, at what size (see `request`)
	0000000.jpg   the frames, from 0 without gaps, each renamed into place once whole
	end           the number of frames, once all are there
	read          how many the engine has read
	waiting       exists while the engine waits for a frame

The audio stays with the sender. Unless `keep` is set, the sender's side deletes frames that
have been used, and a later run is sent all of them again.
"""

import json
import pathlib
import time

import cv2

POLL = 0.02


def is_stream(path):
	return (pathlib.Path(path) / "source.json").is_file()


def replace_text(path, text):
	''' write a small file so that a reader sees the old text or the new, never a part. '''
	tmp = path.with_name(f".{path.name}.tmp")
	tmp.write_text(text)
	tmp.replace(path)


class FrameFolder:
	def __init__(self, path):
		self.path = pathlib.Path(path)
		self.source = json.loads((self.path / "source.json").read_text())

	def frame_path(self, index):
		return self.path / f"{index:07d}{self.source['suffix']}"

	def request(self, size, fps, start, duration, rate, total):
		''' ask for the frames as `video.read_frames` would give them: `size` (w, h), resampled to
		`fps` unless None, from `start` for `duration` seconds. `rate` is the frame rate of the
		output and `total` the expected number of frames. Frames kept from an earlier run are used
		again if it asked for the same ones, and deleted if not. '''
		wanted = {"size": list(size), "fps": fps, "start": start, "duration": duration, "rate": rate}
		try:
			before = json.loads((self.path / "request.json").read_text())
		except (OSError, ValueError):
			before = {}
		if not self.source.get("keep") or any(before.get(k) != v for k, v in wanted.items()):
			(self.path / "end").unlink(missing_ok=True)
			for path in self.path.glob("[0-9]*"):
				path.unlink()
		(self.path / "waiting").unlink(missing_ok=True)
		replace_text(self.path / "read", "0")
		replace_text(self.path / "request.json", json.dumps({**wanted, "total": total, "run": self.source["run"]}))

	def count(self):
		''' the number of frames, or None while that is not known. '''
		try:
			return int((self.path / "end").read_text())
		except (OSError, ValueError):
			return None

	def frames(self, size, stop=None):
		''' yield the frames as RGB, waiting for those still to come; ends early once `stop()` is true. '''
		index, waiting = 0, self.path / "waiting"
		while True:
			path = self.frame_path(index)
			while not path.exists():
				if (count := self.count()) is not None and index >= count or stop and stop():
					waiting.unlink(missing_ok=True)
					return
				if not waiting.exists():
					waiting.touch()
				time.sleep(POLL)
			waiting.unlink(missing_ok=True)
			image = cv2.imread(str(path), cv2.IMREAD_COLOR)
			if image is None or image.shape[:2] != (size[1], size[0]):
				raise ValueError(f"{path} is not a {size[0]}x{size[1]} image")
			index += 1
			replace_text(self.path / "read", str(index))
			yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
