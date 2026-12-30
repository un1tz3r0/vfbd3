"""
Bits shared by both engines: device/dtype selection, stopping cleanly on an interrupt, and
the final encode step.
"""

import gc
import signal
import threading

from tqdm import tqdm

from . import video


def cuda_vram_gb():
	import torch
	if not torch.cuda.is_available():
		return 0.0
	return torch.cuda.get_device_properties(0).total_memory / 2**30


def pick_device():
	import torch
	return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(device):
	''' bfloat16 where the GPU supports it natively, float16 on older cards such as the T4
	(where bfloat16 is emulated and slow), float32 on CPU. '''
	import torch
	if not str(device).startswith("cuda"):
		return torch.float32
	try:
		native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
	except TypeError:
		native_bf16 = torch.cuda.is_bf16_supported()
	return torch.bfloat16 if native_bf16 else torch.float16


def free_memory():
	import torch
	gc.collect()
	if torch.cuda.is_available():
		torch.cuda.empty_cache()


def apply_preset(cfg, presets, defaults):
	''' fill the config fields left at None from the `fast` preset, then from `defaults`.
	A preset's LoRA goes in front of the user's own. '''
	if cfg.fast and cfg.fast not in presets:
		raise ValueError(f"unknown fast preset {cfg.fast!r}; choices: {', '.join(sorted(presets))}")
	preset = presets.get(cfg.fast, {})
	for key, value in {**defaults, **preset}.items():
		if hasattr(cfg, key) and getattr(cfg, key) is None:
			setattr(cfg, key, value)
	cfg.lora = [*([preset["lora"]] if "lora" in preset else []), *cfg.lora]


def load_loras(pipe, specs):
	''' each spec is "repo_or_path[:weight_file][@scale]". '''
	names, scales = [], []
	for i, spec in enumerate(specs or []):
		spec, _, scale = spec.partition("@")
		repo, _, weight_name = spec.partition(":")
		name = f"lora{i}"
		pipe.load_lora_weights(repo, weight_name=weight_name or None, adapter_name=name)
		names.append(name)
		scales.append(float(scale) if scale else 1.0)
	if names:
		pipe.set_adapters(names, scales)


class Interrupts:
	''' Ctrl-C, or Colab's "interrupt execution", as a request to stop cleanly. The first one
	sets `requested`, which the engines check between frames (or windows); the second raises
	KeyboardInterrupt, dropping the frame in progress. After `finishing()` they only print a
	note, so the video is written out whole. Signals arrive in the main thread only; elsewhere
	this does nothing. '''

	def __init__(self, unit="frame"):
		self.unit, self.count, self.closing, self.installed = unit, 0, False, False

	@property
	def requested(self):
		return self.count > 0

	def finishing(self):
		self.closing = True

	def _handle(self, signum, frame):
		self.count += 1
		if self.closing:
			print("\nwriting the video; one moment", flush=True)
		elif self.count == 1:
			print(f"\nstopping after this {self.unit}; interrupt again to stop now", flush=True)
		else:
			raise KeyboardInterrupt

	def __enter__(self):
		if threading.current_thread() is threading.main_thread():
			# None: a handler not set from Python; put Python's default back afterwards
			self.previous = signal.getsignal(signal.SIGINT) or signal.default_int_handler
			signal.signal(signal.SIGINT, self._handle)
			self.installed = True
		return self

	def __exit__(self, *exc):
		if self.installed:
			signal.signal(signal.SIGINT, self.previous)


def workdir(output, signature, cfg):
	''' the Workdir for a run with `cfg`. '''
	label = f"{cfg.upscale} {cfg.upscale_model or 'default'}" if cfg.upscale else None
	return video.Workdir(output, signature, restart=cfg.restart, upscale=label, defer=cfg.defer_upscale)


def load_upscaler(work, cfg):
	from .upscale import Upscaler
	upscaler = Upscaler(cfg.upscale_model) if cfg.upscale_model else Upscaler()
	work.upscaler = lambda frame: upscaler(frame, short_side=cfg.upscale)


def upscale_as_we_go(work, cfg):
	''' unless it is deferred, load the upscaler `work.add` uses, and upscale what an earlier run
	left at working size. '''
	if cfg.upscale and not cfg.defer_upscale:
		load_upscaler(work, cfg)
		for _ in work.catch_up():
			pass


def finish(work, output, fps, cfg, audio_from=None, crf=video.CRF, complete=True):
	''' write `output` from the work directory: its segments joined as they are or, for a
	`complete` run with deferred upscaling, every frame upscaled and encoded again. A run with
	deferred upscaling that stopped early is written at working size. '''
	deferred, audio_start = cfg.upscale and cfg.defer_upscale, cfg.start
	if not work.done:
		print("no frames finished; nothing written")
		return None
	if deferred and complete:
		load_upscaler(work, cfg)
		for _ in tqdm(work.catch_up(), total=work.done, initial=work.upscaled, unit="frame", desc="upscaling"):
			pass
		frames = (work.load_upscaled(i) for i in range(work.done))
		count = video.write_video(output, frames, fps, audio_from=audio_from, audio_start=audio_start, crf=crf)
	else:
		if deferred:
			work.working_size = True
			work.commit(work.done)
		video.concat(work.segment_files(fps), output, audio_from=audio_from, audio_start=audio_start)
		count = work.done
	print(f"wrote {count} frames to {output}")
	if not complete:
		print(f"stopped early{' (written at working size; upscaled once complete)' if deferred else ''}: "
			"run again with the same settings to continue")
	return output
