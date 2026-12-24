"""
Dense optical flow and motion compensation.

One convention throughout: flow(a, b)[y, x] = (dx, dy) such that a[y, x] ~ b[y + dy, x + dx].
To carry the previous output forward onto the current frame we therefore estimate
flow(current_input, previous_input) and sample the previous output at the displaced
positions (`warp`).
"""

import cv2
import numpy as np


def _gray(frame):
	return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)


class DISFlow:
	''' cv2 DIS optical flow: CPU, fast, decent quality. '''

	def __init__(self, preset="medium"):
		presets = {
			"ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
			"fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
			"medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
		}
		self.dis = cv2.DISOpticalFlow_create(presets[preset])

	def __call__(self, a, b):
		return self.dis.calc(_gray(a), _gray(b), None).astype(np.float32)


class FarnebackFlow:
	def __call__(self, a, b):
		return cv2.calcOpticalFlowFarneback(_gray(a), _gray(b), None, 0.5, 3, 15, 3, 5, 1.2, 0).astype(np.float32)


class RAFTFlow:
	''' torchvision RAFT (GPU if available). '''

	def __init__(self, small=False, device=None):
		import torch
		from torchvision.models.optical_flow import raft_large, raft_small, Raft_Large_Weights, Raft_Small_Weights
		self.torch = torch
		self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
		if small:
			self.model = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False)
		else:
			self.model = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False)
		self.model = self.model.to(self.device).eval()

	def _prep(self, frame, size):
		torch = self.torch
		t = torch.from_numpy(frame).to(self.device).permute(2, 0, 1)[None].float() / 127.5 - 1.0
		return torch.nn.functional.interpolate(t, size=size, mode="bilinear", align_corners=False)

	def __call__(self, a, b):
		h, w = a.shape[:2]
		# RAFT needs dimensions divisible by 8
		H, W = max(128, -(-h // 8) * 8), max(128, -(-w // 8) * 8)
		with self.torch.no_grad():
			flow = self.model(self._prep(a, (H, W)), self._prep(b, (H, W)))[-1][0]
		flow = flow.permute(1, 2, 0).float().cpu().numpy()
		flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
		flow[..., 0] *= w / W
		flow[..., 1] *= h / H
		return flow


ESTIMATORS = {
	"dis": lambda: DISFlow(),
	"farneback": lambda: FarnebackFlow(),
	"raft": lambda: RAFTFlow(small=False),
	"raft_small": lambda: RAFTFlow(small=True),
}


def create_estimator(name):
	if name not in ESTIMATORS:
		raise ValueError(f"unknown motion estimator {name!r}; choices: {', '.join(sorted(ESTIMATORS))}")
	return ESTIMATORS[name]()


def stretch(depth):
	''' a depth map stretched to its own range, 0..1 float32: per-frame depth from monocular
	models is only known up to scale and offset, which this cancels. '''
	return cv2.normalize(depth.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)


def depth_image(depth):
	''' `stretch`ed depth as an RGB uint8 image, for the flow estimators. '''
	return np.repeat((stretch(depth) * 255).astype(np.uint8)[..., None], 3, axis=2)


def guided_filter(guide, src, radius, eps):
	''' He et al.'s guided filter: within each (2 radius + 1)^2 window, `src` (h, w, c) is
	fitted as a * guide + b. Where the single-channel `guide` is flat (variance << eps) that
	is a plain local average; across its edges `src` keeps the step. '''
	box = lambda x: cv2.boxFilter(x, -1, (2 * radius + 1,) * 2)
	g = guide.astype(np.float32)[..., None]
	mean_g, mean_s = box(g[..., 0])[..., None], box(src)
	var_g = box(g[..., 0] * g[..., 0])[..., None] - mean_g * mean_g
	a = (box(g * src) - mean_g * mean_s) / (var_g + eps)
	b = mean_s - a * mean_g
	return (box(a) * g + box(b)).astype(np.float32)


class DepthAwareFlow:
	''' wraps a flow estimator `estimate(a, b)` with depth from `depth.predict` (control.DepthControl).

	`on_depth` estimates the flow between the two frames' depth maps instead of the
	frames: smooth within surfaces and sharp at their outlines, but blind to motion along a
	surface of even depth (a pan across a wall). `radius` > 0 then smooths the flow with a
	guided filter steered by `a`'s depth (the grid the flow lives on), averaging vectors
	within a surface but not across a depth edge; `eps` is the depth variance (depth stretched
	to 0..1) below which a window counts as one surface. '''

	def __init__(self, estimate, depth, on_depth=False, radius=0, eps=1e-3):
		self.estimate, self.depth = estimate, depth
		self.on_depth, self.radius, self.eps = on_depth, radius, eps

	def __call__(self, a, b):
		da, db = self.depth.predict([a, b])
		flow = self.estimate(depth_image(da), depth_image(db)) if self.on_depth else self.estimate(a, b)
		return guided_filter(stretch(da), flow, self.radius, self.eps) if self.radius > 0 else flow


def warp(image, flow, border=cv2.BORDER_REPLICATE):
	''' sample `image` at positions displaced by `flow`: out[y, x] = image[y + dy, x + dx]. '''
	h, w = flow.shape[:2]
	xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
	return cv2.remap(image, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=border)


def occlusion_mask(flow_ab, flow_ba, thresh=1.5):
	''' 1.0 where a pixel of `a` has no consistent match in `b` (forward/backward round trip
	fails). Tolerance grows with flow magnitude (Sundaram et al.) so fast motion alone is not
	flagged; `thresh` is the constant error floor in pixels. '''
	err2, tolerance2 = _round_trip(flow_ab, flow_ba, thresh)
	return (err2 > tolerance2).astype(np.float32)


def _round_trip(flow_ab, flow_ba, thresh):
	''' squared forward/backward round-trip error per pixel of `a`, and its tolerance. '''
	back = warp(flow_ba, flow_ab)
	diff = flow_ab + back
	err2 = (diff * diff).sum(axis=2)
	mag2 = (flow_ab * flow_ab).sum(axis=2) + (back * back).sum(axis=2)
	return err2, 0.01 * mag2 + thresh * thresh


def correspondence(estimate, a, b, thresh=1.5):
	''' where each pixel of `a` is found in `b`, as an (h, w, 2) field of x, y positions in `b`
	(pixel centres at i + 0.5), and how sure that is: 0..1, falling off as the forward/backward
	round trip misses by more than the tolerance `occlusion_mask` uses. '''
	flow_ab, flow_ba = estimate(a, b), estimate(b, a)
	err2, tolerance2 = _round_trip(flow_ab, flow_ba, thresh)
	h, w = flow_ab.shape[:2]
	xx, yy = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
	return flow_ab + np.stack([xx, yy], -1), np.exp(-err2 / tolerance2).astype(np.float32)


def flow_to_image(flow):
	''' direction -> hue, magnitude -> brightness. '''
	hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
	mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
	hsv[..., 0] = ang * 180 / np.pi / 2
	hsv[..., 1] = 255
	hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
	return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def remap_flow(backward, forward, correspondence, confidence, iterations=4):
	''' backward flow for an image whose pixel q shows what the input showed at
	correspondence(q) (positions with pixel centres at i + 0.5, as `correspondence` returns
	them): q moves by forward(correspondence(q)), blended with forward(q) where `confidence`
	is low, and the forward displacement is inverted by fixed-point iteration
	(b(p) = -d(p + b(p))). '''
	h, w = forward.shape[:2]
	corr = cv2.resize(correspondence.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) - 0.5
	conf = cv2.resize(confidence.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
	moved = cv2.remap(forward, corr[..., 0], corr[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
	displacement = forward + (moved - forward) * conf
	flow = -displacement
	for _ in range(iterations):
		flow = -warp(displacement, flow)
	return flow.astype(np.float32)


class MotionCompensator:
	''' Carries an image aligned with the previous input frame onto the current one.

	`alpha` blends each flow field with the previous one (temporal smoothing), `sigma` blurs
	it spatially. With `occlusion`, also returns a mask of pixels the previous frame cannot
	explain (newly revealed areas), so the caller can fill those from somewhere else. '''

	def __init__(self, estimator="dis", alpha=0.0, sigma=0.0, occlusion=False):
		self.estimate = create_estimator(estimator) if isinstance(estimator, str) else estimator
		self.alpha = alpha
		self.sigma = sigma
		self.occlusion = occlusion
		self.flow = None

	def _smooth(self, flow):
		return cv2.GaussianBlur(flow, (0, 0), self.sigma) if self.sigma > 0 else flow

	def __call__(self, prev_input, cur_input, prev_image, remap=None):
		''' returns (prev_image warped onto cur_input, occlusion mask or None).

		`remap` = (correspondence, confidence): where each pixel of `prev_image` came from in
		`prev_input` (an (h, w, 2) position field) and how sure that is (0..1). The image is then
		moved the way its source moved in the input, instead of by the input's motion at its
		own position, which matters when the image's shapes differ from the input's. '''
		flow = self._smooth(self.estimate(cur_input, prev_input))
		forward = None
		if self.occlusion or remap is not None:
			forward = self._smooth(self.estimate(prev_input, cur_input))
		occ = occlusion_mask(flow, forward) if self.occlusion else None
		if self.alpha > 0 and self.flow is not None and self.flow.shape == flow.shape:
			keep = self.alpha if occ is None else self.alpha * (1.0 - occ)[..., None]
			flow = self.flow * keep + flow * (1.0 - keep)
		self.flow = flow
		if remap is not None:
			flow = remap_flow(flow, forward, *remap)
		self.output_flow = flow    # what the image was actually moved by
		return warp(prev_image, flow), occ


class NoiseField:
	''' Gaussian noise that travels with the picture, so the diffusion model is seeded with
	the same noise on the same surface from frame to frame instead of noise that is redrawn
	(flicker) or fixed to the screen (texture sticking).

	The field is kept at pixel resolution and moved by nearest-neighbour lookup, which copies
	samples without blending them. A source sample is handed to one destination only; every
	other destination, anything arriving from outside the frame and anything disoccluded gets
	fresh noise, so the field stays white. `latent()` sums `block` x `block` pixels into one
	unit-variance latent sample, which lets sub-latent motion shift the result gradually. '''

	def __init__(self, height, width, channels=4, block=8, seed=None):
		self.rng = np.random.default_rng(seed)
		self.block = block
		self.field = self.rng.standard_normal((height, width, channels), dtype=np.float32)

	def advance(self, flow, occluded=None):
		''' move the field along `flow` (same convention as `warp`). '''
		h, w, c = self.field.shape
		xx, yy = np.meshgrid(np.arange(w), np.arange(h))
		sx, sy = np.rint(xx + flow[..., 0]).astype(np.int64), np.rint(yy + flow[..., 1]).astype(np.int64)
		fresh = (sx < 0) | (sx >= w) | (sy < 0) | (sy >= h)
		if occluded is not None:
			fresh |= occluded > 0.5
		source = (sy.clip(0, h - 1) * w + sx.clip(0, w - 1)).ravel()
		wanted = np.flatnonzero(~fresh.ravel())
		fresh = np.ones(source.size, bool)
		fresh[wanted[np.unique(source[wanted], return_index=True)[1]]] = False
		moved = self.field.reshape(-1, c)[source]
		moved[fresh] = self.rng.standard_normal((int(fresh.sum()), c), dtype=np.float32)
		self.field = moved.reshape(h, w, c)

	def latent(self):
		''' (channels, height / block, width / block) float32, unit variance. '''
		h, w, c = self.field.shape
		b = self.block
		return (self.field.reshape(h // b, b, w // b, b, c).sum(axis=(1, 3)) / b).transpose(2, 0, 1)
