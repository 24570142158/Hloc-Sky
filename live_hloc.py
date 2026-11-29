"""In-memory HLoc localization and optical-flow updates for the live viewer."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Event, Lock
from time import monotonic

import cv2
import h5py
import numpy as np
import pycolmap

from hloc_source import use_project_hloc
from hloc_tracking import track_frame
from run_hloc import CACHE, COLMAP_ROOT

FUSED = COLMAP_ROOT / 'reconstruction_1_2_loop_dense' / 'fused.ply'
REFERENCE = CACHE / 'reference'


def load_display_cloud(path=FUSED, limit=95_000):
    with Path(path).open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('The selected file is not a PLY point cloud.')
        encoding = None
        count = None
        in_vertices = False
        properties = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError('Incomplete PLY header.')
            fields = line.split()
            if not fields or fields[0] in (b'comment', b'obj_info'):
                continue
            if fields[0] == b'format':
                encoding = fields[1].decode('ascii')
            elif fields[0] == b'element':
                in_vertices = fields[1] == b'vertex'
                if in_vertices:
                    count = int(fields[2])
                elif count is None and int(fields[2]) > 0:
                    raise ValueError('The vertex data must be the first nonempty PLY element.')
            elif fields[0] == b'property' and in_vertices:
                if fields[1] == b'list':
                    raise ValueError('List-valued vertex properties are not supported.')
                properties.append((fields[1].decode('ascii'), fields[2].decode('ascii')))
            elif fields[0] == b'end_header':
                break
        if count is None or count < 1:
            raise ValueError('The PLY file has no vertex points.')
        types = {
            'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
            'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
            'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
            'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
        }
        dtype = np.dtype([(name, types[kind]) for kind, name in properties])
        if not {'x', 'y', 'z'}.issubset(dtype.names or ()):
            raise ValueError('The PLY file must contain x, y, and z vertex properties.')
        if encoding == 'ascii':
            vertices = np.loadtxt(stream, dtype=dtype, max_rows=count, ndmin=1)
        elif encoding in ('binary_little_endian', 'binary_big_endian'):
            offset = stream.tell()
            if os.fstat(stream.fileno()).st_size - offset < count * dtype.itemsize:
                raise ValueError('Incomplete PLY vertex data.')
            byte_order = '<' if encoding == 'binary_little_endian' else '>'
            vertices = np.memmap(stream, dtype=dtype.newbyteorder(byte_order), mode='r',
                                 offset=offset, shape=(count,))
        else:
            raise ValueError(f'Unsupported PLY encoding: {encoding}')
        if len(vertices) != count:
            raise ValueError('Incomplete PLY vertex data.')
        rng = np.random.default_rng(0)
        sample = vertices[rng.choice(count, min(count, limit), replace=False)]
    xyz = np.column_stack([sample[name] for name in ('x', 'y', 'z')])
    colors = ('red', 'green', 'blue')
    if not set(colors).issubset(dtype.names):
        colors = ('r', 'g', 'b')
    if set(colors).issubset(dtype.names):
        rgb = np.column_stack([sample[name] for name in colors])
        rgb = np.nan_to_num(rgb, nan=0)
        if np.issubdtype(rgb.dtype, np.floating) and np.nanmax(rgb) <= 1.0:
            rgb = rgb * 255
    else:
        rgb = np.full((len(sample), 3), 180, dtype=np.uint8)
    finite = np.all(np.isfinite(xyz), axis=1)
    if not np.any(finite):
        raise ValueError('The PLY file has no finite point coordinates.')
    return xyz[finite], np.clip(rgb[finite], 0, 255).astype(np.uint8)


@dataclass
class Estimate:
    pose: object
    camera: object
    pixels: np.ndarray
    landmarks: np.ndarray

    def advance(self, previous, current):
        result = track_frame(previous, current, self.pixels, self.landmarks, self.camera)
        if result is None:
            return None
        pixels, landmarks, pose = result
        return Estimate(pose, self.camera, pixels, landmarks)


class Localizer:
    def __init__(self, reference=REFERENCE):
        self.reference = Path(reference)
        for path in (self.reference / 'model' / 'images.bin', self.reference / 'netvlad.h5', self.reference / 'superpoint.h5',
                     CACHE / 'torch' / 'hub' / 'netvlad' / 'VGG16-NetVLAD-Pitts30K.mat',
                     CACHE / 'torch' / 'hub' / 'checkpoints' / 'superpoint_lightglue_v0-1_arxiv.pth'):
            if not path.is_file():
                raise FileNotFoundError(path)
        import torch
        use_project_hloc()
        from hloc.extractors.netvlad import NetVLAD
        from hloc.extractors.superpoint import SuperPoint
        from lightglue import LightGlue

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.model = pycolmap.Reconstruction(self.reference / 'model')
        self.camera = next(iter(self.model.cameras.values()))
        self.images = {image.name: image for image in self.model.images.values()}
        self.netvlad = NetVLAD({}).eval().to(self.device)
        self.superpoint = SuperPoint({'nms_radius': 3, 'max_keypoints': 1536}).eval().to(self.device)
        self.lightglue = LightGlue(features='superpoint').eval().to(self.device)
        with h5py.File(self.reference / 'netvlad.h5', 'r') as store:
            self.names = list(store.keys())
            self.descriptors = self.tensor(np.stack([store[name]['global_descriptor'][()] for name in self.names]))
        self.centers = np.stack([self.images[name].projection_center() for name in self.names])

    def tensor(self, value):
        return self.torch.as_tensor(value, device=self.device, dtype=self.torch.float32)

    def locate(self, rgb, center=None, cancelled=None):
        if cancelled is not None and cancelled.is_set():
            return None
        with self.torch.inference_mode():
            return self._locate(rgb, center, cancelled)

    def _locate(self, rgb, center, cancelled):
        small = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
        descriptor = self.netvlad({'image': self.tensor(small).permute(2, 0, 1)[None] / 255})['global_descriptor'][0]
        scores = self.descriptors @ descriptor
        global_candidates = scores.topk(20).indices.cpu().tolist()
        nearby_candidates = []
        if center is not None:
            distances = np.sum((self.centers - center) ** 2, axis=1)
            nearest = np.argsort(distances)[:40]
            strongest = scores[nearest.tolist()].topk(5).indices.cpu().numpy()
            nearby_candidates = nearest[strongest].tolist()
        if cancelled is not None and cancelled.is_set():
            return None
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA)
        features = self.superpoint({'image': self.tensor(gray)[None, None] / 255})
        xy = (features['keypoints'][0][None] + 0.5) * self.tensor([1280 / 960, 720 / 540]) - 0.5
        query = {'keypoints': xy, 'descriptors': features['descriptors'][0].T[None],
                 'image_size': self.tensor([[1280, 720]])}
        xy = xy[0].cpu().numpy().astype(np.float64) + 0.5
        if len(xy) < 40:
            return None

        with h5py.File(self.reference / 'superpoint.h5', 'r') as store:
            matched_references = {}
            for candidates in (nearby_candidates, global_candidates):
                matches = {}
                for index, rank in enumerate(candidates, 1):
                    if cancelled is not None and cancelled.is_set():
                        return None
                    if rank not in matched_references:
                        matched_references[rank] = self.match_reference(store[self.names[rank]], self.images[self.names[rank]], query)
                    for key, score in matched_references[rank].items():
                        matches[key] = max(matches.get(key, 0.0), score)
                    if index in (1, 2, 5, 10, 20):
                        estimate = self.estimate(xy, matches)
                        if estimate is not None:
                            coverage = cv2.contourArea(cv2.convexHull(estimate.pixels))
                            if index >= 5 or (len(estimate.pixels) >= 120 and coverage >= 45_000):
                                return estimate
        return None

    def match_reference(self, ref, image, query):
        reference = {'keypoints': self.tensor(ref['keypoints'][()])[None],
                     'descriptors': self.tensor(ref['descriptors'][()].T)[None],
                     'image_size': self.tensor(ref['image_size'][()])[None]}
        pred = self.lightglue({'image0': query, 'image1': reference})
        matches = {}
        for (pixel, feature), score in zip(pred['matches'][0].cpu().numpy(), pred['scores'][0].cpu().numpy()):
            point = image.point2D(int(feature))
            if point.has_point3D():
                key = (int(pixel), point.point3D_id)
                matches[key] = max(matches.get(key, 0.0), float(score))
        return matches

    def estimate(self, xy, matches):
        if len(matches) < 40:
            return None
        ordered = sorted(matches, key=matches.get, reverse=True)
        pixels, ids = map(np.array, zip(*ordered))
        points = np.array([self.model.points3D[int(point)].xyz for point in ids])
        camera = pycolmap.Camera(self.camera.todict())
        result = pycolmap.estimate_and_refine_absolute_pose(
            xy[pixels], points, camera,
            estimation_options={'ransac': {'max_error': 8.0, 'max_num_trials': 1000}},
            refinement_options={'refine_focal_length': True},
        )
        if result is None or not 0.8 <= camera.params[0] / self.camera.params[0] <= 1.2:
            return None
        pose = result['cam_from_world']
        in_camera = pose * points
        errors = np.linalg.norm(camera.img_from_cam(in_camera) - xy[pixels], axis=1)
        errors[(in_camera[:, 2] <= 0) | ~np.asarray(result['inlier_mask']).ravel()] = np.inf
        keep_pixels, keep_ids, keep = set(), set(), []
        for row in np.argsort(errors):
            if not errors[row] <= 4.0:
                break
            pixel, point = pixels[row], ids[row]
            if pixel not in keep_pixels and point not in keep_ids:
                keep_pixels.add(pixel)
                keep_ids.add(point)
                keep.append(row)
        if len(keep) < 40:
            return None
        matched_xy = xy[pixels[keep]]
        if np.median(errors[keep]) > 2.5 or cv2.contourArea(cv2.convexHull(matched_xy.astype(np.float32))) < 6000:
            return None
        return Estimate(pose, camera, (matched_xy - 0.5).astype(np.float32), points[keep])


class TrackingSession:
    """A single background map match in flight, with flow replay to the current frame."""

    def __init__(self, executor: ThreadPoolExecutor):
        self.executor = executor
        self.pending = None
        self.cancelled = None
        self.replay = None
        self.history = deque(maxlen=56)
        self.history_lock = Lock()
        self.sequence = 0
        self.active = None
        self.previous = None
        self.last_pose = None
        self.last_attempt = -np.inf

    def update(self, frame, localizer):
        self.sequence += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
        with self.history_lock:
            self.history.append((self.sequence, gray))
        if self.active is not None:
            # Keep an in-flight map match alive when one optical-flow update
            # fails.  Its result can still be replayed through the buffered
            # frames and recover the track at the current image.
            advanced = self.active.advance(self.previous, gray)
            self.active = advanced

        if self.pending is not None and self.pending.done():
            pending, cancelled = self.pending, self.cancelled
            self.pending = None
            self.cancelled = None
            if not cancelled.is_set():
                self.replay = pending.result()
        if self.replay is not None:
            self.advance_match()

        now = monotonic()
        if self.active is not None:
            self.last_pose = self.active.pose
        point_count = len(self.active.pixels) if self.active is not None else 0
        if self.active is None:
            interval = 0.20
        elif point_count < 160:
            interval = 0.20
        elif point_count < 240:
            interval = 0.30
        else:
            interval = 0.40
        if self.pending is None and self.replay is None and now - self.last_attempt >= interval:
            self.last_attempt = now
            sequence = self.sequence
            center = self.last_pose.inverse().translation if self.active is None and self.last_pose is not None else None
            cancelled = self.cancelled = Event()
            self.pending = self.executor.submit(self.match_and_replay, localizer, frame, center, sequence, gray, cancelled)
        self.previous = gray
        return self.active

    def match_and_replay(self, localizer, frame, center, sequence, previous, cancelled):
        estimate = localizer.locate(frame, center, cancelled)
        while estimate is not None and not cancelled.is_set():
            with self.history_lock:
                # 匹配结果属于请求帧；历史断开后不能把它当作当前帧的位姿。
                if not self.history or sequence < self.history[0][0]:
                    return None
                remaining = [(number, image) for number, image in self.history if number > sequence]
            if not remaining:
                return sequence, estimate
            for sequence, current in remaining:
                if cancelled.is_set():
                    return None
                estimate = estimate.advance(previous, current)
                if estimate is None:
                    return None
                previous = current
        return None

    def advance_match(self):
        sequence, estimate = self.replay
        self.replay = None
        oldest = self.history[0][0]
        if sequence < oldest:
            return
        # The worker catches up with the buffered frames. Finish the short
        # gap between its last frame and the one currently on screen.
        deadline = monotonic() + 0.008
        while sequence < self.sequence:
            previous = self.history[sequence - oldest][1]
            current = self.history[sequence - oldest + 1][1]
            estimate = estimate.advance(previous, current)
            if estimate is None:
                return
            sequence += 1
            if sequence < self.sequence and monotonic() >= deadline:
                self.replay = sequence, estimate
                return
        # A refresh is useful precisely when optical flow has lost landmarks.
        # Require a valid, well-spread estimate, but allow it to contain fewer
        # points than the stale track so that it can replenish the set later.
        minimum = 40 if self.active is None else max(40, int(0.40 * len(self.active.pixels)))
        if len(estimate.pixels) >= minimum:
            self.active = estimate

    def cancel_match(self):
        if self.cancelled is not None:
            self.cancelled.set()
            self.pending.cancel()
        self.replay = None
        self.last_attempt = -np.inf

    def pause(self):
        self.cancel_match()
        self.active = None
        self.previous = None
        with self.history_lock:
            self.history.clear()
