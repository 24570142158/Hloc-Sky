"""Measure map initialization and consecutive-frame tracking on the reference video."""

import argparse
from pathlib import Path
import pickle
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import pycolmap

from hloc_tracking import track_frame
from run_hloc import CACHE, ROOT


def measure_segment(video, start, cluster, model, frame_count):
    video.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, image = video.read()
    if not ok:
        raise ValueError(f'Unable to decode frame {start}.')
    previous = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    result = cluster['PnP_ret']
    mask = np.asarray(result['inlier_mask']).ravel()
    ids = np.asarray(cluster['points3D_ids'])[mask]
    landmarks = np.array([model.points3D[int(index)].xyz for index in ids])
    pixels = np.asarray(cluster['keypoints_query'])[mask]
    camera = result['camera']
    projected = camera.img_from_cam(result['cam_from_world'] * landmarks)
    residuals = np.linalg.norm(projected - pixels, axis=1)
    used_pixels = set()
    used_landmarks = set()
    chosen = []
    for i in np.argsort(residuals):
        if not residuals[i] <= 4.0:
            break
        pixel, landmark = tuple(pixels[i]), ids[i]
        if pixel not in used_pixels and landmark not in used_landmarks:
            used_pixels.add(pixel)
            used_landmarks.add(landmark)
            chosen.append(i)
    landmarks = landmarks[chosen]
    pixels = (pixels[chosen] - 0.5).astype(np.float32)
    initial = len(pixels)
    timings = []
    decode_timings = []
    for _ in range(frame_count):
        if len(pixels) < 30:
            break
        began = perf_counter()
        ok, image = video.read()
        if not ok:
            raise ValueError(f'Not enough video frames after frame {start}.')
        decoded = perf_counter()
        current = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        tracked = track_frame(previous, current, pixels, landmarks, camera)
        if tracked is None:
            break
        elapsed = perf_counter() - decoded
        timings.append(elapsed * 1000)
        decode_timings.append((decoded - began) * 1000)
        pixels, landmarks, _ = tracked
        previous = current
    print(f'frame {start}: {len(timings)}/{frame_count} tracked, {initial} initial and {len(pixels)} final landmarks', flush=True)
    return timings, decode_timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, default=ROOT / 'video_frames' / '1.mp4')
    parser.add_argument('--starts', type=int, nargs='+', default=[150, 1500, 3000])
    parser.add_argument('--frames', type=int, default=90)
    args = parser.parse_args()
    if args.frames < 1 or min(args.starts) < 0:
        parser.error('Frame counts must be positive and starting frames nonnegative.')
    cv2.setNumThreads(4)
    video = cv2.VideoCapture(str(args.video))
    if not video.isOpened():
        parser.error(f'Cannot open {args.video}.')
    source_fps = video.get(cv2.CAP_PROP_FPS)
    # The seed-frame inputs live only for this run; TemporaryDirectory removes
    # them on both normal returns and exceptions.  HLoc run outputs under
    # .hloc-cache/runs keep their own lifecycle and are not touched here.
    with TemporaryDirectory(prefix='tracking-benchmark-', dir=CACHE) as inputs_dir:
        inputs = Path(inputs_dir)
        for start in args.starts:
            video.set(cv2.CAP_PROP_POS_FRAMES, start)
            ok, frame = video.read()
            if not ok or not cv2.imwrite(str(inputs / f'frame_{start:06}.png'), frame):
                raise ValueError(f'Unable to extract frame {start}.')

        began = perf_counter()
        process = subprocess.run(
            [sys.executable, '-u', str(ROOT / 'run_hloc.py'), '--query-dir', str(inputs)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if process.returncode:
            raise RuntimeError(process.stdout)
        match = re.search(r'^Localized \d+/\d+\. Poses: (.+)$', process.stdout, re.MULTILINE)
        if match is None:
            raise RuntimeError(process.stdout)
        logs_path = Path(match[1].strip() + '_logs.pkl')
        print(f'HLoc cold batch: {perf_counter() - began:.2f}s for {len(args.starts)} seeds; video {source_fps:g} fps', flush=True)
        with logs_path.open('rb') as stream:
            logs = pickle.load(stream)['loc']
        model = pycolmap.Reconstruction(CACHE / 'reference' / 'model')
        timings = []
        decode = []
        for start in args.starts:
            entry = logs[f'query/frame_{start:06}.png']
            cluster_id = entry['best_cluster']
            if cluster_id is None:
                print(f'frame {start}: HLoc initialization failed', flush=True)
                continue
            elapsed, read = measure_segment(video, start, entry['log_clusters'][cluster_id], model, args.frames)
            timings.extend(elapsed)
            decode.extend(read)
        video.release()
        if not timings:
            raise SystemExit('No frames tracked.')
        tracking = np.array(timings)
        total = tracking + decode
        for name, values in [('tracking', tracking), ('decode + tracking', total)]:
            print(f'{name}: p50={np.median(values):.2f} ms, p95={np.percentile(values, 95):.2f} ms, throughput={1000 / np.mean(values):.1f} fps')
        print(f'Tracked frames: {len(timings)}/{args.frames * len(args.starts)}')


if __name__ == '__main__':
    main()
