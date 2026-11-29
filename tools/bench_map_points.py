"""Measure verified map correspondences on independently localized video frames."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import perf_counter, sleep

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_hloc import Localizer, TrackingSession
from run_hloc import map_reference, ready_reference


def read_rgb(cap):
    ok, bgr = cap.read()
    if not ok:
        raise ValueError('Video frame unavailable')
    return cv2.cvtColor(cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def replay(cap, engine, count):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps > 0:
        raise ValueError('Video FPS unavailable')
    points = []
    first = lost_at = None
    recovered_ms = []
    with ThreadPoolExecutor(1) as executor:
        session = TrackingSession(executor)
        start = perf_counter()
        try:
            for i in range(count):
                frame = read_rgb(cap)
                sleep(max(0, start + i / fps - perf_counter()))
                est = session.update(frame, engine)
                now = perf_counter()
                if est is not None:
                    if first is None:
                        first = now
                    if lost_at is not None:
                        recovered_ms.append(round((now - lost_at) * 1000))
                        lost_at = None
                elif first is not None and lost_at is None:
                    lost_at = now
                points.append(len(est.pixels) if est is not None else 0)
        finally:
            session.pause()
    cold = None if first is None else round((first - start) * 1000)
    tail = None if lost_at is None else round((now - lost_at) * 1000)
    print(f'first_fix_ms={cold} recovered_ms={recovered_ms} unrecovered_tail_ms={tail}')
    print(f'tracked={np.count_nonzero(points)}/{count} '
          f'median_points_including_misses={np.median(points):g} peak={max(points)} '
          f'elapsed_s={perf_counter()-start:.2f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ply', required=True, type=Path)
    parser.add_argument('--video', required=True)
    parser.add_argument('--frames', nargs='+', type=int, default=[0, 150, 300, 450, 600])
    parser.add_argument('--replay', type=int, metavar='N', help='Instead track the first N frames at video FPS')
    args = parser.parse_args()
    if args.replay is not None and args.replay < 1:
        parser.error('--replay must be positive')
    cv2.setNumThreads(4)
    reference = ready_reference(map_reference(args.ply)[1])
    if reference is None:
        parser.error('No ready map-bound reference cache for this PLY')
    engine = Localizer(reference)
    print('device:', engine.device, 'profile:', 'dense' if engine.dense else 'baseline', flush=True)
    cap = cv2.VideoCapture(args.video)
    try:
        if args.replay:
            replay(cap, engine, args.replay)
            return
        for i in args.frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            rgb = read_rgb(cap)
            start = perf_counter()
            est = engine.locate(rgb)
            elapsed = perf_counter() - start
            error = None if est is None else np.linalg.norm(est.camera.img_from_cam(est.pose * est.landmarks) - (est.pixels + .5), axis=1)
            print(f'frame={i} points={0 if est is None else len(est.pixels)} seconds={elapsed:.3f} '
                  f'median_px={np.median(error) if error is not None else float("nan"):.3f}', flush=True)
    finally:
        cap.release()


if __name__ == '__main__':
    main()
