"""Phase B micro-benchmark: split the match segment into tensor conversion vs LightGlue inference.

Uses the production Localizer on one real query frame and five reference candidates,
timing exactly the operations match_reference performs.

Usage: conda run -n hloc-sky python -I tools/phase_b_micro.py
"""

import sys
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_hloc import Localizer, REFERENCE
from run_hloc import ROOT


def stats(values):
    values = np.asarray(values)
    return f'p50={np.median(values):.2f} p95={np.percentile(values, 95):.2f} mean={values.mean():.2f} n={len(values)}'


def main():
    localizer = Localizer()
    torch = localizer.torch

    def sync():
        if localizer.device == 'cuda':
            torch.cuda.synchronize()

    video = cv2.VideoCapture(str(ROOT / 'video_frames' / '1.mp4'))
    video.set(cv2.CAP_PROP_POS_FRAMES, 150)
    ok, frame = video.read()
    assert ok
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA)
    with torch.inference_mode():
        features = localizer.superpoint({'image': localizer.tensor(gray)[None, None] / 255})
        xy = (features['keypoints'][0][None] + 0.5) * localizer.tensor([1280 / 960, 720 / 540]) - 0.5
        query = {'keypoints': xy, 'descriptors': features['descriptors'][0].T[None],
                 'image_size': localizer.tensor([[1280, 720]])}
        sample = localizer.names[::len(localizer.names) // 5][:5]
        convert_ms, glue_ms = [], []
        with h5py.File(REFERENCE / 'superpoint.h5', 'r') as store:
            for name in sample:
                ref = store[name]
                kp, desc, size = ref['keypoints'][()], ref['descriptors'][()], ref['image_size'][()]
                for _ in range(5):
                    sync()
                    began = perf_counter()
                    reference = {'keypoints': localizer.tensor(kp)[None],
                                 'descriptors': localizer.tensor(desc.T)[None],
                                 'image_size': localizer.tensor(size)[None]}
                    sync()
                    convert_ms.append((perf_counter() - began) * 1000)
                    began = perf_counter()
                    localizer.lightglue({'image0': query, 'image1': reference})
                    sync()
                    glue_ms.append((perf_counter() - began) * 1000)
    print(f'query keypoints: {xy.shape[1]}, candidates: {len(sample)}, '
          f'keypoints per candidate {kp.shape[0]} (last sample)')
    print(f'tensor conversion (3 tensors to {localizer.device}): {stats(convert_ms)} ms')
    print(f'LightGlue inference: {stats(glue_ms)} ms')
    video.release()


if __name__ == '__main__':
    main()
