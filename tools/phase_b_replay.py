"""Phase B baseline replay: measure Localizer.locate and TrackingSession.update latency.

Replays decoded frames from the reference video through the live-entry path
(1280x720 RGB input, original frame order, video fps pacing) without modifying
production sources: locate / match_reference / estimate are wrapped at runtime,
and superpoint.h5 reads are timed through a shimmed live_hloc.h5py.File.

Usage: conda run -n hloc-sky python -I tools/phase_b_replay.py [--rounds 3]
"""

import argparse
import ctypes
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from platform import platform
from time import monotonic, perf_counter, sleep

import cv2
import h5py
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import live_hloc
from live_hloc import Localizer, TrackingSession, REFERENCE
from run_hloc import CACHE, ROOT

VIDEO = ROOT / 'video_frames' / '1.mp4'
SEEDS = (150, 1500, 3000)
SEGMENT = 90          # frames per segment, matching the stage-A benchmark
DIRECT_STEP = 10      # 10 direct hot locate calls per segment -> 30 per round


def working_set_mb():
    class COUNTERS(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_uint32), ('PageFaultCount', ctypes.c_uint32),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    pmc = COUNTERS()
    pmc.cb = ctypes.sizeof(COUNTERS)
    get_current_process = ctypes.windll.kernel32.GetCurrentProcess
    get_current_process.restype = ctypes.c_void_p
    get_memory_info = ctypes.windll.kernel32.K32GetProcessMemoryInfo
    get_memory_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    get_memory_info.restype = ctypes.c_int
    if not get_memory_info(get_current_process(), ctypes.byref(pmc), pmc.cb):
        return -1
    return pmc.WorkingSetSize / (1 << 20)


class TimedGroup:
    """Time only requested datasets, so a GPU cache hit does not force disk reads."""

    def __init__(self, group, name, recorder):
        self.group, self.name, self.recorder = group, name, recorder

    def __getitem__(self, key):
        began = perf_counter()
        value = self.group[key][()]
        self.recorder.h5_read(self.name, (perf_counter() - began) * 1000)
        return value


class TimedFile:
    def __init__(self, real, recorder):
        self._real, self._recorder = real, recorder

    def __enter__(self):
        self._real.__enter__()
        return self

    def __exit__(self, *args):
        return self._real.__exit__(*args)

    def __getitem__(self, key):
        began = perf_counter()
        group = self._real[key]
        self._recorder.h5_read(key, (perf_counter() - began) * 1000)
        return TimedGroup(group, key, self._recorder)


class TimedH5py:
    def __init__(self, real, recorder):
        self._real, self._recorder = real, recorder

    def File(self, *args, **kwargs):
        return TimedFile(self._real.File(*args, **kwargs), self._recorder)


class Recorder:
    def __init__(self):
        self.calls = []   # per locate call: total/success/h5/match/pose ms + candidate list
        self.current = None
        self.tag = 'unknown'

    def begin_call(self, source):
        self.current = {'source': source or self.tag, 'total_ms': 0.0, 'success': False, 'h5_ms': 0.0,
                        'match_ms': 0.0, 'pose_ms': 0.0, 'candidates': []}

    def end_call(self, success):
        self.current['success'] = success
        self.calls.append(self.current)
        self.current = None

    def h5_read(self, name, ms):
        if self.current is not None:
            self.current['h5_ms'] += ms
            values = self.current['candidates']
            if values and values[-1][0] == name:
                values[-1] = (name, values[-1][1] + ms)
            else:
                values.append((name, ms))

    def match(self, name, ms):
        if self.current is None:
            return
        for i, (seen, _) in enumerate(self.current['candidates']):
            if seen == name:   # match always follows the h5 read of the same name
                self.current['match_ms'] += ms
                return
        self.current['candidates'].append((name, 0.0))
        self.current['match_ms'] += ms

    def pose(self, ms):
        if self.current is not None:
            self.current['pose_ms'] += ms


def instrument(recorder):
    """Wrap Localizer methods at runtime; superpoint.h5 reads go through the shim."""
    def timed_locate(self, rgb, center=None, cancelled=None, **kwargs):
        if self.device == 'cuda':
            self.torch.cuda.synchronize()
        recorder.begin_call(None)
        began = perf_counter()
        result = locate_original(self, rgb, center, cancelled, **kwargs)
        if self.device == 'cuda':
            self.torch.cuda.synchronize()
        recorder.end_call(result is not None)
        recorder.calls[-1]['total_ms'] = (perf_counter() - began) * 1000
        return result

    def timed_match(self, ref, image, query):
        began = perf_counter()
        if self.device == 'cuda':
            self.torch.cuda.synchronize()
        result = match_original(self, ref, image, query)
        if self.device == 'cuda':
            self.torch.cuda.synchronize()
        name = next(n for n, img in self.images.items() if img is image)
        recorder.match(name, (perf_counter() - began) * 1000)
        return result

    def timed_estimate(self, xy, matches):
        began = perf_counter()
        result = estimate_original(self, xy, matches)
        recorder.pose((perf_counter() - began) * 1000)
        return result

    locate_original, match_original, estimate_original = Localizer.locate, Localizer.match_reference, Localizer.estimate
    Localizer.locate = timed_locate
    Localizer.match_reference = timed_match
    Localizer.estimate = timed_estimate
    live_hloc.h5py = TimedH5py(h5py, recorder)


def restore():
    import live_hloc as m
    if isinstance(m.h5py, TimedH5py):
        m.h5py = h5py


def stats(values):
    if not values:
        return 'n=0'
    values = np.asarray(values)
    return f'p50={np.median(values):.1f} p95={np.percentile(values, 95):.1f} mean={values.mean():.1f} n={len(values)}'


def read_segment(video, start, count):
    video.set(cv2.CAP_PROP_POS_FRAMES, start)
    for index in range(start, start + count):
        ok, frame = video.read()
        if not ok:
            raise SystemExit(f'Video ended at frame {index}')
        yield index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def feature_sizes():
    with h5py.File(REFERENCE / 'superpoint.h5', 'r') as f:
        return {name: f[name]['keypoints'].nbytes + f[name]['descriptors'].nbytes + 8 for name in f}


def simulate_lru(sequences, sizes, capacity=16, budget=32 << 20):
    """Replay per-call candidate sequences through an LRU with both caps."""
    store, hits, total = OrderedDict(), 0, 0
    for sequence in sequences:
        for name in sequence:
            total += 1
            if name in store:
                hits += 1
                store.move_to_end(name)
                continue
            while len(store) >= capacity or (store and sum(sizes[n] for n in store) + sizes[name] > budget):
                store.popitem(last=False)
            store[name] = True
    return hits, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--video', type=Path, default=VIDEO)
    args = parser.parse_args()

    video = cv2.VideoCapture(str(args.video))
    if not video.isOpened():
        raise SystemExit(f'Cannot open {args.video}')
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    sizes = feature_sizes()

    print(f'OS: {platform()}')
    print(f'Video: {args.video} ({fps:g} fps); segments {SEEDS} x {SEGMENT} frames at 1/{fps:g}s pacing')
    print(f'Reference: {len(sizes)} images in superpoint.h5'
          f' ({(REFERENCE / "superpoint.h5").stat().st_size >> 20} MiB),'
          f' per-image tensor bytes min/mean/max = '
          f'{min(sizes.values())}/{int(sum(sizes.values()) / len(sizes))}/{max(sizes.values())}')
    print(f'Working set before models: {working_set_mb():.0f} MiB')

    direct_frames = {}
    for start in SEEDS:
        for index in range(start, start + SEGMENT, DIRECT_STEP):
            if index not in direct_frames:
                video.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = video.read()
                if not ok:
                    raise SystemExit(f'Video ended at frame {index}')
                direct_frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    print(f'{len(direct_frames)} direct hot-locate frames per round: {sorted(direct_frames)}')

    localizer = None
    for round_index in range(1, args.rounds + 1):
        recorder = Recorder()
        rss_before = working_set_mb()
        began = perf_counter()
        localizer = Localizer()
        init_ms = (perf_counter() - began) * 1000
        torch = localizer.torch
        device = localizer.device
        gpu_peak = 0
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        instrument(recorder)
        try:
            recorder.tag = 'session'
            # Session replay: original order and rhythm through TrackingSession.update.
            frames = tracked = 0
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='HLoc') as executor:
                for start in SEEDS:
                    session = TrackingSession(executor)
                    next_frame = monotonic()
                    for index, image in read_segment(video, start, SEGMENT):
                        active = session.update(image, localizer)
                        frames += 1
                        tracked += active is not None
                        next_frame += 1.0 / fps
                        sleep(max(0.0, next_frame - monotonic()))
                    session.pause()
            # Direct hot relocate calls on the same decoded frames.
            recorder.tag = 'direct'
            for index, image in sorted(direct_frames.items()):
                localizer.locate(image)
        finally:
            restore()
        calls = recorder.calls
        located = [c for c in calls if c['success']]
        direct = [c for c in calls if c['source'] == 'direct']
        session_calls = [c for c in calls if c['source'] == 'session']
        total_h5 = sum(c['h5_ms'] for c in calls)
        total_match = sum(c['match_ms'] for c in calls)
        total_pose = sum(c['pose_ms'] for c in calls)
        total_all = sum(c['total_ms'] for c in calls)
        sequences = [[name for name, _ in c['candidates']] for c in calls]
        accesses = sum(len(seq) for seq in sequences)
        repeat_any = sum(1 for i, seq in enumerate(sequences) for name in seq
                         if any(name in earlier for earlier in sequences[:i]))
        hits, seen = simulate_lru(sequences, sizes)
        if device == 'cuda':
            gpu_peak = torch.cuda.max_memory_allocated() >> 20
        print(f'--- round {round_index}: init {init_ms:.0f} ms, device {device},'
              f' RSS {rss_before:.0f}->{working_set_mb():.0f} MiB, GPU peak {gpu_peak} MiB')
        print(f'    locate calls n={len(calls)} (direct {len(direct)}, session {len(session_calls)}),'
              f' success {len(located)} ({100 * len(located) / max(1, len(calls)):.0f}%)')
        if session_calls:
            located_session = [c for c in session_calls if c['success']]
            print(f'    session locate ms:  {stats([c["total_ms"] for c in session_calls])},'
                  f' success {100 * len(located_session) / max(1, len(session_calls)):.0f}%')
        print(f'    direct locate ms:   {stats([c["total_ms"] for c in direct])}'
              + (f', success {100 * sum(c["success"] for c in direct) / max(1, len(direct)):.0f}%' if direct else ''))
        print(f'    all locate ms:      {stats([c["total_ms"] for c in calls])}')
        if located:
            print(f'    successful locate:  {stats([c["total_ms"] for c in located])}')
        if total_all:
            print(f'    segments of locate total: h5read {total_h5:.0f} ms ({100 * total_h5 / total_all:.1f}%),'
                  f' match(tensor+lightglue) {total_match:.0f} ms ({100 * total_match / total_all:.1f}%),'
                  f' pose {total_pose:.0f} ms ({100 * total_pose / total_all:.1f}%),'
                  f' detect+retrieval+rest {total_all - total_h5 - total_match - total_pose:.0f} ms'
                  f' ({100 * (total_all - total_h5 - total_match - total_pose) / total_all:.1f}%)')
        print(f'    candidates: {accesses} accesses ({accesses / max(1, len(calls)):.1f} per call);'
              f' repeat vs earlier calls {100 * repeat_any / max(1, accesses):.0f}%;'
              f' LRU16+32MiB simulated hit rate {100 * hits / max(1, seen):.0f}%')
        print(f'    session replay: {frames} frames, {tracked} tracked ({100 * tracked / max(1, frames):.0f}%)')
        del localizer
        localizer = None
    video.release()


if __name__ == '__main__':
    main()
