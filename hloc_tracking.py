"""Single-frame optical-flow tracking and pose update shared by the live viewer and the benchmark."""

import cv2
import numpy as np
import pycolmap


def track_frame(previous, current, pixels, landmarks, camera):
    bounds = np.array([current.shape[1], current.shape[0]])
    scale = (bounds / [camera.width, camera.height]).astype(np.float32)
    pixels = (pixels + 0.5) * scale - 0.5
    # A live capture can skip a source frame when the localization thread is
    # busy.  A slightly larger pyramid keeps the tracked landmarks alive over
    # that short gap without changing the camera model or map coordinates.
    options = dict(winSize=(31, 31), maxLevel=4)
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, pixels, None, **options)
    keep = (forward.ravel() > 0) & np.all((moved >= 0) & (moved < bounds), axis=1)
    if np.count_nonzero(keep) < 24:
        return None
    pixels, moved, landmarks = pixels[keep], moved[keep], landmarks[keep]
    back, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None, **options)
    # The previous 0.75 px threshold was tuned for nearly static frames.  At
    # normal motion the LK round trip can be a little larger even when the
    # correspondence is correct, so reject only clearly unstable tracks.
    keep = (backward.ravel() > 0) & (np.linalg.norm(back - pixels, axis=1) <= max(1.25, 2.0 * scale.min()))
    if np.count_nonzero(keep) < 24:
        return None
    moved, landmarks = (moved[keep] + 0.5) / scale - 0.5, landmarks[keep]
    result = pycolmap.estimate_and_refine_absolute_pose(
        moved.astype(np.float64) + 0.5, landmarks, camera,
        estimation_options={'ransac': {'max_error': 4.0, 'min_num_trials': 30, 'max_num_trials': 300}},
    )
    if result is None or result['num_inliers'] < max(24, 0.30 * len(moved)):
        return None
    inliers = np.asarray(result['inlier_mask']).ravel()
    pixels, landmarks = moved[inliers], landmarks[inliers]
    if cv2.contourArea(cv2.convexHull(pixels)) < 0.0045 * camera.width * camera.height:
        return None
    pose = result['cam_from_world']
    errors = np.linalg.norm(camera.img_from_cam(pose * landmarks) - (pixels + 0.5), axis=1)
    if not np.median(errors) <= 2.5:
        return None
    return pixels, landmarks, pose
