"""Build a feature map from the existing COLMAP model and localize new frames."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

from hloc_source import use_project_hloc


ROOT = Path(__file__).resolve().parent
COLMAP_ROOT = ROOT.parent / "COLMAP"
REFERENCE_MODEL = COLMAP_ROOT / "reconstruction_1_2_loop_dense" / "sparse" / "0"
REFERENCE_IMAGES = COLMAP_ROOT / "video_frames" / "output" / "1_2" / "images"
CACHE = ROOT / ".hloc-cache"
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))


def map_reference(ply):
    """Bind a cache to the selected cloud and its unmodified COLMAP model."""
    ply = Path(ply).resolve()
    model = ply.parent / 'sparse' / '0'
    files = [ply] + [model / name for name in ('cameras.bin', 'images.bin', 'points3D.bin')]
    digest = hashlib.sha256()
    for path in files:
        stat = path.stat()
        digest.update(f'{path.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}\n'.encode())
    return model, CACHE / 'maps' / digest.hexdigest()


def ready_reference(cache):
    marker = Path(cache) / 'ready'
    if not marker.is_file():
        return None
    value = marker.read_text(encoding='ascii').strip()
    if value == '1':
        reference = Path(cache)
    elif len(value) == 64 and all(c in '0123456789abcdef' for c in value):
        reference = Path(cache) / 'builds' / value
    else:
        return None
    files = (reference / 'model' / 'cameras.bin', reference / 'model' / 'images.bin', reference / 'model' / 'points3D.bin',
             reference / 'netvlad.h5', reference / 'superpoint.h5')
    return reference if all(path.is_file() and path.stat().st_size > 8 for path in files) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Build the reference map.")
    mode.add_argument("--query-dir", type=Path, help="Directory of original frames from the same calibrated camera.")
    mode.add_argument("--smoke", action="store_true", help="Localize held-out frames against a small reference subset.")
    parser.add_argument('--ply', type=Path, help='PLY associated with sparse/0 in the same directory.')
    parser.add_argument('--images', type=Path, help='Original images used to build the COLMAP model.')
    parser.add_argument('--dense-map', action='store_true',
                        help='Build a separate higher-density CUDA reference for --prepare --ply.')
    args = parser.parse_args()
    if args.dense_map and not (args.prepare and args.ply):
        parser.error('--dense-map requires --prepare --ply and --images')

    if args.ply and (not args.prepare or not args.images):
        parser.error('--ply requires --prepare and --images')

    import cv2
    import pycolmap
    import torch
    use_project_hloc()
    from hloc import extract_features, localize_sfm, match_features, pairs_from_covisibility, pairs_from_retrieval, triangulation

    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    print(f"Compute device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    local_conf = deepcopy(extract_features.confs["superpoint_aachen"])
    local_conf["model"]["max_keypoints"] = 2048
    local_conf["preprocessing"]["resize_max"] = 960
    matcher_conf = deepcopy(match_features.confs["superpoint+lightglue"])
    neighbors = 12
    if args.dense_map:
        if not torch.cuda.is_available():
            parser.error('--dense-map requires CUDA; omit it for the baseline map')
        local_conf['model'].update(max_keypoints=4096, nms_radius=2, keypoint_threshold=0.002)
        local_conf['preprocessing']['resize_max'] = 1280
        matcher_conf['model']['mp'] = True
        neighbors = 20
    retrieval_conf = deepcopy(extract_features.confs["netvlad"])
    retrieval_conf["preprocessing"]["resize_max"] = 640

    model_path, reference_cache = map_reference(args.ply) if args.ply else (REFERENCE_MODEL, CACHE / 'reference')
    reference_images = args.images if args.ply else REFERENCE_IMAGES
    source = pycolmap.Reconstruction(model_path)
    reference_names = sorted(source.images[i].name for i in source.reg_image_ids())
    camera = next(iter(source.cameras.values()))
    if args.ply:
        import numpy as np
        from scipy.spatial import cKDTree
        from live_hloc import load_display_cloud
        if len(source.cameras) != 1 or (camera.width, camera.height) != (1280, 720):
            raise ValueError('Live localization currently requires one 1280x720 camera.')
        if len(reference_names) < 2:
            raise ValueError('The model must contain at least two registered images.')
        missing = [name for name in reference_names if not (reference_images / name).is_file()]
        if missing:
            raise ValueError(f'Reference image missing: {missing[0]}')
        metadata = args.ply.parent / 'project.json'
        recorded = {}
        if metadata.is_file():
            data = json.loads(metadata.read_text(encoding='utf-8-sig'))
            recorded = {item['relative_path']: item['sha256'] for item in data.get('images', [])
                        if 'relative_path' in item and 'sha256' in item}
        image_digest = hashlib.sha256()
        for name in reference_names:
            contents = (reference_images / name).read_bytes()
            image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape[:2] != (camera.height, camera.width):
                raise ValueError(f'Reference image has the wrong dimensions: {name}')
            checksum = hashlib.sha256(contents).hexdigest()
            if name in recorded and checksum != recorded[name]:
                raise ValueError(f'Reference image differs from project record: {name}')
            image_digest.update(f'{name}\0{checksum}\n'.encode())
        cache_root = reference_cache
        if args.dense_map:
            # HLoc resumes existing HDF5 entries by image name, not by extractor settings.
            recipe = json.dumps([local_conf, matcher_conf, neighbors], sort_keys=True)
            image_digest.update(recipe.encode('utf-8'))
        build_id = image_digest.hexdigest()
        reference_cache = cache_root / 'builds' / build_id
        cloud, _ = load_display_cloud(args.ply)
        points = np.array([point.xyz for point in source.points3D.values()])
        if len(points) < 100:
            raise ValueError('The sparse model has too few points to validate alignment.')
        extent = np.linalg.norm(np.percentile(cloud, 98, axis=0) - np.percentile(cloud, 2, axis=0))
        distances = cKDTree(cloud).query(points, workers=-1)[0]
        if extent <= 0 or np.median(distances) > extent * .03 or np.percentile(distances, 75) > extent * .08:
            raise ValueError('PLY and sparse model do not appear to share coordinates. Supply the original matching model and cloud.')
    query_paths = []

    if args.smoke:
        section = reference_names[60:85]
        held_out = section[6::7]
        reference_names = [name for name in section if name not in held_out]
        query_paths = [reference_images / name for name in held_out]
        reference_cache = CACHE / "smoke"
        model_path = reference_cache / "source"
        model_path.mkdir(parents=True, exist_ok=True)
        keep = set(reference_names)
        for image_id in list(source.reg_image_ids()):
            image = source.images[image_id]
            if image.name not in keep:
                source.deregister_frame(image.frame_id)
        source.write(model_path)
    elif args.query_dir:
        query_paths = sorted(p for p in args.query_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not query_paths:
            parser.error("query directory has no JPG or PNG images")

    for p in query_paths:
        if any(character.isspace() for character in p.name):
            parser.error(f"query filenames must not contain whitespace: {p.name}")
        image = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or image.shape != (camera.height, camera.width):
            parser.error(f"expected a readable {camera.width}x{camera.height} frame: {p}")

    reference_cache.mkdir(parents=True, exist_ok=True)
    local_features = reference_cache / "superpoint.h5"
    reference_pairs = reference_cache / "pairs.txt"
    reference_matches = reference_cache / "matches.h5"
    feature_model = reference_cache / "model"
    points_file = feature_model / "points3D.bin"
    if not points_file.is_file() or points_file.stat().st_size == 8:
        extract_features.main(local_conf, reference_images, feature_path=local_features, image_list=reference_names)
        pairs_from_covisibility.main(model_path, reference_pairs, num_matched=neighbors)
        match_features.main(matcher_conf, reference_pairs, features=local_features, matches=reference_matches)
        triangulated = triangulation.main(feature_model, model_path, reference_images, reference_pairs, local_features, reference_matches)
    else:
        triangulated = pycolmap.Reconstruction(feature_model)
    if not triangulated.num_points3D():
        raise RuntimeError(f"No 3D points in {feature_model}")

    reference_descriptors = reference_cache / "netvlad.h5"
    extract_features.main(retrieval_conf, reference_images, feature_path=reference_descriptors, image_list=reference_names)
    if args.prepare:
        if args.ply:
            (cache_root / 'ready').write_text(build_id + '\n', encoding='ascii')
        print(f"Reference map ready: {feature_model} ({triangulated.num_points3D()} 3D points)", flush=True)
        return

    runs = CACHE / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="smoke-" if args.smoke else "query-", dir=runs))
    (run / "images" / "query").mkdir(parents=True)
    names = []
    for original in query_paths:
        name = f"query/{original.name}"
        destination = run / "images" / name
        try:
            os.link(original, destination)
        except OSError:
            shutil.copyfile(original, destination)
        names.append(name)

    intrinsics = " ".join(map(str, camera.params))
    query_list = run / "queries.txt"
    query_list.write_text(
        "".join(f"{name} {camera.model.name} {camera.width} {camera.height} {intrinsics}\n" for name in names),
        encoding="utf-8",
    )
    query_features = extract_features.main(local_conf, run / "images", run, image_list=names)
    query_pairs = run / "retrieval.txt"
    query_descriptors = extract_features.main(retrieval_conf, run / "images", run, image_list=names)
    pairs_from_retrieval.main(query_descriptors, query_pairs, num_matched=20, db_descriptors=reference_descriptors)
    query_matches = run / "matches.h5"
    match_features.main(matcher_conf, query_pairs, features=query_features, features_ref=local_features, matches=query_matches)
    results = run / "poses.txt"
    localize_sfm.main(triangulated, query_list, query_pairs, query_features, query_matches, results, covisibility_clustering=True)
    count = len(results.read_text(encoding="utf-8").splitlines())
    print(f"Localized {count}/{len(names)}. Poses: {results}", flush=True)
    if not count or (args.smoke and count != len(names)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
