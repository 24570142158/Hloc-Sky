"""Check the named environment without opening a window or downloading models."""
from pathlib import Path
import sys


def main():
    prefix = Path(sys.prefix)
    if prefix.name.casefold() != 'hloc-sky' or not (prefix / 'conda-meta').is_dir():
        raise SystemExit(f'Wrong interpreter: {sys.executable}. Activate hloc-sky first.')
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from hloc_source import use_project_hloc
    use_project_hloc()
    import hloc
    print('HLoc source:', hloc.__file__)
    import tkinter, cv2, h5py, numpy, scipy, PIL, pycolmap, torch, torchvision
    from hloc.extractors.superpoint import SuperPoint
    from hloc.extractors.netvlad import NetVLAD
    from lightglue import LightGlue
    from hloc import extract_features, match_features, triangulation, localize_sfm
    print('Python:', sys.executable, '| PyTorch:', torch.__version__, '| pycolmap:', pycolmap.__version__)
    print('CUDA:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available (CPU)')
    for path in ('netvlad/VGG16-NetVLAD-Pitts30K.mat', 'checkpoints/superpoint_lightglue_v0-1_arxiv.pth'):
        weight = root / '.hloc-cache/torch/hub' / path
        print('Weight:', 'present' if weight.is_file() else 'missing', weight)


if __name__ == '__main__':
    main()
