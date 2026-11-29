"""Use the external HLoc checkout without installing it in site-packages."""
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parent / 'Hierarchical-Localization-master'


def use_project_hloc():
    package = SOURCE / 'hloc' / '__init__.py'
    if not package.is_file():
        raise ImportError(f'Missing HLoc source: {SOURCE}. See docs/conda-deployment.md.')
    if not (SOURCE / 'third_party/SuperGluePretrainedNetwork/models/superpoint.py').is_file():
        raise ImportError(f'Missing SuperPoint submodule in {SOURCE}. See docs/conda-deployment.md.')
    loaded = sys.modules.get('hloc')
    if loaded is not None and Path(getattr(loaded, '__file__', '') or '').resolve() != package.resolve():
        raise ImportError(f'HLoc from another installation is already loaded: {loaded.__file__}')
    if sys.path[:1] != [str(SOURCE)]:
        sys.path.insert(0, str(SOURCE))
