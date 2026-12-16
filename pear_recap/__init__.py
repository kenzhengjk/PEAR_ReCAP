"""PEAR and ReCAP: probed routing and residual reuse for sparse video attention.

The package builds on the Sparse-VideoGen code base (the `svg` package), which provides
the SVG-EAR baseline, k-means kernels, token permutation and the FlashInfer patch.
"""

import importlib.util
import os
import sys


def _add_svg_kernel_path():
    # Sparse-VideoGen looks for its compiled CUDA kernels under the relative path
    # "svg/kernels/build", which only resolves from its repository root. Add the absolute
    # path so the SVG-EAR baseline uses the same fast kernels when launched from here.
    spec = importlib.util.find_spec("svg")
    if spec is None or not spec.submodule_search_locations:
        return
    build_dir = os.path.join(list(spec.submodule_search_locations)[0], "kernels", "build")
    if os.path.isdir(build_dir) and build_dir not in sys.path:
        sys.path.append(build_dir)


_add_svg_kernel_path()
