import sys

if sys.version_info[:2] >= (3, 8):
    # TODO: Import directly (no need for conditional) when `python_requires = >= 3.8`
    from importlib.metadata import PackageNotFoundError, version  # pragma: no cover
else:
    from importlib_metadata import PackageNotFoundError, version  # pragma: no cover

try:
    # Change here if project is renamed and does not equal the package name
    dist_name = __name__
    __version__ = version(dist_name)
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError

from molmugshot.draw_acs_rdkit import render_image, render_view
from molmugshot.principal_view import (
    MugshotDecision,
    assess_2d_depiction,
    molmugshot_if_useful,
    molmugshot_is_useful,
)

__all__ = [
    "MugshotDecision",
    "assess_2d_depiction",
    "molmugshot_if_useful",
    "molmugshot_is_useful",
    "render_image",
    "render_view",
]
