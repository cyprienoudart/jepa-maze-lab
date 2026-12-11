"""jepa_maze_lab: a small reproduction of PLDM (planning with latent dynamics models).

Heavy data (trajectories, checkpoints, figures) lives outside the repository, under the
directory named by the JEPA_MAZE_LAB_DATA environment variable.
"""

import os
from pathlib import Path

__version__ = "0.1.0"

DATA_ENV = "JEPA_MAZE_LAB_DATA"


def data_dir() -> Path:
    """Return the data directory named by JEPA_MAZE_LAB_DATA; raise if it is not set."""
    value = os.environ.get(DATA_ENV)
    if not value:
        raise RuntimeError(f"{DATA_ENV} is not set: export it to a directory outside the repository.")
    return Path(value).expanduser()
