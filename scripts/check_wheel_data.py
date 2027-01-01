#   Copyright 2027 - 2027 Juan Camilo Orduz (juanitorduz)
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Check that a wheel contains no dataset file.

The hatch wheel target of ``pyproject.toml`` excludes ``numpyro_forecast/data``, and the
loaders of ``numpyro_forecast/datasets.py`` download those files on a wheel install. A wheel
that lists one of them has lost that ``exclude``. The ``base-import`` job of
``.github/workflows/ci.yml`` runs this script on the wheel that it builds.

Usage:

```bash
uv build --wheel --out-dir dist
uv run python scripts/check_wheel_data.py dist/*.whl
```
"""

import argparse
import zipfile
from pathlib import Path

from numpyro_forecast.names import DataLocation


def dataset_files(wheel: Path) -> list[str]:
    """Return the entries of a wheel that are dataset files.

    Parameters
    ----------
    wheel
        Path of the wheel.

    Returns
    -------
    list of str
        The archive names that start with ``DataLocation.FOLDER``.
    """
    with zipfile.ZipFile(wheel) as archive:
        return [name for name in archive.namelist() if name.startswith(DataLocation.FOLDER)]


def main() -> int:
    """Check every wheel given on the command line.

    Returns
    -------
    int
        Process exit code: ``1`` when a wheel lists a dataset file, ``0`` otherwise.
    """
    parser = argparse.ArgumentParser(description="Check that a wheel contains no dataset file.")
    parser.add_argument("wheel", nargs="+", type=Path, help="path of a wheel")
    wheels = parser.parse_args().wheel
    found = [f"{wheel}: {name}" for wheel in wheels for name in dataset_files(wheel)]
    if found:
        print("dataset files in the wheel:", *found, sep="\n  ")
        return 1
    print(f"no dataset file in {', '.join(map(str, wheels))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
