#   Copyright 2026 - 2027 Juan Camilo Orduz (juanitorduz)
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
"""Check that a git ref of the repository serves every dataset file with its pinned digest.

The wheel has no dataset files: an install downloads each one from the release tag of its
version and reads it only when it matches ``DATA_SHA256`` of ``numpyro_forecast/datasets.py``.
The ``build`` job of ``.github/workflows/release.yml`` runs this script before any upload,
with the Python of the environment that has the new wheel, so the URL and the digests are
the ones of that wheel.

Usage:

```bash
uv run python scripts/check_release_data.py 0.5.1
```
"""

import argparse
import hashlib
import urllib.request

from numpyro_forecast.datasets import DATA_SHA256, DOWNLOAD_TIMEOUT
from numpyro_forecast.names import DataLocation


def check_ref(ref: str) -> None:
    """Download every dataset file from a git ref and compare its digest.

    Each URL is printed before its download, so an HTTP error names the file.

    Parameters
    ----------
    ref
        Git ref of the repository: a tag, a branch or a commit.

    Raises
    ------
    SystemExit
        If a download does not match its digest in ``DATA_SHA256``.
    urllib.error.URLError
        If a download fails, for example because ``ref`` does not have the file.
    """
    for name, digest in DATA_SHA256.items():
        url = DataLocation.URL.format(ref=ref, name=name)
        print(url, flush=True)
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response:  # noqa: S310
            actual = hashlib.sha256(response.read()).hexdigest()
        if actual != digest:
            msg = f"unexpected digest {actual} of {name} at {ref}, expected {digest}"
            raise SystemExit(msg)


def main() -> None:
    """Check the git ref given on the command line."""
    parser = argparse.ArgumentParser(
        description="Check that a git ref serves every dataset file with its pinned digest."
    )
    parser.add_argument("ref", help="git ref of the repository, for example the release tag")
    check_ref(parser.parse_args().ref)


if __name__ == "__main__":
    main()
