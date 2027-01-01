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
"""Tests for the dataset loaders."""

import hashlib
import importlib.metadata
import io
import urllib.error
from email.message import Message
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from numpyro_forecast import datasets
from numpyro_forecast.datasets import (
    bart_available,
    load_bart_hierarchical,
    load_state_employment,
    load_us_inflation,
    load_victoria_electricity,
)
from numpyro_forecast.names import DataLocation
from numpyro_forecast.typing import Array


def test_bart_available_false_on_load_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed download (any exception) makes ``bart_available`` return False."""

    def boom() -> None:
        raise RuntimeError("download failed")

    monkeypatch.setattr(datasets, "_load_counts", boom)
    assert bart_available() is False


@pytest.mark.skipif(not bart_available(), reason="BART dataset unavailable")
def test_load_bart_hierarchical_rejects_oversized_window() -> None:
    """An over-large training window must fail fast, not silently wrap."""
    with pytest.raises(ValueError, match="exceeds available history"):
        load_bart_hierarchical(train_days=10**6)


_FAKE_HOURS = 3 * datasets.HOURS_PER_WEEK + 5


@pytest.fixture
def fake_bart_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the BART download with small fake ``(time, origin, destin)`` counts."""
    counts = jnp.asarray(np.arange(_FAKE_HOURS * 4, dtype=np.float32).reshape(_FAKE_HOURS, 2, 2))

    def fake_load_counts() -> tuple[Array, list[str]]:
        return counts, ["A", "B"]

    monkeypatch.setattr(datasets, "_load_counts", fake_load_counts)


@pytest.mark.usefixtures("fake_bart_counts")
def test_load_bart_hierarchical_valid_window() -> None:
    """A valid window keeps ``train_days * 24`` training hours and ``test_weeks`` test weeks."""
    y, split, stations = load_bart_hierarchical(train_days=7, test_weeks=1)
    assert y.shape == (2, 7 * 24 + datasets.HOURS_PER_WEEK, 2)
    assert split == 7 * 24
    assert stations == ["A", "B"]


@pytest.mark.usefixtures("fake_bart_counts")
def test_load_bart_hierarchical_zero_test_weeks() -> None:
    """``test_weeks=0`` returns the training window only (``split == y.shape[1]``)."""
    y, split, _ = load_bart_hierarchical(train_days=7, test_weeks=0)
    assert y.shape == (2, 7 * 24, 2)
    assert split == y.shape[1]


@pytest.fixture
def no_bart_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if the loader reaches the BART download."""

    def fail() -> tuple[Array, list[str]]:
        raise AssertionError("argument validation must run before the download")

    monkeypatch.setattr(datasets, "_load_counts", fail)


@pytest.mark.usefixtures("no_bart_download")
@pytest.mark.parametrize("train_days", [0, -1])
def test_load_bart_hierarchical_rejects_non_positive_train_days(train_days: int) -> None:
    """A ``train_days`` below 1 names the argument and fails before the download."""
    with pytest.raises(ValueError, match=rf"train_days must be at least 1, got {train_days}"):
        load_bart_hierarchical(train_days=train_days, test_weeks=1)


@pytest.mark.usefixtures("no_bart_download")
def test_load_bart_hierarchical_rejects_negative_test_weeks() -> None:
    """A negative ``test_weeks`` fails before the download instead of returning an empty array."""
    with pytest.raises(ValueError, match=r"test_weeks must be non-negative, got -1"):
        load_bart_hierarchical(train_days=7, test_weeks=-1)


@pytest.mark.usefixtures("fake_bart_counts")
def test_load_bart_hierarchical_rejects_oversized_window_fake_counts() -> None:
    """A window longer than the history keeps the history message."""
    with pytest.raises(ValueError, match=f"exceeds available history of {_FAKE_HOURS} hours"):
        load_bart_hierarchical(train_days=30, test_weeks=1)


def test_load_victoria_electricity_shapes_and_values() -> None:
    """The CSV loads into aligned demand/temperature arrays."""
    demand, temperature = load_victoria_electricity()
    assert demand.shape == (1_344, 1)
    assert temperature.shape == (1_344,)
    assert float(demand[0, 0]) == pytest.approx(3.794, abs=1e-3)
    assert float(temperature[0]) == pytest.approx(18.05, abs=1e-3)


def test_load_us_inflation_shapes_and_names() -> None:
    data = load_us_inflation()
    assert data.rates.shape == (data.dates.shape[0], 4)
    assert data.rates.dtype == jnp.float32
    assert data.dates.dtype == np.dtype("datetime64[D]")
    assert data.names == ("cpi", "core_cpi", "pce", "core_pce")


def test_load_us_inflation_first_quarter() -> None:
    data = load_us_inflation()
    assert data.dates[0] == np.datetime64("1959-04-01")
    first_rate = 400.0 * (np.log(15.598) - np.log(15.515))
    assert float(data.rates[0, -1]) == pytest.approx(first_rate, abs=1e-5)


def test_load_us_inflation_dates_are_consecutive_quarters() -> None:
    dates = load_us_inflation().dates
    months = dates.astype("datetime64[M]")
    assert np.all((dates - months).astype(int) == 0)
    assert set(months.astype(int) % 12 + 1) <= {1, 4, 7, 10}
    assert np.all(np.diff(months) == np.timedelta64(3, "M"))


def test_load_us_inflation_rates_are_finite() -> None:
    assert bool(jnp.all(jnp.isfinite(load_us_inflation().rates)))


def test_load_state_employment_shapes_and_names() -> None:
    data = load_state_employment()
    assert data.growth.shape == (data.dates.shape[0], 51)
    assert data.growth.dtype == jnp.float32
    assert data.dates.dtype == np.dtype("datetime64[D]")
    assert data.states[:3] == ("AK", "AL", "AR")
    assert "DC" in data.states
    assert len(set(data.states)) == 51


def test_load_state_employment_first_month() -> None:
    data = load_state_employment()
    assert data.dates[0] == np.datetime64("1990-02-01")
    california = data.states.index("CA")
    first_rate = 1_200.0 * (np.log(12_514.4) - np.log(12_496.6))
    assert float(data.growth[0, california]) == pytest.approx(first_rate, abs=1e-4)


def test_load_state_employment_dates_are_consecutive_months() -> None:
    dates = load_state_employment().dates
    months = dates.astype("datetime64[M]")
    assert np.all((dates - months).astype(int) == 0)
    assert np.all(np.diff(months) == np.timedelta64(1, "M"))


def test_load_state_employment_growth_is_finite() -> None:
    assert bool(jnp.all(jnp.isfinite(load_state_employment().growth)))


def test_every_data_file_has_its_digest_pinned() -> None:
    """A wheel install can only load a CSV whose digest ``DATA_SHA256`` holds."""
    digests = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in datasets.DATA_DIR.iterdir()
        if not path.name.startswith(".")
    }
    assert digests == datasets.DATA_SHA256


_REPOSITORY = Path(__file__).resolve().parent.parent
_RELEASE = importlib.metadata.version("numpyro_forecast")


def _serve_repository(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broken: dict[str, str] | None = None
) -> list[str]:
    """Hide the CSVs of the checkout, as a wheel install does, and serve them at every git ref.

    A ref in ``broken`` answers with HTTP 404 (``"missing"``), with other bytes
    (``"changed"``) or not at all (``"offline"``). Returns the list of the refs that were
    fetched.
    """
    broken = broken or {}
    refs = []

    def fake_urlopen(url: str, timeout: float) -> io.BytesIO:
        ref, _, path = url.removeprefix(DataLocation.REPOSITORY).partition("/")
        refs.append(ref)
        if broken.get(ref) == "missing":
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        if broken.get(ref) == "changed":
            return io.BytesIO(b"another version of the file")
        if broken.get(ref) == "offline":
            raise urllib.error.URLError("no network")
        return io.BytesIO((_REPOSITORY / path).read_bytes())

    monkeypatch.setattr(datasets, "DATA_DIR", tmp_path / "not-in-the-wheel")
    monkeypatch.setattr(datasets.urllib.request, "urlopen", fake_urlopen)
    return refs


def test_csv_loaders_download_once_from_the_release_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the checkout's CSVs the loaders return the same arrays from one download each."""
    demand, temperature = load_victoria_electricity()
    rates = load_us_inflation().rates
    growth = load_state_employment().growth
    refs = _serve_repository(monkeypatch, tmp_path)
    for _ in range(2):
        downloaded_demand, downloaded_temperature = load_victoria_electricity(cache_dir=tmp_path)
        assert bool(jnp.array_equal(downloaded_demand, demand))
        assert bool(jnp.array_equal(downloaded_temperature, temperature))
        assert bool(jnp.array_equal(load_us_inflation(cache_dir=tmp_path).rates, rates))
        assert bool(jnp.array_equal(load_state_employment(cache_dir=tmp_path).growth, growth))
    assert refs == [_RELEASE, _RELEASE, _RELEASE]


def test_csv_loader_replaces_a_cached_file_with_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached CSV of another release is downloaded again, not read."""
    rates = load_us_inflation().rates
    refs = _serve_repository(monkeypatch, tmp_path)
    (tmp_path / "us_inflation.csv").write_text("date,cpi\n")
    assert bool(jnp.array_equal(load_us_inflation(cache_dir=tmp_path).rates, rates))
    assert refs == [_RELEASE]


@pytest.mark.parametrize("tag_state", ["missing", "changed"])
def test_csv_loader_falls_back_to_main(
    tag_state: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A release tag without the file, or with another version of it, is followed by ``main``."""
    rates = load_us_inflation().rates
    refs = _serve_repository(monkeypatch, tmp_path, {_RELEASE: tag_state})
    assert bool(jnp.array_equal(load_us_inflation(cache_dir=tmp_path).rates, rates))
    assert refs == [_RELEASE, "main"]


def test_csv_loader_never_reads_a_download_with_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no ref serves the pinned file the loader raises and caches nothing."""
    _serve_repository(monkeypatch, tmp_path, {_RELEASE: "missing", "main": "changed"})
    with pytest.raises(ValueError, match="unexpected digest"):
        load_us_inflation(cache_dir=tmp_path / "cache")
    assert list((tmp_path / "cache").iterdir()) == []


def test_csv_loader_does_not_fall_back_without_a_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a network the loader raises at the release tag and names the default cache file."""
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    refs = _serve_repository(monkeypatch, tmp_path, {_RELEASE: "offline"})
    cache = tmp_path / ".cache" / "numpyro_forecast" / "data"
    with pytest.raises(OSError, match="no network") as error:
        load_us_inflation()
    assert refs == [_RELEASE]
    assert str(cache / "us_inflation.csv") in "".join(error.value.__notes__)
    assert list(cache.iterdir()) == []
