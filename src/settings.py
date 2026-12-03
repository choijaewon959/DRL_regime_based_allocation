"""Runtime switches, read from environment variables in one place.

USE_BBG     true: pull from Bloomberg and overwrite the parquet. false (default):
            read the saved parquet offline. Nothing else touches the network.
BBG_PARQUET Saved dataset (default data/bloomberg/spxt_index_daily.parquet).
RESULTS_DIR Experiment outputs (default results/).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path

from src.market_data import DEFAULT_DATA_DIR, PROJECT_ROOT

DEFAULT_PARQUET = DEFAULT_DATA_DIR / "bloomberg" / "spxt_index_daily.parquet"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
TRUE_VALUES = frozenset({"true", "1", "yes"})
FALSE_VALUES = frozenset({"false", "0", "no", ""})


class SettingsError(ValueError):
    """An environment variable has a value the project cannot interpret."""


def parse_flag(name: str, raw: str) -> bool:
    """Read a boolean switch strictly, so a typo never triggers a Bloomberg pull."""
    value = raw.strip().lower()
    if value in TRUE_VALUES:
        return True
    if value in FALSE_VALUES:
        return False
    raise SettingsError(f"{name}={raw!r}; use true or false.")


@dataclass(frozen=True, slots=True)
class Settings:
    """Data source switch and the two project paths."""

    use_bbg: bool
    parquet_path: Path
    results_dir: Path

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from `env` (default: the process environment)."""
        env = os.environ if env is None else env
        return cls(
            use_bbg=parse_flag("USE_BBG", env.get("USE_BBG", "false")),
            parquet_path=Path(env.get("BBG_PARQUET") or DEFAULT_PARQUET),
            results_dir=Path(env.get("RESULTS_DIR") or DEFAULT_RESULTS_DIR),
        )
