"""Loading the competition files.

* Format-agnostic (csv / parquet / feather / pickle), float32 downcast to halve memory.
* `sample_frac` draws a *uniform random* sample chunk by chunk: the files are sorted by
  parliament, so `nrows` alone would only return Assemblée nationale speeches.
* x_Italia ships without `id` and `source`: they are added here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

EXTENSIONS = (".csv", ".csv.gz", ".parquet", ".feather", ".pkl")


def find_file(prefix: str, data_dir: Path = C.DATA_DIR) -> Path | None:
    """First file of `data_dir` whose name starts with `prefix` (case-insensitive)."""
    for p in sorted(Path(data_dir).glob("*")):
        if p.name.lower().startswith(prefix.lower()) and p.name.lower().endswith(EXTENSIONS):
            return p
    return None


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype(np.float32)
    return df


def _read(path: Path, nrows: int | None, sample_frac: float | None, seed: int) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith((".csv", ".csv.gz")):
        if sample_frac is None or sample_frac >= 1:
            return _downcast(pd.read_csv(path, nrows=nrows, low_memory=False))
        rng = np.random.default_rng(seed)
        chunks = (c[rng.random(len(c)) < sample_frac]
                  for c in pd.read_csv(path, chunksize=100_000, low_memory=False))
        return pd.concat([_downcast(c) for c in chunks], ignore_index=True)
    reader = {".parquet": pd.read_parquet, ".feather": pd.read_feather, ".pkl": pd.read_pickle}
    df = _downcast(reader[path.suffix](path))
    if sample_frac is not None and sample_frac < 1:
        df = df.sample(frac=sample_frac, random_state=seed)
    return df.iloc[:nrows] if nrows else df


def load_split(prefix: str, data_dir: Path = C.DATA_DIR, path: Path | None = None,
               nrows: int | None = None, sample_frac: float | None = None,
               seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Load one split ('x_train', 'x_test', 'x_italia') or an explicit `path`."""
    path = Path(path) if path else find_file(prefix, data_dir)
    if path is None:
        raise FileNotFoundError(f"no file starting with '{prefix}' in {data_dir}")
    df = _read(path, nrows, sample_frac, seed).reset_index(drop=True).copy()
    if C.ID not in df.columns:
        df.insert(0, C.ID, np.arange(len(df)))
    if C.SOURCE not in df.columns:   # x_Italia -> "italia"
        df[C.SOURCE] = path.stem.lower().removeprefix("x_").split("_")[0]
    if verbose:
        print(f"[io] {path.name}: {len(df):,} rows x {df.shape[1]} cols "
              f"({df.memory_usage(deep=True).sum() / 1e9:.2f} GB)")
    return df


def load_all(data_dir: Path = C.DATA_DIR, sample_frac: float | None = None,
             seed: int = 0) -> pd.DataFrame:
    """Every available split stacked, with a `split` column (for the EDA)."""
    parts = []
    for prefix in C.SPLITS:
        if find_file(prefix, data_dir):
            parts.append(load_split(prefix, data_dir, sample_frac=sample_frac, seed=seed)
                         .assign(split=prefix.removeprefix("x_")))
    return pd.concat(parts, ignore_index=True)


SITE_COLUMNS = (C.ID, C.TEXT, C.DATE, C.SOURCE, "log_n_words", "nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log",
                "ctx_negative_high_arousal_fraction", "ctx_high_arousal_fraction", "exclamation_present",
                "question_present", "interruption_cue_present", "native_applause_cue", "native_interruption_cue",
                "native_laughter_cue")


def cached_sample(columns=SITE_COLUMNS, sample_frac: float = 0.15, seed: int = 0, name: str = "sample_site",
                  data_dir: Path = C.DATA_DIR) -> pd.DataFrame:
    """A uniform random sample of every split (all five chambers) with a few columns, cached as parquet.

    Reading only `columns` chunk by chunk keeps memory low; the cache is artifacts/<name>_<frac>.parquet.
    """
    cache = C.ARTIFACTS_DIR / f"{name}_{int(sample_frac * 100)}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    rng = np.random.default_rng(seed)
    parts = []
    for prefix in C.SPLITS:
        path = find_file(prefix, data_dir)
        if path is None:
            continue
        head = pd.read_csv(path, nrows=0).columns
        use = [c for c in columns if c in head]
        for chunk in pd.read_csv(path, usecols=use, chunksize=100_000, low_memory=False):
            chunk = chunk[rng.random(len(chunk)) < sample_frac]
            if C.SOURCE not in chunk:
                chunk[C.SOURCE] = "italia"
            parts.append(_downcast(chunk.assign(split=prefix.removeprefix("x_"))))
        print(f"[loader] {path.name}: done")
    df = pd.concat(parts, ignore_index=True)
    if C.ID not in df or df[C.ID].isna().any():
        df[C.ID] = np.arange(len(df))
    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    print(f"[loader] {len(df):,} speeches -> {cache}")
    return df


def parse_dates(df: pd.DataFrame) -> pd.Series:
    """Speech dates as datetimes (invalid dates such as '2015-00-26' become NaT)."""
    return pd.to_datetime(df[C.DATE], errors="coerce", format="%Y-%m-%d")


def lexicon_hits(df: pd.DataFrame) -> np.ndarray:
    """Number of NRC-rated words per speech (stored as log1p in the data)."""
    return np.expm1(df["nrc_hit_count_log"].fillna(0).to_numpy(np.float64)).round()


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """Provided numeric companion measures (excludes id / text / date / source / targets)."""
    skip = {C.ID, C.TEXT, C.DATE, C.SOURCE, "split", *C.TARGETS}
    return [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
