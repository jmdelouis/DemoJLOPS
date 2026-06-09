"""
data.py
-------
Download and pre-process the ENSO Nino3.4 monthly anomaly (ERSSTv5 base).

Source: NOAA CPC
  https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.91-20.ascii

File format (space-separated):
  YR  MON  NINO1+2  ANOM  NINO3  ANOM  NINO4  ANOM  NINO3.4  ANOM
Column index 9 (0-based) = Nino3.4 anomaly relative to 1991-2020 climatology.
"""

import numpy as np
import pandas as pd
import requests

NOAA_CPC_URL = (
    "https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.91-20.ascii"
)
# Fallback: PSL long anomaly series (1870-present, 1981-2010 base)
PSL_URL = (
    "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/nino34.long.anom.data"
)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _parse_noaa_cpc(text: str, start_year: int, end_year: int) -> pd.Series:
    """Parse the NOAA CPC Nino indices ASCII file."""
    records = []
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) < 10:
            continue
        try:
            year, month = int(parts[0]), int(parts[1])
            anom = float(parts[9])          # Nino3.4 ANOM column
        except (ValueError, IndexError):
            continue
        if year < start_year or year > end_year:
            continue
        if abs(anom) > 90:                  # missing-value sentinel
            continue
        records.append({"year": year, "month": month, "nino34": anom})

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(
        {"year": df["year"], "month": df["month"], "day": 1}
    )
    return df.set_index("date")["nino34"].sort_index()


def _parse_psl_long(text: str, start_year: int, end_year: int) -> pd.Series:
    """Parse the NOAA PSL long anomaly data file (year + 12 monthly values)."""
    records = []
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            year = int(parts[0])
        except ValueError:
            continue
        if year < start_year or year > end_year:
            continue
        for m_idx, val in enumerate(parts[1:13], start=1):
            try:
                v = float(val)
            except ValueError:
                continue
            if abs(v) > 90:
                continue
            records.append({"year": year, "month": m_idx, "nino34": v})

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(
        {"year": df["year"], "month": df["month"], "day": 1}
    )
    return df.set_index("date")["nino34"].sort_index()


def download_nino34(
    start_year: int = 1983,
    end_year: int = 2022,
    timeout: int = 30,
) -> pd.Series:
    """
    Download monthly Nino3.4 SST anomaly from NOAA CPC (ERSSTv5 base),
    falling back to NOAA PSL if the primary URL is unavailable.

    Parameters
    ----------
    start_year, end_year : int
        Inclusive year range to retain.
    timeout : int
        HTTP request timeout in seconds.

    Returns
    -------
    pd.Series
        Monthly Nino3.4 anomaly indexed by datetime (first day of month).
    """
    for url, parser in [
        (NOAA_CPC_URL, _parse_noaa_cpc),
        (PSL_URL, _parse_psl_long),
    ]:
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            series = parser(resp.text, start_year, end_year)
            if len(series) > 0:
                print(f"[data] Downloaded {len(series)} months from {url}")
                return series
        except Exception as exc:
            print(f"[data] Warning: {url} failed ({exc}). Trying fallback.")

    raise RuntimeError(
        "Could not download Nino3.4 data from any source. "
        "Check network connectivity or supply data manually."
    )


# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------

def to_quarterly(monthly: pd.Series) -> pd.Series:
    """
    Resample to quarterly means aligned on DJF, MAM, JJA, SON
    (QS-DEC convention: quarter starts in December).
    """
    return monthly.resample("QS-DEC").mean().dropna()


def preprocess(
    monthly: pd.Series,
    start_year: int = 1983,
    end_year: int = 2022,
    max_T: int = 160,
) -> tuple:
    """
    Full pre-processing pipeline:
      1. Filter to [start_year, end_year].
      2. Quarterly resampling (4 steps / year -> T = 160 for 40 years).
      3. Z-score normalisation.

    Returns
    -------
    y      : np.ndarray, shape (T,)  normalised Nino3.4 anomaly
    dates  : pd.DatetimeIndex        quarterly timestamps
    y_mean : float                   original mean (for back-transform)
    y_std  : float                   original std  (for back-transform)
    """
    series = monthly[
        (monthly.index.year >= start_year)
        & (monthly.index.year <= end_year)
    ]
    quarterly = to_quarterly(series).iloc[:max_T]
    dates = quarterly.index

    y_raw = quarterly.values.astype(float)
    y_mean = float(y_raw.mean())
    y_std = float(y_raw.std(ddof=1))
    y = (y_raw - y_mean) / y_std

    print(
        f"[data] T={len(y)} quarterly steps | "
        f"mean={y_mean:.3f} std={y_std:.3f} | "
        f"{dates[0].date()} to {dates[-1].date()}"
    )
    return y, dates, y_mean, y_std
