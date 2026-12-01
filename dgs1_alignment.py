"""Align saved FRED DGS1 observations to the Bitcoin calendar.

Availability is an explicit conservative proxy, not historical release metadata.
Rates remain in percent. No interpolation or backward filling is performed.
"""
import pandas as pd  # pyright: ignore[reportMissingModuleSource]
from pandas.tseries.holiday import USFederalHolidayCalendar  # pyright: ignore[reportMissingModuleSource]
from pandas.tseries.offsets import CustomBusinessDay  # pyright: ignore[reportMissingModuleSource]


def align_dgs1(bitcoin, rates):
    bitcoin = bitcoin.copy().sort_index()
    bitcoin.index = pd.to_datetime(bitcoin.index)
    if bitcoin.index.has_duplicates:
        raise ValueError("Duplicate Bitcoin dates")
    if not bitcoin.index.equals(pd.date_range(bitcoin.index.min(), bitcoin.index.max())):
        raise ValueError("Bitcoin dates must be consecutive calendar days")
    rates = rates.copy()
    rates["rate_observation_date"] = pd.to_datetime(rates["observation_date"], errors="raise")
    original = rates["DGS1"]
    values = pd.to_numeric(original, errors="coerce")
    allowed_missing = original.isna() | original.astype(str).str.strip().isin(["", ".", "NA", "nan"])
    if (values.isna() & ~allowed_missing).any():
        raise ValueError("Unexpected nonnumeric DGS1 value")
    rates["DGS1"] = values
    if rates["rate_observation_date"].duplicated().any():
        raise ValueError("Duplicate DGS1 observation dates")
    rates = rates.dropna(subset=["DGS1"]).sort_values("rate_observation_date")
    # Board observed federal holidays plus the January 9, 2025 closure.
    # Jan 9 releases were postponed to Jan 10; bank payment calendars differ.
    holidays = USFederalHolidayCalendar().holidays(
        rates["rate_observation_date"].min() - pd.Timedelta(days=370),
        rates["rate_observation_date"].max() + pd.Timedelta(days=370))
    holidays = holidays.union(pd.DatetimeIndex(["2025-01-09"]))
    business_day = CustomBusinessDay(holidays=holidays)
    rates["rate_available_date"] = rates["rate_observation_date"].map(lambda d: d + business_day)
    schedule = rates[["rate_observation_date", "rate_available_date", "DGS1"]].copy()
    # If availability dates tie, retain the most recent observation available.
    available = schedule.sort_values(["rate_available_date", "rate_observation_date"])
    available = available.drop_duplicates("rate_available_date", keep="last")
    daily = bitcoin.rename_axis("observation_date").reset_index()
    aligned = pd.merge_asof(daily, available, left_on="observation_date",
                            right_on="rate_available_date", direction="backward")
    matched = aligned["DGS1"].notna()
    assert (aligned.loc[matched, "rate_available_date"] <= aligned.loc[matched, "observation_date"]).all()
    assert (aligned.loc[matched, "rate_observation_date"] < aligned.loc[matched, "observation_date"]).all()
    assert len(aligned) == len(bitcoin)
    return aligned, schedule
