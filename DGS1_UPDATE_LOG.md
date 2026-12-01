# DGS1 preparation update log

Prepared by Tessa Chen with AI assistance on October 23, 2026.

## Scope and starting version

This update builds on Nguyen's revised `Feature_Engineering.py` and README supplied from the separate GitHub checkout. Those supplied files are preserved here as `Feature_Engineering_original.py.txt` and `README_updated_original.md`. The corrected runnable copy is `Feature_Engineering.py` in this folder. The external GitHub checkout and the older `main.py` are unchanged. Use the corrected Feature_Engineering script for this preparation task; main.py still contains the earlier methodology. Sarsen's capstone data and results are unchanged.

## Changes in execution order

1. Preserve the supplied revised script before editing. An exact line-by-line record is in `Feature_Engineering_changes.diff`. The one-time assembly script is `update_feature_workflow.py`; it is an instructor provenance tool, not the student's normal entry point.
2. Read the saved `Data/BTC-USD.csv` instead of downloading new observations on each run. The loader handles this snapshot's two-row price/ticker header and separate Date row. Removing `raw_data.dropna()` prevents silently discarding Bitcoin dates; date continuity is checked instead. No new market data were downloaded and neither source CSV was edited. Unused yfinance, sklearn, ruptures and plotting imports were removed because this feature-only script no longer uses them. This is dependency simplification, not a correction of those packages.
3. Preserve the student's log-return, lag, rolling-volatility-proxy, rolling-price-statistic, EMA, MACD, RSI, stochastic and ROC calculation blocks exactly. The current volatility proxy is a rolling mean of squared returns; it is not the sample standard deviation used as descriptive context in Sarsen's capstone. We have not replaced it or added a forecasting target to the thesis dataset.
4. Add `dgs1_alignment.py`. Parse FRED missing-value markers as missing; reject unexpected nonnumeric values and duplicate dates. Rates remain in their original percent units. Missing rate observations do not become zeros.
5. Replace the outer merge plus `DGS1.shift(1)`. Moving values by one row also moves missing values, leaves weekend gaps and does not explicitly encode publication availability. The replacement assigns each valid rate an assumed availability date: the next Board business day after its observation date. It uses observed US federal holidays plus the January 9, 2025 national day of mourning closure. This matches the availability convention used in the capstone reference analysis. Friday observations generally first become eligible on Monday, or later after a holiday; weekends continue using the most recent already eligible rate.
6. Join backward on availability date using the complete Bitcoin calendar. This is a last-known-value carry-forward, with no interpolation and no filling from the future. If no earlier rate is available at the beginning, leave that value missing. Keep `rate_observation_date` and `rate_available_date` so the source of every filled value can be audited.
7. Save `prepared_data/bitcoin_daily_features.csv` before initialization trimming. It includes the complete 1,826-day Bitcoin history, September 17, 2021 through September 16, 2026, with expected initial feature/rate missing values. This preserves a reusable common daily base without imposing the thesis's longest feature window on other studies.
8. Retain the student's existing `Volatility_100_days` initialization filter for the thesis output. Save `prepared_data/bitcoin_engineered_features.csv`: 1,726 rows, December 26, 2021 through September 16, 2026. There are now 37 columns, including two rate audit dates. All thesis columns, including DGS1, have zero missing values. No Bitcoin interior date is removed to fix interest-rate missing values.
9. Save the source-to-availability mapping as `prepared_data/dgs1_availability_schedule.csv`. Add assertions for unique, sorted, consecutive Bitcoin dates and rate availability no later than the Bitcoin row date. Save a repeatable run report to `prepared_data/validation_log.txt`.
10. Update the copied README's DGS1 explanation and add running instructions. Its earlier row/column and missing-count statement is historical; the run log gives the corrected counts. The exact download timestamp remains undocumented; a requested date interval is not a download timestamp.
11. Run `verify_dgs1_update.py`. It checks that the student's feature blocks are textually unchanged, independently checks every joined daily rate against all eligible source records, and tests synthetic weekend, observed-holiday, initial-missing and January 9 closure cases. Source-file SHA256 hashes and results are saved in `prepared_data/independent_verification_log.txt`.

## Availability assumption and interpretation

The next-business-day rule is an explicit conservative modeling proxy, not a reconstruction of all historical publication timestamps. FRED revisions and website ingestion delays are not reconstructed. Therefore the data should not be described as proven real-time vintage data or as guaranteeing the absence of every form of look-ahead bias. The previous README statement about fixed 6 PM ET and 7 PM ET times is removed; it was not sufficient to justify a row shift, and UTC-to-Eastern conversion also depends on daylight saving time.

For a future next-day forecasting study, specify the forecast origin and target separately. Current-day OHLC/volume and indicators cannot be assumed available before that day's close. The two new rate audit-date columns are metadata, not additional model predictors; downstream code must explicitly exclude them from numeric predictor lists. No downstream models or change-point results were rerun in this update.

Official calendar references:

- Board observed holidays: https://www.federalreserve.gov/aboutthefed/k8.htm
- January 9, 2025 postponed statistical releases: https://www.federalreserve.gov/newsevents/2025-january.htm

## Normal use

Run `python Feature_Engineering.py` from this folder or by its full path. It uses locally installed pandas and numpy; there is no package installation or environment setup. All generated files are saved beside the script in `prepared_data`, regardless of the working directory. Rerunning replaces the same output files. Run `python verify_dgs1_update.py` afterward for the independent checks.
