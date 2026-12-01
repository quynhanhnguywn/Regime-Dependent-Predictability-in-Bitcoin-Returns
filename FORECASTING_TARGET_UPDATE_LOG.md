# Next day forecasting target update

Prepared by Tessa Chen with AI assistance on October 23, 2026.

## Reason for the change

The student's `Log return` formula correctly calculates the return ending on the row date. Positive shifts correctly create past-return lags. Neither operation creates a next-day response. The earlier main.py selected current Log return as y while retaining current Close, High, Low, Volume and derived indicators in X. Interpreting that pairing as a forecast made before the current close would use information not yet known. The revised feature-only script had not specified a modeling response.

## Changes in order

1. Add `forecast_target.py` without editing any student feature formulas or the completed DGS1 alignment.
2. After saving the feature-only file, call `write_forecasting_data`. Set origin_date to observation_date, target_date to the next row date, and target_next_day_return to the next row's Log return. Verify a complete calendar before creating leads.
3. Exclude only the final origin from the labeled forecasting export because its next-day close is not in the saved raw data. Do not invent, fill or set its target to zero. The feature-only export still retains that row.
4. Write `prepared_data/bitcoin_forecasting_data.csv` and `forecasting_schema.json`. The schema explicitly names the response and allowed predictors. Current Log return remains a predictor. Both rate audit dates, all other dates and the future target are excluded from X. The manifest is an allowed-feature list, not evidence that every feature has predictive value.
5. Add `load_forecasting_xy` as a safe optional loader. Use its explicit X/y selection in subsequent modeling; do not reuse the old main.py target selection. No scaling, feature selection, tuning or fitting is performed here.
6. Validate targets against both the next-row return and log(next Close/current Close). Verify each target date is exactly one day after its origin and each rate availability date is no later than its origin. Save `forecast_target_validation_log.txt`.
7. Rerun the feature script and existing independent DGS1 checks, then verify forecast targets against the saved raw Bitcoin prices independently.

## Forecast interpretation and downstream rules

The forecast is made after the close of the origin-date Bitcoin UTC daily bar, once its OHLC/volume and features are available; it predicts the next complete daily bar's return. This is not an intraday forecast or a forecast made before the origin close. Same-day indicators are legitimate only under that stated timing. The DGS1 availability proxy and vintage limitations in DGS1_UPDATE_LOG.md still apply.

Split the labeled dataset chronologically. For each validation/test forecast, use only training labels whose target_date is no later than that forecast's origin_date. Fit scalers and feature selection only on those training rows. Do not use full-sample retrospective change-point labels as predictors known in real time. No change-point or model results were rerun.

The earlier update_feature_workflow.py is a one-time historical assembly tool. Do not rerun it: it reconstructs the earlier DGS1-only version. The current entry point is Feature_Engineering.py.
