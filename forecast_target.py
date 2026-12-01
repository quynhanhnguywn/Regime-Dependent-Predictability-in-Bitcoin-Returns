"""Build an explicitly dated next-calendar-day forecasting dataset."""
import json
import numpy as np
import pandas as pd


def write_forecasting_data(features, output_dir):
    data = features.copy().sort_values('observation_date').reset_index(drop=True)
    data['origin_date'] = pd.to_datetime(data['observation_date'])
    assert data['origin_date'].is_unique
    assert data['origin_date'].diff().dropna().eq(pd.Timedelta(days=1)).all()
    # Build the lead before removing the terminal unlabeled origin.
    data['target_date'] = data['origin_date'].shift(-1)
    data['target_next_day_return'] = data['Log return'].shift(-1)
    complete = data['target_next_day_return'].notna() & data['target_date'].notna()
    forecast = data.loc[complete].copy()
    assert (forecast['target_date'] - forecast['origin_date']).eq(pd.Timedelta(days=1)).all()
    expected = np.log(data['Close'].shift(-1) / data['Close'])
    np.testing.assert_allclose(forecast['target_next_day_return'], expected.loc[complete], atol=1e-12, rtol=0)
    # Every feature is recorded by the origin close; dates are audit metadata.
    excluded = ['observation_date', 'origin_date', 'target_date',
                'rate_observation_date', 'rate_available_date', 'target_next_day_return']
    predictors = [c for c in forecast.columns if c not in excluded]
    assert forecast[predictors].notna().all().all()
    assert np.isfinite(forecast[predictors].to_numpy(dtype=float)).all()
    assert (forecast['rate_available_date'] <= forecast['origin_date']).all()
    forecast.to_csv(output_dir / 'bitcoin_forecasting_data.csv', index=False)
    manifest = {
        'response': 'target_next_day_return',
        'forecast_origin': 'After the close of the origin_date UTC Bitcoin daily bar',
        'horizon': 'One calendar day',
        'predictors': predictors,
        'excluded_metadata_and_response': excluded,
        'rows': len(forecast),
        'origin_start': str(forecast.origin_date.min().date()),
        'origin_end': str(forecast.origin_date.max().date()),
        'target_start': str(forecast.target_date.min().date()),
        'target_end': str(forecast.target_date.max().date()),
        'excluded_terminal_origin': str(data.origin_date.iloc[-1].date()),
        'note': 'The current Log return is an allowed predictor, never the response in this setup. No models have been fitted.'
    }
    (output_dir / 'forecasting_schema.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    (output_dir / 'forecast_target_validation_log.txt').write_text(
        f"PASS: {len(forecast)} labeled origins, {len(predictors)} allowed predictors.\n"
        "PASS: target equals next day's return and next/current close log ratio.\n"
        "PASS: every target is exactly one calendar day after origin; no future rate used.\n"
        f"Terminal origin {data.origin_date.iloc[-1].date()} excluded because its next close is not supplied.\n",
        encoding='utf-8')


def load_forecasting_xy(output_dir):
    """Explicit X/y selection avoids accidentally modeling the current return."""
    schema = json.loads((output_dir / 'forecasting_schema.json').read_text(encoding='utf-8'))
    data = pd.read_csv(output_dir / 'bitcoin_forecasting_data.csv',
                       parse_dates=['origin_date', 'target_date'])
    X = data.loc[:, schema['predictors']].copy()
    y = data.loc[:, schema['response']].copy()
    return data, X, y
