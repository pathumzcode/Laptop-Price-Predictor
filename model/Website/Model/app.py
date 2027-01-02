from flask import Flask, render_template, request, session, abort
import hashlib
import math
import hmac
import secrets
import time
import re
from threading import Lock
from functools import lru_cache
import os
import pickle
from pathlib import Path
import pandas as pd

app = Flask(__name__)
APP_ENV = os.environ.get('APP_ENV', 'development').strip().lower()
IS_PRODUCTION = APP_ENV == 'production'
SECRET_KEY = os.environ.get('SECRET_KEY')
MODEL_SHA256 = os.environ.get('MODEL_SHA256', '').strip().lower()

if IS_PRODUCTION and not SECRET_KEY:
    raise RuntimeError('SECRET_KEY must be configured when APP_ENV=production.')
if IS_PRODUCTION and not MODEL_SHA256:
    raise RuntimeError('MODEL_SHA256 must be configured when APP_ENV=production.')
if MODEL_SHA256 and not re.fullmatch(r'[0-9a-f]{64}', MODEL_SHA256):
    raise RuntimeError('MODEL_SHA256 must be a 64-character SHA-256 hex digest.')

app.config.update(
    SECRET_KEY=SECRET_KEY or secrets.token_hex(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=os.environ.get(
        'COOKIE_SECURE', 'true' if IS_PRODUCTION else 'false'
    ).lower() == 'true',
    MAX_CONTENT_LENGTH=16 * 1024,
)
if not SECRET_KEY:
    app.logger.warning('SECRET_KEY is not configured; sessions will not survive restarts.')
EUR_TO_USD = float(os.environ.get('EUR_TO_USD', '1.17'))
_rate_lock = Lock()
_rate_windows = {}


def csrf_token():
    if 'csrf_token' not in session:
        session['csrf_token'] = secrets.token_urlsafe(32)
    return session['csrf_token']


@app.context_processor
def security_context():
    return {'csrf_token': csrf_token}


@app.before_request
def protect_prediction():
    if request.endpoint != 'index' or request.method != 'POST':
        return
    # Per-process limiter. Use a shared proxy limiter for multi-worker deployments.
    now = time.monotonic()
    client = request.remote_addr or 'unknown'
    with _rate_lock:
        for key in list(_rate_windows):
            if now - _rate_windows[key][0] >= 60:
                del _rate_windows[key]
        if client not in _rate_windows and len(_rate_windows) >= 10000:
            abort(429)
        start, count = _rate_windows.get(client, (now, 0))
        if count >= 30:
            abort(429)
        _rate_windows[client] = (start, count + 1)
    supplied = request.form.get('csrf_token', '')
    expected = session.get('csrf_token', '')
    if not expected or not hmac.compare_digest(expected.encode(), supplied.encode()):
        abort(400)


@app.after_request
def security_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    )
    response.headers['Cache-Control'] = 'no-store'
    return response


@lru_cache(maxsize=1)
def load_model():
    # Pickle can execute code: deploy only trusted, read-only model artifacts.
    data = Path(__file__).with_name('predictor_normalized.pickle').read_bytes()
    expected_hash = MODEL_SHA256
    if expected_hash and not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected_hash):
        raise RuntimeError('The model integrity check failed.')
    return pickle.loads(data)


def valid_weight(value):
    return bool(value and re.fullmatch(r'(?:0|[1-4])(?:\.[0-9]{1,2})?', value)
                and 0.69 <= float(value) <= 4.70)


MODEL_PATH = Path(__file__).with_name('predictor_normalized.pickle')
DATASET_PATH = Path(__file__).resolve().parents[2] / 'data set' / 'laptop_price.csv'
FORM_COMPANIES = {'Acer', 'Apple', 'Asus', 'Dell', 'HP', 'Lenovo', 'MSI', 'Toshiba'}
RAM_VALUES = {2, 4, 6, 8, 12, 16, 24, 32, 64}
MIN_WEIGHT_KG = 0.69
MAX_WEIGHT_KG = 4.7
ALLOWED_VALUES = {
    'company': {'acer', 'apple', 'asus', 'dell', 'hp', 'lenovo', 'msi', 'other', 'toshiba'},
    'typename': {'2in1convertible', 'gaming', 'netbook', 'notebook', 'ultrabook', 'workstation'},
    'opsys': {'linux', 'mac', 'other', 'windows'},
    'cpuname': {'amd', 'intelcorei3', 'intelcorei5', 'intelcorei7', 'other'},
    'gpuname': {'amd', 'intel', 'nvidia'},
}


def form_features(ram, weight, company, typename, opsys, cpu, gpu, touchscreen, ips):
    return {
        'Ram_GB': float(ram),
        'Weight_KG': float(weight),
        'Company': {
            'acer': 'Acer', 'apple': 'Apple', 'asus': 'Asus',
            'dell': 'Dell', 'hp': 'HP', 'lenovo': 'Lenovo',
            'msi': 'MSI', 'toshiba': 'Toshiba', 'other': 'Other',
        }[company],
        'TypeName': {
            '2in1convertible': '2 in 1 Convertible', 'gaming': 'Gaming',
            'netbook': 'Netbook', 'notebook': 'Notebook',
            'ultrabook': 'Ultrabook', 'workstation': 'Workstation',
        }[typename],
        'OpSys': {'windows': 'Windows', 'mac': 'Mac', 'linux': 'Linux', 'other': 'Other'}[opsys],
        'CPU': {
            'intelcorei3': 'Intel Core i3', 'intelcorei5': 'Intel Core i5',
            'intelcorei7': 'Intel Core i7', 'amd': 'AMD', 'other': 'Other',
        }[cpu],
        'GPU': {'intel': 'Intel', 'amd': 'AMD', 'nvidia': 'Nvidia'}[gpu],
        'Touchscreen': 'Yes' if touchscreen else 'No',
        'IPS': 'Yes' if ips else 'No',
    }


@lru_cache(maxsize=1)
def load_price_dataset():
    data = pd.read_csv(DATASET_PATH, encoding='latin-1')
    features = pd.DataFrame(index=data.index)
    features['Ram_GB'] = data['Ram'].str.replace('GB', '', regex=False).astype(float)
    features['Weight_KG'] = data['Weight'].str.replace('kg', '', regex=False).astype(float)
    features['Company'] = data['Company'].where(data['Company'].isin(FORM_COMPANIES), 'Other')
    features['TypeName'] = data['TypeName']
    features['OpSys'] = 'Other'
    features.loc[data['OpSys'].str.startswith('Windows'), 'OpSys'] = 'Windows'
    features.loc[data['OpSys'].isin(['macOS', 'Mac OS X']), 'OpSys'] = 'Mac'
    features.loc[data['OpSys'].eq('Linux'), 'OpSys'] = 'Linux'
    features['CPU'] = 'Other'
    features.loc[data['Cpu'].str.contains('Intel Core i3', regex=False), 'CPU'] = 'Intel Core i3'
    features.loc[data['Cpu'].str.contains('Intel Core i5', regex=False), 'CPU'] = 'Intel Core i5'
    features.loc[data['Cpu'].str.contains('Intel Core i7', regex=False), 'CPU'] = 'Intel Core i7'
    features.loc[data['Cpu'].str.startswith('AMD'), 'CPU'] = 'AMD'
    features['GPU'] = 'Intel'
    features.loc[data['Gpu'].str.startswith('Nvidia'), 'GPU'] = 'Nvidia'
    features.loc[data['Gpu'].str.startswith('AMD'), 'GPU'] = 'AMD'
    features['Touchscreen'] = data['ScreenResolution'].str.contains(
        'Touchscreen', regex=False
    ).map({True: 'Yes', False: 'No'})
    features['IPS'] = data['ScreenResolution'].str.contains(
        'IPS', regex=False
    ).map({True: 'Yes', False: 'No'})
    features['Price_USD'] = data['Price_euros'].astype(float) * EUR_TO_USD
    return features


def find_matching_dataset_price(selected_features):
    data = load_price_dataset()
    matches = (
        data['Ram_GB'].eq(selected_features['Ram_GB'])
        & data['Weight_KG'].round(2).eq(round(selected_features['Weight_KG'], 2))
    )
    for column in ('Company', 'TypeName', 'OpSys', 'CPU', 'GPU', 'Touchscreen', 'IPS'):
        matches &= data[column].eq(selected_features[column])

    matching_prices = data.loc[matches, 'Price_USD']
    if matching_prices.empty:
        return None, 0
    return round(float(matching_prices.mean()), 2), len(matching_prices)


def prediction(lst, ram, weight, company, typename, opsys, cpu, gpu, touchscreen, ips):
    model = load_model()

    form_values = form_features(
        ram, weight, company, typename, opsys, cpu, gpu, touchscreen, ips
    )
    return model.predict(pd.DataFrame([form_values]))[0]

@app.route('/', methods =['POST', 'GET'])
def index():
    pred_value = 0
    error = None
    actual_price = None
    matching_laptops = 0
    comparison_error = None
    actual_chart_y = None
    predicted_chart_y = None
    backend_logs = []
    if request.method == 'POST':
        backend_logs.append('[REQUEST] POST / HTTP/1.1 from 127.0.0.1')
        values = {field: request.form.get(field) for field in ALLOWED_VALUES}
        invalid_fields = [
            field for field, allowed in ALLOWED_VALUES.items()
            if values[field] not in allowed
        ]

        if invalid_fields:
            error = 'Please select a valid value for every laptop field.'
            backend_logs.append(f'[ERROR] Invalid fields detected: {", ".join(invalid_fields)}')
        else:
            try:
                ram_value = float(request.form.get('ram', ''))
                weight_value = float(request.form.get('weight', ''))
                valid_ram = (
                    math.isfinite(ram_value)
                    and ram_value.is_integer()
                    and ram_value in RAM_VALUES
                )
                valid_weight = (
                    valid_weight(request.form.get('weight'))
                )
            except (TypeError, ValueError):
                valid_ram = False
                valid_weight = False

            if not valid_ram or not valid_weight:
                error = 'Enter a supported RAM value (2–64 GB) and a weight from 0.69–4.7 kg.'
                backend_logs.append(f'[ERROR] Parameter validation failed: ram={request.form.get("ram")}, weight={request.form.get("weight")}')

        if error is None:
            touchscreen = bool(request.form.getlist('touchscreen'))
            ips = bool(request.form.getlist('ips'))
            backend_logs.append(f'[CONFIG] Parameters: RAM={int(ram_value)}GB, Weight={weight_value}kg, OEM={values["company"]}, Type={values["typename"]}, OS={values["opsys"]}, CPU={values["cpuname"]}, GPU={values["gpuname"]}, Touch={touchscreen}, IPS={ips}')
            try:
                backend_logs.append('[PIPELINE] Encoding feature vector for model input...')
                selected_features = form_features(
                    ram_value, weight_value, values['company'],
                    values['typename'], values['opsys'], values['cpuname'],
                    values['gpuname'], touchscreen, ips
                )
                backend_logs.append('[MODEL] Loading weights: predictor_normalized.pickle')
                predicted_eur = float(prediction(
                    [], ram_value, weight_value, values['company'],
                    values['typename'], values['opsys'], values['cpuname'],
                    values['gpuname'], touchscreen, ips
                ))
                pred_value = round(predicted_eur * EUR_TO_USD, 2)
                backend_logs.append(f'[INFERENCE] Model raw output: EUR {predicted_eur:.2f}')
                backend_logs.append(f'[CONVERSION] EUR to USD conversion (@{EUR_TO_USD}): USD {pred_value:.2f}')
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                app.logger.exception('Laptop price prediction failed')
                error = 'Unable to calculate the estimate right now.'
                backend_logs.append('[ERROR] Prediction failed. Check server logs for details.')

            if error is None:
                try:
                    backend_logs.append('[DATASET] Scanning reference dataset laptop_price.csv (1,303 rows)...')
                    actual_price, matching_laptops = find_matching_dataset_price(selected_features)
                    if actual_price is not None:
                        backend_logs.append(f'[BENCHMARK] Matched {matching_laptops} configuration(s) in dataset with mean: USD {actual_price:.2f}')
                    else:
                        backend_logs.append('[BENCHMARK] No exact dataset matches found for selected configuration.')
                except (OSError, UnicodeError, ValueError, KeyError, pd.errors.ParserError) as exc:
                    app.logger.exception('Laptop price dataset lookup failed')
                    comparison_error = 'The dataset price comparison is currently unavailable.'
                    backend_logs.append('[WARNING] Dataset lookup unavailable. Check server logs for details.')

            if error is None and actual_price is not None:
                chart_max = max(actual_price, pred_value, 1)
                chart_top = 42
                chart_bottom = 142
                chart_height = chart_bottom - chart_top
                actual_chart_y = chart_bottom - (actual_price / chart_max * chart_height)
                predicted_chart_y = chart_bottom - (pred_value / chart_max * chart_height)

            if error is None:
                backend_logs.append(f'[SUCCESS] Execution complete. Estimated Price: ${pred_value:,.2f} USD')

        if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.headers.get('Accept') == 'application/json':
            return {
                'success': error is None,
                'pred_value': pred_value,
                'error': error,
                'actual_price': actual_price,
                'matching_laptops': matching_laptops,
                'backend_logs': backend_logs,
            }

    model_active = MODEL_PATH.is_file()
    return render_template(
        'index.html',
        pred_value=pred_value,
        eur_to_usd=EUR_TO_USD,
        error=error,
        model_active=model_active,
        actual_price=actual_price,
        matching_laptops=matching_laptops,
        comparison_error=comparison_error,
        actual_chart_y=actual_chart_y,
        predicted_chart_y=predicted_chart_y,
        backend_logs=backend_logs,
    )

if __name__ == '__main__':
    app.run(debug=False)