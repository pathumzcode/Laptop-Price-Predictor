from flask import Flask, render_template, request, session, abort
import hashlib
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
app.config.update(
    SECRET_KEY=os.environ.get('SECRET_KEY') or secrets.token_hex(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=os.environ.get('COOKIE_SECURE', 'false').lower() == 'true',
    MAX_CONTENT_LENGTH=16 * 1024,
)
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
    expected_hash = os.environ.get('MODEL_SHA256')
    if expected_hash and not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected_hash.lower()):
        raise RuntimeError('The model integrity check failed.')
    return pickle.loads(data)


def valid_weight(value):
    return bool(value and re.fullmatch(r'(?:0|[1-4])(?:\.[0-9]{1,2})?', value)
                and 0.69 <= float(value) <= 4.70)

ALLOWED_VALUES = {
    'ram': {'2', '4', '6', '8', '12', '16', '24', '32', '64'},
    'company': {'acer', 'apple', 'asus', 'dell', 'hp', 'lenovo', 'msi', 'other', 'toshiba'},
    'typename': {'2in1convertible', 'gaming', 'netbook', 'notebook', 'ultrabook', 'workstation'},
    'opsys': {'linux', 'mac', 'other', 'windows'},
    'cpuname': {'amd', 'intelcorei3', 'intelcorei5', 'intelcorei7', 'other'},
    'gpuname': {'amd', 'intel', 'nvidia'},
}

def prediction(lst, ram, weight, company, typename, opsys, cpu, gpu, touchscreen, ips):
    model = load_model()

    form_values = {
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
    return model.predict(pd.DataFrame([form_values]))[0]

@app.route('/', methods =['POST', 'GET'])
def index():
    pred_value = 0
    error = None
    if request.method == 'POST':
        values = {field: request.form.get(field) for field in ALLOWED_VALUES}
        invalid_fields = [
            field for field, allowed in ALLOWED_VALUES.items()
            if values[field] not in allowed
        ]

        values['weight'] = request.form.get('weight')
        if not valid_weight(values['weight']):
            invalid_fields.append('weight')

        if invalid_fields:
            error = 'Please select a valid value for every laptop field.'
        else:
            touchscreen = request.form.get('touchscreen') == 'on'
            ips = request.form.get('ips') == 'on'
            try:
                predicted_eur = float(prediction(
                    [], values['ram'], values['weight'], values['company'],
                    values['typename'], values['opsys'], values['cpuname'],
                    values['gpuname'], touchscreen, ips
                ))
                pred_value = round(predicted_eur * EUR_TO_USD, 2)
            except (OSError, RuntimeError, TypeError, ValueError):
                app.logger.exception('Laptop price prediction failed')
                error = 'Unable to calculate the estimate right now.'

    return render_template('index.html', pred_value=pred_value, error=error, model_active=True, eur_to_usd=EUR_TO_USD)

if __name__ == '__main__':
    app.run(debug=False)