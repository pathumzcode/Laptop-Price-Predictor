# Predictor security configuration

## Production environment

Set `APP_ENV=production` before starting either application. Production startup requires:

- `SECRET_KEY`: a persistent, high-entropy secret shared by all Flask workers.
- `MODEL_SHA256`: the 64-character SHA-256 digest of the trusted `predictor_normalized.pickle` artifact.

The application fails to start in production if either value is missing. Generate the digest from the exact model artifact deployed with the application (for example, with `sha256sum predictor_normalized.pickle`) and provide the digest through your deployment secret/configuration manager. Do not commit secret values or the digest-specific deployment configuration to the repository.

Set `COOKIE_SECURE=true` when serving over HTTPS. It defaults to true in production and false in development; never disable it on a public HTTPS deployment.

## Model artifact

Pickle deserialization can execute code. Only load model files produced by a trusted build process. Restrict write access to the model artifact and deployment configuration, and verify the artifact digest using `MODEL_SHA256` before deserialization. A hash is useful only when the expected digest is delivered through a trusted channel separate from the artifact.

## Request protection

- The Flask application checks CSRF tokens and applies an in-process limit of 30 prediction POST requests per IP per minute.
- The in-process limiter is not shared between Gunicorn workers or multiple instances. Configure rate limiting at a trusted reverse proxy or gateway for production. Do not trust arbitrary forwarded client-IP headers.
- The Streamlit interface should also be placed behind a trusted reverse proxy/gateway with rate limits and resource limits. Streamlit's built-in request protections must remain enabled.
- The Flask response and Streamlit UI return generic prediction/dataset errors. Detailed exception information is written to server-side logs rather than sent to clients.

## Other settings

- `EUR_TO_USD` overrides the default 1.17 conversion estimate; it is not a live exchange rate.
- The Content Security Policy still permits inline scripts and styles for compatibility with the existing Flask templates. Moving inline code into static assets and removing `unsafe-inline` should be a separate template-aware change.

## Tests

Run the regression tests from `model/Website/Model` with:

```bash
python -m unittest test_security
```

Tests mock prediction and do not validate model accuracy. Also run dependency auditing (for example, `pip-audit`) in CI and keep dependency versions pinned and reviewed.
