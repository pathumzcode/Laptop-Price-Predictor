# Predictor security configuration

- Set SECRET_KEY to a persistent, high-entropy secret shared by all workers.
- Set COOKIE_SECURE=true when serving over HTTPS. Local HTTP development requires false.
- Set MODEL_SHA256 to the SHA-256 digest of the trusted predictor_normalized.pickle artifact. Without this setting, no integrity verification is performed. Never load untrusted pickle files; restrict write access to the model and deployment configuration. The digest is checked against the same bytes that are loaded.
- EUR_TO_USD overrides the default 1.17 conversion rate; this is a configured estimate, not a live exchange rate.
- The in-process limiter allows 30 POSTs per IP per minute. It is not distributed and uses the direct peer address; configure a trusted reverse proxy and shared rate limiting for production. Do not trust arbitrary forwarded headers.
- The CSP permits inline scripts and styles for the existing template and Google Fonts. A future improvement is to move inline code to static assets and use a stricter CSP.

Run the regression tests from this directory with `python -m unittest test_security` in the project's Python environment. Tests mock prediction and do not validate model accuracy.
