import unittest
from unittest.mock import patch
import app as predictor


class SecurityTests(unittest.TestCase):
    def setUp(self):
        predictor.app.config.update(TESTING=True)
        predictor._rate_windows.clear()
        self.client = predictor.app.test_client()

    def token(self):
        self.client.get('/')
        with self.client.session_transaction() as session:
            return session['csrf_token']

    def test_missing_csrf_rejected(self):
        self.assertEqual(self.client.post('/').status_code, 400)

    def test_headers(self):
        response = self.client.get('/')
        self.assertEqual(response.headers['X-Frame-Options'], 'DENY')
        self.assertIn("frame-ancestors 'none'", response.headers['Content-Security-Policy'])

    def test_weight_bounds(self):
        for value in ('0.69', '1.85', '4.70'):
            self.assertTrue(predictor.valid_weight(value))
        for value in ('0.68', '4.71', 'nan', 'inf', '-1', '1.234', ''):
            self.assertFalse(predictor.valid_weight(value))

    @patch.object(predictor, 'prediction', return_value=100)
    def test_prediction(self, prediction):
        data = dict(csrf_token=self.token(), ram='8', weight='1.85',
                    company='dell', typename='notebook', opsys='windows',
                    cpuname='intelcorei5', gpuname='intel')
        self.assertEqual(self.client.post('/', data=data).status_code, 200)
        prediction.assert_called_once()
        data['weight'] = '999'
        self.client.post('/', data=data)
        prediction.assert_called_once()

    @patch.object(predictor, 'prediction', side_effect=RuntimeError('private model path /secret/model.bin'))
    def test_prediction_error_does_not_leak_exception(self, prediction):
        token = self.token()
        data = dict(csrf_token=token, ram='8', weight='1.85',
                    company='dell', typename='notebook', opsys='windows',
                    cpuname='intelcorei5', gpuname='intel')
        response = self.client.post('/', data=data, headers={'Accept': 'application/json'})
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn('Unable to calculate', payload['error'])
        self.assertNotIn('private model path', str(payload['backend_logs']))

    def test_rate_limit(self):
        token = self.token()
        for _ in range(30):
            self.client.post('/', data={'csrf_token': token})
        self.assertEqual(self.client.post('/', data={'csrf_token': token}).status_code, 429)


if __name__ == '__main__':
    unittest.main()
