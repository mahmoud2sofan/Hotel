"""Exercise the public Flask views using the saved study outputs."""
import unittest
import pandas as pd
from app import app, groups, scores, test, results


class HotelSenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.reference = pd.read_csv(results / 'test_predictions.csv')

    def booking(self, index):
        row = test.iloc[index]
        data = {}
        for fields in groups.values():
            for field in fields:
                value = row[field]
                if pd.isna(value):
                    value = 'Unknown' if field == 'country' else ''
                data[field] = value if isinstance(value, str) else str(int(value))
        return data

    def test_views(self):
        for path in ['/', '/dataset?data=city', '/training', '/evaluation', '/prediction', '/importance', '/about']:
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(self.client.get('/health').json['models'], 5)
        self.assertEqual(self.client.get('/evaluation?model=invalid').status_code, 400)

    def test_study_predictions(self):
        indices = [0, 1, test.country.isna().idxmax(), test.lead_time.idxmax()]
        for index in indices:
            for name in scores.index:
                with self.subTest(model=name, row=index):
                    data = dict(self.booking(index), model=name, sample=index+1)
                    page = self.client.post('/prediction', data=data).get_data(as_text=True)
                    label = 'Canceled' if self.reference.loc[index, name+'_label'] else 'Kept'
                    self.assertIn(f'<strong>{label}</strong>', page)
                    score = self.reference.loc[index, name+'_score']
                    value = f'Decision score {score:.3f}' if name == 'SVM' else f'Cancellation score {score:.1%}'
                    self.assertIn(value, page)

    def test_validation(self):
        invalid = dict(self.booking(0), arrival_date_month='February', arrival_date_day_of_month='31')
        self.assertIn(b'valid calendar date', self.client.post('/prediction', data=invalid).data)
        invalid = dict(self.booking(0), adults='0', children='0', babies='0')
        self.assertIn(b'at least one guest', self.client.post('/prediction', data=invalid).data)

    def test_training(self):
        for action, message in [('load', b'loaded'), ('train', b'27,879')]:
            data = dict(model='Decision Tree', data='resort', action=action)
            self.assertIn(message, self.client.post('/training', data=data).data)
        data = dict(self.booking(1), model='Decision Tree', source='resort')
        self.assertIn(b'Decision Tree predicts', self.client.post('/prediction', data=data).data)


if __name__ == '__main__':
    unittest.main()
