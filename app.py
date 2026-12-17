"""HotelSense — interactive companion to the two executed notebooks."""
from calendar import month_name
from datetime import date
from functools import lru_cache
import base64
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from flask import Flask, abort, render_template, request, Response
from sklearn.base import clone

root = Path(__file__).resolve().parent
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32_768
nav = {'home': 'Home', 'dataset': 'Dataset', 'training': 'Training',
       'evaluation': 'Evaluation', 'prediction': 'Prediction',
       'importance': 'Feature importance', 'about': 'About'}
datasets = {'all': 'All hotels', 'city': 'City Hotel', 'resort': 'Resort Hotel'}
study = json.loads((root / 'models/study.json').read_text())
scores = pd.DataFrame.from_dict(study['models'], orient='index').sort_values('combined', ascending=False)
params = scores.pop('parameters').to_dict()
counts = pd.DataFrame(scores.pop('counts').to_dict()).T
best = scores.index[0]
importance_data = pd.DataFrame(study['importance'])
ids = {'agent': str, 'company': str}
train = pd.read_csv(root / 'data/train.csv', dtype=ids)
test = pd.read_csv(root / 'data/test.csv', dtype=ids)
features = train.columns.drop('is_canceled').tolist()
groups = {
    'Stay': ['hotel','arrival_date_year','arrival_date_month','arrival_date_day_of_month',
             'lead_time','reserved_room_type','stays_in_week_nights','stays_in_weekend_nights'],
    'Guests and history': ['adults','children','babies','country','is_repeated_guest',
                           'previous_cancellations','previous_bookings_not_canceled'],
    'Booking details': ['market_segment','distribution_channel','customer_type','meal',
                        'arrival_date_week_number','deposit_type','adr','agent','company']
}
labels = {'adr':'Average daily rate (€)', 'arrival_date_week_number':'Recorded arrival week',
          'agent':'Agent ID (0 if missing)', 'company':'Company ID (0 if missing)',
          'arrival_date_year':'Arrival year', 'arrival_date_month':'Arrival month',
          'arrival_date_day_of_month':'Arrival day', 'lead_time':'Lead time (days)',
          'reserved_room_type':'Reserved room', 'stays_in_week_nights':'Weeknights',
          'stays_in_weekend_nights':'Weekend nights', 'previous_cancellations':'Prior cancellations',
          'is_repeated_guest':'Returning guest', 'previous_bookings_not_canceled':'Prior kept bookings',
          'distribution_channel':'Sales channel', 'country':'Country code'}
options = {f:sorted(set(train[f].dropna()) | set(test[f].dropna())) for f in train.select_dtypes('object')}
options['arrival_date_month'] = list(month_name)[1:]
options['country'].append('Unknown')
options['is_repeated_guest'] = [0,1]
options['arrival_date_year'] = [2015,2016,2017]
maximum = {f:int(max(train[f].max(), test[f].max())) for f in train.select_dtypes('number')}
maximum['adr'] = 1000
maximum['arrival_date_day_of_month'] = 31
histograms = {}
for field, limit in [('lead_time',365),('total_nights',20),('total_guests',10)]:
    hist, edges = np.histogram(train[field].dropna().clip(upper=limit), bins=min(34,limit+1), range=(0,limit+1))
    histograms[field] = (limit, [round(100*int(v)/hist.max(),2) for v in hist])
trained = {}
train_lock = Lock()


def sample_row():
    index = request.values.get('sample', 1, type=int)
    index = min(len(test), max(1,index))
    row = test.iloc[index-1][features].to_dict()
    if pd.isna(row['country']):
        row['country'] = 'Unknown'
    return index, row


def subset(frame, key):
    if key == 'all':
        return frame
    return frame[frame.hotel == datasets[key]]


def choice(field, choices, default):
    values = request.form if request.method == 'POST' else request.args
    value = values.get(field, default)
    if value not in choices:
        abort(400)
    return value


@lru_cache(maxsize=5)
def load_model(name):
    if name == 'Naive Bayes':
        name = 'Gaussian NB'
    model = joblib.load(root / 'models' / (name.replace(' ','_')+'.joblib'))
    if name in ['Random Forest','XGBoost']:
        model.named_steps['model'].set_params(n_jobs=1)
    return model


def parse_booking(form):
    booking = {}
    for fields in groups.values():
        for field in fields:
            value = form.get(field, '')
            if field in options and value not in [str(x) for x in options[field]]:
                raise ValueError('Choose a value from each list.')
            if field == 'children' and value == '':
                value = np.nan
            elif field == 'adr':
                try:
                    value = float(value)
                except ValueError:
                    raise ValueError('Enter a numeric daily rate.') from None
                if not 0 <= value <= 1000:
                    raise ValueError('Daily rate must be between 0 and 1000.')
            elif train[field].dtype != 'object':
                if not value.isascii() or not value.isdigit() or len(value) > 4:
                    raise ValueError('Enter whole numbers for the booking counts.')
                value = int(value)
                if value > maximum[field] or (field == 'arrival_date_week_number' and value < 1):
                    raise ValueError('A count exceeds the range used in this study.')
            booking[field] = value
    try:
        date(booking['arrival_date_year'], list(month_name).index(booking['arrival_date_month']),
             booking['arrival_date_day_of_month'])
    except ValueError:
        raise ValueError('Select a valid calendar date.') from None
    booking['total_guests'] = booking['adults'] + booking['children'] + booking['babies']
    booking['total_nights'] = booking['stays_in_week_nights'] + booking['stays_in_weekend_nights']
    if booking['total_guests'] == 0 or (pd.isna(booking['children']) and booking['adults']+booking['babies']==0):
        raise ValueError('A booking needs at least one guest.')
    return booking


@app.before_request
def check_form():
    if request.method == 'POST' and request.headers.get('Sec-Fetch-Site') == 'cross-site':
        abort(403)


@app.after_request
def privacy(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    if response.mimetype == 'text/html':
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.context_processor
def shared():
    return dict(nav=nav, scores=scores, best=best, datasets=datasets, repository='https://github.com/mahmoud2sofan/Hotel')


@app.get('/health')
def health():
    return {'status':'ok','models':len(scores),'test_bookings':len(test)}


@app.get('/figures/<filename>')
def figure(filename):
    if not filename.endswith('.png') or filename[:-4] not in study['figures']:
        abort(404)
    return Response(base64.b64decode(study['figures'][filename[:-4]]), mimetype='image/png')


@app.get('/')
def home():
    number, row = sample_row()
    return render_template('home.html', row=row, sample=number, size=len(test),
                           histograms=histograms, labels=labels, groups=groups)


@app.get('/dataset')
def dataset():
    key = choice('data',datasets,'all')
    data = subset(train,key)
    other = subset(test,key)
    cols = ['hotel','lead_time','total_nights','total_guests','country','market_segment','is_canceled']
    total = len(data)+len(other)
    canceled = int(data.is_canceled.sum() + other.is_canceled.sum())
    return render_template('dataset.html', key=key, preview=data[cols].head(7),
                           total=total, canceled=canceled, n_train=len(data), n_test=len(other))


@app.route('/training', methods=['GET','POST'])
def training():
    name = choice('model',scores.index,best)
    key = choice('data',datasets,'all')
    selected = subset(train,key)
    message = None
    source = 'saved'
    if request.method == 'POST':
        action = choice('action',['train','load'],'load')
        if action == 'load':
            load_model(name)
            message = f'{name} loaded from the saved study. It was trained on all {len(train):,} training bookings.'
        elif not train_lock.acquire(blocking=False):
            message = 'A training run is already in progress. Try again when it finishes.'
        else:
            try:
                start = perf_counter()
                pipeline = clone(load_model(name))
                pipeline.fit(selected[features], selected.is_canceled)
                trained[name,key] = pipeline
                source = key
                message = f'{name} trained on {len(selected):,} rows in {perf_counter()-start:.1f} seconds.'
            finally:
                train_lock.release()
    return render_template('training.html', model=name, key=key, sizes={k:len(subset(train,k)) for k in datasets},
                           message=message, source=source, tuning=scores, params=params)


@app.get('/evaluation')
def evaluation():
    name = choice('model',scores.index,best)
    return render_template('evaluation.html', model=name, metric=scores.loc[name],
                           cm=counts.loc[name], file=name.replace(' ','_'), tuning=scores)


@app.route('/prediction',methods=['GET','POST'])
def prediction():
    name = choice('model',scores.index,best)
    source = choice('source',['saved',*datasets],'saved')
    number, row = sample_row()
    error = result = None
    if source!='saved' and (name,source) not in trained:
        error = 'This training run is no longer in memory. Train it again or run the saved model.'
        source = 'saved'
    elif request.method == 'POST':
        try:
            row = parse_booking(request.form)
            pipeline = load_model(name) if source=='saved' else trained[name,source]
            frame = pd.DataFrame([row],columns=features)
            label = int(pipeline.predict(frame)[0])
            value = float(pipeline.decision_function(frame)[0]) if name=='SVM' else float(pipeline.predict_proba(frame)[0,1])
            result = {'label':'Canceled' if label else 'Kept','value':value}
        except ValueError as exc:
            error = str(exc)
            for field in features:
                if field in request.form:
                    row[field] = request.form[field]
    return render_template('prediction.html', model=name, row=row, source=source, groups=groups, sample=number,
                           labels=labels, options=options, error=error, result=result, maximum=maximum,
                           available=[{'model':m,'key':k,'title':datasets[k]} for m,k in list(trained)])


@app.get('/importance')
def importance():
    return render_template('importance.html', ranked=importance_data)


@app.get('/about')
def about():
    return render_template('about.html')


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT',5000)),debug=False)
