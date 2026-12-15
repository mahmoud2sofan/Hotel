from pathlib import Path
import sys,re,shutil
from urllib.parse import unquote_plus
sys.path.insert(0,'.')
import app
out=Path('browser/dist')
for d in ['static','figures']:
    shutil.copytree(Path('.')/d,out/d,dirs_exist_ok=True)
slug=lambda n:n.lower().replace(' ','-')
def html(path):
    s=client.get(path).get_data(as_text=True)
    assert 'HotelSense' in s
    s=re.sub('href="/evaluation[?]model=([^"]+)"',lambda m:'href="/evaluation-'+slug(unquote_plus(m.group(1)))+'.html"',s)
    s=re.sub('href="/dataset[?]data=([^"]+)"',r'href="/dataset-\1.html"',s)
    s=re.sub(r'href="/(evaluation|prediction|dataset|training|about|importance)(?=["?])',r'href="/\1.html',s)
    s=s.replace('</head>','<script type="module" src="/site.mjs"></script></head>')
    s=s.replace('A new fit stays in memory until restart and leaves the study results unchanged.','New fits stay in this browser and leave the study results unchanged.')
    s=s.replace('The button above repeats one fit using the chosen settings.', 'Training runs locally in a browser worker. It downloads about 38 MB of Python packages on first use. Keep this tab open. A large model can take several minutes on a phone. Browser libraries may give slightly different refit results. Saved model scores use the original study pipelines.')
    s=s.replace('Load a fitted classifier or train a fresh copy with the selected settings.', 'Load a fitted classifier or train a copy on this device.')
    s=s.replace('</form>\n\n<div class="note">','</form>\n<div class="notice" role="status" hidden></div>\n<div class="note">')
    s=s.replace('HotelSense &nbsp; / &nbsp; Machine Learning 10672311','HotelSense &nbsp; / &nbsp; Browser edition')
    return s
with app.app.test_client() as client:
    for n in ['','prediction','dataset','training','evaluation','importance','about']:
        (out/((n or 'index')+'.html')).write_text(html('/'+n))
    for name in app.scores.index:
        (out/('evaluation-'+slug(name)+'.html')).write_text(html('/evaluation?model='+name))
    for key in app.datasets:
        (out/('dataset-'+key+'.html')).write_text(html('/dataset?data='+key))
assert 'class="notice"' in (out/'training.html').read_text()
path=out/'static/app.js'
s=path.read_text().split('if ($(\'#train\'))')[0]
path.write_text(s)
