r"""SpeechLabAI V3 grafikleri.

Tüm grafikler yalnızca deney çıktılarından (JSON/CSV/manifest) üretilir; elle girilmiş sonuç yoktur.
Çalıştırma (proje kök klasöründe):  python make_figures_v3.py
Çıktı: figures/v3/*.png
"""
import json, unicodedata
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

OUT = Path('figures/v3'); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .25, 'grid.linewidth': .6, 'legend.frameon': False, 'savefig.dpi': 220})
MODELS = ['baseline', 'E5', 'E6', 'E7']
LABEL = {'baseline': 'Whisper Small (hazır)', 'E5': 'E5: LoRA, 2.000 kayıt', 'E6': 'E6: LoRA, 5.120 kayıt', 'E7': 'E7: LoRA, 5.120 kayıt + gürültü'}
SHORT = {'baseline': 'Hazır', 'E5': 'E5', 'E6': 'E6', 'E7': 'E7'}
COLOR = {'baseline': '#7f7f7f', 'E5': '#2a6fb0', 'E6': '#e08a1e', 'E7': '#2e9e5b'}
MARK = {'baseline': 'o', 'E5': 's', 'E6': '^', 'E7': 'D'}
CONDS = ['clean', '20', '10', '5', '0']
XT = ['Temiz', '20 dB', '10 dB', '5 dB', '0 dB']
RUNS = {'E5': 'advanced_raw_r32_lr1e5_v2', 'E6': 'v3_full_r32_lr1e5', 'E7': 'v3_noise_r32_lr1e5'}


def rd(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def norm(s, lang):
    s = unicodedata.normalize('NFC', s)
    if lang == 'tr': s = s.replace('I', '\u0131').replace('\u0130', 'i').replace('i\u0307', 'i')
    return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in s.lower()).split())


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, bbox_inches='tight'); plt.close(fig); print('yazildi', OUT / name)


H = rd('experiments/v3_final_holdout/holdout_results.json')
R = H['results']
pct = lambda m, c, l, k: 100 * R[m][c]['metrics'][l][k]

# 1) Eğitim verisi dağılımı
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
v2 = {l: rd(f'data/expanded/{l}/train/manifest.json') for l in ('tr', 'en')}
v3 = {l: rd(f'data/full_raw/{l}/train/manifest.json') for l in ('tr', 'en')}
groups = ['Kayıt\n(E5)', 'Kayıt\n(E6/E7)', 'Farklı cümle\n(E5)', 'Farklı cümle\n(E6/E7)']
x = np.arange(len(groups)); w = .38
for j, (l, name, col) in enumerate([('tr', 'Türkçe', '#c0392b'), ('en', 'İngilizce', '#2a6fb0')]):
    vals = [len(v2[l]), len(v3[l]), len({norm(r['text'], l) for r in v2[l]}), len({norm(r['text'], l) for r in v3[l]})]
    b = ax[0].bar(x + (j - .5) * w, vals, w, label=name, color=col, alpha=.85)
    ax[0].bar_label(b, fmt='%d', fontsize=7, padding=1)
ax[0].set_xticks(x, groups, fontsize=8); ax[0].set_ylabel('Sayı'); ax[0].legend(fontsize=8); ax[0].set_title('(a) Eğitim kümesi büyüklüğü', fontsize=9)
bins = np.arange(0, 31, 1.5)
for l, name, col in [('tr', 'Türkçe', '#c0392b'), ('en', 'İngilizce', '#2a6fb0')]:
    s = np.array([r['seconds'] for r in v3[l]])
    ax[1].hist(s, bins=bins, alpha=.55, color=col, label=f'{name} (medyan {np.median(s):.1f} s)')
ax[1].set_xlabel('Kayıt süresi (s)'); ax[1].set_ylabel('Kayıt sayısı'); ax[1].legend(fontsize=8); ax[1].set_title('(b) Süre dağılımı, 5.120 kayıtlık eğitim kümesi', fontsize=9)
save(fig, 'v3_01_veri_dagilimi.png')

# 2) Eğitim dinamikleri
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for m, run in RUNS.items():
    h = rd(f'experiments/{run}/training_history.json'); e = [q['epoch'] for q in h]
    ax[0].plot(e, [q['train_loss'] for q in h], '-', color=COLOR[m], marker=MARK[m], ms=3, lw=1.2, label=f'{m} eğitim')
    ax[0].plot(e, [q['validation_loss'] for q in h], '--', color=COLOR[m], lw=1.2, label=f'{m} doğrulama')
    wer = [100 * q['metrics']['all']['wer'] for q in h]
    best = rd(f'experiments/{run}/best_validation.json')['epoch']
    ax[1].plot(e, wer, '-', color=COLOR[m], marker=MARK[m], ms=3, lw=1.2, label=m)
    ax[1].plot([best], [wer[e.index(best)]], marker='o', ms=10, mfc='none', mec=COLOR[m], mew=1.5)
base = 100 * rd('experiments/advanced_baseline/baseline.json')['metrics']['all']['wer']
if base: ax[1].axhline(base, color=COLOR['baseline'], ls=':', lw=1.2, label=f'Hazır model ({base:.2f})')
ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Kayıp'); ax[0].set_title('(a) Kayıp (E7 eğitim kaybı gürültülü veride)', fontsize=9); ax[0].legend(fontsize=6.5, ncol=2)
ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Doğrulama WER (%)'); ax[1].set_title('(b) Doğrulama WER (halka: seçilen epoch)', fontsize=9); ax[1].set_ylim(10.35, 11.7); ax[1].legend(fontsize=6.5, ncol=4, loc='upper center', handlelength=1.2, columnspacing=.8)
for a in ax: a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
save(fig, 'v3_02_egitim_dinamikleri.png')

# 3) SNR-WER ve SNR-CER (genel)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for k, (key, t) in enumerate([('wer', '(a) WER'), ('cer', '(b) CER')]):
    for m in MODELS:
        ax[k].plot(XT, [pct(m, c, 'all', key) for c in CONDS], marker=MARK[m], color=COLOR[m], lw=1.4, ms=4, label=LABEL[m])
    ax[k].set_ylabel(f'{key.upper()} (%)'); ax[k].set_xlabel('Koşul (sentetik beyaz Gauss gürültüsü)'); ax[k].set_title(t + ', bağımsız test-2 (200 kayıt)', fontsize=9)
ax[0].legend(fontsize=7)
save(fig, 'v3_03_snr_wer_cer.png')

# 4) Dil bazında SNR-WER
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for k, (l, t) in enumerate([('tr', '(a) Türkçe'), ('en', '(b) İngilizce')]):
    for m in MODELS:
        ax[k].plot(XT, [pct(m, c, l, 'wer') for c in CONDS], marker=MARK[m], color=COLOR[m], lw=1.4, ms=4, label=LABEL[m])
    ax[k].set_ylabel('WER (%)'); ax[k].set_title(t, fontsize=9)
ax[0].legend(fontsize=7)
save(fig, 'v3_04_dil_bazinda_wer.png')

# 5) Forest plot: 30 genel WER karşılaştırması, Bonferroni düzeltmeli aralıklar
comp = [c for c in H['comparisons'] if c['lang'] == 'all']
pairs = []
for c in comp:
    if (c['left'], c['right']) not in pairs: pairs.append((c['left'], c['right']))
fig, ax = plt.subplots(figsize=(7.2, 5.6))
y = 0; ticks = []; labels = []
for (a_, b_) in pairs:
    for cnd, xt in zip(CONDS, XT):
        c = next(q for q in comp if q['left'] == a_ and q['right'] == b_ and q['condition'] == cnd)
        lo, hi = [100 * v for v in c['bonferroni_ci']]; d = 100 * c['absolute_improvement']
        sig = lo > 0 or hi < 0
        col = COLOR[b_] if sig else '#9a9a9a'
        ax.plot([lo, hi], [y, y], color=col, lw=2 if sig else 1.2)
        ax.plot([d], [y], 'o', color=col, ms=4 if sig else 3)
        ticks.append(y); labels.append(f'{SHORT[a_]} → {SHORT[b_]}, {xt}')
        y -= 1
    y -= .8
ax.axvline(0, color='k', lw=.8)
ax.set_yticks(ticks, labels, fontsize=7); ax.set_xlabel('WER farkı (yüzde puan, pozitif: sağdaki model daha iyi)')
ax.set_title('Eşleştirilmiş bootstrap farkları ve Bonferroni düzeltmeli aralıklar (30 karşılaştırma)', fontsize=9)
ax.grid(axis='y', alpha=0)
save(fig, 'v3_05_forest_plot.png')

# 6) Hata türleri
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
x = np.arange(len(MODELS)); bottom = np.zeros(len(MODELS))
for k, name, col in [('substitutions', 'Yer değiştirme (S)', '#4c72b0'), ('deletions', 'Silme (D)', '#dd8452'), ('insertions', 'Ekleme (I)', '#c44e52')]:
    v = np.array([R[m]['0']['metrics']['all'][k] for m in MODELS])
    ax[0].bar(x, v, .6, bottom=bottom, label=name, color=col); bottom += v
ax[0].set_xticks(x, [SHORT[m] for m in MODELS]); ax[0].set_ylabel('Kelime hatası sayısı'); ax[0].set_title('(a) 0 dB hata türleri (4.170 referans kelime)', fontsize=9); ax[0].set_ylim(0, 3400); ax[0].legend(fontsize=7, ncol=3, loc='upper center', handlelength=1, columnspacing=.8)
for m in MODELS:
    ax[1].plot(XT, [R[m][c]['metrics']['all']['insertions'] for c in CONDS], marker=MARK[m], color=COLOR[m], lw=1.4, ms=4, label=SHORT[m])
ax[1].set_ylabel('Ekleme hatası sayısı'); ax[1].set_title('(b) Koşullara göre ekleme hataları', fontsize=9); ax[1].legend(fontsize=7)
save(fig, 'v3_06_hata_turleri.png')

# 7) Hesaplama maliyeti
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for m in MODELS:
    ax[0].plot(XT, [R[m][c]['metrics']['all']['rtf_generation'] for c in CONDS], marker=MARK[m], color=COLOR[m], lw=1.4, ms=4, label=SHORT[m])
ax[0].set_ylabel('RTF (yalnızca üretim)'); ax[0].set_title('(a) Gerçek zaman oranı (düşük daha hızlı)', fontsize=9); ax[0].legend(fontsize=7)
names = list(RUNS); x = np.arange(len(names))
mem = [max(q['peak_allocated_mib'] for q in rd(f'experiments/{RUNS[m]}/training_history.json')) / 1024 for m in names]
dur = [sum(q['total_seconds'] for q in rd(f'experiments/{RUNS[m]}/training_history.json')) / 60 for m in names]
b = ax[1].bar(x - .2, mem, .4, color='#5b7fa8', label='Tepe GPU belleği (GiB)'); ax[1].bar_label(b, fmt='%.2f', fontsize=7)
ax2 = ax[1].twinx(); b2 = ax2.bar(x + .2, dur, .4, color='#c9a227', label='Toplam eğitim süresi (dk)'); ax2.bar_label(b2, fmt='%.0f', fontsize=7)
ax[1].set_xticks(x, names); ax[1].set_ylabel('GiB'); ax2.set_ylabel('dakika'); ax2.grid(False); ax2.spines['right'].set_visible(True)
ax[1].set_ylim(0, 8.5); ax2.set_ylim(0, 135); ax[1].axhline(6, color='k', ls=':', lw=.8); ax[1].text(-.45, 6.1, 'GPU belleği: 6 GB', fontsize=7)
ax[1].set_title('(b) Eğitim maliyeti (RTX 4050, 6 GB)', fontsize=9)
h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax[1].legend(h1 + h2, l1 + l2, fontsize=6.5, loc='upper right', ncol=1)
save(fig, 'v3_07_hesaplama_maliyeti.png')
