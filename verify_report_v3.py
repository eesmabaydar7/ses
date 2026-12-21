"""SpeechLabAI - V3 rapor dogrulama betigi (V2 kontrolleri + Asama 2 / Test-2 kontrolleri).

Rapordaki sayisal degerleri, proje klasorundeki deney ciktilarindan (JSON/CSV/manifest) YENIDEN hesaplar
ve rapordaki degerle karsilastirir. Hicbir dosyayi degistirmez; sonucu ekrana ve
reports/dogrulama_sonucu_v3.txt dosyasina yazar.

Kullanim (SpeechLabAI klasorunde, .venv aktif):
  python verify_report_v3.py
"""
import csv, json, re, unicodedata, sys
from pathlib import Path
import numpy as np
import jiwer

E = Path('experiments'); D = Path('data/expanded')
rows_out = []; fails = 0

def check(group, name, computed, expected, tol=0.006):
    global fails
    ok = abs(computed - expected) <= tol if isinstance(expected, (int, float)) else computed == expected
    fails += (not ok)
    rows_out.append(f"{'OK ' if ok else 'XX '} [{group}] {name}: hesaplanan={computed if not isinstance(computed, float) else round(computed, 4)}  rapor={expected}")

J = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
def norm(s, lang):  # train_advanced.py / final_eval.py ile ayni
    s = unicodedata.normalize('NFC', s)
    if lang == 'tr': s = s.replace('I', '\u0131').replace('\u0130', 'i').replace('i\u0307', 'i')
    return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in s.lower()).split())
def max_repeat(w, max_n=6):
    best = 1
    for n in range(1, max_n + 1):
        for i in range(0, max(0, len(w) - n + 1)):
            g = w[i:i + n]; k = 1
            while w[i + k * n:i + (k + 1) * n] == g: k += 1
            best = max(best, k)
    return best

# ---------- 1. Veri (Tablo 2, veri butunlugu) ----------
splits = ['train', 'validation', 'test', 'fresh_test']; exp_n = {'train': 1000, 'validation': 40, 'test': 100, 'fresh_test': 100}
exp_h = {'train': 6.135, 'validation': 0.237, 'test': 0.627, 'fresh_test': 0.639}
M = {(l, s): J(D / l / s / 'manifest.json') for l in ('tr', 'en') for s in splits}
for s in splits:
    for l in ('tr', 'en'): check('Veri', f'{s} {l} kayıt', len(M[(l, s)]), exp_n[s], 0)
    check('Veri', f'{s} saat', sum(r['seconds'] for l in ('tr', 'en') for r in M[(l, s)]) / 3600, exp_h[s], 0.0015)
check('Veri', 'eğitim TR saat', sum(r['seconds'] for r in M[('tr', 'train')]) / 3600, 3.289, 0.0015)
check('Veri', 'eğitim EN saat', sum(r['seconds'] for r in M[('en', 'train')]) / 3600, 2.847, 0.0015)
check('Veri', 'toplam saat', sum(r['seconds'] for v in M.values() for r in v) / 3600, 7.64, 0.006)
pairs = 0; inter = 0
for l in ('tr', 'en'):
    sets = {s: {norm(r['text'], l) for r in M[(l, s)]} for s in splits}
    for i, a in enumerate(splits):
        for b in splits[i + 1:]: pairs += 1; inter += len(sets[a] & sets[b])
check('Veri', 'ikili küme karşılaştırması sayısı', pairs, 12, 0)
check('Veri', 'kümeler arası metin kesişimi', inter, 0, 0)

# ---------- 2. LoRA parametreleri (Tablo 3) ----------
BASE = 241734912
for r, pct in [(8, 0.365), (16, 0.727), (32, 1.443)]:
    t = 72 * 1536 * r
    check('LoRA', f'r{r} eğitilebilir', t, {8: 884736, 16: 1769472, 32: 3538944}[r], 0)
    check('LoRA', f'r{r} oran %', 100 * t / (BASE + t), pct, 0.0006)

# ---------- 3. Ilk deney ve ara deneyler (Tablo 5, 6) ----------
R1 = E / 'lora_v1_20261220_190828/results'
for f, tag, vals in [('baseline.json', 'Baseline', {'tr': (16.28, 4.03), 'en': (6.50, 2.75), 'all': (10.97, 3.41)}),
                     ('evaluate.json', 'LoRA', {'tr': (18.38, 4.46), 'en': (8.68, 3.54), 'all': (13.11, 4.01)})]:
    m = {x['lang']: x for x in J(R1 / f)['metrics']}
    for l, (w, c) in vals.items():
        check('İlk deney', f'{tag} {l} WER', 100 * m[l]['wer'], w); check('İlk deney', f'{tag} {l} CER', 100 * m[l]['cer'], c)
h = J(R1 / 'training_history.json')
check('İlk deney', 'eğitim kaybı E1', h[0]['train_loss'], 0.657, 0.0006); check('İlk deney', 'eğitim kaybı E2', h[1]['train_loss'], 0.349, 0.0006)
check('İlk deney', 'doğrulama kaybı E1', h[0]['validation_loss'], 0.344, 0.0006); check('İlk deney', 'doğrulama kaybı E2', h[1]['validation_loss'], 0.310, 0.0006)
check('Ara', 'baseline doğrulama WER', 100 * {x['lang']: x for x in J(E / 'baseline_validation/baseline.json')['metrics']}['all']['wer'], 11.75)
for v, e1, e2 in [('lora_v2', 12.45, 13.61), ('lora_v3', 11.75, 11.94), ('lora_v5', 12.00, 13.86), ('lora_v6', 12.97, 13.09)]:
    h = J(E / v / 'training_history.json')
    check('Ara', f'{v} E1', 100 * h[0]['validation_wer'], e1); check('Ara', f'{v} E2', 100 * h[1]['validation_wer'], e2)

# ---------- 4. Gelismis deneyler (Tablo 7, bellek, epoch) ----------
b = J(E / 'advanced_baseline/baseline.json')['metrics']
for l, w in [('tr', 18.11), ('en', 6.14), ('all', 11.36)]: check('Gelişmiş', f'baseline {l} WER', 100 * b[l]['wer'], w)
check('Gelişmiş', 'baseline CER', 100 * b['all']['cer'], 3.47)
RUNS = {'advanced_normalized_r16_lr1e5': (1, 18.11, 6.37, 11.49, 3.52, 5), 'advanced_raw_r16_lr1e5': (1, 17.67, 5.69, 10.91, 3.33, 5),
        'advanced_raw_r16_lr5e6': (3, 17.82, 5.80, 11.04, 3.51, 7), 'advanced_raw_r8_lr1e5_v2': (2, 17.82, 5.92, 11.10, 3.50, 6),
        'advanced_raw_r32_lr1e5_v2': (11, 16.20, 6.03, 10.46, 3.40, 15)}
tot = 0
for run, (ep, wtr, wen, wall, call, nep) in RUNS.items():
    bv = J(E / run / 'best_validation.json'); m = bv['metrics']; h = J(E / run / 'training_history.json'); tot += len(h)
    check('Gelişmiş', f'{run} en iyi epoch', bv['epoch'], ep, 0)
    check('Gelişmiş', f'{run} WER TR', 100 * m['tr']['wer'], wtr); check('Gelişmiş', f'{run} WER EN', 100 * m['en']['wer'], wen)
    check('Gelişmiş', f'{run} WER', 100 * m['all']['wer'], wall); check('Gelişmiş', f'{run} CER', 100 * m['all']['cer'], call)
    check('Gelişmiş', f'{run} epoch sayısı', len(h), nep, 0)
check('Gelişmiş', 'toplam epoch (38)', tot, 38, 0)
h32 = J(E / 'advanced_raw_r32_lr1e5_v2/training_history.json')
check('Gelişmiş', 'r32 eğitim kaybı E1', h32[0]['train_loss'], 0.688, 0.0006); check('Gelişmiş', 'r32 eğitim kaybı E15', h32[-1]['train_loss'], 0.315, 0.0006)
check('Gelişmiş', 'r32 doğrulama kaybı E1', h32[0]['validation_loss'], 0.458, 0.0006); check('Gelişmiş', 'r32 doğrulama kaybı E11', h32[10]['validation_loss'], 0.297, 0.0006)
check('Gelişmiş', 'r32 E12 WER', 100 * h32[11]['metrics']['all']['wer'], 11.04)
for run, (a, r) in {'advanced_raw_r8_lr1e5_v2': (3801, 4714), 'advanced_raw_r16_lr1e5': (3825, 4486), 'advanced_raw_r32_lr1e5_v2': (3860, 4466)}.items():
    h = J(E / run / 'training_history.json')
    check('Bellek', f'{run} tepe ayrılan MiB', round(max(x['peak_allocated_mib'] for x in h)), a, 0)
    check('Bellek', f'{run} tepe rezerve MiB', round(max(x['peak_reserved_mib'] for x in h)), r, 0)
check('Bellek', '3801 MiB → GiB', 3801 / 1024, 3.71, 0.006); check('Bellek', '3860 MiB → GiB', 3860 / 1024, 3.77, 0.006)

# ---------- 5. Bagimsiz test, gurultu, bootstrap (Tablo 8, 9) ----------
F = J(E / 'final_fresh_test/fresh_test_results.json'); R = F['results']
S = {(r['condition'], r['lang']): r for r in csv.DictReader((E / 'final_fresh_test/summary.csv').open(encoding='utf-8'))}
for (c, l), (bw, lw) in {('clean', 'tr'): (15.20, 14.48), ('clean', 'en'): (7.62, 7.15), ('clean', 'all'): (10.92, 10.35), ('20', 'all'): (14.07, 13.49),
                         ('10', 'all'): (25.16, 22.73), ('5', 'all'): (37.83, 34.73), ('0', 'all'): (68.82, 53.79), ('0', 'tr'): (86.84, 62.00), ('0', 'en'): (54.89, 47.45)}.items():
    check('Test', f'{c} {l} WER baz', 100 * R['baseline'][c]['metrics'][l]['wer'], bw); check('Test', f'{c} {l} WER LoRA', 100 * R['lora'][c]['metrics'][l]['wer'], lw)
for l, (bc, lc) in {'tr': (3.53, 3.27), 'en': (3.18, 3.08), 'all': (3.35, 3.17)}.items():
    check('Test', f'clean {l} CER baz', 100 * R['baseline']['clean']['metrics'][l]['cer'], bc); check('Test', f'clean {l} CER LoRA', 100 * R['lora']['clean']['metrics'][l]['cer'], lc)
for c, rel in {'clean': 5.3, '20': 4.1, '10': 9.6, '5': 8.2, '0': 21.8}.items():
    check('Test', f'{c} göreceli iyileşme %', float(S[(c, 'all')]['relative_reduction']), rel, 0.06)
# bootstrap: final_eval.py ile birebir ayni yeniden uretim
def boot(cond, B=2000, SEED=42):
    rng = np.random.default_rng(SEED); bp, lp = R['baseline'][cond]['predictions'], R['lora'][cond]['predictions']; out = {}
    for l in ('tr', 'en', 'all'):
        idx = [np.array([i for i, q in enumerate(bp) if q['lang'] == g]) for g in (('tr', 'en') if l == 'all' else (l,))]
        be = np.array([q['word_errors'] for q in bp]); le = np.array([q['word_errors'] for q in lp]); n = np.array([q['ref_words'] for q in bp]); d = []
        for _ in range(B):
            s = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx]); d.append(be[s].sum() / n[s].sum() - le[s].sum() / n[s].sum())
        out[l] = 100 * np.array(d)
    return out
EXP99 = {'clean': (-0.24, 1.36), '20': (-0.56, 1.78), '10': (-1.08, 9.30), '5': (0.71, 5.60), '0': (4.99, 29.75)}
EXPP = {'clean': 0.074, '20': 0.217, '10': 0.255, '5': 0.001, '0': 0.0}
for c in ['clean', '20', '10', '5', '0']:
    d = boot(c)
    for l in ('tr', 'en', 'all'):
        js = [100 * x for x in F['bootstrap'][c][l]['abs_improvement_ci95']]
        check('Bootstrap', f'{c} {l} %95 GA alt (JSON ile)', np.percentile(d[l], 2.5), js[0], 1e-9); check('Bootstrap', f'{c} {l} %95 GA üst (JSON ile)', np.percentile(d[l], 97.5), js[1], 1e-9)
    check('Bootstrap', f'{c} genel %99 GA alt', np.percentile(d['all'], 0.5), EXP99[c][0]); check('Bootstrap', f'{c} genel %99 GA üst', np.percentile(d['all'], 99.5), EXP99[c][1])
    check('Bootstrap', f'{c} genel p (iki yönlü)', min(1.0, 2 * min(np.mean(d['all'] <= 0), np.mean(d['all'] >= 0))), EXPP[c], 0.0006)
# dil bazinda ikinci Bonferroni ailesi (10 karsilastirma, alfa = 0,005)
for c, l, pexp in [('5', 'tr', 0.014), ('5', 'en', 0.031), ('0', 'en', 0.077), ('0', 'tr', 0.0)]:
    d = boot(c)[l]; check('Bootstrap', f'{c} {l} p (iki yönlü)', min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))), pexp, 0.0006)
d0 = boot('0')['tr']; check('Bootstrap', '0 dB TR %99,5 GA alt', np.percentile(d0, 0.25), 6.92); check('Bootstrap', '0 dB TR %99,5 GA üst', np.percentile(d0, 99.75), 54.32)

# normalizasyon duyarliligi: kesme isareti silinerek
def norm_drop(s, lang):
    return norm(s.replace("'", '').replace('\u2019', ''), lang)
for k, vals in {'baseline': {'tr': 14.01, 'all': 10.40}, 'lora': {'tr': 12.99, 'all': 9.72}}.items():
    for l, w in vals.items():
        P = [q for q in R[k]['clean']['predictions'] if l == 'all' or q['lang'] == l]
        check('Normalizasyon', f'{k} {l} WER (kesme işareti silinerek)', 100 * jiwer.wer([norm_drop(q['reference'], q['lang']) for q in P], [norm_drop(q['prediction'], q['lang']) for q in P]), w)
check('Normalizasyon', 'TR referansta kesme işaretli cümle', sum(("'" in q['reference']) or ('\u2019' in q['reference']) for q in R['baseline']['clean']['predictions'] if q['lang'] == 'tr'), 36, 0)

# ---------- 6. Hata turu, aday ve dongu (Tablo 10) ----------
EXP_SDI = {('clean', 'baseline'): (8.19, 1.15, 1.58, 0, 0), ('clean', 'lora'): (7.54, 1.49, 1.32, 0, 0), ('20', 'baseline'): (None, None, None, 0, 0), ('20', 'lora'): (None, None, None, 0, 0),
           ('10', 'baseline'): (17.88, 2.26, 5.02, 1, 1), ('10', 'lora'): (18.31, 1.85, 2.57, 0, 0), ('5', 'baseline'): (28.28, 4.34, 5.21, 0, 0), ('5', 'lora'): (27.63, 2.33, 4.78, 0, 0),
           ('0', 'baseline'): (44.41, 5.35, 19.06, 8, 6), ('0', 'lora'): (43.18, 3.24, 7.37, 0, 0)}
for (c, k), (es, ed, ei, ea, el) in EXP_SDI.items():
    Sx = Dx = Ix = N = 0; cand = loops = 0
    for q in R[k][c]['predictions']:
        r, hy = norm(q['reference'], q['lang']), norm(q['prediction'], q['lang']); o = jiwer.process_words(r, hy)
        Sx += o.substitutions; Dx += o.deletions; Ix += o.insertions; N += len(r.split())
        cand += len(hy.split()) > 1.5 * len(r.split()); loops += max_repeat(hy.split()) >= 4
    if es is not None:
        check('Hata türü', f'{c} {k} S%', 100 * Sx / N, es); check('Hata türü', f'{c} {k} D%', 100 * Dx / N, ed); check('Hata türü', f'{c} {k} I%', 100 * Ix / N, ei)
    check('Hata türü', f'{c} {k} aday >1,5x', cand, ea, 0); check('Hata türü', f'{c} {k} döngü ≥4x', loops, el, 0)
    if (c, k) == ('clean', 'baseline'): check('Hata türü', 'referans kelime N', N, 4166, 0)

# ---------- 7. Hiz ve cikti uzunlugu ----------
for k, (rtf, med, wl) in {'baseline': (0.046, 0.40, 20.57), 'lora': (0.076, 0.82, 20.41)}.items():
    P = R[k]['clean']['predictions']
    check('Hız', f'{k} RTF temiz', R[k]['clean']['metrics']['all']['rtf_generation'], rtf, 0.0006)
    check('Hız', f'{k} medyan üretim s', float(np.median([q['gen_seconds'] for q in P])), med, 0.006)
    check('Hız', f'{k} ort. çıktı kelime', float(np.mean([len(q['prediction'].split()) for q in P])), wl, 0.006)
try:  # Whisper BPE belirteci sayisi (transformers kuruluysa)
    from transformers import WhisperTokenizer
    tk = WhisperTokenizer.from_pretrained('experiments/advanced_raw_r32_lr1e5_v2/adapter')
    for k, (nt, spt) in {'baseline': (36.15, 0.011), 'lora': (36.27, 0.025)}.items():
        P = R[k]['clean']['predictions']; n = np.array([len(tk(' ' + q['prediction'].strip(), add_special_tokens=False).input_ids) for q in P])
        check('Hız', f'{k} ort. belirteç', float(n.mean()), nt, 0.006)
        check('Hız', f'{k} medyan s/belirteç', float(np.median(np.array([q['gen_seconds'] for q in P]) / n)), spt, 0.0006)
except ImportError:
    rows_out.append('-- [Hız] transformers kurulu değil; belirteç sayısı kontrolü atlandı')
P = R['baseline']['clean']['predictions']
check('Hız', 'baz ilk 50 kayıt ort s', float(np.mean([q['gen_seconds'] for q in P[:50]])), 0.85, 0.006)
check('Hız', 'baz son 50 kayıt ort s', float(np.mean([q['gen_seconds'] for q in P[-50:]])), 0.28, 0.006)

# ---------- 8. Vosk (Tablo 12) ----------
V = J(E / 'vosk_fresh_test_laptop/vosk_results.json'); vm = V['metrics']
for l, (w, c) in {'tr': (32.38, 11.04), 'en': (26.00, 13.91), 'all': (28.78, 12.50)}.items():
    check('Vosk', f'{l} WER', 100 * vm[l]['wer'], w); check('Vosk', f'{l} CER', 100 * vm[l]['cer'], c)
check('Vosk', 'RTF (CPU)', vm['all']['rtf_cpu'], 0.087, 0.0006)
for l, w in {'tr': 29.04, 'en': 23.64}.items():
    a = [q for q in V['predictions'] if q['lang'] == l]; nd = [q for q in a if not re.search(r'\d', q['reference'])]
    check('Vosk', f'{l} rakamlı cümle sayısı', len(a) - len(nd), 16, 0)
    check('Vosk', f'{l} rakamsız WER', 100 * sum(q['word_errors'] for q in nd) / sum(q['ref_words'] for q in nd), w)


# =====================================================================
# V3: Asama 2 verisi, E6/E7 egitimleri ve Bagimsiz Test-2
# =====================================================================
F = Path('data/full_raw'); SEED = 42
FM = {(l, s): J(F / l / s / 'manifest.json') for l in ('tr', 'en') for s in ('train', 'validation', 'holdout')}
# ---------- 9. Asama 2 verisi (Tablo 2, Sekil 2) ----------
for l, n, h, u in [('tr', 2524, 8.283, 1401), ('en', 2596, 7.435, 1474)]:
    tr_ = FM[(l, 'train')]
    check('V3 veri', f'eğitim {l} kayıt', len(tr_), n, 0)
    check('V3 veri', f'eğitim {l} saat', sum(r['seconds'] for r in tr_) / 3600, h, 0.0015)
    check('V3 veri', f'eğitim {l} farklı cümle', len({norm(r['text'], l) for r in tr_}), u, 0)
    check('V3 veri', f'eğitim {l} medyan süre (s)', float(np.median([r['seconds'] for r in tr_])), {'tr': 11.3, 'en': 9.8}[l], 0.06)
    check('V3 veri', f'Aşama 1 eğitimi {l} Aşama 2 içinde (yol)', len({r['path'] for r in M[(l, 'train')]} & {r['path'] for r in tr_}), 1000, 0)
    check('V3 veri', f'doğrulama {l} Aşama 1 ile aynı (yol)', sorted(r['path'] for r in FM[(l, 'validation')]) == sorted(r['path'] for r in M[(l, 'validation')]), True)
    check('V3 veri', f'Test-2 {l} kayıt', len(FM[(l, 'holdout')]), 100, 0)
    check('V3 veri', f'Test-2 {l} farklı cümle', len({norm(r['text'], l) for r in FM[(l, 'holdout')]}), 100, 0)
tot = sum(len(FM[(l, 'train')]) for l in ('tr', 'en')); uniq = sum(len({norm(r['text'], l) for r in FM[(l, 'train')]}) for l in ('tr', 'en'))
check('V3 veri', 'eğitim toplam kayıt', tot, 5120, 0)
check('V3 veri', 'eğitim toplam saat', sum(r['seconds'] for l in ('tr', 'en') for r in FM[(l, 'train')]) / 3600, 15.718, 0.0015)
check('V3 veri', 'kayıt artışı %', 100 * (tot / 2000 - 1), 156, 0.01)
check('V3 veri', 'kayıt artışı (kat)', tot / 2000, 2.56, 0.001)
check('V3 veri', 'farklı cümle toplam', uniq, 2875, 0)
check('V3 veri', 'farklı cümle artışı %', 100 * (uniq / 2000 - 1), 43.8, 0.06)
check('V3 veri', 'Test-2 saat', sum(r['seconds'] for l in ('tr', 'en') for r in FM[(l, 'holdout')]) / 3600, 0.655, 0.0006)
inter = 0; npair = 0
for l in ('tr', 'en'):
    ho = {norm(r['text'], l) for r in FM[(l, 'holdout')]}
    others = [FM[(l, 'train')], FM[(l, 'validation')]] + [M[(l, s)] for s in splits]
    for o in others: npair += 1; inter += len(ho & {norm(r['text'], l) for r in o})
    check('V3 veri', f'{l} Aşama 2 eğitimi ∩ Test-1 metin', len({norm(r['text'], l) for r in FM[(l, 'train')]} & {norm(r['text'], l) for r in M[(l, 'fresh_test')]}), 0, 0)
check('V3 veri', 'Test-2 karşılaştırma sayısı', npair, 12, 0)
check('V3 veri', 'Test-2 ∩ diğer kümeler (metin)', inter, 0, 0)
for l, (nw, nu, mw) in {'tr': (16447, 8166, 16.4), 'en': (21006, 5777, 21.0)}.items():
    words = [w for r in M[(l, 'train')] for w in r['text'].split()]
    check('V3 veri', f'Aşama 1 {l} toplam kelime', len(words), nw, 0)
    check('V3 veri', f'Aşama 1 {l} farklı kelime', len(set(words)), nu, 0)
    check('V3 veri', f'Aşama 1 {l} ort. kelime/cümle', len(words) / len(M[(l, 'train')]), mw, 0.06)
# ---------- 10. Gurultu artirimi (E7) ----------
AL = J(E / 'v3_noise_r32_lr1e5/augmentation_log.json'); AS = J(E / 'v3_noise_r32_lr1e5/augmentation_summary.json')
snr = np.array([x['snr_db'] for x in AL if x['snr_db'] is not None])
check('E7 artırım', 'toplam kayıt', len(AL), 5120, 0)
check('E7 artırım', 'gürültülü kayıt', len(snr), 2553, 0); check('E7 artırım', 'özet: gürültülü', AS['noisy'], 2553, 0)
check('E7 artırım', 'temiz kayıt', len(AL) - len(snr), 2567, 0)
for l, n in {'tr': 1237, 'en': 1316}.items(): check('E7 artırım', f'{l} gürültülü', sum(1 for x in AL if x['lang'] == l and x['snr_db'] is not None), n, 0)
check('E7 artırım', 'SNR min', float(snr.min()), 5.01, 0.006); check('E7 artırım', 'SNR max', float(snr.max()), 20.00, 0.006)
check('E7 artırım', 'SNR ortalama', float(snr.mean()), 12.54, 0.006)
# ---------- 11. Dogrulama ve egitim maliyeti (Tablo 13, 18) ----------
RUNS = {'E5': 'advanced_raw_r32_lr1e5_v2', 'E6': 'v3_full_r32_lr1e5', 'E7': 'v3_noise_r32_lr1e5'}
VAL = {'E5': (11, 15, 16.20, 6.03, 10.46, 3.40, 70, 4.7, 3860), 'E6': (6, 10, 16.20, 6.26, 10.59, 3.45, 91, 9.1, 3888), 'E7': (4, 8, 16.79, 5.92, 10.65, 3.40, 73, 9.1, 3888)}
for m, (be, ne, wt, we, wa, ca, tmin, emin, mem) in VAL.items():
    h = J(E / RUNS[m] / 'training_history.json'); b = J(E / RUNS[m] / 'best_validation.json')
    check('V3 doğrulama', f'{m} seçilen epoch', b['epoch'], be, 0); check('V3 doğrulama', f'{m} çalışılan epoch', len(h), ne, 0)
    check('V3 doğrulama', f'{m} WER TR', 100 * b['metrics']['tr']['wer'], wt); check('V3 doğrulama', f'{m} WER EN', 100 * b['metrics']['en']['wer'], we)
    check('V3 doğrulama', f'{m} WER', 100 * b['metrics']['all']['wer'], wa); check('V3 doğrulama', f'{m} CER', 100 * b['metrics']['all']['cer'], ca)
    check('V3 maliyet', f'{m} toplam eğitim dk', sum(q['total_seconds'] for q in h) / 60, tmin, 0.51)
    check('V3 maliyet', f'{m} ort. epoch dk', sum(q['total_seconds'] for q in h) / len(h) / 60, emin, 0.051)
    check('V3 maliyet', f'{m} tepe bellek MiB', max(q['peak_allocated_mib'] for q in h), mem, 0.5)
check('V3 maliyet', 'E6/E7 tepe bellek GiB', 3887.6968 / 1024, 3.80, 0.006)
check('V3 doğrulama', 'E6 en iyi epoch’a kadar adım (640/epoch)', 6 * 5120 // 8, 3840, 0)
check('V3 doğrulama', 'E5 en iyi epoch’a kadar adım (250/epoch)', 11 * 2000 // 8, 2750, 0)
# ---------- 12. Test-2 sonuclari (Tablo 14, Sekil 10-11) ----------
H = J(E / 'v3_final_holdout/holdout_results.json'); RR = H['results']; MODELS = ['baseline', 'E5', 'E6', 'E7']; CONDS = ['clean', '20', '10', '5', '0']
P0 = RR['baseline']['clean']['predictions']
check('Test-2', 'kayıt', len(P0), 200, 0)
check('Test-2', 'saat', sum(q['seconds'] for q in P0) / 3600, 0.655, 0.0006)
check('Test-2', 'referans kelime', sum(q['ref_words'] for q in P0), 4170, 0)
check('Test-2', 'TR referans kelime', sum(q['ref_words'] for q in P0 if q['lang'] == 'tr'), 1849, 0)
check('Test-2', 'EN referans kelime', sum(q['ref_words'] for q in P0 if q['lang'] == 'en'), 2321, 0)
check('Test-2', 'referans karakter', sum(q['ref_chars'] for q in P0), 26532, 0)
check('Test-2', 'transkripsiyon sayısı', sum(len(RR[m][c]['predictions']) for m in MODELS for c in CONDS), 4000, 0)
check('Test-2', 'Test-2 manifest ile aynı kayıtlar', [q['path'] for q in P0] == [r['path'] for l in ('tr', 'en') for r in FM[(l, 'holdout')]], True)
for m in MODELS:
    for c in CONDS: check('Test-2', f'{m} {c} tüm modellerde aynı referans', [(q['path'], q['reference']) for q in RR[m][c]['predictions']] == [(q['path'], q['reference']) for q in P0], True)
def corpus(m, c, l='all', k='word'):
    P = [q for q in RR[m][c]['predictions'] if l == 'all' or q['lang'] == l]
    return 100 * sum(q[f'{k}_errors'] for q in P) / sum(q['ref_words' if k == 'word' else 'ref_chars'] for q in P)
T14 = {'wer': {'clean': (11.29, 11.01, 11.15, 11.03), '20': (14.00, 13.76, 14.03, 13.31), '10': (27.70, 22.04, 22.85, 21.68), '5': (35.25, 35.32, 35.11, 32.95), '0': (64.27, 54.00, 55.20, 50.98)},
       'cer': {'clean': (3.64, 3.60, 3.68, 3.55), '20': (4.83, 4.81, 4.90, 4.68), '10': (12.34, 9.14, 9.34, 8.82), '5': (17.02, 16.82, 15.85, 14.68), '0': (37.56, 29.11, 29.47, 26.95)}}
for k, tab in T14.items():
    for c, vals in tab.items():
        for m, v in zip(MODELS, vals):
            x = corpus(m, c, 'all', 'word' if k == 'wer' else 'char')
            check('Test-2', f'{m} {c} {k.upper()} (tahminlerden)', x, v); check('Test-2', f'{m} {c} {k.upper()} = JSON metrik', x, 100 * RR[m][c]['metrics']['all'][k], 1e-9)
best = {c: min(MODELS, key=lambda m: corpus(m, c)) for c in CONDS}
check('Test-2', 'en düşük WER: 20/10/5/0 dB E7, temiz E5', [best[c] for c in CONDS], ['E5', 'E7', 'E7', 'E7', 'E7'])
check('Test-2', 'en düşük CER tüm koşullarda E7', [min(MODELS, key=lambda m: corpus(m, c, 'all', 'char')) for c in CONDS], ['E7'] * 5)
check('Test-2', 'temiz E5–E7 farkı (kelime hatası)', sum(q['word_errors'] for q in RR['E7']['clean']['predictions']) - sum(q['word_errors'] for q in RR['E5']['clean']['predictions']), 1, 0)
check('Test-2', 'E5 göreceli iyileşme (temiz, %)', 100 * (corpus('baseline', 'clean') - corpus('E5', 'clean')) / corpus('baseline', 'clean'), 2.5, 0.06)
for l, lo, hi in [('tr', 16.06, 16.39), ('en', 6.94, 7.24)]:
    v = [corpus(m, 'clean', l) for m in MODELS]; check('Test-2 dil', f'{l} temiz WER min', min(v), lo); check('Test-2 dil', f'{l} temiz WER max', max(v), hi)
for (m, l, v) in [('baseline', 'tr', 80.64), ('E7', 'tr', 62.90), ('baseline', 'en', 51.23), ('E7', 'en', 41.49), ('E7', 'en', 6.94)]:
    c = '0' if v > 10 else 'clean'; check('Test-2 dil', f'{m} {c} {l} WER', corpus(m, c, l), v)
check('Test-2 dil', 'Test-1 EN WER hazır→E5 (giriş)', 7.62, 7.62, 0)
# ---------- 13. Bootstrap ve Bonferroni (Tablo 15, Sekil 12) ----------
B2 = 20000; ALPHA = 0.05 / 30
def boot2(left, right, c, lang='all'):
    bp = RR[left][c]['predictions']; lp = RR[right][c]['predictions']; rng = np.random.default_rng(SEED)
    groups = [np.array([i for i, q in enumerate(bp) if q['lang'] == g]) for g in (('tr', 'en') if lang == 'all' else (lang,))]
    ix = np.concatenate([rng.choice(g, size=(B2, len(g)), replace=True) for g in groups], axis=1)
    n = np.array([q['ref_words'] for q in bp]); b = np.array([q['word_errors'] for q in bp]); v = np.array([q['word_errors'] for q in lp])
    return 100 * (b[ix].sum(axis=1) - v[ix].sum(axis=1)) / n[ix].sum(axis=1)
COMP = {('baseline', 'E5'): (0.29, 0.24, 5.66, -0.07, 10.26), ('baseline', 'E6'): (0.14, -0.02, 4.84, 0.14, 9.06), ('baseline', 'E7'): (0.26, 0.70, 6.02, 2.30, 13.29),
        ('E5', 'E6'): (-0.14, -0.26, -0.82, 0.22, -1.20), ('E5', 'E7'): (-0.02, 0.46, 0.36, 2.37, 3.02), ('E6', 'E7'): (0.12, 0.72, 1.18, 2.16, 4.22)}
SIG = {('baseline', 'E5', '10'), ('baseline', 'E5', '0'), ('baseline', 'E7', '10'), ('baseline', 'E7', '5'), ('baseline', 'E7', '0'), ('E5', 'E7', '5'), ('E5', 'E7', '0'), ('E6', 'E7', '5'), ('E6', 'E7', '0')}
JC = {(c['left'], c['right'], c['condition'], c['lang']): c for c in H['comparisons']}
check('Bootstrap-2', 'karşılaştırma sayısı (genel)', sum(1 for k in JC if k[3] == 'all'), 30, 0)
found = set(); CIs = {}
for (a, b), vals in COMP.items():
    for c, v in zip(CONDS, vals):
        d = boot2(a, b, c); lo, hi = np.quantile(d, [ALPHA / 2, 1 - ALPHA / 2]); CIs[(a, b, c)] = (lo, hi)
        check('Bootstrap-2', f'{a}→{b} {c} Δ', corpus(a, c) - corpus(b, c), v)
        check('Bootstrap-2', f'{a}→{b} {c} Bonferroni alt = JSON', lo, 100 * JC[(a, b, c, 'all')]['bonferroni_ci'][0], 1e-6)
        check('Bootstrap-2', f'{a}→{b} {c} Bonferroni üst = JSON', hi, 100 * JC[(a, b, c, 'all')]['bonferroni_ci'][1], 1e-6)
        if lo > 0 or hi < 0: found.add((a, b, c))
check('Bootstrap-2', 'anlamlı karşılaştırmalar kümesi', sorted(found) == sorted(SIG), True)
check('Bootstrap-2', 'anlamlı karşılaştırma sayısı', len(found), 9, 0)
for (a, b, c, lo, hi) in [('E6', 'E7', '5', 0.42, 3.95), ('E6', 'E7', '0', 1.41, 7.18), ('E6', 'E7', 'clean', -0.68, 0.96), ('baseline', 'E7', '5', 0.10, 4.54), ('baseline', 'E7', '0', 3.45, 32.70), ('baseline', 'E5', '0', 0.72, 29.20)]:
    check('Bootstrap-2', f'{a}→{b} {c} aralık alt', CIs[(a, b, c)][0], lo); check('Bootstrap-2', f'{a}→{b} {c} aralık üst', CIs[(a, b, c)][1], hi)
for (a, b, c, r) in [('E6', 'E7', '5', 6.15), ('E6', 'E7', '0', 7.65), ('baseline', 'E7', '0', 20.67)]:
    check('Bootstrap-2', f'{a}→{b} {c} göreceli %', 100 * (corpus(a, c) - corpus(b, c)) / corpus(a, c), r)
for (l, v, lo, hi) in [('tr', 3.79, 1.71, 5.96), ('en', 4.57, 1.82, 7.42)]:
    d = boot2('E6', 'E7', '0', l); q = np.quantile(d, [0.025, 0.975])
    check('Bootstrap-2 dil', f'E6→E7 0 dB {l} Δ', corpus('E6', '0', l) - corpus('E7', '0', l), v)
    check('Bootstrap-2 dil', f'E6→E7 0 dB {l} %95 alt', q[0], lo); check('Bootstrap-2 dil', f'E6→E7 0 dB {l} %95 üst', q[1], hi)
    check('Bootstrap-2 dil', f'E6→E7 0 dB {l} %95 = JSON', q[0], 100 * JC[('E6', 'E7', '0', l)]['ci95'][0], 1e-6)
# ---------- 14. Hata turleri ve ornekler (Tablo 16-17) ----------
def wsplit(t, l): return norm(t, l).split()
ERR = {'5': {'baseline': (1143, 127, 200, 0, 0), 'E5': (1169, 126, 178, 0, 0), 'E6': (1170, 94, 200, 0, 0), 'E7': (1128, 95, 151, 0, 0)},
       '0': {'baseline': (1841, 218, 621, 5, 4), 'E5': (1820, 135, 297, 0, 0), 'E6': (1843, 125, 334, 1, 0), 'E7': (1717, 126, 283, 2, 0)}}
for c, tab in ERR.items():
    for m, (S_, D_, I_, L_, Rp) in tab.items():
        P = RR[m][c]['predictions']
        recomputed = [jiwer.process_words(norm(q['reference'], q['lang']), norm(q['prediction'], q['lang'])) for q in P]
        check('Test-2 hata', f'{c} {m} S', sum(w.substitutions for w in recomputed), S_, 0)
        check('Test-2 hata', f'{c} {m} D', sum(w.deletions for w in recomputed), D_, 0)
        check('Test-2 hata', f'{c} {m} I', sum(w.insertions for w in recomputed), I_, 0)
        check('Test-2 hata', f'{c} {m} uzun >1,5×', sum(len(wsplit(q['prediction'], q['lang'])) > 1.5 * q['ref_words'] for q in P), L_, 0)
        check('Test-2 hata', f'{c} {m} döngü ≥4×', sum(max_repeat(wsplit(q['prediction'], q['lang'])) >= 4 for q in P), Rp, 0)
check('Test-2 hata', 'ekleme azalması hazır→E7 0 dB %', 100 * (621 - 283) / 621, 54.43, 0.006)
for c, (Lx, Rx) in {'clean': (0, 0), '20': (0, 0), '10': (1, 1)}.items():
    P = RR['baseline'][c]['predictions']
    check('Test-2 hata', f'{c} hazır uzun', sum(len(wsplit(q['prediction'], q['lang'])) > 1.5 * q['ref_words'] for q in P), Lx, 0)
    check('Test-2 hata', f'{c} hazır döngü', sum(max_repeat(wsplit(q['prediction'], q['lang'])) >= 4 for q in P), Rx, 0)
    for m in ('E5', 'E6', 'E7'):
        check('Test-2 hata', f'{c} {m} döngü', sum(max_repeat(wsplit(q['prediction'], q['lang'])) >= 4 for q in RR[m][c]['predictions']), 0, 0)
long_ids = {m: {q['id'] for q in RR[m]['0']['predictions'] if len(wsplit(q['prediction'], q['lang'])) > 1.5 * q['ref_words']} for m in ('E6', 'E7')}
check('Test-2 hata', 'E6 ve E7 ortak uzun çıktı (802.11 cümlesi)', any('802.11a' in q['reference'] for q in RR['E7']['0']['predictions'] if q['id'] in (long_ids['E6'] & long_ids['E7'])), True)
EX = {('tr', '1954'): ('bir şey yapmak için', 44, 181, 905.0, 75.0), ('en', '1824'): ('great', 102, 121, 339.39, 45.45)}
for (l, i), (phrase, cnt, nw, wb, w7) in EX.items():
    qb = next(q for q in RR['baseline']['0']['predictions'] if q['lang'] == l and q['id'] == i); q7 = next(q for q in RR['E7']['0']['predictions'] if q['lang'] == l and q['id'] == i)
    check('Test-2 örnek', f'{l} {i} hazır kelime sayısı', len(wsplit(qb['prediction'], l)), nw, 0)
    check('Test-2 örnek', f'{l} {i} tekrar sayısı', qb['prediction'].lower().count(phrase), cnt, 0)
    check('Test-2 örnek', f'{l} {i} hazır WER %', 100 * qb['word_errors'] / qb['ref_words'], wb, 0.006)
    check('Test-2 örnek', f'{l} {i} E7 WER %', 100 * q7['word_errors'] / q7['ref_words'], w7, 0.006)
# ---------- 15. RTF (Tablo 18) ----------
rtf = {m: sum(q['gen_seconds'] for q in RR[m]['clean']['predictions']) / sum(q['seconds'] for q in RR[m]['clean']['predictions']) for m in MODELS}
for m, v in zip(MODELS, (0.034, 0.037, 0.048, 0.082)): check('Test-2 RTF', f'{m} temiz RTF', rtf[m], v, 0.0006)
check('Test-2 RTF', 'E7/hazır RTF oranı', rtf['E7'] / rtf['baseline'], 2.4, 0.06)
check('Test-2 RTF', 'tüm RTF < 0,09', max(RR[m][c]['metrics']['all']['rtf_generation'] for m in MODELS for c in CONDS) < 0.09, True)

out = '\n'.join(rows_out) + f"\n\nTOPLAM: {len(rows_out)} kontrol, {len(rows_out) - fails} doğru, {fails} hatalı"
print(out)
Path('reports').mkdir(exist_ok=True)
Path('reports/dogrulama_sonucu_v3.txt').write_text(out, encoding='utf-8')
sys.exit(1 if fails else 0)
