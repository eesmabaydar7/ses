"""SpeechLabAI - rapor dogrulama betigi.

Rapordaki sayisal degerleri, proje klasorundeki deney ciktilarindan (JSON/CSV/manifest) YENIDEN hesaplar
ve rapordaki degerle karsilastirir. Hicbir dosyayi degistirmez; sonucu ekrana ve
reports/dogrulama_sonucu.txt dosyasina yazar.

Kullanim (SpeechLabAI klasorunde, .venv aktif):
  python verify_report.py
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

out = '\n'.join(rows_out) + f"\n\nTOPLAM: {len(rows_out)} kontrol, {len(rows_out) - fails} doğru, {fails} hatalı"
print(out)
Path('reports').mkdir(exist_ok=True)
Path('reports/dogrulama_sonucu.txt').write_text(out, encoding='utf-8')
sys.exit(1 if fails else 0)
