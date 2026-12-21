r"""SpeechLabAI - Vosk (Kaldi tabanli) ile ayni fresh test uzerinde karsilastirma.

Kurulum (bir kez, .venv aktifken):
  pip install vosk
  Modelleri https://alphacephei.com/vosk/models adresinden indirip models\ klasorune ac:
    models\vosk-model-small-tr-0.3
    models\vosk-model-small-en-us-0.15
Kullanim:
  python vosk_eval.py --run vosk_fresh_test
  python vosk_eval.py --run vosk_fresh_test --whisper experiments/final_fresh_test   (Whisper ile tek tabloda karsilastir)

Not: Vosk CPU'da calisir; RTF CPU uzerindendir, Whisper RTF'si GPU'dadir (dogrudan hiz karsilastirmasi degildir).
Not: Vosk sayilari kelime olarak yazar (ornegin 45 -> "forty five"); FLEURS referanslarinda rakam varsa Vosk WER'i bir miktar cezalandirilir.
"""
import argparse, json, time, unicodedata, platform
from pathlib import Path
import numpy as np
import soundfile as sf
import jiwer
from vosk import Model, KaldiRecognizer, SetLogLevel

p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
p.add_argument('--tr_model', default='models/vosk-model-small-tr-0.3')
p.add_argument('--en_model', default='models/vosk-model-small-en-us-0.15')
p.add_argument('--whisper', default=None, help='final_eval.py cikti klasoru (opsiyonel)')
a = p.parse_args()
SetLogLevel(-1)
out = Path('experiments') / a.run
out.mkdir(parents=True, exist_ok=False)

def norm(s, lang):  # train_advanced.py ile ayni
    s = unicodedata.normalize('NFC', s)
    if lang == 'tr': s = s.replace('I', '\u0131').replace('\u0130', 'i').replace('i\u0307', 'i')
    return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in s.lower()).split())

models = {'tr': Model(a.tr_model), 'en': Model(a.en_model)}
rows = [r for lang in ('tr', 'en')
        for r in json.loads((Path('data/expanded') / lang / 'fresh_test' / 'manifest.json').read_text(encoding='utf-8'))]

preds = []
for i, r in enumerate(rows, 1):
    # WAV'lar FLOAT alt tipinde; dogrudan int16 okumak olceklemeden sifira yuvarlar -> once float oku, sonra olcekle
    xf, sr = sf.read(r['path'], dtype='float32')
    assert sr == 16000 and xf.ndim == 1
    x = (np.clip(xf, -1.0, 1.0) * 32767).astype(np.int16)
    t0 = time.perf_counter()
    rec = KaldiRecognizer(models[r['lang']], 16000)
    pcm = x.tobytes(); parts = []
    for k in range(0, len(pcm), 8000):
        if rec.AcceptWaveform(pcm[k:k + 8000]):
            parts.append(json.loads(rec.Result()).get('text', ''))
    parts.append(json.loads(rec.FinalResult()).get('text', ''))
    el = time.perf_counter() - t0
    pred = ' '.join(t for t in parts if t)
    ref_n, hyp_n = norm(r['text'], r['lang']), norm(pred, r['lang'])
    w = jiwer.process_words(ref_n, hyp_n); c = jiwer.process_characters(ref_n, hyp_n)
    preds.append(dict(id=r['id'], lang=r['lang'], seconds=r['seconds'], reference=r['text'], prediction=pred,
                      word_errors=w.substitutions + w.deletions + w.insertions, ref_words=len(ref_n.split()),
                      char_errors=c.substitutions + c.deletions + c.insertions, ref_chars=len(ref_n), cpu_seconds=el))
    if i % 50 == 0: print(f'{i}/{len(rows)}', flush=True)

metrics = {}
for l in ('tr', 'en', 'all'):
    rr = [q for q in preds if l == 'all' or q['lang'] == l]
    metrics[l] = dict(count=len(rr), wer=sum(q['word_errors'] for q in rr) / sum(q['ref_words'] for q in rr),
                      cer=sum(q['char_errors'] for q in rr) / sum(q['ref_chars'] for q in rr),
                      rtf_cpu=sum(q['cpu_seconds'] for q in rr) / sum(q['seconds'] for q in rr))
(out / 'vosk_results.json').write_text(json.dumps(dict(
    config=dict(vars(a), cpu=platform.processor(), note='Vosk small models, CPU, language known, 16 kHz int16 PCM, same norm() as Whisper eval'),
    metrics=metrics, predictions=preds), ensure_ascii=False, indent=2), encoding='utf-8')

table = [('Vosk (small)', metrics)]
if a.whisper:
    W = json.loads((Path(a.whisper) / 'fresh_test_results.json').read_text(encoding='utf-8'))['results']
    table = [('Whisper Small (hazir)', W['baseline']['clean']['metrics']),
             ('Whisper Small + LoRA r32', W['lora']['clean']['metrics'])] + table
lines = ['model,wer_tr,wer_en,wer_all,cer_tr,cer_en,cer_all']
for name, m in table:
    lines.append(','.join([name] + [f"{100*m[l]['wer']:.2f}" for l in ('tr', 'en', 'all')] + [f"{100*m[l]['cer']:.2f}" for l in ('tr', 'en', 'all')]))
(out / 'karsilastirma.csv').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
print(f"Vosk RTF (CPU): {metrics['all']['rtf_cpu']:.4f}")

if a.whisper:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4)); w = 0.27
    for j, (name, m) in enumerate(table):
        bars = ax.bar([i + (j - 1) * w for i in range(3)], [100 * m[l]['wer'] for l in ('tr', 'en', 'all')], w, label=name)
        ax.bar_label(bars, fmt='%.1f', fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(['Türkçe', 'İngilizce', 'Genel']); ax.set_ylabel('WER (%)')
    ax.set_title('Fresh test (200 kayıt): Whisper vs Vosk'); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out / '09_whisper_vs_vosk.png', dpi=200)
    print('->', out / '09_whisper_vs_vosk.png')
