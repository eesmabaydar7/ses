"""SpeechLabAI - bagimsiz fresh test + gurultu dayanikliligi + paired bootstrap.

Degerlendirme protokolu train_advanced.py evaluate() ile ayni:
  fp32 agirlik + bf16 autocast, greedy (num_beams=1), attention_mask, max_new_tokens=225,
  dil bilinir (language=tr/en), referans = manifest 'text', ayni norm() fonksiyonu.
LoRA adapter merge_and_unload() ile birlestirilir (RTF adil olsun diye).

Kullanim (SpeechLabAI klasorunde, .venv aktif):
  python final_eval.py --run final_fresh_test
  python final_eval.py --run final_fresh_test_clean --snr clean      (sadece temiz)
Mevcut hicbir dosyanin uzerine yazmaz; experiments/<run> zaten varsa hata verir.
"""
import argparse, json, random, time, unicodedata, zlib, platform
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import jiwer
import transformers, peft
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import PeftModel

p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
p.add_argument('--adapter', default='experiments/advanced_raw_r32_lr1e5_v2/adapter')
p.add_argument('--snr', default='clean,20,10,5,0', help='virgulle: clean ve/veya dB degerleri')
p.add_argument('--bootstrap', type=int, default=2000)
p.add_argument('--precision', choices=['bf16', 'fp16'], default='bf16')
a = p.parse_args()

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
assert torch.cuda.is_available(), 'CUDA gerekli'
dtype = torch.bfloat16 if a.precision == 'bf16' else torch.float16
conditions = [c.strip() for c in a.snr.split(',') if c.strip()]
out = Path('experiments') / a.run
out.mkdir(parents=True, exist_ok=False)

def save(name, obj):
    (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

# train_advanced.py ile ayni normalizasyon
def norm(s, lang):
    s = unicodedata.normalize('NFC', s)
    if lang == 'tr': s = s.replace('I', '\u0131').replace('\u0130', 'i').replace('i\u0307', 'i')
    return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in s.lower()).split())

rows = [r for lang in ('tr', 'en')
        for r in json.loads((Path('data/expanded') / lang / 'fresh_test' / 'manifest.json').read_text(encoding='utf-8'))]
audio = {}
for r in rows:
    x, sr = sf.read(r['path'], dtype='float32')
    assert sr == 16000 and x.ndim == 1 and 0 < len(x) <= 480000, r['path']
    audio[r['path']] = x
print(f"Fresh test: {len(rows)} kayit, {sum(r['seconds'] for r in rows)/3600:.3f} saat", flush=True)

def noisy(r, cond):
    x = audio[r['path']]
    if cond == 'clean': return x
    snr = float(cond)
    # her kayit+SNR icin sabit tohum: iki model de birebir ayni gurultuyu gorur
    rng = np.random.default_rng(zlib.crc32(f"{SEED}|{r['lang']}|{r['id']}|{cond}".encode()))
    power = float(np.mean(x ** 2)) + 1e-12
    return (x + rng.normal(0.0, np.sqrt(power / 10 ** (snr / 10)), x.shape)).astype(np.float32)

proc = WhisperProcessor.from_pretrained('openai/whisper-small')

def load(kind):
    m = WhisperForConditionalGeneration.from_pretrained('openai/whisper-small', use_safetensors=True)
    m.generation_config.forced_decoder_ids = None; m.config.forced_decoder_ids = None
    if kind == 'lora':
        m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload()
    m = m.cuda().eval(); m.config.use_cache = True
    return m

def run(model, cond):
    preds = []
    # isinma: ilk cagrinin CUDA baslatma suresi RTF'ye girmesin
    with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
        f = proc.feature_extractor(audio[rows[0]['path']], sampling_rate=16000, return_attention_mask=True, return_tensors='pt')
        model.generate(input_features=f.input_features.cuda().float(), attention_mask=f.attention_mask.cuda().long(),
                       language='tr', task='transcribe', max_new_tokens=8, num_beams=1, do_sample=False)
    for i, r in enumerate(rows, 1):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        x = noisy(r, cond)
        f = proc.feature_extractor(x, sampling_rate=16000, return_attention_mask=True, return_tensors='pt')
        xf = f.input_features.cuda().float(); mk = f.attention_mask.cuda().long()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
            ids = model.generate(input_features=xf, attention_mask=mk, language=r['lang'], task='transcribe',
                                 max_new_tokens=225, num_beams=1, do_sample=False)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        pred = proc.batch_decode(ids, skip_special_tokens=True)[0]
        ref_n, hyp_n = norm(r['text'], r['lang']), norm(pred, r['lang'])
        w = jiwer.process_words(ref_n, hyp_n) if ref_n else None
        c = jiwer.process_characters(ref_n, hyp_n) if ref_n else None
        preds.append(dict(id=r['id'], lang=r['lang'], seconds=r['seconds'], reference=r['text'], prediction=pred,
                          word_errors=(w.substitutions + w.deletions + w.insertions) if w else 0,
                          ref_words=len(ref_n.split()),
                          char_errors=(c.substitutions + c.deletions + c.insertions) if c else 0,
                          ref_chars=len(ref_n),
                          gen_seconds=t2 - t1, e2e_seconds=t2 - t0))
        if i % 50 == 0: print(f'  {cond}: {i}/{len(rows)}', flush=True)
    return preds

def metrics(preds):
    res = {}
    for l in ('tr', 'en', 'all'):
        rr = [q for q in preds if l == 'all' or q['lang'] == l]
        res[l] = dict(count=len(rr),
                      wer=sum(q['word_errors'] for q in rr) / sum(q['ref_words'] for q in rr),
                      cer=sum(q['char_errors'] for q in rr) / sum(q['ref_chars'] for q in rr),
                      rtf_generation=sum(q['gen_seconds'] for q in rr) / sum(q['seconds'] for q in rr),
                      rtf_end_to_end=sum(q['e2e_seconds'] for q in rr) / sum(q['seconds'] for q in rr))
    return res

results = {}
for kind in ('baseline', 'lora'):
    print(f'== {kind} ==', flush=True)
    model = load(kind)
    torch.cuda.reset_peak_memory_stats()
    results[kind] = {}
    for cond in conditions:
        preds = run(model, cond)
        results[kind][cond] = dict(metrics=metrics(preds), predictions=preds)
        m = results[kind][cond]['metrics']
        print(f"{kind:8s} {cond:>5s}  WER all {100*m['all']['wer']:.2f}  tr {100*m['tr']['wer']:.2f}  en {100*m['en']['wer']:.2f}"
              f"  CER all {100*m['all']['cer']:.2f}  RTF {m['all']['rtf_generation']:.4f}", flush=True)
    results[kind]['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 1048576
    del model; torch.cuda.empty_cache()

# Paired bootstrap (ayni kayit orneklemi iki modele uygulanir), dil icinde tabakali
def bootstrap(cond, B):
    rng = np.random.default_rng(SEED)
    bp, lp = results['baseline'][cond]['predictions'], results['lora'][cond]['predictions']
    assert [q['id'] for q in bp] == [q['id'] for q in lp]
    out_ = {}
    for l in ('tr', 'en', 'all'):
        idx_by_lang = [np.array([i for i, q in enumerate(bp) if q['lang'] == g]) for g in (('tr', 'en') if l == 'all' else (l,))]
        be = np.array([q['word_errors'] for q in bp]); le = np.array([q['word_errors'] for q in lp])
        n = np.array([q['ref_words'] for q in bp])
        bw, lw, d = [], [], []
        for _ in range(B):
            s = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_lang])
            x, y = be[s].sum() / n[s].sum(), le[s].sum() / n[s].sum()
            bw.append(x); lw.append(y); d.append(x - y)
        d = np.array(d)
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        out_[l] = dict(baseline_wer_ci95=ci(bw), lora_wer_ci95=ci(lw),
                       abs_improvement_ci95=ci(d),  # baseline - lora (pozitif = LoRA daha iyi)
                       share_resamples_lora_not_better=float(np.mean(d <= 0)))
    return out_

boot = {cond: bootstrap(cond, a.bootstrap) for cond in conditions}

summary = []
for cond in conditions:
    for l in ('tr', 'en', 'all'):
        b = results['baseline'][cond]['metrics'][l]; q = results['lora'][cond]['metrics'][l]
        summary.append(dict(condition=cond, lang=l, baseline_wer=b['wer'], lora_wer=q['wer'],
                            relative_wer_reduction=(b['wer'] - q['wer']) / b['wer'] if b['wer'] else None,
                            baseline_cer=b['cer'], lora_cer=q['cer'],
                            baseline_rtf=b['rtf_generation'], lora_rtf=q['rtf_generation'],
                            improvement_ci95=boot[cond][l]['abs_improvement_ci95']))

save('config.json', dict(vars(a), seed=SEED, conditions=conditions, n_utterances=len(rows),
                         noise='additive white Gaussian, per-utterance seed crc32(seed|lang|id|snr); synthetic, not real-world noise',
                         rtf_note='rtf_generation: only model.generate (GPU synchronized); rtf_end_to_end: noise+feature extraction+generate, audio already in RAM',
                         protocol='same as train_advanced.py evaluate(): fp32 weights + autocast, greedy, attention_mask, reference=text, same norm()',
                         lora='merge_and_unload() before evaluation',
                         versions=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                                       peft=peft.__version__, jiwer=jiwer.__version__ if hasattr(jiwer, '__version__') else 'n/a',
                                       gpu=torch.cuda.get_device_name(0))))
save('fresh_test_results.json', dict(summary=summary, bootstrap=boot, results=results))
lines = ['condition,lang,baseline_wer,lora_wer,relative_reduction,baseline_cer,lora_cer,baseline_rtf,lora_rtf,improvement_ci_low,improvement_ci_high']
for s in summary:
    lines.append(','.join(str(v) for v in [s['condition'], s['lang'], round(100*s['baseline_wer'], 3), round(100*s['lora_wer'], 3),
                 None if s['relative_wer_reduction'] is None else round(100*s['relative_wer_reduction'], 3),
                 round(100*s['baseline_cer'], 3), round(100*s['lora_cer'], 3), round(s['baseline_rtf'], 5), round(s['lora_rtf'], 5),
                 round(100*s['improvement_ci95'][0], 3), round(100*s['improvement_ci95'][1], 3)]))
(out / 'summary.csv').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
print(f'\nKaydedildi: {out}\\fresh_test_results.json ve summary.csv')
print('NOT: Bu sonuclar model secimi icin KULLANILMAMALI; model validation ile zaten secildi.')
