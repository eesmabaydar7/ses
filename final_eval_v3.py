import csv, itertools, hashlib, argparse, json, random, time, unicodedata, zlib, platform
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
p.add_argument('--limit', type=int, default=100)
p.add_argument('--resume', action='store_true')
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
out.mkdir(parents=True, exist_ok=a.resume)

def save(name, obj):
    tmp = out / (name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(out / name)

# train_advanced.py ile ayni normalizasyon
def norm(s, lang):
    s = unicodedata.normalize('NFC', s)
    if lang == 'tr': s = s.replace('I', '\u0131').replace('\u0130', 'i').replace('i\u0307', 'i')
    return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in s.lower()).split())

rows = [r for lang in ('tr', 'en')
        for r in json.loads((Path('data/full_raw') / lang / 'holdout' / 'manifest.json').read_text(encoding='utf-8'))]
assert len(rows)==200 and 1 <= a.limit <= 100
assert a.bootstrap >= 2000
assert conditions and len(set(conditions))==len(conditions) and set(conditions)<= {'clean','20','10','5','0'}
rows = [r for l in ('tr','en') for r in [q for q in rows if q['lang']==l][:a.limit]]
assert len(rows)==2*a.limit
assert len({r['path'] for r in rows})==len(rows)
audio = {}
for r in rows:
    x, sr = sf.read(r['path'], dtype='float32')
    assert sr == 16000 and x.ndim == 1 and np.isfinite(x).all() and 0 < len(x) <= 480000, r['path']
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
    if adapters[kind] is not None:
        m = PeftModel.from_pretrained(m, adapters[kind]).merge_and_unload(safe_merge=True)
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
        t3 = time.perf_counter()
        ref_n, hyp_n = norm(r['text'], r['lang']), norm(pred, r['lang'])
        w = jiwer.process_words(ref_n, hyp_n) if ref_n else None
        c = jiwer.process_characters(ref_n, hyp_n) if ref_n else None
        assert ref_n and w is not None and c is not None
        words = hyp_n.split()
        repeat = any(words[j:j+n]*4 == words[j:j+4*n] for n in range(1,7) for j in range(len(words)-4*n+1))
        preds.append(dict(path=r['path'], substitutions=w.substitutions, deletions=w.deletions, insertions=w.insertions, long_output=len(words)>1.5*len(ref_n.split()), repeated_ngram=repeat, id=r['id'], lang=r['lang'], seconds=r['seconds'], reference=r['text'], prediction=pred,
                          word_errors=(w.substitutions + w.deletions + w.insertions) if w else 0,
                          ref_words=len(ref_n.split()),
                          char_errors=(c.substitutions + c.deletions + c.insertions) if c else 0,
                          ref_chars=len(ref_n),
                          gen_seconds=t2 - t1, e2e_seconds=t3 - t0))
        if i % 50 == 0: print(f'  {cond}: {i}/{len(rows)}', flush=True)
    return preds

def metrics(preds):
    res = {}
    for l in ('tr', 'en', 'all'):
        rr = [q for q in preds if l == 'all' or q['lang'] == l]
        res[l] = dict(count=len(rr), **{k:sum(q[k] for q in rr) for k in ('substitutions','deletions','insertions','long_output','repeated_ngram','ref_words','ref_chars')},
                      wer=sum(q['word_errors'] for q in rr) / sum(q['ref_words'] for q in rr),
                      cer=sum(q['char_errors'] for q in rr) / sum(q['ref_chars'] for q in rr),
                      rtf_generation=sum(q['gen_seconds'] for q in rr) / sum(q['seconds'] for q in rr),
                      rtf_end_to_end=sum(q['e2e_seconds'] for q in rr) / sum(q['seconds'] for q in rr))
    return res


adapters = {
    'baseline': None,
    'E5': 'experiments/advanced_raw_r32_lr1e5_v2/adapter',
    'E6': 'experiments/v3_full_r32_lr1e5/adapter',
    'E7': 'experiments/v3_noise_r32_lr1e5/adapter',
}
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
config = dict(seed=SEED, precision=a.precision, conditions=conditions, limit=a.limit,
              bootstrap=a.bootstrap, adapters=adapters, adapter_hashes={k:{f:digest(Path(v)/f) for f in ('adapter_model.safetensors','adapter_config.json')} for k,v in adapters.items() if v},
              data_hash=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
              audio_hashes={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in audio.items()},
              versions=dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,gpu=torch.cuda.get_device_name(0)),
              rtf_note='generation only; e2e includes synthetic noise, feature extraction, generation and decoding; audio in RAM',
              noise='same CRC32 seeded AWGN as V2; nominal SNR, no clipping',
              protocol='FP32 weights, autocast, known language, greedy, max_new_tokens=225, merged adapters')
if (out/'config.json').exists():
    assert json.loads((out/'config.json').read_text(encoding='utf-8'))==config, 'Resume config mismatch'
else:
    save('config.json',config)
results={}
for kind in adapters:
    results[kind]={}
    model=None
    for cond in conditions:
        name=f'{kind}_{cond}.json'
        if (out/name).exists():
            q=json.loads((out/name).read_text(encoding='utf-8'))
            assert [p['path'] for p in q['predictions']]==[r['path'] for r in rows]
            print('RESUMED',kind,cond,flush=True)
        else:
            if model is None: model=load(kind)
            torch.cuda.reset_peak_memory_stats()
            preds=run(model,cond)
            q=dict(metrics=metrics(preds),predictions=preds,peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576)
            save(name,q)
        results[kind][cond]=q
        print(kind,cond,'WER',100*q['metrics']['all']['wer'],flush=True)
    del model
    torch.cuda.empty_cache()
summary=[dict(model=k,condition=c,lang=l,**results[k][c]['metrics'][l]) for k in adapters for c in conditions for l in ('tr','en','all')]
comparisons=[]
# Bonferroni family: all six model pairs x conditions, overall WER only.
alpha=.05/(6*len(conditions))
for left,right in itertools.combinations(adapters,2):
    for cond in conditions:
        bp=results[left][cond]['predictions']; lp=results[right][cond]['predictions']
        assert [(q['path'],q['reference']) for q in bp]==[(q['path'],q['reference']) for q in lp]
        for lang in ('tr','en','all'):
            rng=np.random.default_rng(SEED)
            groups=[np.array([i for i,q in enumerate(bp) if q['lang']==l]) for l in (('tr','en') if lang=='all' else (lang,))]
            ix=np.concatenate([rng.choice(g,size=(a.bootstrap,len(g)),replace=True) for g in groups],axis=1)
            n=np.array([q['ref_words'] for q in bp]); b=np.array([q['word_errors'] for q in bp]); v=np.array([q['word_errors'] for q in lp])
            d=(b[ix].sum(axis=1)-v[ix].sum(axis=1))/n[ix].sum(axis=1)
            bw=results[left][cond]['metrics'][lang]['wer']; lw=results[right][cond]['metrics'][lang]['wer']
            comparisons.append(dict(left=left,right=right,condition=cond,lang=lang,absolute_improvement=bw-lw,relative_improvement=(bw-lw)/bw if bw else None,ci95=np.quantile(d,[.025,.975]).tolist(),bonferroni_ci=np.quantile(d,[alpha/2,1-alpha/2]).tolist() if lang=='all' else None,share_resamples_not_better=float(np.mean(d<=0))))
save('holdout_results.json',dict(summary=summary,comparisons=comparisons,results=results))
for name,records in [('summary.csv',summary),('comparisons.csv',comparisons)]:
    with (out/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
print('COMPLETED',out,flush=True)
