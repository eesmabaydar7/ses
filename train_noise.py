import hashlib
import argparse, json, math, random, time, unicodedata
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import WhisperProcessor, WhisperForConditionalGeneration, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from jiwer import wer, cer

p=argparse.ArgumentParser()
p.add_argument('--run',required=True)
p.add_argument('--mode',choices=['smoke','baseline','train'],default='train')
p.add_argument('--text',choices=['raw','normalized'],default='raw')
p.add_argument('--epochs',type=int,default=15)
p.add_argument('--patience',type=int,default=4)
p.add_argument('--lr',type=float,default=1e-5)
p.add_argument('--rank',type=int,default=16)
p.add_argument('--batch',type=int,default=4)
p.add_argument('--precision',choices=['bf16','fp16'],default='bf16')
p.add_argument('--checkpointing',action='store_true')
a=p.parse_args()
assert a.batch in (1,2,4,8) and a.epochs>0 and a.patience>0
random.seed(42); np.random.seed(42); torch.manual_seed(42)
assert torch.cuda.is_available()
if a.precision=='bf16': assert torch.cuda.is_bf16_supported()
dtype=torch.bfloat16 if a.precision=='bf16' else torch.float16
out=Path('experiments')/a.run
out.mkdir(parents=True,exist_ok=False)
def save(name,obj):
    (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
save('config.json',vars(a))
proc=WhisperProcessor.from_pretrained('openai/whisper-small')
model=WhisperForConditionalGeneration.from_pretrained('openai/whisper-small',use_safetensors=True).cuda()
model.generation_config.forced_decoder_ids=None
model.config.forced_decoder_ids=None

def norm(s,lang):
    s=unicodedata.normalize('NFC',s)
    if lang=='tr': s=s.replace('I','\u0131').replace('\u0130','i').replace('i\u0307','i')
    return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in s.lower()).split())

def rows(split):
    return [r for lang in ('tr','en') for r in json.loads((Path('data/full_raw')/lang/split/'manifest.json').read_text(encoding='utf-8'))]

def add_noise(audio, r):
    key = f"42|{r['lang']}|{r['id']}|{r['path']}"
    seed = int.from_bytes(
        hashlib.sha256(key.encode("utf-8")).digest()[:8],
        "little"
    )
    rng = np.random.default_rng(seed)

    if rng.random() >= 0.5:
        return audio, None

    snr_db = float(rng.uniform(5.0, 20.0))

    signal_power = float(
        np.mean(audio.astype(np.float64) ** 2)
    )

    if signal_power < 1e-12:
        return audio, None

    noise = rng.normal(
        0.0, 1.0, size=audio.shape
    ).astype(np.float32)

    noise_power = float(
        np.mean(noise.astype(np.float64) ** 2)
    )

    scale = np.sqrt(
        signal_power /
        (noise_power * 10 ** (snr_db / 10))
    )

    noisy = audio + noise * scale

    peak = float(np.max(np.abs(noisy)))

    if peak > 1.0:
        noisy = noisy / peak

    return noisy.astype(np.float32), snr_db


def prepare(rs, augment=False):
    augmentation_log = []

    result=[]
    for i,r in enumerate(rs):
        audio,sr=sf.read(r['path'],dtype='float32')
        assert sr==16000 and audio.ndim==1 and 0<len(audio)<=480000
        if augment:
            audio, snr = add_noise(audio, r)
            augmentation_log.append({
                "lang": r["lang"],
                "id": r["id"],
                "path": r["path"],
                "snr_db": snr
            })
        f=proc.feature_extractor(audio,sampling_rate=sr,return_attention_mask=True,return_tensors='pt')
        proc.tokenizer.set_prefix_tokens(language=r['lang'],task='transcribe')
        ids=proc.tokenizer(r['raw_text'] if a.text=='raw' else r['text']).input_ids
        assert ids[0]==model.config.decoder_start_token_id
        assert len(ids)-1<=model.config.max_target_positions
        result.append((f.input_features[0].half(),f.attention_mask[0].bool(),torch.tensor(ids[1:]),r))
        if (i+1)%250==0: print('Cached',i+1,'/',len(rs),flush=True)
    if augment:
        noisy_count = sum(
            x["snr_db"] is not None
            for x in augmentation_log
        )
        save("augmentation_log.json", augmentation_log)
        save("augmentation_summary.json", {
            "total": len(rs),
            "noisy": noisy_count,
            "clean": len(rs) - noisy_count,
            "snr_min_db": 5.0,
            "snr_max_db": 20.0,
            "seed": 42
        })
        print(
            f"AUGMENTATION: {noisy_count} noisy, "
            f"{len(rs)-noisy_count} clean",
            flush=True
        )
    return result

def collate(rs):
    x,m,y,_=zip(*rs)
    return torch.stack(x),torch.stack(m),pad_sequence(y,batch_first=True,padding_value=-100)

val_rows=rows('validation')
train_rows=rows('train') if a.mode!='baseline' else []
if a.mode=='smoke':
    train_rows=[r for l in ('tr','en') for r in [q for q in train_rows if q['lang']==l][:8]]
    val_rows=[r for l in ('tr','en') for r in [q for q in val_rows if q['lang']==l][:2]]
val=prepare(val_rows)

def evaluate():
    model.eval(); model.config.use_cache=True
    predictions=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=dtype):
        for x,m,y,r in val:
            ids=model.generate(input_features=x[None].cuda().float(),attention_mask=m[None].cuda().long(),language=r['lang'],task='transcribe',max_new_tokens=225,num_beams=1,do_sample=False)
            pred=proc.batch_decode(ids,skip_special_tokens=True)[0]
            predictions.append(dict(lang=r['lang'],reference=r['text'],prediction=pred))
    metrics={}
    for l in ('tr','en','all'):
        rr=[r for r in predictions if l=='all' or r['lang']==l]
        ref=[norm(r['reference'],r['lang']) for r in rr]; hyp=[norm(r['prediction'],r['lang']) for r in rr]
        metrics[l]=dict(wer=float(wer(ref,hyp)),cer=float(cer(ref,hyp)),count=len(rr))
    model.config.use_cache=False
    return metrics,predictions

if a.mode=='baseline':
    metrics,predictions=evaluate(); save('baseline.json',dict(metrics=metrics,predictions=predictions)); print(metrics); raise SystemExit
train=prepare(train_rows, augment=True)
model=get_peft_model(model,LoraConfig(r=a.rank,lora_alpha=2*a.rank,lora_dropout=.05,target_modules=['q_proj','v_proj'],bias='none'))
model.config.use_cache=False
if a.checkpointing:
    model.enable_input_require_grads(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
model.print_trainable_parameters()
opt=torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],lr=a.lr)
scaler=torch.amp.GradScaler('cuda',enabled=a.precision=='fp16')
acc=8//a.batch
loader=DataLoader(train,batch_size=a.batch,shuffle=True,collate_fn=collate)
epochs=1 if a.mode=='smoke' else a.epochs
steps=math.ceil(len(loader)/acc)*epochs
scheduler=get_cosine_schedule_with_warmup(opt,num_warmup_steps=max(1,int(.05*steps)),num_training_steps=steps)
best=float('inf'); stale=0; history=[]
for epoch in range(1,epochs+1):
    start=time.perf_counter(); torch.cuda.reset_peak_memory_stats(); model.train(); opt.zero_grad(set_to_none=True); total=0
    for i,(x,m,y) in enumerate(loader,1):
        with torch.autocast('cuda',dtype=dtype):
            loss=model(input_features=x.cuda().float(),attention_mask=m.cuda().long(),labels=y.cuda()).loss
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        scaler.scale(loss/min(acc,len(loader)-((i-1)//acc)*acc)).backward(); total+=loss.item()
        if i%acc==0 or i==len(loader):
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            old=scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale()>=old: scheduler.step()
            opt.zero_grad(set_to_none=True)
        if i%50==0 or i==len(loader): print(f'epoch={epoch} batch={i}/{len(loader)} loss={total/i:.4f}',flush=True)
    torch.cuda.synchronize(); train_seconds=time.perf_counter()-start
    model.eval(); losses=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=dtype):
        for x,m,y in DataLoader(val,batch_size=a.batch,collate_fn=collate):
            losses.append(model(input_features=x.cuda().float(),attention_mask=m.cuda().long(),labels=y.cuda()).loss.item())
    metrics,predictions=evaluate()
    h=dict(epoch=epoch,train_loss=total/len(loader),validation_loss=float(np.mean(losses)),metrics=metrics,train_seconds=train_seconds,total_seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576,peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576,lr=opt.param_groups[0]['lr'])
    history.append(h); save('training_history.json',history); print(h,flush=True)
    score=metrics['all']['wer']
    if score<best:
        best=score; stale=0; model.save_pretrained(out/'adapter'); proc.save_pretrained(out/'adapter'); save('best_validation.json',dict(epoch=epoch,metrics=metrics,predictions=predictions))
    else: stale+=1
    if stale>=a.patience: print('EARLY STOPPING',flush=True); break
print('COMPLETED',flush=True)
