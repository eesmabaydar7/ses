import argparse, json, time, random, unicodedata
from pathlib import Path
import numpy as np
import torch, soundfile as sf
from jiwer import wer, cer
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import LoraConfig, get_peft_model, PeftModel
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

P=argparse.ArgumentParser(); P.add_argument('mode',choices=['audit','baseline','smoke','train','evaluate']); P.add_argument('--epochs',type=int,default=2); P.add_argument('--limit',type=int,default=0); P.add_argument('--lr',type=float,default=5e-5)
P.add_argument('--run',type=str,required=True)
P.add_argument('--split',choices=['validation','test','fresh_test'],default='validation')
A=P.parse_args()
random.seed(42); np.random.seed(42); torch.manual_seed(42)
root=Path('data/expanded'); out=Path('experiments')/A.run; out.mkdir(parents=True,exist_ok=True); adapter=out/'adapter'
def rows(split):
 return [r for lang in ['tr','en'] for r in json.loads((root/lang/split/'manifest.json').read_text(encoding='utf-8'))]
def save(name,obj):
 (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def norm(s,lang):
 s=unicodedata.normalize('NFC',s)
 if lang=='tr': s=s.replace('I','ı').replace('İ','i')
 return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in s.lower()).split())
if A.mode=='audit':
 stats=[]; sets={}
 for split in ['train','validation','test']:
  rr=rows(split)
  for lang in ['tr','en']:
   rs=[r for r in rr if r['lang']==lang]; sets[lang,split]={norm(r['text'],lang) for r in rs}
   for r in rs:
    info=sf.info(r['path']); assert info.samplerate==16000 and info.channels==1 and 0<info.frames<=480000
   stats.append(dict(split=split,lang=lang,count=len(rs),seconds=sum(r['seconds'] for r in rs),mean_seconds=float(np.mean([r['seconds'] for r in rs]))))
 overlaps=[dict(lang=l,a=a,b=b,count=len(sets[l,a]&sets[l,b])) for l in ['tr','en'] for a,b in [('train','validation'),('train','test'),('validation','test')]]
 save('data_audit.json',dict(stats=stats,overlaps=overlaps)); print(json.dumps(dict(stats=stats,overlaps=overlaps),indent=2)); raise SystemExit
assert torch.cuda.is_available(), 'CUDA required'
proc=WhisperProcessor.from_pretrained('openai/whisper-small'); model=WhisperForConditionalGeneration.from_pretrained('openai/whisper-small',use_safetensors=True).cuda()
def features(r):
 x,sr=sf.read(r['path'],dtype='float32'); return proc.feature_extractor(x,sampling_rate=sr,return_tensors='pt').input_features[0]
def labels(r):
 proc.tokenizer.set_prefix_tokens(language=r['lang'],task='transcribe'); ids=proc.tokenizer(r['text']).input_ids
 return torch.tensor(ids[1:] if ids[0]==model.config.decoder_start_token_id else ids)
def collate(rs):
 return torch.stack([features(r) for r in rs]),pad_sequence([labels(r) for r in rs],batch_first=True,padding_value=-100)
if A.mode in ['baseline','evaluate']:
 if A.mode=='evaluate': model=PeftModel.from_pretrained(model,str(adapter)).merge_and_unload()
 model.eval(); model.half(); predictions=[]
 model.generation_config.forced_decoder_ids = None
 for lang in ['tr','en']:
  rr=[r for r in rows(A.split) if r['lang']==lang]; rr=rr[:A.limit] if A.limit else rr
  for i,r in enumerate(rr,1):
   x_audio, sr = sf.read(r['path'], dtype='float32')
   inputs = proc.feature_extractor(x_audio, sampling_rate=sr, return_attention_mask=True, return_tensors='pt')
   x = inputs.input_features.cuda().half()
   mask = inputs.attention_mask.cuda()
   torch.cuda.synchronize()
   start = time.perf_counter()
   with torch.inference_mode():
       ids = model.generate(
           input_features=x,
           attention_mask=mask,
           language=lang,
           task='transcribe',
           max_new_tokens=225
       )
   torch.cuda.synchronize(); elapsed=time.perf_counter()-start
   pred=proc.batch_decode(ids,skip_special_tokens=True)[0]; predictions.append(dict(**r,prediction=pred,elapsed=elapsed)); print(lang,i,len(rr),flush=True)
 metrics=[]
 for lang in ['tr','en','all']:
  rr=[r for r in predictions if lang=='all' or r['lang']==lang]; ref=[norm(r['text'],r['lang']) for r in rr]; hyp=[norm(r['prediction'],r['lang']) for r in rr]
  metrics.append(dict(lang=lang,count=len(rr),wer=wer(ref,hyp),cer=cer(ref,hyp),rtf=sum(r['elapsed'] for r in rr)/sum(r['seconds'] for r in rr)))
 save(f'{A.mode}{"_preview" if A.limit else ""}.json',dict(metrics=metrics,predictions=predictions)); print(metrics); raise SystemExit
model.config.use_cache=False; model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj'],bias='none')); model.enable_input_require_grads(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False}); model.print_trainable_parameters()
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=A.lr); scaler=torch.amp.GradScaler('cuda'); train=rows('train'); val=rows('validation'); history=[]
def validation_wer():
 model.eval()
 model.config.use_cache=True
 refs=[]; hyps=[]
 with torch.inference_mode(), torch.autocast('cuda',dtype=torch.float16):
  for r in val:
   audio,sr=sf.read(r['path'],dtype='float32')
   inputs=proc.feature_extractor(audio,sampling_rate=sr,return_attention_mask=True,return_tensors='pt')
   ids=model.generate(input_features=inputs.input_features.cuda(),attention_mask=inputs.attention_mask.cuda(),language=r['lang'],task='transcribe',max_new_tokens=225)
   pred=proc.batch_decode(ids,skip_special_tokens=True)[0]
   refs.append(norm(r['text'],r['lang']))
   hyps.append(norm(pred,r['lang']))
 model.config.use_cache=False
 return float(wer(refs,hyps))

if A.mode=='smoke': train=train[:8]; val=val[:2]
for epoch in range(1,(1 if A.mode=='smoke' else A.epochs)+1):
 model.train(); opt.zero_grad(); loader=DataLoader(train,batch_size=1,shuffle=True,collate_fn=collate); total=0; start=time.perf_counter()
 for i,(x,y) in enumerate(loader,1):
  with torch.autocast('cuda',dtype=torch.float16): loss=model(input_features=x.cuda(),labels=y.cuda()).loss
  if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
  scaler.scale(loss/min(8,len(loader)-((i-1)//8)*8)).backward(); total+=loss.item()
  if i%8==0 or i==len(loader):
   scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update(); opt.zero_grad()
  if i%8==0 or i==len(loader): print(f'epoch={epoch} step={i}/{len(loader)} loss={total/i:.4f} elapsed={time.perf_counter()-start:.1f}s',flush=True)
 model.eval(); losses=[]
 with torch.no_grad():
  for x,y in DataLoader(val,batch_size=1,collate_fn=collate):
   with torch.autocast('cuda',dtype=torch.float16): losses.append(model(input_features=x.cuda(),labels=y.cuda()).loss.item())
 history.append(dict(epoch=epoch,train_loss=total/len(loader),validation_loss=float(np.mean(losses)),seconds=time.perf_counter()-start,peak_vram_mb=torch.cuda.max_memory_allocated()/1048576)); print(history[-1],flush=True)
 if A.mode=='train':
  history[-1]['validation_wer']=validation_wer()
  print('Validation WER:',history[-1]['validation_wer'],flush=True)
  save('training_history.json',history)
  if history[-1]['validation_wer']==min(h['validation_wer'] for h in history): model.save_pretrained(str(adapter)); proc.save_pretrained(str(adapter))
 else: save('smoke.json',history)
