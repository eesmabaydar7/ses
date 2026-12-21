import json, hashlib, unicodedata, random
from pathlib import Path
import numpy as np
import soundfile as sf
from datasets import load_dataset
ROOT=Path('data/expanded'); RAW=Path('data/expanded_raw'); OUT=Path('data/full_raw')
if OUT.exists(): raise SystemExit('data/full_raw already exists; preserve it and inspect before rerunning')
def norm(s,l):
 s=unicodedata.normalize('NFC',s)
 if l=='tr': s=s.replace('I','\u0131').replace('\u0130','i').replace('i\u0307','i')
 return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in s.lower()).split())
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(l,s,rows):
 p=OUT/l/s/'manifest.json'; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
def digest(x): return hashlib.sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest()
def collect(l,c,s,blocked,hashes,limit=None):
 rows=[]; texts=set(); rejected={}
 def skip(k): rejected[k]=rejected.get(k,0)+1
 ds=load_dataset('google/fleurs',c,split=s,streaming=True,trust_remote_code=True).shuffle(seed=42,buffer_size=256)
 folder=OUT/l/('holdout' if s=='test' else s); folder.mkdir(parents=True,exist_ok=True)
 for item in ds:
  text=item['transcription'].strip(); raw=item['raw_transcription'].strip(); key=norm(text,l)
  if not key or not raw or key in blocked or (s=='test' and key in texts): skip('text'); continue
  audio=item['audio']; x=np.asarray(audio['array'],dtype=np.float32); sr=audio['sampling_rate']
  if sr!=16000 or x.ndim!=1 or not 0<len(x)<=480000 or not np.isfinite(x).all() or not np.any(x): skip('audio'); continue
  h=digest(x)
  if h in hashes: skip('duplicate_audio'); continue
  p=folder/f'v3_{len(rows):05d}.wav'; sf.write(p,x,sr,subtype='FLOAT')
  rows.append(dict(path=p.as_posix(),text=text,raw_text=raw,lang=l,id=str(item['id']),seconds=len(x)/sr,sha256=h)); hashes.add(h); texts.add(key)
  if len(rows)%250==0: print(l,s,len(rows),flush=True)
  if limit and len(rows)>=limit: break
 print(l,s,'accepted',len(rows),'rejected',rejected,flush=True)
 return rows
summary={}
for l,c in [('tr','tr_tr'),('en','en_us')]:
 old={s:read(ROOT/l/s/'manifest.json') for s in ['train','validation','test','fresh_test']}
 val=read(RAW/l/'validation'/'manifest.json'); seed=read(RAW/l/'train'/'manifest.json')
 blocked={norm(r['text'],l) for s in ['validation','test','fresh_test'] for r in old[s]}
 hashes=set()
 for s in old:
  for r in old[s]:
   x,sr=sf.read(r['path'],dtype='float32'); hashes.add(digest(x))
 hold=collect(l,c,'test',blocked|{norm(r['text'],l) for r in seed},hashes,100)
 if len(hold)<100: raise RuntimeError(f'{l}: insufficient new holdout: {len(hold)}')
 save(l,'holdout',hold); save(l,'validation',val)
 blocked |= {norm(r['text'],l) for r in hold}
 extra=collect(l,c,'train',blocked,hashes)
 train=seed+extra
 assert not ({norm(r['text'],l) for r in train}&blocked)
 save(l,'train',train)
 summary[l]={s:{'count':len(rs),'hours':sum(r['seconds'] for r in rs)/3600} for s,rs in [('train',train),('validation',val),('holdout',hold)]}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
