import argparse, json, random
from pathlib import Path
import numpy as np
import soundfile as sf
from datasets import load_dataset

p=argparse.ArgumentParser(); p.add_argument('--train',type=int,default=300); p.add_argument('--validation',type=int,default=40); p.add_argument('--test',type=int,default=100); a=p.parse_args()
root=Path('data/prepared'); root.mkdir(parents=True,exist_ok=True)
for lang,config in [('tr','tr_tr'),('en','en_us')]:
 for split in ['train','validation','test']:
  target=getattr(a,split); folder=root/lang/split; folder.mkdir(parents=True,exist_ok=True)
  ds=load_dataset('google/fleurs',config,split=split,streaming=True,trust_remote_code=True).shuffle(seed=42,buffer_size=256)
  rows=[]; seen=set()
  for item in ds:
   audio=item['audio']; x=np.asarray(audio['array'],dtype=np.float32); sr=audio['sampling_rate']; text=item['transcription'].strip(); uid=str(item['id'])
   if sr!=16000 or x.ndim!=1 or not 0<len(x)<=30*sr or not text or uid in seen: continue
   seen.add(uid); path=folder/f'{len(rows):05d}.wav'; sf.write(path,x,sr,subtype='FLOAT'); rows.append(dict(path=path.as_posix(),text=text,lang=lang,id=uid,seconds=len(x)/sr))
   if len(rows)%25==0: print(lang,split,len(rows),flush=True)
   if len(rows)>=target: break
  (folder/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8'); print(lang,split,len(rows),'records',flush=True)
