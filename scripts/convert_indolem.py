"""Build a safetensors copy of indolem/indobert-base-uncased from its Flax weights (no pickle loading)."""
import msgpack,numpy as np,torch,re
from huggingface_hub import hf_hub_download
from transformers import AutoConfig,AutoModel,AutoTokenizer
m='indolem/indobert-base-uncased'
def ext(c,b):
    sh,dt,buf=msgpack.unpackb(b,raw=False); return np.frombuffer(buf,dtype=dt).reshape(sh)
raw=msgpack.unpackb(open(hf_hub_download(m,'flax_model.msgpack'),'rb').read(),ext_hook=ext,raw=False,strict_map_key=False)
flat={}
def walk(d,p=''):
    for k,v in d.items(): walk(v,p+k+'.') if isinstance(v,dict) else flat.__setitem__(p+k,v)
walk(raw); sd={}
for k,v in flat.items():
    if k.startswith('cls.'): continue
    k=re.sub(r'^bert\.','',k); v=torch.tensor(np.array(v))
    if k.endswith('.kernel'): k=k[:-7]+'.weight'; v=v.T
    k=re.sub(r'\.(scale|embedding)$','.weight',k); sd[k]=v.contiguous()
torch.manual_seed(0); mo=AutoModel.from_config(AutoConfig.from_pretrained(m)); r=mo.load_state_dict(sd,strict=False); print('missing',len(r.missing_keys),r.missing_keys,'unexpected',r.unexpected_keys)
assert not r.unexpected_keys and all('position_ids' in x or 'pooler' in x for x in r.missing_keys)
mo.save_pretrained('models/indolem'); AutoTokenizer.from_pretrained(m).save_pretrained('models/indolem')
