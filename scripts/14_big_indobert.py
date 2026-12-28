"""Usage: 14_big_indobert.py [shard] [number of shards]. Train the IndoBERT sentiment model on all of PRDECT-ID (as in 06), save it, and score every distinct text of the large collection."""
import sys,time,os,importlib; sys.path.insert(0,'.'); M=importlib.import_module('06_transformers'); from common import *; import torch
SH=int(sys.argv[1]) if len(sys.argv)>1 else 0; NSH=int(sys.argv[2]) if len(sys.argv)>2 else 1; torch.set_num_threads(4//NSH); d=load_prdect(); t0=time.time()
if os.path.exists('models/sent/config.json'): tk,m=M.AutoTokenizer.from_pretrained('models/sent'),M.AutoModelForSequenceClassification.from_pretrained('models/sent').eval()
else: tk,m=M.train('indobert',d.text.values,(d.Sentiment=='Positive').astype(int).values,2,2,SEEDS[0]); m.save_pretrained('models/sent'); tk.save_pretrained('models/sent')
print('trained',time.time()-t0,flush=True)
t=pd.read_pickle('out/toko_scored.pkl'); o=M.logits(tk,m,t.text.values[:2000]); r=np.load('out/toko_indobert.npy')[:2000]; print('vs earlier run: corr',np.corrcoef(o[:,0]-o[:,1],r[:,0]-r[:,1])[0,1],'same decision',((o[:,0]>o[:,1])==(r[:,0]>r[:,1])).mean(),flush=True)
b=pd.read_pickle('out/big.pkl').text; u,inv=np.unique(np.array(b.tolist(),dtype=object),return_inverse=True); L=np.array([len(x) for x in u]); od=np.argsort(L,kind='stable'); S=np.zeros((len(u),2)); M.BS=64; print('unique cleaned',len(u),flush=True)
od=od[SH::NSH]; f=lambda k:f'out/shard_{k}of{NSH}.npy'
for i,c in enumerate(np.array_split(od,40)):
    S[c]=M.logits(tk,m,u[c])
    if i%5==0: print(SH,i,round(time.time()-t0),flush=True)
np.save(f(SH),S[od]); print('SHARD DONE',SH,time.time()-t0,flush=True)
if all(os.path.exists(f(k)) for k in range(NSH)):  # last shard assembles
    o=np.argsort(L,kind='stable')
    for k in range(NSH): S[o[k::NSH]]=np.load(f(k))
    np.save('out/big_indobert.npy',S[inv]); print('BIG DONE',flush=True)
