"""Fine-tuned encoders under the same product-grouped folds (seed 11) as the classical models.
Hyperparameters were fixed in advance; no test fold was used for tuning or early stopping."""
import sys,time,importlib,warnings; warnings.filterwarnings('ignore')
import torch,numpy as np
from torch.nn import functional as Fn
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup,logging
from common import *
logging.set_verbosity_error()
MODELS={'indobert':'models/indobert-p1','xlmr':'FacebookAI/xlm-roberta-base','indolem':'models/indolem'}
LR=3e-5;BS=32;ML=96
DEV='cuda' if torch.cuda.is_available() else 'cpu'  # GPU: 32-bit training, 16-bit inference; CPU: bfloat16
def batches(L,rng=None):
    n=len(L); i=np.arange(n) if rng is None else rng.permutation(n)
    out=[]
    for a in range(0,n,BS*20):
        c=i[a:a+BS*20]; c=c[np.argsort([L[j] for j in c],kind='stable')]; out+= [c[b:b+BS] for b in range(0,len(c),BS)]
    if rng is not None: rng.shuffle(out)
    return out
def train(name,X,y,K,ep,seed):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); tk=AutoTokenizer.from_pretrained(MODELS[name]); m=AutoModelForSequenceClassification.from_pretrained(MODELS[name],num_labels=K).to(DEV)
    E=tk(list(X),truncation=True,max_length=ML)['input_ids']; L=[len(e) for e in E]; y=torch.tensor(y,device=DEV)
    w=torch.tensor(len(y)/(K*np.bincount(y.cpu().numpy(),minlength=K)),dtype=torch.float32,device=DEV)
    dec=[p for n,p in m.named_parameters() if p.ndim>1]; nod=[p for n,p in m.named_parameters() if p.ndim<=1]
    opt=torch.optim.AdamW([{'params':dec,'weight_decay':.01},{'params':nod,'weight_decay':0.}],lr=LR); T=ep*len(batches(L)); sc=get_linear_schedule_with_warmup(opt,int(.1*T),T); m.train()
    for _ in range(ep):
        for b in batches(L,rng):
            e=tk.pad({'input_ids':[E[j] for j in b]},return_tensors='pt').to(DEV)
            with torch.autocast(DEV,torch.bfloat16,enabled=DEV=='cpu'): lo=m(input_ids=e['input_ids'],attention_mask=e['attention_mask']).logits
            l=Fn.cross_entropy(lo.float(),y[b],weight=w); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); sc.step(); opt.zero_grad()
    return tk,m.eval()
def logits(tk,m,X):
    E=tk(list(X),truncation=True,max_length=ML)['input_ids']; o=None
    m.to(DEV)
    with torch.no_grad(),torch.autocast(DEV,torch.bfloat16 if DEV=='cpu' else torch.float16):
        for b in batches([len(e) for e in E]):
            e=tk.pad({'input_ids':[E[j] for j in b]},return_tensors='pt').to(DEV); z=m(input_ids=e['input_ids'],attention_mask=e['attention_mask']).logits.float().cpu().numpy()
            if o is None:o=np.zeros((len(E),z.shape[1]))
            o[b]=z
    return o
if __name__=='__main__':
    d=load_prdect(); X=d.text.values; g=d['product'].values; ye=d.Emotion.map(EMO.index).values; ys=(d.Sentiment=='Positive').astype(int).values; F=folds(d.Emotion.values,g,SEEDS[0])
    def cv(name,task,y,K,ep):
        o=np.zeros((len(y),K)); lab=EMO if K==5 else ['Negative','Positive']
        for k,(tr,te) in enumerate(F):
            t=time.time(); tk,m=train(name,X[tr],y[tr],K,ep,SEEDS[0]); o[te]=logits(tk,m,X[te]); print(name,task,'fold',k,'F1',round(f1s(y[te],o[te].argmax(1),range(K)).mean(),4),'min',round((time.time()-t)/60,1),flush=True); np.save(f'out/logits_{task}_{name}.npy',o)
        np.savez_compressed(f'out/oof_{task}_{name}.npz',**{f'{task}|{name}':np.array(lab)[o.argmax(1)][None]})
    STAGE=sys.argv[1] if len(sys.argv)>1 else 'indobert'
    if STAGE=='xlmr': cv('xlmr','emotion',ye,5,4); cv('xlmr','sentiment',ys,2,2); print('XLMR DONE'); sys.exit()
    cv('indobert','emotion',ye,5,4)
    # leakage check with the encoder: perturbation-based balancing before a random split, fold 1 of 5
    p3=importlib.import_module('03_protocol'); Xa,ya=p3.balance(X.astype(object),d.Emotion.values.astype(str),np.random.default_rng(SEEDS[0]))
    from sklearn.model_selection import StratifiedKFold
    ya=np.array([EMO.index(v) for v in ya]); tr,te=next(StratifiedKFold(5,shuffle=True,random_state=SEEDS[0]).split(Xa,ya))
    tk,m=train('indobert',Xa[tr],ya[tr],5,4,SEEDS[0]); q=logits(tk,m,Xa[te]).argmax(1); r=f1s(ya[te],q,range(5)).mean(),(q==ya[te]).mean(); print('LEAK indobert augment-before-split F1/acc',r,flush=True); np.save('out/leak_indobert.npy',np.array(r))
    cv('indobert','sentiment',ys,2,2)
    tk,m=train('indobert',X,ys,2,2,SEEDS[0]); t=pd.read_pickle('out/toko_scored.pkl'); o=logits(tk,m,t.text.values); np.save('out/toko_indobert.npy',o); print('toko done',flush=True)
