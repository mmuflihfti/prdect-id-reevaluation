"""Shared loading, cleaning, splitting and inference helpers."""
import re, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
SEEDS=[11,22,33,44,55]
EMO=['Anger','Fear','Sadness','Happy','Love']; NEG=['Anger','Fear','Sadness']; POS=['Happy','Love']
_url=re.compile(r'https?://\S+|www\.\S+')
def clean(s):
    """Lower-case, drop URLs and undecodable symbols; keep digits, negation and function words."""
    s=_url.sub(' ',str(s).lower()); s=re.sub(r'[^0-9a-z!?]+',' ',s)
    s=re.sub(r'([a-z!?])\1{2,}',r'\1\1',s)
    return re.sub(r'\s+',' ',s).strip()
def key(s): return re.sub(r'\W+',' ',str(s).lower()).strip()
def load_prdect(path='data/prdect_id.csv',dedup=True):
    d=pd.read_csv(path); d['text']=d['Customer Review'].map(clean); d['key']=d['Customer Review'].map(key)
    d['product']=d['Product Name']
    if dedup: d=d.drop_duplicates('key')
    return d.reset_index(drop=True)
def load_toko(path='data/tokopedia_product_reviews_2025.csv',dedup=True):
    d=pd.read_csv(path); d['text']=d.review_text.map(clean); d['key']=d.review_text.map(key)
    d=d[d.text.str.contains('[a-z]')]
    if dedup: d=d.drop_duplicates('key')
    d['date']=pd.to_datetime(d.review_date); return d.reset_index(drop=True)
def folds(y,groups,seed,k=5):
    return list(StratifiedGroupKFold(k,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
def f1s(y,p,labels):
    """Per-class F1 vector from integer/str arrays (fast)."""
    y=np.asarray(y);p=np.asarray(p);o=[]
    for l in labels:
        a=(y==l);b=(p==l);tp=(a&b).sum();o.append(2*tp/max(a.sum()+b.sum(),1))
    return np.array(o)
def cluster_boot(y,preds,groups,labels,B=2000,seed=7):
    """Product-level bootstrap. preds: dict name -> (R, n) array of out-of-fold predictions (R repeats).
    Macro-F1 is averaged over repeats inside every resample. Returns dict name -> (point, draws)."""
    rng=np.random.default_rng(seed); g=pd.factorize(np.asarray(groups))[0]; G=g.max()+1; y=np.asarray(y)
    W=rng.multinomial(G,np.ones(G)/G,size=B).astype(float); out={}
    for n,P in preds.items():
        P=np.atleast_2d(P); pt=np.mean([f1s(y,p,labels).mean() for p in P]); dr=np.zeros(B)
        for p in P:
            acc=np.zeros(B)
            for l in labels:
                a=(y==l);b=(p==l)
                tp=W@np.bincount(g,a&b,G); den=W@np.bincount(g,a.astype(float)+b,G); acc+=2*tp/np.maximum(den,1)
            dr+=acc/len(labels)
        out[n]=(pt,dr/len(P))
    return out
def ci(d): return np.percentile(d,[2.5,97.5])
