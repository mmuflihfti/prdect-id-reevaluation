"""Threshold adaptation, naive counting and yearly stability for the transferred IndoBERT sentiment model."""
import importlib.util; from common import *; from sklearn.metrics import roc_auc_score
t=pd.read_pickle('out/toko_scored.pkl'); o=np.load('out/toko_indobert.npy'); t['s']=o[:,0]-o[:,1]; e=t[t.y>=0].reset_index(drop=True); y=e.y.values; s=e.s.values; P=e.product_id.values; U=np.unique(P)
def best(y,s):
    o=np.argsort(-s); tp=np.cumsum(y[o]); f=2*tp/(np.arange(1,len(y)+1)+y.sum()); return s[o][f.argmax()]
rows=[]
for r in range(200):
    rng=np.random.default_rng(r); A=np.isin(P,rng.permutation(U)[:len(U)//2]); i=np.where(A)[0]; te=~A
    for n in (0,500,1000,2000,5000):
        if n:
            j=rng.choice(i,n,replace=False)
            if y[j].sum()<2: continue
            th=best(y[j],s[j])
        p=s[te]>=(th if n else 1e-12); rows.append((n,f1s(y[te],p*1,[1])[0],y[te][p].mean(),p[y[te]==1].mean()))
q=pd.DataFrame(rows,columns='n f1 prec rec'.split()).groupby('n').agg(['mean','std','count']); print(q.round(3).to_string()); q.to_csv('out/adapt_indobert.csv')
sp=np.load('out/oof_sentiment_indobert.npz')['sentiment|indobert'][0]; d=load_prdect(); ys=d.Sentiment.values; rec=(sp[ys=='Negative']=='Negative').mean(); spc=(sp[ys=='Positive']=='Positive').mean(); cc=(s>0).mean(); print('PRDECT rec/spec',rec,spc,'cc',cc,'adj',(cc-1+spc)/(rec+spc-1),'implied prec',rec*y.mean()/(rec*y.mean()+(1-spc)*(1-y.mean())))
e['era']=pd.cut(e.date.dt.year,[2014,2019,2020,2021,2022,2023,2024,2025]); print(e.groupby('era',observed=True).apply(lambda g:pd.Series(dict(auc=roc_auc_score(g.y,g.s),prec=g.y[g.s>0].mean()))).round(3)); print('flag by star',(t.s>0).groupby(t.rating).mean().round(3).to_dict())
c=e.groupby('product_category').apply(lambda g:pd.Series(dict(true=g.y.mean(),cc=(g.s>0).mean()))); print('rho',c.corr('spearman').iloc[0,1])
