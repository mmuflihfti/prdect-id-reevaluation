"""How far can a few labelled target reviews repair the transferred model? Threshold only, product-disjoint."""
from common import *
t=pd.read_pickle('out/toko_scored.pkl'); e=t[t.y>=0].reset_index(drop=True); y=e.y.values; s=e.score.values; P=e.product_id.values; U=np.unique(P)
def f1n(y,p): return f1s(y,p,[1])[0]
def best(y,s):
    o=np.argsort(-s); tp=np.cumsum(y[o]); f=2*tp/(np.arange(1,len(y)+1)+y.sum()); return s[o][f.argmax()]
rows=[]
for r in range(200):
    rng=np.random.default_rng(r); pu=rng.permutation(U); A=np.isin(P,pu[:len(U)//2]); i=np.where(A)[0]; te=~A
    base=f1n(y[te],(s[te]>0)*1); rows.append(('default threshold',0,base,base and (y[te][s[te]>0]).mean(),(s[te][y[te]==1]>0).mean()))
    for n in (500,1000,2000,5000):
        j=rng.choice(i,n,replace=False)
        if y[j].sum()<2: continue
        th=best(y[j],s[j]); p=s[te]>=th; rows.append(('tuned',n,f1n(y[te],p*1),y[te][p].mean(),(s[te][y[te]==1]>=th).mean()))
r=pd.DataFrame(rows,columns='mode n f1_neg precision recall'.split()); q=r.groupby(['mode','n']).agg(['mean','std']).round(3); print(q.to_string()); q.to_csv('out/adapt.csv')
cc=(s>0).mean(); rec,sp=.9777,.9398; print('classify&count',cc,'adjusted',(cc-(1-sp))/(rec+sp-1),'true',y.mean())
for c,g in e.groupby('product_category'): print(c,'true',round(g.y.mean(),4),'cc',round((g.score>0).mean(),4))
tb=e.groupby('product_category').agg(true=('y','mean'),cc=('pred','mean')); print('spearman across categories',tb.corr('spearman').iloc[0,1])
