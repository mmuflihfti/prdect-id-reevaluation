"""How many local star labels does adaptation need? Threshold tuning (200 random product halves, distinct texts)."""
import sys,json; sys.path.insert(0,'.'); from common import *; from joblib import Parallel,delayed
b=pd.read_pickle('out/big.pkl'); b['svm']=np.load('out/big_svm.npy'); o=np.load('out/big_indobert.npy'); b['indobert']=o[:,0]-o[:,1]
b=b[(b.rating!=3)&b.rating.notna()]; y=(b.rating<=2).values.astype(int); P,U=pd.factorize(b.product_id); G=len(U); S={m:b[m].values for m in('svm','indobert')}
def best(y,s):
    o=np.argsort(-s); tp=np.cumsum(y[o]); f=2*tp/(np.arange(1,len(y)+1)+y.sum()); return s[o][f.argmax()]
def rep(r):
    rng=np.random.default_rng(r); h=np.zeros(G,bool); h[rng.permutation(G)[:G//2]]=True; A=h[P]; i=np.where(A)[0]; te=~A; out=[]
    J={n:rng.choice(i,n,replace=False) for n in(500,1000,2000,5000,10000,50000)}
    for m,s in S.items():
        Y,T=y[te],s[te]
        for n,j in {0:None,**J}.items():
            if n and y[j].sum()<2: continue
            p=T>=(best(y[j],s[j]) if n else 1e-12); tp=(p&(Y==1)).sum(); out.append((m,n,2*tp/(p.sum()+Y.sum()),tp/p.sum(),tp/Y.sum()))
    return out
q=pd.DataFrame(sum(Parallel(2)(delayed(rep)(r) for r in range(200)),[]),columns='model n f1 prec rec'.split()).groupby(['model','n']).agg(['mean','std']); q.columns=['_'.join(c) for c in q]; print(q.round(3).to_string()); q.to_csv('out/big_adapt.csv')
