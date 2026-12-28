"""RQ3 at scale: transferred sentiment models on the large Tokopedia collection.
'stream' = every review that contains text (repeated texts kept, as a marketplace receives them); 'distinct' = one review per normalised text.
Confidence intervals: 300 product-level bootstrap resamples (multinomial product weights)."""
import sys,json; sys.path.insert(0,'.'); from common import *
b=pd.read_pickle('out/big.pkl'); b['svm']=np.load('out/big_svm.npy'); o=np.load('out/big_indobert.npy'); b['indobert']=o[:,0]-o[:,1]
a=pd.read_pickle('out/big_all.pkl'); pk=set(load_prdect().key); n0=len(a); a=a[~a.key.isin(pk)]; J={'stream_with_text':n0,'stream_overlap_prdect_removed':n0-len(a)}
a=a.merge(b[['key','svm','indobert']],on='key',how='left'); assert a.svm.notna().all()
for d in (a,b): d['y']=np.select([d.rating<=2,d.rating>=4],[1,0],-1)
# identical texts whose reviewers gave opposite polarity: a floor on star noise
v=a[a.y>=0].groupby('key').y.agg(['size','mean']); r=v[v['size']>1]; J['repeated_polar_texts']=len(r); J['repeated_conflicting']=float(((r['mean']>0)&(r['mean']<1)).mean())
def metrics(y,s,g=None,B=0,seed=7):
    """Weighted metrics; bootstrap over groups g when B>0."""
    u,ix=np.unique(s,return_inverse=True); K=len(u); th=np.searchsorted(u,0,side='right')
    def one(w):
        P=np.bincount(ix,w*y,K); N=np.bincount(ix,w*(1-y),K); p,n=P.sum(),N.sum(); tp,fp=P[th:].sum(),N[th:].sum(); auc=(P*(np.cumsum(N)-N/2)).sum()/(p*n)
        cp,cn=np.cumsum(P[::-1]),np.cumsum(N[::-1]); prec=cp/np.maximum(cp+cn,1e-12); ap=(P[::-1]/p*prec).sum(); rec,sp=tp/p,1-fp/n; pr=tp/max(tp+fp,1e-12); f1=2*tp/(2*tp+fp+p-tp); fn=p-tp; tn=n-fp; f0=2*tn/(2*tn+fp+fn)
        return dict(prev=p/(p+n),recall=rec,spec=sp,bal=(rec+sp)/2,auc=auc,prec=pr,ap=ap,f1neg=f1,macro=(f1+f0)/2,cc=(tp+fp)/(p+n))
    pt=one(np.ones(len(y)))
    if not B: return pt
    rng=np.random.default_rng(seed); g=pd.factorize(g)[0]; G=g.max()+1; D=pd.DataFrame([one(rng.multinomial(G,np.ones(G)/G).astype(float)[g]) for _ in range(B)]).quantile([.025,.975])
    return {k:[pt[k],*D[k]] for k in pt}
def rebal(y,s,seed=0,R=50):
    rng=np.random.default_rng(seed); p=np.where(y==1)[0]; n=np.where(y==0)[0]; return pd.DataFrame([(lambda i:metrics(y[i],s[i]))(np.r_[p,rng.choice(n,int(len(p)*2524/2741),replace=False)]) for _ in range(R)]).mean().to_dict()
from joblib import Parallel,delayed
E={'stream':a[a.y>=0].reset_index(drop=True),'distinct':b[b.y>=0].reset_index(drop=True)}; job={}
for k,e in E.items():
    J[k]=dict(n=len(e),neg=int((e.y==1).sum()),three=int(((a if k=='stream' else b).rating==3).sum()),products=int(e.product_id.nunique()),shops=int(e.shop_id.nunique()))
    for m in ('svm','indobert'): job[f'{k}_{m}']=(e.y.values,e[m].values,e.product_id.values,300)
R=Parallel(-1)(delayed(metrics)(*x) for x in job.values()); J.update(dict(zip(job,R)))
e=E['stream']
for m in ('svm','indobert'): J['rebal_'+m]=rebal(e.y.values,e[m].values)
e['cat']=e.category.str.split('|').str[0]; e['yr']=e.date.dt.year.clip(lower=2018)
for nm,by in (('cat','cat'),('year','yr')):
    rows=[dict(k=k,n=len(g),neg=int(g.y.sum()),**{f'{m}_{q}':x[q] for m in('svm','indobert') for x in [metrics(g.y.values,g[m].values)] for q in('prev','auc','prec','recall','spec','cc')}) for k,g in e.groupby(by) if g.y.sum()>=100]
    t=pd.DataFrame(rows).set_index('k'); t.to_csv(f'out/big_{nm}.csv'); print(t[['n','neg','svm_prev','svm_auc','svm_prec','svm_cc','indobert_auc','indobert_prec','indobert_recall','indobert_spec','indobert_cc']].round(3).to_string())
    if nm=='cat': J['rho']={m:float(t[['svm_prev',m+'_cc']].corr('spearman').iloc[0,1]) for m in('svm','indobert')}; J['ncat']=len(t)
J['flag_by_star']={m:(a[m]>0).groupby(a.rating).mean().round(4).to_dict() for m in('svm','indobert')}
S=dict(svm=(.9777,.9398)); sp=np.load('out/oof_sentiment_indobert.npz')['sentiment|indobert'][0]; ys=load_prdect().Sentiment.values; S['indobert']=((sp[ys=='Negative']=='Negative').mean(),(sp[ys=='Positive']=='Positive').mean())
J['adjusted_count']={m:(J['stream_'+m]['cc'][0]-1+S[m][1])/(sum(S[m])-1) for m in S}; pi=J['stream_svm']['prev'][0]; J['implied_prec']={m:S[m][0]*pi/(S[m][0]*pi+(1-S[m][1])*(1-pi)) for m in S}
sh=e.product_id.value_counts(normalize=True); J['top100_products_share']=float(sh.head(100).sum())
json.dump(J,open('out/big_eval.json','w'),indent=1,default=float); print(json.dumps(J,default=lambda x:round(float(x),4)))
a[['product_id','rating','y','svm','indobert']].to_pickle('out/big_stream_scored.pkl')
