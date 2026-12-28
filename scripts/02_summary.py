"""RQ1 tables: OOF scores with product-cluster bootstrap, decomposition, trivial baselines, paired differences."""
import json,sys; from common import *
import glob
d=load_prdect(); g=d['product'].values; ye=d.Emotion.values; ys=d.Sentiment.values
print('n',len(d),'products',d['product'].nunique(),d.Emotion.value_counts().to_dict(),d.Sentiment.value_counts().to_dict())
P={}
for f in glob.glob('out/oof_*.npz'):
    z=np.load(f); P.update({k:z[k] for k in z.files})
rows=[]; draws={}
for t,y,L in (('sentiment',ys,['Negative','Positive']),('emotion',ye,EMO)):
    B=cluster_boot(y,{k.split('|')[1]:v for k,v in P.items() if k.startswith(t+'|')},g,L)
    for n,(pt,dr) in B.items():
        A=P[f'{t}|{n}']; rows.append((t,n,len(A),pt,*ci(dr),np.mean([(p==y).mean() for p in A]),np.std([f1s(y,p,L).mean() for p in A]))); draws[t,n]=(pt,dr)
r=pd.DataFrame(rows,columns='task model repeats macroF1 lo hi acc sd_repeat'.split()).sort_values(['task','macroF1'],ascending=False)
print(r.round(3).to_string()); r.to_csv('out/table_main.csv',index=False)
for t in ('sentiment','emotion'):
    best=r[r.task==t].iloc[0].model
    for n in r[r.task==t].model[1:]:
        a,b=draws[t,best],draws[t,n]; print(t,best,'-',n,round(a[0]-b[0],3),ci(a[1]-b[1]).round(3))
pol=lambda e: np.where(np.isin(e,NEG),'Negative','Positive')
# trivial references
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
def oof(X,y):
    out=[]
    for s in SEEDS:
        p=np.full(len(y),'',dtype=object)
        for tr,te in folds(ye,g,s): p[te]=DecisionTreeClassifier(class_weight=None,random_state=0).fit(X[tr],y[tr]).predict(X[te])
        out.append(p)
    return np.stack(out).astype(str)
star=d[['Customer Rating']].values; cat=OneHotEncoder(sparse_output=False).fit_transform(d[['Category']])
T={'majority':np.array([['Happy']*len(d)]),'gold polarity only (majority within)':np.where(ys=='Negative','Sadness','Happy')[None],
   'stars only':oof(star,ye),'stars+category':oof(np.hstack([star,cat]),ye)}
for n,(pt,dr) in cluster_boot(ye,T,g,EMO).items(): print('baseline',n,round(pt,3),ci(dr).round(3),'acc',np.mean([(p==ye).mean() for p in T[n]]).round(3))
print('sentiment stars only',cluster_boot(ys,{'s':oof(star,ys)},g,['Negative','Positive'])['s'][0])
# decomposition
for n in [m for m in r[r.task=='emotion'].model]:
    A=P['emotion|'+n]; b=cluster_boot(ys,{'p':pol(A)},g,['Negative','Positive'])['p']; s=f'{n}: polarity F1 from 5-class {b[0]:.3f}'
    err=np.mean([((p!=ye)).sum() for p in A]); cross=np.mean([((p!=ye)&(pol(p)!=ys)).sum() for p in A]); s+=f' | errors {err:.0f}, cross-polarity share {cross/err:.3f}'
    print(s)
    print('   per-class F1',dict(zip(EMO,np.mean([f1s(ye,p,EMO) for p in A],0).round(3))))
for pn,L in (('Negative',NEG),('Positive',POS)):
    m=ys==pn
    for k in P:
        if k.startswith('within_'+pn):
            b=cluster_boot(ye[m],{'x':P[k][:,m]},g[m],L)['x']; print(k,round(b[0],3),ci(b[1]).round(3),'acc',np.mean([(p==ye[m]).mean() for p in P[k][:,m]]).round(3),dict(zip(L,np.mean([f1s(ye[m],p,L) for p in P[k][:,m]],0).round(3))))
    mj={'Negative':'Sadness','Positive':'Happy'}[pn]; print('  majority within',pn,f1s(ye[m],np.full(m.sum(),mj),L).mean().round(3), 'acc',(ye[m]==mj).mean().round(3))
