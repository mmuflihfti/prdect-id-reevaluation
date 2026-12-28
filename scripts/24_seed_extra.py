"""Per-partition scores with product-bootstrap intervals, and polarity checks, for the additional partitions (seeds 22 and 33)."""
import os; from common import *
d=load_prdect(); g=d['product'].values; O=os.environ.get('OUT','out'); ye=d.Emotion.map(EMO.index).values; ys=(d.Sentiment=='Positive').astype(int).values; R=[]; P=[]
for t,y,K in(('emotion',ye,5),('sentiment',ys,2)):
    z=np.load(f'{O}/oof_seeds_{t}.npz')
    for i,s in enumerate(z['seeds']):
        B=cluster_boot(y,{m:z[m][i] for m in z.files if m!='seeds'},g,range(K))
        for m,(v,b) in B.items():
            R.append(dict(seed=int(s),task=t,model=m,macroF1=v,lo=ci(b)[0],hi=ci(b)[1],accuracy=(z[m][i]==y).mean()))
            if t=='emotion': p=z[m][i]; e=p!=y; P.append(dict(seed=int(s),model=m,polarity_macroF1=f1s(ys,(p>2)*1,[0,1]).mean(),cross_share=(e&((p>2)!=(y>2))).sum()/e.sum()))
pd.DataFrame(R).to_csv(f'{O}/per_partition_ci.csv',index=False); q=pd.DataFrame(P); q.to_csv(f'{O}/polarity_from_emotion.csv',index=False); print(pd.DataFrame(R).round(4).to_string()); print(q.round(4).to_string())
