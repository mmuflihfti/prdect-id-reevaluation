"""Encoders versus the best classical model on identical folds (seed 11), plus transfer of IndoBERT."""
import json,os; from common import *; from sklearn.metrics import roc_auc_score,average_precision_score
d=load_prdect(); g=d['product'].values; ye=d.Emotion.values.astype(str); ys=d.Sentiment.values.astype(str); z=np.load('out/oof_classical.npz'); J={}
pol=lambda e:np.where(np.isin(e,NEG),'Negative','Positive')
for t,y,L in (('emotion',ye,EMO),('sentiment',ys,['Negative','Positive'])):
    P={'svm':z[f'{t}|svm_wordchar'][:1]}
    for m in ('indobert','xlmr'):
        f=f'out/oof_{t}_{m}.npz'
        if os.path.exists(f): P[m]=np.load(f)[f'{t}|{m}']
    B=cluster_boot(y,P,g,L)
    for m in P:
        D=B[m][1]-B['svm'][1]; J[f'{t}_{m}']=dict(f1=B[m][0],ci=ci(B[m][1]).tolist(),acc=(P[m][0]==y).mean(),per=dict(zip(L,f1s(y,P[m][0],L))),diff=B[m][0]-B['svm'][0],dci=ci(D).tolist())
        if t=='emotion':
            e=P[m][0]!=y; J[f'{t}_{m}'].update(cross=(e&(pol(P[m][0])!=ys)).sum()/e.sum(),err=int(e.sum()),pol=f1s(ys,pol(P[m][0]),['Negative','Positive']).mean(),weighted=float((f1s(y,P[m][0],L)*np.array([(y==l).mean() for l in L])).sum()))
            if m!='svm':
                o=np.load(f'out/logits_emotion_{m}.npy')
                for pn,S in (('Negative',NEG),('Positive',POS)):
                    k=ys==pn; s=[EMO.index(x) for x in S]; q=np.array(S)[o[k][:,s].argmax(1)]; b=cluster_boot(y[k],{'q':q[None]},g[k],S)['q']; J[f'{t}_{m}']['within_'+pn]=[b[0],*ci(b[1]),(q==y[k]).mean()]
if 'emotion_xlmr' in J and 'emotion_indobert' in J:
    P={m:np.load(f'out/oof_emotion_{m}.npz')[f'emotion|{m}'] for m in('indobert','xlmr')}; B=cluster_boot(ye,P,g,EMO); J['indobert_minus_xlmr']=[B['indobert'][0]-B['xlmr'][0],*ci(B['indobert'][1]-B['xlmr'][1])]
if os.path.exists('out/toko_indobert.npy'):
    t=pd.read_pickle('out/toko_scored.pkl'); o=np.load('out/toko_indobert.npy'); m=(t.y>=0).values; y=t.y.values[m]; G=pd.factorize(t.product_id.values[m])[0]
    S={'svm':t.score.values[m],'indobert':(o[:,0]-o[:,1])[m]}; idx=pd.Series(range(len(y))).groupby(G).apply(np.array).tolist(); rng=np.random.default_rng(7)
    def met(y,s):
        h=s>0;tp=(h&(y==1)).sum();r=tp/(y==1).sum();sp=(~h&(y==0)).sum()/(y==0).sum();p=tp/max(h.sum(),1); f=f1s(y,h*1,[0,1]); return dict(recall=r,spec=sp,bal=(r+sp)/2,prec=p,f1neg=f[1],macro=f.mean(),auc=roc_auc_score(y,s),ap=average_precision_score(y,s))
    BS=[np.concatenate([idx[j] for j in rng.integers(len(idx),size=len(idx))]) for _ in range(300)]
    for k,s in S.items():
        b=pd.DataFrame([met(y[i],s[i]) for i in BS]); J['toko_'+k]={c:[v,*b[c].quantile([.025,.975])] for c,v in met(y,s).items()}
    n1=np.where(y==1)[0]; J['toko_bal_macro_indobert']=float(np.mean([met(*(lambda i:(y[i],S['indobert'][i]))(np.r_[n1,rng.choice(np.where(y==0)[0],int(len(n1)*2524/2741),replace=False)]))['macro'] for _ in range(100)]))
if os.path.exists('out/leak_indobert.npy'): J['leak_indobert']=np.load('out/leak_indobert.npy').tolist()
json.dump(J,open('out/encoder.json','w'),indent=1,default=float); print(json.dumps(J,indent=0,default=lambda x:round(float(x),4)))
