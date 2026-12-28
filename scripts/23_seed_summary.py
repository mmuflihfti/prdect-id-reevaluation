"""Summary over seeds: scores per seed, mean and SD, and product-bootstrap intervals averaged over seeds. Arguments: comma-separated seeds.
Predictions of seed 11 come from the main run (folder `lama11`) if available; otherwise only its published scores enter the mean and SD."""
import sys,os,json,importlib,warnings; os.environ['PYTHONWARNINGS']='ignore'; warnings.filterwarnings('ignore'); sys.path.insert(0,'.'); from common import *
from joblib import Parallel,delayed; from scipy.special import log_softmax
O=os.environ.get('OUT','out'); c1=importlib.import_module('01_classical'); s19=importlib.import_module('19_stacking'); from sklearn.model_selection import GroupKFold,GridSearchCV
NEW=[int(x) for x in sys.argv[1].split(',') if x]; OLD='lama11'; PUB=json.load(open('skor_seed11.json'))
d=load_prdect(); g=d['product'].values; X=d.text.values; ye=d.Emotion.values; ENC={'emotion':['indobert','indolem','xlmr'],'sentiment':['indobert','xlmr']}
T={'emotion':(d.Emotion.map(EMO.index).values,EMO),'sentiment':((d.Sentiment=='Positive').astype(int).values,['Negative','Positive'])}
def part(s): F=folds(ye,g,s); return F,[(tr[a],tr[b]) for tr,_ in F for a,b in [folds(ye[tr],g[tr],s)[0]]]
def load(s,t,n,kind,k,F):
    if s!=11: return np.load(f'{O}/seed{s}_{t}_{n}_{kind}{k}.npy')
    f=f'{OLD}/stack_{t}_{n}_{kind}{k}.npy'; return np.load(f) if os.path.exists(f) else np.load(f'{OLD}/logits_{t}_{n}.npy')[F[k][1]]
def tuned(s,t,k,F): tr,te=F[k]; yy=(d.Emotion if t=='emotion' else d.Sentiment).values; p=c1.fit('svm_wordchar',X[tr],yy[tr],g[tr]).predict(X[te]); return np.array([T[t][1].index(v) for v in p])
def one(s,t):
    y,L=T[t]; K=len(L); F,IN=part(s); en=ENC[t]; cl=list(s19.CL); jobs=[(n,kd,k) for n in cl for kd in('outer','inner') for k in range(5)]
    R=dict(zip(jobs,Parallel(-1)(delayed(s19.cfit)(n,*(F if kd=='outer' else IN)[k],y) for n,kd,k in jobs)))
    for n in en:
        for k in range(5):
            for kd in('outer','inner'): R[n,kd,k]=log_softmax(load(s,t,n,kd,k,F),1); assert len(R[n,kd,k])==len((F if kd=='outer' else IN)[k][1])
    P={n:np.zeros(len(y),int) for n in['svm']+en+['average','stack']}; LO={n:np.zeros((len(y),K)) for n in en}
    for k,sv in enumerate(Parallel(-1)(delayed(tuned)(s,t,k,F) for k in range(5))):
        te,ho=F[k][1],IN[k][1]; assert not set(g[te])&(set(g[ho])|set(g[IN[k][0]])) and not set(g[ho])&set(g[IN[k][0]]); P['svm'][te]=sv
        for n in en: P[n][te]=R[n,'outer',k].argmax(1); LO[n][te]=R[n,'outer',k]
        P['average'][te]=np.mean([np.exp(R[n,'outer',k]) for n in en],0).argmax(1); al=cl+en
        P['stack'][te]=GridSearchCV(s19.learner(),{'logisticregression__C':[.001,.003,.01,.03,.1,.3,1]},scoring='neg_log_loss',cv=GroupKFold(5)).fit(np.hstack([R[n,'inner',k] for n in al]),y[ho],groups=g[ho]).predict(np.hstack([R[n,'outer',k] for n in al]))
    W={}
    if t=='emotion':
        for pn,S in(('neg',[0,1,2]),('pos',[3,4])):
            i=np.isin(y,S)
            for n in en: W[n,pn]=f1s(y[i],np.array(S)[LO[n][i][:,S].argmax(1)],S).mean()
    return P,W
def scores(y,p,K): f=f1s(y,p,range(K)); return f.mean(),float(f@np.bincount(y,minlength=K)/len(y)),float((p==y).mean()),f
have11=os.path.isdir(OLD) and all(os.path.exists(f'{OLD}/{x}') for x in ['logits_emotion_indobert.npy','logits_emotion_xlmr.npy','logits_sentiment_indobert.npy','logits_sentiment_xlmr.npy']+[f'stack_emotion_indolem_outer{k}.npy' for k in range(5)]+[f'stack_{t}_{n}_inner{k}.npy' for t in ENC for n in ENC[t] for k in range(5)])
rows=[]; J={'seeds':[11]+NEW,'seed11_predictions':have11,'per_task':{}}
for t,(y,L) in T.items():
    K=len(L); S=([11] if have11 else [])+NEW; Z={s:one(s,t) for s in S}; Q={}
    for s in S:
        for n,p in Z[s][0].items():
            f,w,a,per=scores(y,p,K); rows.append(dict(seed=s,task=t,model=n,macroF1=f,weightedF1=w,accuracy=a,**{f'F1_{l}':v for l,v in zip(L,per)},F1_within_negative=Z[s][1].get((n,'neg')),F1_within_positive=Z[s][1].get((n,'pos')),source='predictions'))
            if s==11 and abs(f-PUB[t][n]['macroF1'])>.0006: print(f'PERHATIAN: seed 11 {t} {n} = {f:.4f}, di naskah {PUB[t][n]["macroF1"]:.4f}')
    if not have11: rows+=[dict(seed=11,task=t,model=n,**v,source='published') for n,v in PUB[t].items()]
    for n in Z[S[0]][0]: Q[n]=np.stack([Z[s][0][n] for s in S])
    np.savez_compressed(f'{O}/oof_seeds_{t}.npz',seeds=S,**Q)
    B=cluster_boot(y,Q,g,range(K)); gi=pd.factorize(g)[0]; G=gi.max()+1; w=np.random.default_rng(7).multinomial(G,np.ones(G)/G,size=2000).astype(float); N=w@np.bincount(gi,minlength=G)
    A={n:(np.mean(q==y),np.mean([(w@np.bincount(gi,p==y,G))/N for p in q],0)) for n,q in Q.items()}
    J['per_task'][t]=dict(seeds_in_intervals=S,models={n:dict(macroF1=B[n][0],ci=ci(B[n][1]).tolist(),accuracy=A[n][0],acc_ci=ci(A[n][1]).tolist()) for n in Q},
      differences={f'{a} - {b}':dict(macroF1=B[a][0]-B[b][0],ci=ci(B[a][1]-B[b][1]).tolist(),accuracy=A[a][0]-A[b][0],acc_ci=ci(A[a][1]-A[b][1]).tolist()) for a,b in(('indobert','svm'),('xlmr','svm'),('xlmr','indobert'),('stack','indobert'),('stack','xlmr'),('stack','average'))})
r=pd.DataFrame(rows).sort_values(['task','model','seed']); r.to_csv(f'{O}/skor_per_seed.csv',index=False)
m=r.groupby(['task','model'])[['macroF1','weightedF1','accuracy','F1_within_negative','F1_within_positive']].agg(['mean','std','min','max']); m.columns=['_'.join(c) for c in m.columns]; m['n_seeds']=r.groupby(['task','model']).seed.nunique(); m.to_csv(f'{O}/ringkasan_seed.csv')
import glob
if all(os.path.exists(f'{O}/seed11_emotion_indobert_leak{k}.npy') for k in range(5)):
    from sklearn.model_selection import StratifiedKFold
    p3=importlib.import_module('03_protocol'); Xa,ya=p3.balance(X.astype(object),ye.astype(str),np.random.default_rng(11)); y=np.array([EMO.index(v) for v in ya]); p=np.zeros(len(y),int); L=[]
    for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=11).split(Xa,y)): p[te]=np.load(f'{O}/seed11_emotion_indobert_leak{k}.npy').argmax(1); L.append(dict(fold=k+1,macroF1=f1s(y[te],p[te],range(5)).mean(),accuracy=(p[te]==y[te]).mean()))
    L.append(dict(fold='all',macroF1=f1s(y,p,range(5)).mean(),accuracy=(p==y).mean())); q=pd.DataFrame(L); q.to_csv(f'{O}/kebocoran_indobert.csv',index=False); J['leak_indobert']=L; print('\nKebocoran IndoBERT (augmentasi sebelum pembagian acak)\n'+q.round(4).to_string(index=False))
json.dump(J,open(f'{O}/ringkasan_seed.json','w'),indent=1,default=float)
print('\nSkor macro-F1 per seed\n'+r.pivot_table(index=['task','model'],columns='seed',values='macroF1').round(4).to_string()); print('\nRata-rata dan simpangan baku\n'+m[['macroF1_mean','macroF1_std','accuracy_mean','accuracy_std','n_seeds']].round(4).to_string())
for t,v in J['per_task'].items():
    print(f"\nSelisih {t} (rata-rata seed {v['seeds_in_intervals']}, interval 95%)")
    for n,x in v['differences'].items(): print(f"  {n:20s} macro-F1 {x['macroF1']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]  akurasi {x['accuracy']:+.4f} [{x['acc_ci'][0]:+.4f}, {x['acc_ci'][1]:+.4f}]")
