"""Stacking ensemble with a strictly held-out meta-learner. See 18_stack_encoders.py for the split logic."""
import sys,json,warnings,os; warnings.filterwarnings('ignore'); sys.path.insert(0,'.'); from common import *
from sklearn.pipeline import make_pipeline,make_union; from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.svm import LinearSVC; from sklearn.linear_model import LogisticRegression; from sklearn.naive_bayes import ComplementNB; from sklearn.preprocessing import StandardScaler; from sklearn.model_selection import GroupKFold,GridSearchCV
from scipy.special import log_softmax; from joblib import Parallel,delayed
W=lambda:TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b|[!?]+'); C=lambda:TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=60000)
CL={'svm':lambda:make_pipeline(make_union(W(),C()),LinearSVC(C=.1,class_weight='balanced')),'lr':lambda:make_pipeline(W(),LogisticRegression(C=3,class_weight='balanced',max_iter=2000)),'cnb':lambda:make_pipeline(W(),ComplementNB(alpha=.5))}
d=load_prdect(); g=d['product'].values; X=d.text.values; ye=d.Emotion.values.astype(str); F=folds(d.Emotion.values,g,SEEDS[0]); INNER=[(tr[a],tr[b]) for tr,_ in F for a,b in [folds(d.Emotion.values[tr],g[tr],SEEDS[0])[0]]]
meta=np.hstack([pd.get_dummies(d['Customer Rating']).values,pd.get_dummies(d.Category).values]).astype(float)
def cfit(n,tr,te,y):
    m=CL[n]().fit(X[tr],y[tr]); s=m.decision_function(X[te]) if n=='svm' else m.predict_log_proba(X[te]); return s if s.ndim>1 else np.c_[-s,s]
def learner(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000))
def run(task,y,lab,enc):
    K=len(lab); jobs=[(n,kd,k) for n in CL for kd in('outer','inner') for k in range(5)]
    R=dict(zip(jobs,Parallel(int(os.environ.get('NJ',2)))(delayed(cfit)(n,*(F if kd=='outer' else INNER)[k],y) for n,kd,k in jobs)))
    for n in enc:
        for k in range(5):
            R[n,'inner',k]=log_softmax(np.load(f'out/stack_{task}_{n}_inner{k}.npy'),1); f=f'out/stack_{task}_{n}_outer{k}.npy'
            R[n,'outer',k]=log_softmax(np.load(f) if os.path.exists(f) else np.load(f'out/logits_{task}_{n}.npy')[F[k][1]],1)
    al=list(CL)+enc; P={n:np.zeros(len(y),int) for n in al+['average of encoders','stack','stack+meta','stack, cross-fitted','IndoBERT recalibrated']}; Cs=[]; PR={}
    O={n:np.zeros((len(y),K)) for n in al}
    for k in range(5):
        for n in al: O[n][F[k][1]]=R[n,'outer',k]
    for k in range(5):
        te=F[k][1]; ho=INNER[k][1]; assert not set(g[te])&set(g[ho]) and not set(g[te])&set(g[INNER[k][0]]) and not set(g[ho])&set(g[INNER[k][0]])
        for n in al: P[n][te]=R[n,'outer',k].argmax(1)
        P['average of encoders'][te]=np.mean([np.exp(R[n,'outer',k]) for n in enc],0).argmax(1)
        A=np.hstack([R[n,'inner',k] for n in al]); B=np.hstack([R[n,'outer',k] for n in al])
        for nm,a,b in (('stack',A,B),('stack+meta',np.hstack([A,meta[ho]]),np.hstack([B,meta[te]])),('IndoBERT recalibrated',R['indobert','inner',k],R['indobert','outer',k])):  # last: same meta-learner, one base model (is the gain due to combining?)
            m=GridSearchCV(learner(),{'logisticregression__C':[.001,.003,.01,.03,.1,.3,1]},scoring='neg_log_loss',cv=GroupKFold(5)).fit(a,y[ho],groups=g[ho]); P[nm][te]=m.predict(b); Cs.append((nm,k,m.best_params_['logisticregression__C']))
        tr=F[k][0]; M=np.hstack([O[n] for n in al]); P['stack, cross-fitted'][te]=GridSearchCV(learner(),{'logisticregression__C':[.001,.003,.01,.03,.1,.3,1]},scoring='neg_log_loss',cv=GroupKFold(5)).fit(M[tr],y[tr],groups=g[tr]).predict(M[te])
    Q={n:p[None] for n,p in P.items()}; BT=cluster_boot(y,Q,g,range(K)); gi=pd.factorize(g)[0]; G=gi.max()+1; w=np.random.default_rng(7).multinomial(G,np.ones(G)/G,size=2000).astype(float); N=w@np.bincount(gi,minlength=G); ac={n:(w@np.bincount(gi,p==y,G))/N for n,p in P.items()}
    best=max(enc,key=lambda n:BT[n][0]); J={'reference':best,'C':Cs}
    for n in P: J[n]=dict(f1=BT[n][0],ci=ci(BT[n][1]).tolist(),acc=(P[n]==y).mean(),acc_ci=ci(ac[n]).tolist(),df1=BT[n][0]-BT[best][0],df1_ci=ci(BT[n][1]-BT[best][1]).tolist(),dacc=(P[n]==y).mean()-(P[best]==y).mean(),dacc_ci=ci(ac[n]-ac[best]).tolist(),per=dict(zip(lab,f1s(y,P[n],range(K)))))
    if task=='emotion':
        neg=np.isin(ye,NEG); 
        for n in P:
            p=P[n]; J[n]['pol_cross']=float(((p<3)!=(y<3)).mean())
    np.savez_compressed(f'out/oof_stack_{task}.npz',**P); return J
if __name__=='__main__':
    task=sys.argv[1]; J=run('emotion',d.Emotion.map(EMO.index).values,EMO,sys.argv[2].split(',')) if task=='emotion' else run('sentiment',(d.Sentiment=='Positive').astype(int).values,['Negative','Positive'],sys.argv[2].split(','))
    json.dump(J,open(f'out/stack_{task}.json','w'),indent=1,default=float)
    for n,v in J.items():
        if isinstance(v,dict): print(f"{n:24s} F1 {v['f1']:.4f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] acc {v['acc']:.4f} dF1 {v['df1']:+.4f} [{v['df1_ci'][0]:+.3f},{v['df1_ci'][1]:+.3f}] dacc {v['dacc']:+.4f} [{v['dacc_ci'][0]:+.3f},{v['dacc_ci'][1]:+.3f}]")
    print(J['reference'],J['C'])
