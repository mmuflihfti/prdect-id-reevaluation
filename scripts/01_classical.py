"""RQ1: grouped, de-duplicated, repeated CV of classical models on PRDECT-ID, with polarity decomposition."""
import json,warnings,sys; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from sklearn.pipeline import make_pipeline,make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from common import *
W=lambda:TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b|[!?]+')
C=lambda:TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=60000)
M={ 'lr_word':(lambda:make_pipeline(W(),LogisticRegression(max_iter=2000,class_weight='balanced')),{'logisticregression__C':[.3,1,3,10]}),
    'svm_word':(lambda:make_pipeline(W(),LinearSVC(class_weight='balanced')),{'linearsvc__C':[.03,.1,.3,1]}),
    'svm_wordchar':(lambda:make_pipeline(make_union(W(),C()),LinearSVC(class_weight='balanced')),{'linearsvc__C':[.03,.1,.3]}),
    'cnb_word':(lambda:make_pipeline(W(),ComplementNB()),{'complementnb__alpha':[.1,.3,1,3]}),
    'rf_word':(lambda:make_pipeline(W(),RandomForestClassifier(300,class_weight='balanced_subsample',n_jobs=1,random_state=0)),{'randomforestclassifier__min_samples_leaf':[1,3]})}
def fit(name,X,y,g):
    mk,grid=M[name]
    inner=StratifiedGroupKFold(3,shuffle=True,random_state=0)
    return GridSearchCV(mk(),grid,scoring='f1_macro',cv=inner,n_jobs=1).fit(X,y,groups=g)
def job(task,name,seed,k,tr,te,X,y,g):
    m=fit(name,X[tr],y[tr],g[tr]); return task,name,seed,te,m.predict(X[te]),str(m.best_params_)
if __name__=='__main__':
    d=load_prdect(); X=d.text.values; g=d['product'].values
    ys={'sentiment':d.Sentiment.values,'emotion':d.Emotion.values}
    jobs=[]
    for s in SEEDS:
        F=folds(ys['emotion'],g,s)            # same partitions for both tasks
        for k,(tr,te) in enumerate(F):
            assert not set(g[tr])&set(g[te])
            for t in ys:
                for n in M:
                    if n=='rf_word' and s not in SEEDS[:2]: continue
                    jobs.append((t,n,s,k,tr,te,X,ys[t],g))
            # within-polarity experts, trained and tested on gold polarity
            for pol,L in (('Negative',NEG),('Positive',POS)):
                mk=ys['sentiment']==pol
                jobs.append(('within_'+pol,'svm_wordchar',s,k,tr[mk[tr]],te[mk[te]],X,ys['emotion'],g))
                jobs.append(('within_'+pol,'lr_word',s,k,tr[mk[tr]],te[mk[te]],X,ys['emotion'],g))
    R=Parallel(-1,verbose=1)(delayed(job)(*j) for j in jobs)
    P={}; par=[]
    for t,n,s,te,p,bp in R:
        A=P.setdefault((t,n),{}).setdefault(s,np.full(len(d),'',dtype=object)); A[te]=p; par.append((t,n,s,bp))
    out={f'{t}|{n}':np.stack([v[s] for s in sorted(v)]).astype(str) for (t,n),v in P.items()}
    np.savez_compressed('out/oof_classical.npz',**out)
    pd.DataFrame(par,columns=['task','model','seed','best']).to_csv('out/classical_params.csv',index=False)
