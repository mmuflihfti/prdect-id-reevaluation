"""Why does logistic regression beat the random forest? Same TF-IDF word features for every model; the kernel SVM and the forest can use interactions between words, the linear models cannot.
Also writes the composition of the folds (S1 Table) and weighted F1 for the classical models."""
import os,warnings; os.environ['PYTHONWARNINGS']='ignore'; warnings.filterwarnings('ignore'); from common import *
from sklearn.pipeline import make_pipeline; from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.svm import LinearSVC,SVC
from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import RandomForestClassifier; from sklearn.model_selection import GridSearchCV,StratifiedGroupKFold
from joblib import Parallel,delayed
d=load_prdect(); X=d.text.values; g=d['product'].values; y=d.Emotion.values.astype(str)
W=lambda n:TfidfVectorizer(ngram_range=(1,n),min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b|[!?]+')
M={'logistic regression, single words':(lambda:make_pipeline(W(1),LogisticRegression(class_weight='balanced',max_iter=2000)),{'logisticregression__C':[.3,1,3,10]}),
   'logistic regression, words and pairs':(lambda:make_pipeline(W(2),LogisticRegression(class_weight='balanced',max_iter=2000)),{'logisticregression__C':[.3,1,3,10]}),
   'linear SVM, single words':(lambda:make_pipeline(W(1),LinearSVC(class_weight='balanced')),{'linearsvc__C':[.03,.1,.3,1]}),
   'RBF SVM, single words':(lambda:make_pipeline(W(1),SVC(class_weight='balanced',cache_size=500)),{'svc__C':[1,3,10],'svc__gamma':[.3,1]}),
   'random forest, single words':(lambda:make_pipeline(W(1),RandomForestClassifier(300,class_weight='balanced_subsample',random_state=0)),{'randomforestclassifier__min_samples_leaf':[1,3]})}
def job(n,s,k):
    tr,te=folds(d.Emotion.values,g,s)[k]; mk,gr=M[n]
    m=GridSearchCV(mk(),gr,scoring='f1_macro',cv=StratifiedGroupKFold(3,shuffle=True,random_state=0)).fit(X[tr],y[tr],groups=g[tr]); return n,s,k,m.predict(X[te]),str(m.best_params_)
if __name__=='__main__':
    S=SEEDS[:2]; R=Parallel(-1)(delayed(job)(n,s,k) for n in M for s in S for k in range(5)); P={n:np.empty((len(S),len(y)),dtype=object) for n in M}
    for n,s,k,p,b in R: P[n][S.index(s),folds(d.Emotion.values,g,s)[k][1]]=p
    B=cluster_boot(y,P,g,EMO); ref=B['logistic regression, single words']; o=[]
    for n,(p,b) in B.items(): o.append(dict(model=n,macroF1=p,lo=ci(b)[0],hi=ci(b)[1],diff=p-ref[0],dlo=ci(b-ref[1])[0],dhi=ci(b-ref[1])[1]))
    o=pd.DataFrame(o); o.to_csv('out/interactions.csv',index=False); print(o.round(3).to_string())
    f=[]
    for k,(tr,te) in enumerate(folds(d.Emotion.values,g,SEEDS[0]),1): f.append(dict(fold=k,train=len(tr),train_products=len(set(g[tr])),test=len(te),test_products=len(set(g[te])),**{e:int((y[te]==e).sum()) for e in EMO}))
    pd.DataFrame(f).to_csv('out/fold_composition.csv',index=False); print(pd.DataFrame(f).to_string())
    z=np.load('out/oof_classical.npz'); w=[]
    for key_ in z.files:
        t,m=key_.split('|')
        if t in('emotion','sentiment'):
            yy=d[t.capitalize()].values.astype(str); L,c=np.unique(yy,return_counts=True); w.append(dict(task=t,model=m,weightedF1=np.mean([f1s(yy,p,L)@c/len(yy) for p in z[key_].astype(str)])))
    w=pd.DataFrame(w); w.to_csv('out/weighted_f1.csv',index=False); print(w.round(4).to_string())
