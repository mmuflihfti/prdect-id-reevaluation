"""RQ1: how much does the evaluation protocol change the score? Same classifier throughout."""
import warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel,delayed
from sklearn.pipeline import make_pipeline,make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
W=lambda:TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b|[!?]+')
C=lambda:TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=60000)
clf=lambda:make_pipeline(make_union(W(),C()),LinearSVC(C=.1,class_weight='balanced'))
def aug(t,rng,p=.1):
    w=t.split(); 
    if len(w)<3: return t
    w=[x for x in w if rng.random()>p] or w
    i,j=rng.integers(len(w),size=2); w[i],w[j]=w[j],w[i]; return ' '.join(w)
def balance(X,y,rng):
    n=pd.Series(y).value_counts().max(); A,B=list(X),list(y)
    for c in np.unique(y):
        src=X[y==c]
        for t in rng.choice(src,n-len(src)): A.append(aug(t,rng));B.append(c)
    return np.array(A,dtype=object),np.array(B)
def run(proto,s):
    rng=np.random.default_rng(s); d=load_prdect(dedup=proto not in('random+dups',)); X=d.text.values;y=d.Emotion.values.astype(str);g=d['product'].values
    if proto=='augment before split': X,y=balance(X,y,rng); F=StratifiedKFold(5,shuffle=True,random_state=s).split(X,y)
    elif proto in('random+dups','random, dedup'): F=StratifiedKFold(5,shuffle=True,random_state=s).split(X,y)
    elif proto=='leave-category-out': F=folds(y,d.Category.values,s)
    else: F=folds(y,g,s)
    p=np.full(len(y),'',dtype=object)
    for tr,te in F:
        a,b=X[tr],y[tr]
        if proto=='augment inside training fold': a,b=balance(a,b,rng)
        p[te]=clf().fit(a,b).predict(X[te])
    return proto,s,len(y),f1s(y,p,EMO).mean(),(p==y).mean()
if __name__=='__main__':
    PR=['random+dups','random, dedup','grouped, dedup','leave-category-out','augment inside training fold','augment before split']
    r=pd.DataFrame(Parallel(-1)(delayed(run)(p,s) for p in PR for s in SEEDS),columns=['protocol','seed','n','macroF1','acc'])
    r.to_csv('out/protocol.csv',index=False); print(r.groupby('protocol',sort=False)[['n','macroF1','acc']].agg(['mean','std']).round(3).to_string())
