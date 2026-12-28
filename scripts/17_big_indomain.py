"""Learning curve of a word+character SVM trained on local star labels: product-disjoint test folds, distinct texts.
The label budget n covers fitting and threshold choice: out-of-fold scores (3 folds) for n<=20,000, an 80/20 split above.
Arguments: fold (0-4), then training sizes (0 = all). Budgets up to 5,000 are drawn five times. Output columns: fold,n,negatives,AUC,AP,default P,R,F1,tuned P,R,F1"""
import sys; sys.path.insert(0,'.'); from common import *; from sklearn.pipeline import make_pipeline,make_union; from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.svm import LinearSVC; from sklearn.metrics import roc_auc_score,average_precision_score; from sklearn.model_selection import StratifiedKFold
clf=lambda c=.1:make_pipeline(make_union(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b|[!?]+',max_features=500000),TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=60000)),LinearSVC(C=c,class_weight='balanced'))
def best(y,s):
    o=np.argsort(-s); tp=np.cumsum(y[o]); f=2*tp/(np.arange(1,len(y)+1)+y.sum()); return s[o][f.argmax()]
b=pd.read_pickle('out/big.pkl'); b=b[(b.rating!=3)&b.rating.notna()]; y=(b.rating<=2).values.astype(int); X=b.text.values; K=int(sys.argv[1]); tr,te=folds(y,b.product_id.values,11)[K]; rng=np.random.default_rng(K); Q=te if len(te)<60000 else rng.choice(te,60000,replace=False)
def prf(p): tp=(p&(y[Q]==1)).sum(); return tp/max(p.sum(),1),tp/y[Q].sum(),2*tp/(p.sum()+y[Q].sum())
for n in map(int,sys.argv[2:]):
    for r in range(5 if 0<n<=5000 else 1):
        i=rng.choice(tr,n,replace=False) if n else rng.permutation(tr)
        if len(i)<=20000:
            v=np.zeros(len(i))
            for a,c in StratifiedKFold(3,shuffle=True,random_state=r).split(i,y[i]): v[c]=clf().fit(X[i[a]],y[i[a]]).decision_function(X[i[c]])
            th=best(y[i],v); m=clf().fit(X[i],y[i])
        else: c=int(.8*len(i)); m=clf().fit(X[i[:c]],y[i[:c]]); th=best(y[i[c:]],m.decision_function(X[i[c:]]))
        s=m.decision_function(X[Q]); print(','.join(map(str,(K,len(i),y[i].sum(),roc_auc_score(y[Q],s),average_precision_score(y[Q],s),*prf(s>0),*prf(s>=th)))),flush=True)
