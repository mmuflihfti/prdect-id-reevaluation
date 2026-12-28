"""Control: the same pre-split balancing, but every perturbed copy stays in the fold of its source review."""
import importlib,warnings; warnings.filterwarnings('ignore')
from common import *; from joblib import Parallel,delayed
p3=importlib.import_module('03_protocol')
def run(s):
    d=load_prdect(); X=d.text.values.astype(object); y=d.Emotion.values.astype(str); rng=np.random.default_rng(s); n=pd.Series(y).value_counts().max()
    A,B,S=list(X),list(y),list(range(len(y)))
    for c in np.unique(y):
        i=np.where(y==c)[0]
        for j in rng.choice(i,n-len(i)): A.append(p3.aug(X[j],rng));B.append(c);S.append(j)
    A,B,S=np.array(A,dtype=object),np.array(B),np.array(S); out=[]
    from sklearn.model_selection import StratifiedKFold
    for name,F in (('copies kept with source',folds(B,S,s)),('copies split at random',StratifiedKFold(5,shuffle=True,random_state=s).split(A,B))):
        p=np.full(len(B),'',dtype=object)
        for tr,te in F: p[te]=p3.clf().fit(A[tr],B[tr]).predict(A[te])
        o=np.arange(len(B))<len(y); out.append((name,s,f1s(B,p,EMO).mean(),f1s(B[o],p[o],EMO).mean(),f1s(B[~o],p[~o],['Anger','Fear','Sadness','Love']).mean()))
    return out
r=pd.DataFrame(sum(Parallel(2)(delayed(run)(s) for s in SEEDS[:3]),[]),columns=['split','seed','macroF1 all','macroF1 originals only','macroF1 copies only (4 cls)']); print(r.groupby('split').mean().round(3).to_string(),'\n',r.groupby('split').std().round(3).to_string()); r.to_csv('out/leak_control.csv',index=False)
