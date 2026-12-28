"""Construct audit: annotation consistency on identical texts and communicative function of Fear."""
from common import *; import re,warnings
from sklearn.pipeline import make_pipeline; from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression
r=load_prdect(dedup=False); g=r.groupby('key'); m=g.size()>1; print('dup groups',m.sum(),'reviews in them',g.size()[m].sum(),'emotion conflict',(g.Emotion.nunique()[m]>1).sum())
pairs=[(a,b) for k,x in g if len(x)>1 for i,a in enumerate(x.Emotion) for b in list(x.Emotion)[i+1:]]; print('pairs',len(pairs),'agree',np.mean([a==b for a,b in pairs])); print(pd.Series([tuple(sorted(q)) for q in pairs]).value_counts())
kp=[(a,b) for a,b in pairs]; 
import itertools
d=load_prdect(); T={
 'warning to others':r'\b(hati ?hati|ati ?ati|waspada|awas|jangan|jgn|jngn|jangn|not recommended|(?:tidak|ga|gak|tdk|nggak|ngga|kurang) (?:recommended|rekomen\w*|recomm?end\w*|disarankan|merekomendasikan)|pikir ?pikir|mending(?:an)? (?:cari|beli)|cari (?:toko|seller|yang|yg) lain)\b',
 'question / request to seller':r'\?|\b(tolong|mohon|harap|gimana|bagaimana|kenapa|knp|mengapa|solusi\w*|tanggung ?jawab)\b',
 'first-person fear or worry':r'\b(takut\w*|khawatir\w*|kuatir|was ?was|cemas|deg ?deg\w*|ngeri|ragu\w*|curiga)\b',
 'disappointment':r'\b(kecewa\w*|mengecewakan|sedih|nyesel|menyesal|sayang)\b',
 'insult / anger':r'\b(jelek|sampah|parah\w*|penipu\w*|nipu|menipu|bohong|payah|kapok|bangsat|tolol|goblok|brengsek)\b'}
F=pd.DataFrame({k:d.text.str.contains(v) if k!='question / request to seller' else d['Customer Review'].str.lower().str.replace(r'\?{2,}','',regex=True).str.contains(v) for k,v in T.items()})
o=F.groupby(d.Emotion).mean().loc[EMO]; print((100*o).round(1).to_string()); o.to_csv('out/fear_markers.csv'); d[F['first-person fear or worry']].Emotion.value_counts().pipe(print)
# top terms, bootstrapped by product
v=TfidfVectorizer(ngram_range=(1,2),min_df=10,sublinear_tf=True); X=v.fit_transform(d.text); names=np.array(v.get_feature_names_out()); rows=[]
for pol,L in (('Negative',NEG),('Positive',POS)):
    i=np.where(d.Sentiment==pol)[0]; f=lambda i:LogisticRegression(C=1,max_iter=2000,class_weight='balanced').fit(X[i],d.Emotion.values[i])
    m0=f(i); rng=np.random.default_rng(1); G=pd.Series(i).groupby(d['product'].values[i]).apply(list).tolist(); B=[]
    for _ in range(1000):
        j=np.concatenate([G[k] for k in rng.integers(len(G),size=len(G))]).astype(int); B.append(f(j).coef_)
    B=np.array(B)
    for c in L:
        if len(L)==2: co=m0.coef_[0]*(1 if m0.classes_[1]==c else -1); b=B[:,0]*(1 if m0.classes_[1]==c else -1)
        else: k=list(m0.classes_).index(c); co=m0.coef_[k]; b=B[:,k]
        for q in np.argsort(-co)[:10]: rows.append((c,names[q],co[q],*np.percentile(b[:,q],[2.5,97.5])))
z=pd.DataFrame(rows,columns='emotion term coef lo hi'.split()); z.to_csv('out/terms.csv',index=False); print(z.groupby('emotion',sort=False).term.apply(', '.join).to_string())
