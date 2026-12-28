"""Extra checks: chance-corrected agreement on duplicated texts, and product category as an additional predictor."""
import importlib,warnings; warnings.filterwarnings('ignore')
from common import *; from scipy.sparse import hstack; from sklearn.preprocessing import OneHotEncoder; from sklearn.svm import LinearSVC
p3=importlib.import_module('03_protocol')
r=load_prdect(dedup=False)
def alpha(units):
    """Krippendorff alpha, nominal."""
    L=sorted({v for u in units for v in u}); O=pd.DataFrame(0.,L,L)
    for u in units:
        for i,a in enumerate(u):
            for j,b in enumerate(u):
                if i!=j: O.loc[a,b]+=1/(len(u)-1)
    n=O.values.sum(); m=O.sum(axis=1).values; return 1-(n-np.trace(O.values))/n/(1-((m*(m-1)).sum()/(n*(n-1))))
U=[g for _,g in r.groupby('key') if len(g)>1]
for n,S in (('all',U),('negative',[u for u in U if u.Sentiment.iloc[0]=='Negative']),('positive',[u for u in U if u.Sentiment.iloc[0]=='Positive'])):
    E=[list(u.Emotion) for u in S]; a=alpha(E); rng=np.random.default_rng(0); B=[alpha([E[i] for i in rng.integers(len(E),size=len(E))]) for _ in range(500)]
    pr=[x==y for e in E for i,x in enumerate(e) for y in e[i+1:]]
    print(n,'groups',len(E),'reviews',sum(map(len,E)),'conflicting',sum(len(set(e))>1 for e in E),'pairs',len(pr),'agree',round(np.mean(pr),3),'alpha',round(a,3),np.percentile(B,[2.5,97.5]).round(3))
C=[u for u in U if u.Emotion.nunique()>1]; print('conflict groups within one category',sum(u.Category.nunique()==1 for u in C),'of',len(C),'; multi-category dup groups',sum(u.Category.nunique()>1 for u in U))
print('words in dup texts median',np.median([len(u.key.iloc[0].split()) for u in U])); print([(u.key.iloc[0][:60],dict(u.Emotion.value_counts())) for u in C][:14])
d=load_prdect(); y=d.Emotion.values.astype(str); g=d['product'].values; o=[]
for s in SEEDS[:2]:
    p={k:np.full(len(d),'',dtype=object) for k in('text','text+category')}
    for tr,te in folds(y,g,s):
        v=p3.clf()[:-1].fit(d.text.values[tr]); A,B=v.transform(d.text.values[tr]),v.transform(d.text.values[te]); h=OneHotEncoder(handle_unknown='ignore').fit(d[['Category']].iloc[tr])
        p['text'][te]=LinearSVC(C=.1,class_weight='balanced').fit(A,y[tr]).predict(B)
        p['text+category'][te]=LinearSVC(C=.1,class_weight='balanced').fit(hstack([A,.5*h.transform(d[['Category']].iloc[tr])]).tocsr(),y[tr]).predict(hstack([B,.5*h.transform(d[['Category']].iloc[te])]).tocsr())
    o.append([f1s(y,p[k],EMO).mean() for k in p])
print('text / text+category',np.mean(o,0).round(3))
t=load_toko(dedup=False); print('toko max per product',t.groupby('product_id').size().max(), 'words med',t.text.str.split().str.len().median(),'prdect',d.text.str.split().str.len().median(), 'shops',t.shop_id.nunique())
raw=pd.read_csv('data/tokopedia_product_reviews_2025.csv'); print('raw',len(raw),'neg share raw',(raw.rating<=2).mean(),'mean stars',raw.rating.mean(), 'dates',raw.review_date.min(),raw.review_date.max())
