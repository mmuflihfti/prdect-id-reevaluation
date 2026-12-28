"""RQ3: apply PRDECT-ID-trained sentiment model to Tokopedia 2015-2025 reviews at natural prevalence."""
import warnings; warnings.filterwarnings('ignore')
import json
from common import *
from joblib import Parallel,delayed
from sklearn.pipeline import make_pipeline,make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import roc_auc_score,average_precision_score
W=lambda:TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b|[!?]+')
C=lambda:TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=60000)
clf=lambda c=.1:make_pipeline(make_union(W(),C()),LinearSVC(C=c,class_weight='balanced'))
p=load_prdect(); a=load_toko(dedup=False); t=load_toko()
print('raw usable',len(a),'dedup',len(t),'products',t.product_id.nunique(),'shops',t.shop_id.nunique())
ov=t.key.isin(set(p.key)); print('text overlap with PRDECT',ov.sum()); t=t[~ov].reset_index(drop=True)
t['y']=np.select([t.rating<=2,t.rating>=4],[1,0],-1); print('final',len(t),t.rating.value_counts().to_dict())
m=clf().fit(p.text,(p.Sentiment=='Negative').astype(int)); t['score']=m.decision_function(t.text); t['pred']=(t.score>0).astype(int)
def met(y,s,pr):
    tp=((y==1)&(pr==1)).sum(); rec=tp/(y==1).sum(); prec=tp/max(pr.sum(),1); spec=((y==0)&(pr==0)).sum()/(y==0).sum()
    f=f1s(y,pr,[0,1]); return dict(n=len(y),neg=int((y==1).sum()),prev=(y==1).mean(),recall_neg=rec,spec=spec,bal_acc=(rec+spec)/2,prec_neg=prec,f1_neg=f[1],macroF1=f.mean(),auc=roc_auc_score(y,s),ap=average_precision_score(y,s))
e=t[t.y>=0].reset_index(drop=True); y,s,pr=e.y.values,e.score.values,e.pred.values
R={'PRDECT->Toko, natural':met(y,s,pr)}
# product-cluster bootstrap
rng=np.random.default_rng(7); idx=[g.values for g in e.groupby('product_id').indices.values()] if False else list(e.groupby('product_id').indices.values()); D=[]
for _ in range(300):
    i=np.concatenate([idx[j] for j in rng.integers(len(idx),size=len(idx))]); D.append(met(y[i],s[i],pr[i]))
D=pd.DataFrame(D); print('CI transfer'); print(D.quantile([.025,.975]).round(3).to_string()); D.quantile([.025,.975]).to_csv('out/transfer_ci.csv')
# balanced resample (same prevalence as PRDECT-ID)
n1=np.where(y==1)[0]; bal=[met(*(lambda i:(y[i],s[i],pr[i]))(np.r_[n1,rng.choice(np.where(y==0)[0],int(len(n1)*2524/2741),replace=False)])) for _ in range(200)]
R['PRDECT->Toko, rebalanced']=pd.DataFrame(bal).mean().to_dict()
# expected precision from PRDECT recall/specificity at target prevalence (Bayes)
z=np.load('out/oof_classical.npz')['sentiment|svm_wordchar']; yy=p.Sentiment.values
star=p['Customer Rating'].values
rec=np.mean([(q[yy=='Negative']=='Negative').mean() for q in z]); sp=np.mean([(q[yy=='Positive']=='Positive').mean() for q in z]); pi=y.mean()
print('PRDECT recall/spec',round(rec,4),round(sp,4),'implied precision at prevalence',pi,'=',rec*pi/(rec*pi+(1-sp)*(1-pi)))
# in-domain reference: grouped CV on Tokopedia
def indom(seed):
    o=np.zeros(len(e))
    for tr,te in folds(y,e.product_id.values,seed): o[te]=clf().fit(e.text.values[tr],y[tr]).decision_function(e.text.values[te])
    return o
O=Parallel(2)(delayed(indom)(s_) for s_ in SEEDS[:2]); R['in-domain grouped CV']=pd.DataFrame([met(y,o,(o>0).astype(int)) for o in O]).mean().to_dict()
r=pd.DataFrame(R).T; print(r.round(3).to_string()); r.to_csv('out/transfer.csv')
e['era']=pd.cut(e.date.dt.year,[2014,2019,2020,2021,2022,2023,2024,2025]); 
E_=pd.DataFrame({str(k.right):met(g.y.values,g.score.values,g.pred.values) for k,g in e.groupby('era',observed=True)}).T; print(E_.round(3).to_string()); E_.to_csv('out/transfer_year.csv')
K=pd.DataFrame({k:met(g.y.values,g.score.values,g.pred.values) for k,g in e.groupby('product_category')}).T; print(K.round(3).to_string()); K.to_csv('out/transfer_cat.csv')
print('pred neg rate by star',t.groupby('rating').pred.mean().round(3).to_dict(), 'share of FP from 4-star',(e[(e.y==0)&(e.pred==1)].rating==4).mean())
fp=e[(e.y==0)&(e.pred==1)]; print(len(fp)); print('\n'.join(fp.sample(25,random_state=2).review_text.str.slice(0,160)))
t.to_pickle('out/toko_scored.pkl')
