"""Explode the 'Tokopedia Product and Review Dataset' (Kaggle, musabiam, CC BY-NC 4.0) to one row per review and count every filter."""
import sys,ast,json; sys.path.insert(0,'.'); from common import *; from joblib import Parallel,delayed
SRC=sys.argv[1]; L=['review_id','message','review_rating','review_time','bad_rating_reason']
def ex(c):
    out=[];bad=0
    for r in c.itertuples(index=False):
        v=[]
        for k in L:
            s=getattr(r,k)
            try: v.append(ast.literal_eval(s) if isinstance(s,str) else [])
            except Exception: v.append(None)
        if any(x is None for x in v) or len({len(x) for x in v})!=1: bad+=1; continue
        out+= [(r.product_id,r.shop_id,r.category,*z) for z in zip(*v)]
    d=pd.DataFrame(out,columns=['product_id','shop_id','category','review_id','message','rating','time','reason']); d['message']=d.message.fillna('').astype(str); d['text']=d.message.map(clean); d['key']=d.message.map(key); return d,bad,len(c),c.product_id.tolist()
P=Parallel(-1)(delayed(ex)(c) for c in pd.read_csv(SRC,chunksize=150,usecols=['product_id','shop_id','category']+L))
d=pd.concat([p[0] for p in P],ignore_index=True); pid=[x for p in P for x in p[3]]
F=dict(product_rows=len(pid),products=len(set(pid)),bad_product_rows=sum(p[1] for p in P),reviews_raw=len(d))
d=d.drop_duplicates('review_id'); F['unique_review_id']=len(d); F['empty']=int((d.message.str.strip()=='').sum())
d['rating']=pd.to_numeric(d.rating,errors='coerce'); d['date']=pd.to_datetime(pd.to_numeric(d.time,errors='coerce'),unit='s')
F['stars_all']=d.rating.value_counts().to_dict(); d=d[d.text.str.contains('[a-z]')]; F['with_letters']=len(d); F['stars_text']=d.rating.value_counts().to_dict()
d['conf']=d.groupby('key').rating.transform(lambda x:x.nunique()) if False else 0
n=d.drop_duplicates('key'); F['distinct_text']=len(n)
p=load_prdect(); t=load_toko()
F['overlap_prdect']=int(n.key.isin(set(p.key)).sum()); F['overlap_toko55k']=int(n.key.isin(set(t.key)).sum()); F['overlap_reviewid_products']=len(set(n.product_id)&set(t.product_id))
F['overlap_long_toko55k']=int((n.key.isin(set(t.key))&(n.key.str.split().str.len()>=6)).sum())
n=n[~n.key.isin(set(p.key))]; F['final']=len(n); F['stars']=n.rating.value_counts().to_dict(); F['products_final']=n.product_id.nunique(); F['shops_final']=n.shop_id.nunique()
F['date']=[str(n.date.min()),str(n.date.max())]; F['year']=n.date.dt.year.value_counts().sort_index().to_dict(); F['cats']=n.category.str.split('|').str[0].value_counts().to_dict(); F['words']=n.text.str.split().str.len().describe().to_dict(); F['reasons']=n.reason.value_counts().head(15).to_dict()
F['reviews_per_product']=n.groupby('product_id').size().describe().to_dict()
n.drop(columns=['conf','time']).reset_index(drop=True).to_pickle('out/big.pkl'); d.drop(columns=['conf','time']).to_pickle('out/big_all.pkl')
json.dump(F,open('out/big_flow.json','w'),indent=1,default=str); print(json.dumps(F,indent=0,default=str,ensure_ascii=False))
print(n.sample(15,random_state=1)[['rating','category','message']].to_string())
