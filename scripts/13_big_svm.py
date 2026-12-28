"""Score every distinct text of the large collection with the PRDECT-ID-trained SVM."""
import importlib.util,sys; sys.path.insert(0,'.'); from common import *; from joblib import Parallel,delayed
from sklearn.pipeline import make_pipeline,make_union; from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.svm import LinearSVC
clf=lambda c=.1:make_pipeline(make_union(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b|[!?]+'),TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=60000)),LinearSVC(C=c,class_weight='balanced'))
p=load_prdect(); m=clf().fit(p.text,(p.Sentiment=='Negative').astype(int)); d=pd.read_pickle('out/big.pkl')
s=np.concatenate(Parallel(-1)(delayed(m.decision_function)(x) for x in np.array_split(d.text.values,64))); np.save('out/big_svm.npy',s)
t=pd.read_pickle('out/toko_scored.pkl'); print('same model as before:',np.abs(m.decision_function(t.text[:3000])-t.score[:3000]).max())
from sklearn.metrics import roc_auc_score
y=np.select([d.rating<=2,d.rating>=4],[1,0],-1); k=y>=0; print(k.sum(),(y==1).sum(),y[k].mean(),'AUC',roc_auc_score(y[k],s[k]),'prec',y[k][s[k]>0].mean(),'rec',(s[y==1]>0).mean())
a=pd.read_pickle('out/big_all.pkl'); print('raw per product max',a.groupby('product_id').size().nlargest(5).tolist(),'len>300 words',(d.text.str.split().str.len()>300).sum())
