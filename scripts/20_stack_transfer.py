"""Transfer of a two-model stack (SVM + IndoBERT sentiment scores). The meta-learner is fitted on out-of-fold PRDECT-ID scores (seed 11 folds) and applied unchanged to the large collection."""
import sys,json,importlib,re; sys.path.insert(0,'.'); from common import *; from sklearn.linear_model import LogisticRegressionCV; from sklearn.model_selection import GroupKFold
S=importlib.import_module('19_stacking'); d=S.d; y=(d.Sentiment=='Negative').astype(int).values; s=np.zeros(len(y))
for tr,te in S.F: s[te]=S.CL['svm']().fit(S.X[tr],y[tr]).decision_function(S.X[te])
o=np.load('out/logits_sentiment_indobert.npy'); A=np.c_[s,o[:,0]-o[:,1]]
m=LogisticRegressionCV(Cs=[.01,.1,1,10],cv=list(GroupKFold(5).split(A,y,S.g)),scoring='neg_log_loss').fit(A,y); print('coef',m.coef_,m.intercept_)
q=pd.read_pickle('out/big_stream_scored.pkl'); q=q[q.y>=0]; z=m.decision_function(q[['svm','indobert']].values); src=open('15_big_eval.py').read(); a=src.index('def metrics'); exec(src[a:src.index('def rebal')])
J=dict(coef=m.coef_[0].tolist(),big=metrics(q.y.values,z,q.product_id.values,300)); f1i=metrics(q.y.values,q.indobert.values)['f1neg']; J['indobert_f1']=f1i
json.dump(J,open('out/stack_transfer.json','w'),indent=1,default=float); print(json.dumps(J,default=float))
