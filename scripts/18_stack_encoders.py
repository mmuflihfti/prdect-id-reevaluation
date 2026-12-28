"""Encoder fits needed by the stacking ensemble (19). Arguments: model task kind fold.
outer: train on four product-grouped folds, predict the fifth (same folds as Table 3).
inner: train on about 80% of the products in the outer training folds, predict the remaining 20%; these rows train the meta-learner,
so no base model or meta-learner ever sees a label from the outer test fold."""
import sys,time,os,importlib; sys.path.insert(0,'.'); M=importlib.import_module('06_transformers'); from common import *; import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
name,task,kind,k=*sys.argv[1:4],int(sys.argv[4]); f=f'out/stack_{task}_{name}_{kind}{k}.npy'
if not os.path.exists(f):
    d=load_prdect(); g=d['product'].values; X=d.text.values; ye=d.Emotion.values; F=folds(ye,g,SEEDS[0]); tr,te=F[k]
    y,K,ep=(d.Emotion.map(EMO.index).values,5,4) if task=='emotion' else ((d.Sentiment=='Positive').astype(int).values,2,2)
    if kind=='inner': a,b=folds(ye[tr],g[tr],SEEDS[0])[0]; tr,te=tr[a],tr[b]
    t=time.time(); tk,m=M.train(name,X[tr],y[tr],K,ep,SEEDS[0]); o=M.logits(tk,m,X[te]); np.save(f,o); print(name,task,kind,k,len(tr),len(te),'F1',round(f1s(y[te],o.argmax(1),range(K)).mean(),4),'min',round((time.time()-t)/60,1),flush=True)
