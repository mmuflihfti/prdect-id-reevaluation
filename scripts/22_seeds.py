"""Encoder fits for additional seeds. Arguments: seed task model kind fold.
The seed sets the product-grouped partition, the initialisation of the classifier head, dropout and batch order.
outer: train on four folds, predict the fifth. inner: train on about 80% of the products in the outer training folds, predict the
rest (these rows train the meta-learner). leak: perturbation-based balancing before a random split (all five folds)."""
import sys,time,os,importlib; sys.path.insert(0,'.'); M=importlib.import_module('06_transformers'); from common import *
seed,task,name,kind,k=int(sys.argv[1]),*sys.argv[2:5],int(sys.argv[5]); O=os.environ.get('OUT','out'); QUICK=os.environ.get('UJI')=='1'
f=f'{O}/seed{seed}_{task}_{name}_{kind}{k}.npy'
if not os.path.exists(f):
    d=load_prdect(); g=d['product'].values; X=d.text.values.astype(object); ye=d.Emotion.values
    if kind=='leak':
        from sklearn.model_selection import StratifiedKFold
        p3=importlib.import_module('03_protocol'); X,ya=p3.balance(X,ye.astype(str),np.random.default_rng(seed)); y=np.array([EMO.index(v) for v in ya]); K,ep=5,4
        tr,te=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y))[k]
    else:
        y,K,ep=(d.Emotion.map(EMO.index).values,5,4) if task=='emotion' else ((d.Sentiment=='Positive').astype(int).values,2,2)
        tr,te=folds(ye,g,seed)[k]
        if kind=='inner': a,b=folds(ye[tr],g[tr],seed)[0]; tr,te=tr[a],tr[b]
        assert not set(g[tr])&set(g[te])
    if QUICK: tr,ep=np.random.default_rng(0).choice(tr,64,replace=False),1
    t=time.time(); tk,m=M.train(name,X[tr],y[tr],K,ep,seed); o=M.logits(tk,m,X[te]); np.save(f+'.tmp.npy',o); os.replace(f+'.tmp.npy',f)
    print(f'seed {seed} {task} {name} {kind} {k}: latih {len(tr)}, uji {len(te)}, macro-F1 {f1s(y[te],o.argmax(1),range(K)).mean():.4f}, {(time.time()-t)/60:.1f} menit',flush=True)
