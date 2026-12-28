import os,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from common import *
from sklearn.metrics import precision_recall_curve
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8.5,'axes.edgecolor':'#bbbbbb','axes.labelcolor':'#191919','text.color':'#191919','xtick.color':'#444','ytick.color':'#191919','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42})
B,O,A,Y,M='#257de0','#f47230','#00b894','#f2a600','#ee7fac'; EC=dict(zip(['Happy','Love','Sadness','Fear','Anger'],[B,A,Y,M,O]))
def save(f,n): f.savefig(f'fig/{n}.png',dpi=300,bbox_inches='tight',facecolor='white'); f.savefig(f'fig/{n}.pdf',bbox_inches='tight'); plt.close(f)
# Fig 1 quota design
r=load_prdect(dedup=False); ct=pd.crosstab(r.Category,r.Emotion)[list(EC)]; q=(ct==40).all(axis=1); neg=ct[NEG].sum(axis=1)==0
order=list(ct.index[q])+list(ct[~q&~neg].sort_values('Happy').index)+list(ct.index[neg]); c=ct.loc[order[::-1]]
f,ax=plt.subplots(figsize=(6.5,6)); l=np.zeros(len(c))
for e in EC: ax.barh(c.index,c[e],left=l,color=EC[e],edgecolor='white',linewidth=1.2,height=.78,label=e); l+=c[e].values
ax.set_xlabel('Number of reviews in PRDECT-ID'); ax.set_xlim(0,200.5); ax.tick_params(axis='y',length=0,labelsize=7.8); ax.legend(ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.45,1.0),handlelength=1,columnspacing=1.4)
n=len(c); 
for a,b,t in ((n-11-.4,n-.6,'40 per emotion\n(11 categories)'),(3-.4,n-11-.6,'about 100 positive,\n100 negative\n(15 categories)'),(-.4,2.4,'positive only\n(3 categories)')):
    ax.plot([205,205],[a,b],color='#888',lw=1,clip_on=False); ax.text(208,(a+b)/2,t,va='center',fontsize=7.8,color='#444')
save(f,'fig1_quota')
# Fig 2 protocol
p=pd.read_csv('out/protocol.csv').groupby('protocol').macroF1.agg(['mean','min','max']); k=pd.read_csv('out/leak_control.csv').groupby('split')['macroF1 all'].agg(['mean','min','max'])
R=[('Random split, duplicates kept',p.loc['random+dups'],B),('Random split, duplicates removed',p.loc['random, dedup'],B),('Product-grouped split (reference)',p.loc['grouped, dedup'],B),('Leave-category-out split',p.loc['leave-category-out'],B),('Augmentation inside training folds',p.loc['augment inside training fold'],B),('Augmentation before split,\ncopies kept with their source',k.loc['copies kept with source'],B),('Augmentation before split,\ncopies split at random',p.loc['augment before split'],O)]
f,ax=plt.subplots(figsize=(6.3,3)); ref=p.loc['grouped, dedup','mean']; ax.axvline(ref,color='#bbb',lw=.8,ls='--')
for i,(n_,v,cl) in enumerate(R[::-1]): ax.plot([v['min'],v['max']],[i,i],color=cl,lw=2); ax.plot(v['mean'],i,'o',ms=8,color=cl,mec='white',mew=1); ax.text(v['mean']+.012,i,f"{v['mean']:.3f}",va='center')
ax.set_yticks(range(len(R)),[x[0] for x in R[::-1]]); ax.set_xlim(.55,.85); ax.set_xlabel('Five-class emotion macro-F1 (same classifier in every row)'); ax.tick_params(axis='y',length=0); save(f,'fig2_protocol')
# Fig 3 confusion
d=load_prdect(); ye=d.Emotion.values; z=np.load('out/oof_classical.npz')['emotion|svm_wordchar']; P=[('Word + character SVM',z)]
if os.path.exists('out/oof_emotion_indobert.npz'): P.append(('IndoBERT',np.load('out/oof_emotion_indobert.npz')['emotion|indobert']))
f,ax=plt.subplots(1,len(P),figsize=(3.3*len(P),3.1),squeeze=False)
for a,(n_,q_) in zip(ax[0],P):
    C=np.mean([pd.crosstab(pd.Series(ye),pd.Series(x)).reindex(index=EMO,columns=EMO,fill_value=0).values for x in q_],0); C=100*C/C.sum(1,keepdims=True)
    a.imshow(C,cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b',['#ffffff','#a8cdf5','#257de0','#0d3f7a']),vmin=0,vmax=100)
    for i in range(5):
        for j in range(5): a.text(j,i,f'{C[i,j]:.0f}',ha='center',va='center',color='white' if C[i,j]>50 else '#191919')
    for (s,w) in ((-.5,3),(2.5,2)): a.add_patch(plt.Rectangle((s,s),w,w,fill=False,ec='#191919',lw=1.2))
    a.set_xticks(range(5),EMO,rotation=30,ha='right'); a.set_yticks(range(5),EMO); a.set_title(n_,fontsize=9); a.set_xlabel('Predicted'); a.tick_params(length=0)
    for s in a.spines.values(): s.set_visible(False)
ax[0][0].set_ylabel('Annotated'); f.tight_layout(); save(f,'fig3_confusion')
# Fig 4 PR (large collection, every review with text)
if os.path.exists('out/big_stream_scored.pkl'):
    t=pd.read_pickle('out/big_stream_scored.pkl'); t=t[t.y>=0]; y=t.y.values; f,ax=plt.subplots(1,2,figsize=(6.6,2.9))
    S=[('SVM',t.svm.values,B),('IndoBERT',t.indobert.values,O)]
    rng=np.random.default_rng(0); n1=np.where(y==1)[0]; ib=np.r_[n1,rng.choice(np.where(y==0)[0],int(len(n1)*2524/2741),replace=False)]
    for a,(ti,ix) in zip(ax,(('Rebalanced (52% negative)',ib),(f'Natural prevalence ({100*y.mean():.1f}% negative)',np.arange(len(y))))):
        for n_,s_,cl in S:
            pr,rc,_=precision_recall_curve(y[ix],s_[ix]); q=np.unique(np.linspace(0,len(pr)-2,4000).astype(int)); q=np.unique(np.r_[q,np.searchsorted(-rc,-np.linspace(1,0.001,1500)).clip(0,len(pr)-2)]); a.plot(rc[q],pr[q],color=cl,lw=2,label=n_); h=s_[ix]>0; a.plot((h&(y[ix]==1)).sum()/(y[ix]==1).sum(),y[ix][h].mean(),'o',ms=8,color=cl,mec='white',mew=1)
        a.set_xlim(0,1.02);a.set_ylim(0,1.03);a.set_xlabel('Recall, negative reviews');a.set_title(ti,fontsize=9)
    ax[0].set_ylabel('Precision, negative reviews'); ax[0].legend(frameon=False,loc='lower left'); f.tight_layout(); save(f,'fig4_pr')
# Fig 5 label budget
if os.path.exists('out/big_adapt.csv') and os.path.exists('out/big_indomain.csv'):
    q=pd.read_csv('out/big_adapt.csv'); c=pd.read_csv('out/big_indomain.csv',header=None,names='k n neg auc ap p0 r0 f0 p1 r1 f1'.split()); c['n']=c.n.where(c.n<=100000,-1); full=int(pd.read_csv('out/big_indomain.csv',header=None)[1].max())
    f,a=plt.subplots(figsize=(6.3,3.2)); xz=250
    for m_,n_,cl in (('svm','SVM from PRDECT-ID, threshold tuned locally',B),('indobert','IndoBERT from PRDECT-ID, threshold tuned locally',O)):
        v=q[q.model==m_].sort_values('n'); w_=v[v.n>0]; a.fill_between(w_.n,w_.f1_mean-w_.f1_std,w_.f1_mean+w_.f1_std,color=cl,alpha=.15,lw=0); a.plot(w_.n,w_.f1_mean,'-o',color=cl,lw=2,ms=6,mec='white',mew=1,label=n_); a.plot(xz,v[v.n==0].f1_mean,'o',ms=8,color=cl,mec='white',mew=1)
    z=c.groupby('n').f1.agg(['mean','min','max']); z.index=[full if i==-1 else i for i in z.index]; z=z.sort_index(); a.plot(z.index,z['mean'],'-o',color=A,lw=2,ms=6,mec='white',mew=1,label='SVM trained on local reviews only'); a.fill_between(z.index,z['min'],z['max'],color=A,alpha=.15,lw=0)
    a.set_xscale('log'); a.set_xticks([xz,1000,10000,100000,full],['0','1,000','10,000','100,000',f'{full/1000:.0f}k']); a.minorticks_off(); a.set_ylim(0,.8); a.set_xlabel('Labelled local reviews used'); a.set_ylabel('F1, negative reviews'); a.legend(frameon=False,loc='lower right'); f.tight_layout(); save(f,'fig5_budget')
