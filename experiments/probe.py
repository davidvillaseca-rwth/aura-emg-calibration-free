import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from common import *
tr=pd.read_pickle('cache/feat_train.pkl'); cols=feature_cols(tr)
d=session_norm(tr,cols,True); y=d.label.map(LABELS.index).to_numpy()
oof=np.zeros((len(d),6))
for trn,val in GroupKFold(7).split(d,y,d.session):
    m=fit(d.iloc[trn][cols],y[trn],class_weights(d.label.iloc[trn])); oof[val]=m.predict_proba(d.iloc[val][cols])
np.save('cache/oof.npy',oof)
def assign(P, counts):
    slots=np.concatenate([[k]*c for k,c in enumerate(counts)])
    C=-np.log(P[:,slots]+1e-9); r,c=linear_sum_assignment(C); out=np.empty(len(P),int); out[r]=slots[c]; return out
# test-like: one window per segment at offset o (gestures) / 0 (rest)
for o in [0.0,0.8,1.6]:
    m=((d.label=='rest')&(d.offset==0))|((d.label!='rest')&(d.offset==o))
    sub=d[m]; P=oof[m.values]; yy=y[m.values]
    a=f1_score(yy,P.argmax(1),average='macro')
    pr=np.empty(len(sub),int)
    for s,i in sub.groupby('session').indices.items():
        n=len(i); g=(n)//2//5 if True else 6
        counts=[6,6,6,6,n-30,6] if n>=30 else None
        pr[i]=assign(P[i],counts)
    b=f1_score(yy,pr,average='macro')
    print(f'offset {o}: argmax {a:.4f} -> count-constrained {b:.4f}  (n={len(sub)})')
