"""Estimate where inside the gesture segment the test windows were cut."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
from common import LABELS
tr=pd.read_pickle('cache/feat_train.pkl'); te=pd.read_pickle('cache/feat_test.pkl')
P=np.load('cache/test_proba.npy')
prof=[c for c in tr.columns if c.startswith(('h_q','imu_q','imu_trend'))]
g=tr[tr.label!='rest'].reset_index(drop=True)
y=g.offset.values
# grouped CV: is offset predictable from profile features?
oof=np.zeros(len(g))
for a,b in GroupKFold(7).split(g,y,g.session):
    m=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.03,num_leaves=15,verbose=-1).fit(g.iloc[a][prof],y[a]); oof[b]=m.predict(g.iloc[b][prof])
print('offset predictability: corr', np.corrcoef(oof,y)[0,1].round(3))
print(pd.Series(oof).groupby(y).mean().round(2).to_dict())
m=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.03,num_leaves=15,verbose=-1).fit(g[prof],y)
gest=P[:,LABELS.index('rest')]<0.3
pt=m.predict(te.loc[gest,prof])
print('test confident-gesture windows:',gest.sum(),'predicted offset mean',pt.mean().round(2),'quantiles',np.percentile(pt,[10,25,50,75,90]).round(2))
print(pd.Series(pt.round(1)).value_counts().sort_index().to_dict())
print('per file', pd.Series(pt).groupby(te.session[gest].values).mean().round(2).to_dict())
