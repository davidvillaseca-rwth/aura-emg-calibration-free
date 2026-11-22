"""Channel-permutation-invariant transforms of per-channel features."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import numpy as np, pandas as pd, re

def families(df):
    fam={}
    for c in df.columns:
        m=re.match(r'(.+)_ch(\d)$',c)
        if m: fam.setdefault(m.group(1),[]).append(c)
    return {k:sorted(v) for k,v in fam.items() if len(v)==8}

def corr_families(df):
    fam={}
    for c in df.columns:
        m=re.match(r'(.+corr)_(\d)(\d)$',c)
        if m: fam.setdefault(m.group(1),[]).append(c)
    return fam

def make_invariant(df, mode='sort'):
    out={}
    for k,cs in families(df).items():
        X=df[cs].to_numpy(float)
        if mode in ('sort','both'):
            S=np.sort(X,1)
            for j in range(8): out[f'{k}_s{j}']=S[:,j]
        out[f'{k}_mean']=X.mean(1); out[f'{k}_std']=X.std(1)
        out[f'{k}_max']=X.max(1); out[f'{k}_min']=X.min(1)
    for k,cs in corr_families(df).items():
        X=df[cs].to_numpy(float); S=np.sort(X,1)
        for j in [0,3,7,13,20,24,27]: out[f'{k}_s{j}']=S[:,j]
        out[f'{k}_mean']=X.mean(1); out[f'{k}_std']=X.std(1)
    # rank-aligned: reorder all families by channel activity rank (lrel)
    if mode=='both':
        order=np.argsort(-df[[f'h_lrel_ch{i}' for i in range(1,9)]].to_numpy(),1)
        for k,cs in families(df).items():
            if 'lrel' in k: continue
            X=df[cs].to_numpy(float); R=np.take_along_axis(X,order,1)
            for j in range(3): out[f'{k}_r{j}']=R[:,j]
    other=[c for c in df.columns if not re.search(r'_ch\d$|corr_\d\d$',c)]
    return pd.concat([df[other].reset_index(drop=True),pd.DataFrame(out).add_prefix('inv_')],axis=1)
