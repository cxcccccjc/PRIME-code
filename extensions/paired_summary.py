"""Date-level summary and circular block-bootstrap interval."""
import numpy as np
import pandas as pd

def interval(values,block=3):
    a=np.asarray(values,float);a=a[np.isfinite(a)];n=len(a)
    if not n:return np.nan,np.nan
    if n==1:return a[0],a[0]
    rng=np.random.default_rng(410705);starts=rng.integers(n,size=(5000,int(np.ceil(n/block))))
    ids=((starts[:,:,None]+np.arange(block))%n).reshape(5000,-1)[:,:n]
    return np.quantile(a[ids].mean(1),[.025,.975])


def summary(z,keys,metric,day='day',factor=1.):
    rows=[]
    for key,g in z.groupby(keys,dropna=False):
        if not isinstance(key,tuple):key=(key,)
        d=g.groupby(day,sort=True)[metric].mean()*factor;lo,hi=interval(d)
        rows.append(dict(zip(keys,key),mean=d.mean(),lo=lo,hi=hi,dates=len(d),rows=len(g)))
    return pd.DataFrame(rows)
