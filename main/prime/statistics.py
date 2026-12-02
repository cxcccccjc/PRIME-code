"""Paired seed bootstrap, sign-flip test and familywise adjustment."""
import numpy as np

def effect(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b;n=len(d);rng=np.random.default_rng(762193)
    ii=rng.integers(0,n,(30000,n));ab=a[ii].mean(1);bb=b[ii].mean(1);diff=ab-bb
    lo,hi=np.quantile(diff,[.025,.975]);rlo,rhi=np.quantile(100*(ab/bb-1),[.025,.975])
    null=(rng.choice([-1.,1.],(99999,n))*d).mean(1)
    p=(1+int((np.abs(null)>=abs(d.mean())-1e-12).sum()))/100000
    return dict(n=n,prime=a.mean(),comparator=b.mean(),difference=d.mean(),ci_low=lo,ci_high=hi,
        relative_percent=100*(a.mean()/b.mean()-1),relative_low=rlo,relative_high=rhi,p_value=p)


def holm(p):
    p=np.asarray(p,float);order=np.argsort(p);adjusted=np.empty(len(p));cur=0
    for i,j in enumerate(order):cur=max(cur,(len(p)-i)*p[j]);adjusted[j]=min(cur,1.)
    return adjusted
