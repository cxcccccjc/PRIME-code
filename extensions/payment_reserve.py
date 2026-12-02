"""Count-based and joint-channel reserve calculations."""
import functools, math
import numpy as np

@functools.lru_cache(None)
def upper_table(d,eps,alpha,n):
    p=1/(1+np.exp(-eps));q=1-p;pmf=[]
    for L in range(d+1):
        a=np.array([math.comb(L,t)*p**t*q**(L-t) for t in range(L+1)])
        b=np.array([math.comb(d-L,t)*q**t*p**(d-L-t) for t in range(d-L+1)])
        pmf.append(np.convolve(a,b))
    pmf=np.array(pmf);cdf=np.cumsum(pmf,axis=1)
    upper=np.max(np.where(cdf>alpha/n,np.arange(d+1)[:,None],0),axis=0)
    failure=np.array([pmf[L,upper<L].sum() for L in range(d+1)])
    assert failure.max()<=alpha/n+1e-10
    return upper,float(failure.max())

def logsumexp(x,axis):
    m=np.max(x,axis=axis,keepdims=True)
    return np.squeeze(m+np.log(np.sum(np.exp(x-m),axis=axis,keepdims=True)),axis=axis)


@functools.lru_cache(None)
def count_table(D,el,beta,N):
    return upper_table(D,el,beta,N)[0]


@functools.lru_cache(maxsize=300000)
def joint_upper(D,el,ec,a,b,beta,N,K,nplus):
    """Invert a conservative Chernoff bound plus the exact count confidence set.

    Candidate costs are continuous. Every evaluation uses a finite grid of
    valid Chernoff bounds; bisection returns the upper endpoint conservatively.
    """
    Lplus=int(count_table(D,el,beta/2,N)[K])
    if Lplus==0:return 0.
    if abs(b-a)<1e-14:return b*float(count_table(D,el,beta,N)[K])
    pl=1/(1+math.exp(-el));ql=1-pl;pc=1/(1+math.exp(-ec));tc=2*pc-1
    m=(a+b)/2;d=(b-a)/2
    yy=np.array([-m*ql/(pl-ql),m*(1-ql)/(pl-ql)+d/(pl*tc),m*(1-ql)/(pl-ql)-d/(pl*tc)])
    s=(D-K)*yy[0]+nplus*yy[1]+(K-nplus)*yy[2]
    P=np.array([[pl,ql/2,ql/2],[ql,pl*(1-pc),pl*pc],[ql,pl*pc,pl*(1-pc)]])
    lam=np.r_[0.,np.geomspace(1e-5,30,96)/max(np.ptp(yy),1e-10)]
    mg=np.exp(logsumexp(np.log(P)[:,None,:]-lam[None,:,None]*yy[None,None,:],axis=2))
    L=np.arange(1,Lplus+1,dtype=float);lo=a*L;hi=b*L
    logalpha=math.log(beta/(2*N))
    def valid(C):
        z=np.clip((C/L-a)/(b-a),0,1)
        mix=(1-z[:,None])*mg[1]+z[:,None]*mg[2]
        logh=np.min(lam[None,:]*s+(D-L[:,None])*np.log(mg[0])+L[:,None]*np.log(mix),axis=1)
        return logh>logalpha
    has=valid(lo)
    # Possible L=0 has C=0, irrespective of the lower-tail inversion.
    if not has.any():return 0.
    for _ in range(32):
        mid=(lo+hi)/2;good=valid(mid)
        lo=np.where(good,mid,lo);hi=np.where(good,hi,mid)
    return float(np.max(hi[has])+1e-9)


def reserves(x,cfg,kind='count',beta=.01):
    D=x['u'].shape[1];N=len(x['u']);K=x['u'].sum(1).astype(int)
    if kind=='count':u=cfg['cmax']*count_table(D,cfg['epsloc'],beta,N)[K]
    elif kind=='joint':
        np_=np.isclose(x['endpoints'],cfg['cmax']).sum(1).astype(int)
        u=np.array([joint_upper(D,float(cfg['epsloc']),float(cfg['epscost']),float(cfg['cmin']),float(cfg['cmax']),beta,N,int(ki),int(pi)) for ki,pi in zip(K,np_)])
    else:raise ValueError(kind)
    # Original source rounds each cell quotation to four decimal places.
    u=u+.00005*D
    return np.ceil(u*10000)/10000
