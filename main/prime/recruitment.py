"""Posterior expected coverage per quoted price (Algorithm 1)."""
import itertools, math, random
import numpy as np

def feasible_starts(cost,budget,seed,max_size=3,cap=500):
    rng=random.Random(seed);n=len(cost);out=[]
    for r in range(min(max_size,n)+1):
        total=math.comb(n,r)
        if total<=cap:
            choices=list(itertools.combinations(range(n),r))
        else:
            # The source rejection sampler hangs if <500 subsets are feasible.
            # Enumerate the finite pool once, then sample uniformly among feasible.
            allc=np.array(list(itertools.combinations(range(n),r)),dtype=int)
            valid=allc[cost[allc].sum(1)<budget]
            chosen=rng.sample(range(len(valid)),min(cap,len(valid)))
            choices=[tuple(x) for x in valid[chosen]]
        out.extend(s for s in choices if cost[list(s)].sum()<=budget)
    return out or [()]

def posterior(u,model):
    R=np.asarray(u.sum(1),int)
    return np.where(u>0,model['q1'][R,None],model['q0'][R,None])


def select_probability(q,cost,budget,tasks,seed,gamma=1.,power=1.,cap=500):
    """Original multi-start marginal-gain/price greedy, with expected coverage.

    F(S)=sum_j t_j [1-prod_i(1-gamma*q_ij)]. A monotone submodular
    model objective; the sampled search is not given an exact-optimizer claim.
    """
    q=np.asarray(q,float);cost=np.asarray(cost,float);tasks=np.asarray(tasks,float)
    assert q.ndim==2 and np.isfinite(q).all() and np.all((q>=0)&(q<=1))
    assert np.all(cost>0) and 0<gamma<=1
    starts=feasible_starts(cost,budget,seed,cap=cap);B=len(starts);n,d=q.shape
    chosen=np.zeros((B,n),bool);survival=np.ones((B,d));spent=np.zeros(B)
    for pos in range(3):
        batch=np.array([j for j,s in enumerate(starts) if len(s)>pos],int)
        if len(batch):
            ids=np.array([starts[j][pos] for j in batch]);chosen[batch,ids]=True
            survival[batch]*=1-gamma*q[ids];spent[batch]+=cost[ids]
    available=~chosen;rows=np.arange(B)
    for _ in range(n):
        live=np.flatnonzero(available.any(1))
        if not len(live):break
        gain=(survival[live]*tasks)@(gamma*q).T
        score=gain/np.power(cost,power)
        score=np.round(score,12);score[~available[live]]=-np.inf
        pick=np.argmax(score,axis=1);take=spent[live]+cost[pick]<=budget+1e-9
        lr=live[take];ids=pick[take]
        chosen[lr,ids]=True;survival[lr]*=1-gamma*q[ids];spent[lr]+=cost[ids]
        available[live,pick]=False
    values=(1-survival)@tasks;best=int(np.argmax(np.round(values,10)))
    selected=np.flatnonzero(chosen[best])
    return selected,float(values[best])


def cardinality_decoder(length, eps=.9, side=10):
    """E[H_j | all RR bits], under an exchangeable cardinality prior.

    The prior contains only a length histogram, never a spatial fingerprint.
    Exact summation over true-positive and false-positive counts.
    """
    d=side*side;length=np.asarray(length, dtype=int)
    prior=np.bincount(length,minlength=d+1).astype(float)+.5
    prior/=prior.sum();p=1/(1+np.exp(-eps));q=1-p
    joint=np.zeros(d+1);tp=np.zeros(d+1);ls=np.zeros(d+1)
    for L in range(d+1):
        a=np.arange(L+1);b=np.arange(d-L+1)
        pa=np.array([math.comb(L,int(i))*p**i*(1-p)**(L-i) for i in a])
        pb=np.array([math.comb(d-L,int(i))*q**i*(1-q)**(d-L-i) for i in b])
        prob=np.convolve(pa,pb)
        joint+=prior[L]*prob
        tp+=prior[L]*np.convolve(a*pa,pb)
        ls+=prior[L]*L*prob
    eL=ls/joint;et=tp/joint;rr=np.arange(d+1)
    q1=np.divide(et,rr,out=np.zeros(d+1),where=rr>0)
    q0=np.divide(eL-et,d-rr,out=np.zeros(d+1),where=rr<d)
    q1=np.clip(q1,0,1);q0=np.clip(q0,0,1)
    assert np.allclose(rr*q1+(d-rr)*q0,eL,atol=1e-9)
    return dict(q1=q1,q0=q0,expected_length=eL,prior=prior,probability=joint)
