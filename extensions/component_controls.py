"""Quadratic reconstruction objective with component-level controls."""
import numpy as np
from main.prime import core
VERSION="prime-public-clipping-calibration-20261030"

def aggregate(v,method='mean'):
    if len(v)==0:raise ValueError('empty aggregation')
    if method=='mean':return v.mean(0)
    if method=='trimmed':
        k=int(.1*len(v));return np.sort(v,axis=0)[k:len(v)-k].mean(0)
    if method=='geomedian':
        loc=np.median(v,axis=0)
        for _ in range(60):
            d=np.maximum(np.linalg.norm(v-loc,axis=1),1e-8);w=1/d
            new=(v*w[:,None]).sum(0)/w.sum()
            if np.linalg.norm(new-loc)<1e-8:break
            loc=new
        return new
    if method=='huber':
        loc=np.median(v,axis=0);bound=1.5*np.sqrt(v.shape[1])
        for _ in range(30):
            d=np.linalg.norm(v-loc,axis=1);w=np.minimum(1,bound/np.maximum(d,1e-8))
            new=(v*w[:,None]).sum(0)/w.sum()
            if np.linalg.norm(new-loc)<1e-8:break
            loc=new
        return new
    raise ValueError(method)

def calibrated_quadratic(report,prior,reg=1.,aggregator='trimmed',variant='full'):
    """Original calibrated objective, with an equilibrated numerical solve.

    The mean-vs-trimmed ablation holds its working variance fixed, isolating the
    aggregation operation. Working covariance is not an exact confidence bound.
    """
    n=len(report['zb']);r=prior['B'].shape[1];q=r*(r+1)//2
    z=np.concatenate([report['za']/report['sa'],report['zb']/report['sb']],axis=1)
    if variant!='no_server_clip':z=core.clip_rows(z,np.sqrt(q+r)+3)
    m=aggregate(z,aggregator);a=m[:q]*report['sa'];b=m[q:]*report['sb']
    neff=max(.8*n,1.)
    if variant=='no_aggregate_scale':neff=1.
    avar=report['sa']**2/neff;bvar=report['sb']**2/neff
    gamma=report['CA']**2/(report['CA']**2+q*avar)
    H=core.psd(report['A0']+gamma*core.smat(a,r))
    cover=gamma*gamma*(r+1)/2*avar if variant!='no_coverage' else 0.
    precision=np.diag(1/np.maximum(prior['priorvar'],1e-10))
    Q=(H.T@H+cover*np.eye(r))/bvar+reg*precision+1e-10*np.eye(r)
    rhs=H.T@b/bvar;scale=1/np.sqrt(np.diag(Q));Qp=scale[:,None]*Q*scale[None,:]
    theta=scale*np.linalg.solve(Qp,scale*rhs)
    return dict(theta=theta,support_cov=np.linalg.inv(precision+(H.T@H+cover*np.eye(r))/(reg*bvar)),
                prediction=np.clip(prior['mu']+prior['B']@theta,0,1),H=H,gamma=float(gamma),
                effective_n=neff,coverage_error_penalty=cover,Q=Q,rhs=rhs,preconditioner=scale,
                preconditioned_Q=Qp,aggregate=m,sanitized_reports=z,version=VERSION+'-tight-joint')
