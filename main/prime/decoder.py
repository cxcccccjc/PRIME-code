"""One-shot field reconstruction from locally randomized sufficient statistics."""
from functools import lru_cache
import numpy as np
from . import core
VERSION="prime-public-clipping-calibration-20261030"

@lru_cache(maxsize=128)
def rho_for_epsilon(epsilon,delta=1e-6):
    """Tighter standard RDP-to-DP conversion; every chosen finite order is valid."""
    orders=1+np.exp(np.linspace(-4,10,20000))
    correction=np.log1p(-1/orders)-(np.log(delta)+np.log(orders))/(orders-1)
    candidates=(epsilon-correction)/orders
    i=int(np.argmax(candidates));rho=float(candidates[i])
    return rho,dict(order=float(orders[i]),epsilon_bound=float(orders[i]*rho+correction[i]),delta=delta,
                    formula='alpha*rho+log(1-1/alpha)-log(delta*alpha)/(alpha-1)')


def calibrated_quadratic(report,prior,reg=1.,aggregator='trimmed',variant='full'):
    """Original calibrated objective, with an equilibrated numerical solve.

    The mean-vs-trimmed ablation holds its working variance fixed, isolating the
    aggregation operation. Working covariance is not an exact confidence bound.
    """
    n=len(report['zb']);r=prior['B'].shape[1];q=r*(r+1)//2
    z=np.concatenate([report['za']/report['sa'],report['zb']/report['sb']],axis=1)
    z=core.clip_rows(z,np.sqrt(q+r)+3)
    trim=int(.1*n) if aggregator=='trimmed' else 0
    m=np.sort(z,axis=0)[trim:n-trim].mean(0) if trim else z.mean(0);a=m[:q]*report['sa'];b=m[q:]*report['sb']
    neff=max(.8*n,1.)
    if variant=='no_aggregate_scale':neff=1.
    avar=report['sa']**2/neff;bvar=report['sb']**2/neff
    gamma=report['CA']**2/(report['CA']**2+q*avar)
    H=core.psd(report['A0']+gamma*core.smat(a,r))
    cover=gamma*gamma*(r+1)/2*avar
    precision=np.diag(1/np.maximum(prior['priorvar'],1e-10))
    Q=(H.T@H+cover*np.eye(r))/bvar+reg*precision+1e-10*np.eye(r)
    rhs=H.T@b/bvar;scale=1/np.sqrt(np.diag(Q));Qp=scale[:,None]*Q*scale[None,:]
    theta=scale*np.linalg.solve(Qp,scale*rhs)
    return dict(theta=theta,support_cov=np.linalg.inv(precision+(H.T@H+cover*np.eye(r))/(reg*bvar)),
                prediction=np.clip(prior['mu']+prior['B']@theta,0,1),H=H,gamma=float(gamma),
                effective_n=neff,coverage_error_penalty=cover,Q=Q,rhs=rhs,preconditioner=scale,
                preconditioned_Q=Qp,aggregate=m,sanitized_reports=z,version=VERSION+'-tight-joint')


@lru_cache(maxsize=4096)
def epsilon_for_rho(rho,delta=1e-6):
    if rho==0:return 0.
    orders=1+np.exp(np.linspace(-4,10,20000))
    bounds=orders*rho+np.log1p(-1/orders)-(np.log(delta)+np.log(orders))/(orders-1)
    return max(0.,float(np.min(bounds)))
