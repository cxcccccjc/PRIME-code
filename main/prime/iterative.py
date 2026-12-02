"""Iterative LDP with the common accountant and frozen numerical optimizer."""
import numpy as np
from . import core
from .decoder import rho_for_epsilon

def iterative_equal(values,mask,prior,cal,epsilon,seed,rounds=12,reg=1.):
    """Equal accountant; preserve the old numerical step and regularization.

    The original kernel derives its optimizer from the noise scale. Here the
    reference noise retains that old optimizer exactly; only released noise is
    calibrated with the shared accountant. No hyperparameter search is run.
    """
    rho=.8*rho_for_epsilon(float(epsilon))[0]
    reference_rho=.8*core.rho_of(float(epsilon))
    A,b=core.stats(values,mask,prior);rank=b.shape[1];n=len(b)
    if n==0:return dict(prediction=prior['mu'].copy(),theta=np.zeros(rank),trace=[],upload_bytes=0,downlink_bytes=0,sigma=0.)
    cg=cal['CB'];sigma=np.sqrt(2*cg*cg/(rho/rounds))
    reference_sigma=np.sqrt(2*cg*cg/(reference_rho/rounds))
    vmax=max(float(np.linalg.eigvalsh(prior['A0'])[-1]),1e-6)
    rd=reg*(reference_sigma*reference_sigma/n)/rounds/np.maximum(prior['priorvar']*vmax,1e-8)
    eta=.7/(vmax+float(max(rd)));theta=np.zeros(rank);trace=[]
    rng=np.random.default_rng(seed)
    for _ in range(rounds):
        z=core.clip_rows(np.einsum('nij,j->ni',A,theta)-b,cg)+rng.normal(0,sigma,b.shape)
        trace.append(dict(theta=theta.copy(),report=z.copy(),sigma=sigma))
        theta-=eta*(z.mean(0)+rd*theta)
    return dict(prediction=np.clip(prior['mu']+prior['B']@theta,0,1),theta=theta,trace=trace,
                upload_bytes=int(n*rank*8*rounds),downlink_bytes=int(n*rank*8*rounds),
                sigma=float(sigma),learning_step=float(eta),regularization=rd.tolist(),rho=rho,
                optimizer_reference_rho=reference_rho)
