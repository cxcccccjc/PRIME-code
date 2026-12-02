"""PRIME numerical kernels and the Gaussian-selection replay."""
import json
import numpy as np
DELTA=1e-6
VERSION="prime-window-v1"

def rho_of(epsilon, delta=DELTA):
    return float((np.sqrt(np.log(1/delta)+epsilon)-np.sqrt(np.log(1/delta)))**2)


def clip_rows(x, bound):
    x=np.asarray(x,dtype=float)
    return x*np.minimum(1.,bound/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30))


def svec(a):
    ix=np.triu_indices(a.shape[-1]); v=np.asarray(a)[...,ix[0],ix[1]].copy()
    v[...,ix[0]!=ix[1]]*=np.sqrt(2)
    return v


def smat(v,r):
    ix=np.triu_indices(r); z=np.asarray(v).copy(); z[...,ix[0]!=ix[1]]/=np.sqrt(2)
    a=np.zeros(z.shape[:-1]+(r,r)); a[...,ix[0],ix[1]]=z; a[...,ix[1],ix[0]]=z
    return a


def psd(a):
    e,v=np.linalg.eigh((a+np.swapaxes(a,-1,-2))/2)
    return (v*np.maximum(e,0)[...,None,:])@np.swapaxes(v,-1,-2)


def stats(values,mask,prior):
    B=prior['B']; mu=prior['mu']; h=np.asarray(mask,dtype=bool)
    A=np.einsum('nd,dr,ds->nrs',h,B,B,optimize=True)
    b=np.where(h,np.nan_to_num(values)-mu,0)@B
    return A,b


def public_a0(prior,probabilities):
    p=np.asarray(probabilities).reshape(-1)
    return prior['B'].T@(p[:,None]*prior['B'])


def recruitment_means(predicted_mask,bids,contracts,prior,cal):
    A,_=stats(np.zeros_like(predicted_mask,dtype=float),predicted_mask,prior)
    av=svec(A-prior['A0'])/cal['CA']
    c=(np.clip(np.asarray(bids)/contracts,0,1)-.5)*cal.get('bid_weight',.25)
    return clip_rows(np.column_stack([av,c]),1.)


def release_recruitment(predicted_mask,bids,contracts,prior,cal,rho,seed):
    means=recruitment_means(predicted_mask,bids,contracts,prior,cal)
    sigma=np.sqrt(2/rho)
    z=means+np.random.default_rng(seed).normal(0,sigma,means.shape)
    return dict(z=z,sigma=float(sigma),rho=float(rho),kind='recruitment')


def recruit(report,contracts,budget,prior,cal,mode='information',seed=0):
    """Fixed public payments enforce the budget, irrespective of noisy bids."""
    contracts=np.asarray(contracts,dtype=float); n=len(contracts); r=prior['B'].shape[1]
    if mode=='random':
        order=np.random.default_rng(seed).permutation(n); S=[];spent=0.
        for i in order:
            if spent+contracts[i]<=budget+1e-9: S.append(int(i));spent+=contracts[i]
        return np.array(S,dtype=int),spent
    z=report['z']; q=r*(r+1)//2
    gamma=1/(1+q*report['sigma']**2)
    J=psd(prior['A0'][None,:,:]+gamma*cal['CA']*smat(z[:,:q],r))
    # Cost is used only for ranking, never for the actual payment obligation.
    cost_weight=1+.1*np.tanh(z[:,-1]/max(report['sigma'],1e-12))
    S=[];spent=0.; M=np.eye(r);remaining=np.ones(n,dtype=bool)
    normalizer=max(float(np.trace(prior['A0'])),1e-8)
    J=J/normalizer
    while True:
        possible=np.flatnonzero(remaining & (contracts<=budget-spent+1e-9))
        if len(possible)==0:break
        if mode=='information':
            gains=np.linalg.slogdet(M[None,:,:]+J[possible])[1]-np.linalg.slogdet(M)[1]
        elif mode=='coverage': gains=np.trace(J[possible],axis1=1,axis2=2)
        else:raise ValueError(mode)
        scores=gains/(contracts[possible]*cost_weight[possible])
        k=int(possible[np.argmax(scores)]); S.append(k);remaining[k]=False
        M+=J[k]; spent+=contracts[k]
    return np.array(S,dtype=int),float(spent)


def release_inference(values,mask,prior,cal,rho_a,rho_b,seed,center=True,clip=True):
    A,b=stats(values,mask,prior); A0=prior['A0'] if center else np.zeros_like(prior['A0'])
    a=svec(A-A0); ca=cal['CA'] if center else cal['CA_uncentered'];cb=cal['CB']
    if clip:a=clip_rows(a,ca);b=clip_rows(b,cb)
    sa=np.sqrt(2*ca*ca/rho_a);sb=np.sqrt(2*cb*cb/rho_b)
    rng=np.random.default_rng(seed)
    za=a+rng.normal(0,sa,a.shape);zb=b+rng.normal(0,sb,b.shape)
    return dict(za=za,zb=zb,sa=float(sa),sb=float(sb),rho_a=float(rho_a),rho_b=float(rho_b),
                CA=ca,CB=cb,A0=A0,center=center,client_clipped=clip,kind='inference')


def output_packet(solution,public_model_id,window_id):
    """Fixed packet; private DR query is deliberately absent from this API."""
    content={'version':VERSION,'public_model_id':public_model_id,'window_id':str(window_id),
             'theta':solution['theta'].tolist(),'support_cov':solution['support_cov'].tolist()}
    return json.dumps(content,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def local_readout(packet,prior,query):
    msg=json.loads(packet);q=np.asarray(query,dtype=int)
    return np.clip(prior['mu'][q]+prior['B'][q]@np.asarray(msg['theta']),0,1)


def measure(prediction,truth,observed,scale):
    """Evaluator only: natural missing values are never treated as labels."""
    p=np.asarray(prediction);truth=np.asarray(truth);finite=np.isfinite(truth)
    regions={'all':finite,'hidden':finite & ~observed,'observed':finite & observed}
    result={}
    for name,m in regions.items():
        e=(p[...,m]-truth[m])*scale
        result[name+'_n']=int(m.sum())
        result[name+'_rmse']=float(np.sqrt(np.mean(e*e))) if len(e.ravel()) else float('nan')
        result[name+'_mae']=float(np.mean(np.abs(e))) if len(e.ravel()) else float('nan')
    return result
