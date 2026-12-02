"""Local benchmark adaptations for Table VIII and Figure 9."""
import math, time
import numpy as np
RANK=5
ROUNDS=150
BATCH=8

def _rho(epsilon, delta):
    return (math.sqrt(math.log(1.0 / delta) + epsilon) - math.sqrt(math.log(1.0 / delta))) ** 2


def _clip_rows(x, bound):
    return x * np.minimum(1.0, bound / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _bmv(x, w):
    return np.einsum('ni,nij->nj', x, w, optimize=False)


def _outer(x, y):
    return x[:, :, None] * y[:, None, :]


def _init_time_model(rng, count, times, sites, hidden):
    h = hidden
    # One common initialization; clients are copied only after each broadcast.
    scales = {'wl': (2*h, 4*h), 'wd': (2*h, h), 'wx': (h, 2*h),
              'wt': (1, 2*h), 'w1': (h, h), 'w2': (h, sites)}
    common = {k: rng.normal(0, 1 / math.sqrt(shape[0]), shape) for k, shape in scales.items()}
    common['w2'] *= 0.1
    common.update(x=rng.normal(0, .1, (times, h)), bl=np.zeros(4*h),
                  bd=np.zeros(h), bt=np.zeros(2*h), b1=np.zeros(h), b2=np.zeros(sites))
    common['bl'][h:2*h] = 1.0
    return {k: np.repeat(v[None], count, axis=0) for k, v in common.items()}


def _time_forward(params, active, prior, gradient=False, targets=None, mask=None):
    """Vectorized independent-client TIME-DMF and exact BPTT.

    The input X is learned. Actual active times affect local recurrent state;
    public full-time inference does not need a worker's raw measurements.
    """
    n, nt, h = params['x'].shape
    ns = params['b2'].shape[1]
    hp = np.zeros((n, h)); cp = hp.copy(); gp = hp.copy()
    last = np.full(n, -1.0)
    outs = np.empty((n, nt, ns)); tape = []
    for t in range(nt):
        x = params['x'][:, t]
        dt = (t-last)[:, None]
        a = active[:, t, None].astype(float)
        cat = np.concatenate((hp, x), axis=1)
        ll = _bmv(cat, params['wl']) + params['bl']
        ii, ff, oo = (_sigmoid(v) for v in np.split(ll[:, :3*h], 3, axis=1))
        gg = np.tanh(ll[:, 3*h:])
        cn = ff*cp+ii*gg
        tc = np.tanh(cn)
        zn = oo*tc
        cd = np.concatenate((hp, zn), axis=1)
        dd = _sigmoid(_bmv(cd, params['wd'])+params['bd'])
        blend = dd*hp+(1-dd)*zn
        inner = _sigmoid(_bmv(dt, params['wt']))
        gates = _sigmoid(_bmv(x, params['wx'])+inner+params['bt'])
        g1, g2 = np.split(gates, 2, axis=1)
        gn = gp*g1+blend*(1-g1)
        local = gp*g2+blend*(1-g2)
        hidden = np.tanh(_bmv(local, params['w1'])+params['b1'])
        outs[:, t] = prior[t]+_bmv(hidden, params['w2'])+params['b2']
        if gradient:
            tape.append((x, dt, a, hp, cp, gp, cat, ii, ff, oo, gg, tc,
                         zn, cd, dd, blend, inner, g1, g2, local, hidden))
        hp=a*zn+(1-a)*hp; cp=a*cn+(1-a)*cp; gp=a*gn+(1-a)*gp
        last=np.where(active[:, t], t, last)
    if not gradient:
        return outs
    denom = np.maximum(mask.sum(axis=(1, 2)), 1)[:, None, None]
    residual = np.where(mask, outs-targets, 0.0)
    losses = .5*np.sum(residual*residual, axis=(1, 2))/denom[:, 0, 0]
    dout = residual/denom
    grads={k:np.zeros_like(v) for k,v in params.items()}
    dh=np.zeros((n,h)); dc=dh.copy(); dg=dh.copy()
    for t in range(nt-1, -1, -1):
        (x, dt, a, hp, cp, gp, cat, ii, ff, oo, gg, tc,
         zn, cd, dd, blend, inner, g1, g2, local, hidden)=tape[t]
        dy=dout[:, t]
        grads['w2'] += _outer(hidden,dy); grads['b2'] += dy
        dhid=_bmv(dy,params['w2'].transpose(0,2,1))*(1-hidden*hidden)
        grads['w1'] += _outer(local,dhid); grads['b1'] += dhid
        dlocal=_bmv(dhid,params['w1'].transpose(0,2,1))
        dgn=dg*a; dgp=dg*(1-a)+dgn*g1+dlocal*g2
        dg1=dgn*(gp-blend); dg2=dlocal*(gp-blend)
        dblend=dgn*(1-g1)+dlocal*(1-g2)
        ddd=dblend*(hp-zn)*dd*(1-dd)
        grads['wd'] += _outer(cd,ddd); grads['bd'] += ddd
        dcd=_bmv(ddd,params['wd'].transpose(0,2,1))
        dhprev=dh*(1-a)+dblend*dd+dcd[:, :h]
        dzn=dh*a+dblend*(1-dd)+dcd[:, h:]
        dgate=np.concatenate((dg1*g1*(1-g1),dg2*g2*(1-g2)),axis=1)
        grads['wx'] += _outer(x,dgate); grads['bt'] += dgate
        dxx=_bmv(dgate,params['wx'].transpose(0,2,1))
        dinner=dgate*inner*(1-inner)
        grads['wt'] += _outer(dt,dinner)
        dcn=dc*a+dzn*oo*(1-tc*tc)
        do=dzn*tc*oo*(1-oo)
        di=dcn*gg*ii*(1-ii); df=dcn*cp*ff*(1-ff)
        dgg=dcn*ii*(1-gg*gg)
        dpre=np.concatenate((di,df,do,dgg),axis=1)
        grads['wl'] += _outer(cat,dpre); grads['bl'] += dpre
        dcat=_bmv(dpre,params['wl'].transpose(0,2,1))
        grads['x'][:,t]=dxx+dcat[:,h:]
        dh=dhprev+dcat[:,:h]; dc=dc*(1-a)+dcn*ff; dg=dgp
    return outs,losses,grads


def _flatten(params):
    keys=sorted(params)
    shapes={k:params[k].shape[1:] for k in keys}
    return np.concatenate([params[k].reshape(len(params[k]),-1) for k in keys],axis=1),keys,shapes


def _unflatten(flat, keys, shapes):
    out={}; offset=0
    for k in keys:
        width=int(np.prod(shapes[k])); out[k]=flat[:,offset:offset+width].reshape((len(flat),)+shapes[k]); offset+=width
    if offset!=flat.shape[1]: raise ValueError('parameter length mismatch')
    return out


def _flamf(values, mask, prior, epsilon, delta, seed, config):
    rng=np.random.default_rng(seed); n,d=values.shape; nt,ns=map(int,prior['shape'])
    if nt*ns!=d: raise ValueError('shape must describe flattened T x S matrix')
    h=int(config.get('hidden',128)); local_epochs=int(config.get('local_epochs',30))
    rounds=int(config.get('rounds',5)); lr=float(config.get('learning_rate',.001))
    clip_l1=float(config.get('clip_l1',.1)); meta_fraction=float(config.get('metadata_fraction',.1))
    if h<1 or rounds<1 or local_epochs<1: raise ValueError('positive model and training sizes required')
    if not (0<meta_fraction<1) or epsilon<=0 or clip_l1<=0: raise ValueError('invalid privacy calibration')
    active=mask.reshape(n,nt,ns).any(axis=2)
    vv=values.reshape(n,nt,ns); mm=mask.reshape(n,nt,ns); mu=np.asarray(prior['mu']).reshape(nt,ns)
    initial=_init_time_model(rng,1,nt,ns,h)
    global_flat,keys,shapes=_flatten(initial)
    init_flat=global_flat.copy(); total_params=global_flat.shape[1]
    eps_meta=epsilon*meta_fraction; eps_model=epsilon*(1-meta_fraction)/rounds
    # This full timestamp-vector release is reused in every communication round.
    meta_raw=active.astype(float)+rng.laplace(0,nt/eps_meta,(n,nt))
    meta=_sigmoid(meta_raw/max(nt/eps_meta,1e-12))
    rng_schedule=np.random.default_rng(seed+971)
    stale_models=[global_flat.copy()]
    trace=[]; uploads=0
    for rd in range(rounds):
        # Public cohort delays make a genuine stale-model asynchronous event
        # schedule without revealing privately active or inactive timestamps.
        delay=rng_schedule.integers(0,min(rd,2)+1,size=n)
        base=np.concatenate([stale_models[max(0,rd-int(v))] for v in delay],axis=0)
        params=_unflatten(base.copy(),keys,shapes)
        adam_m={k:np.zeros_like(v) for k,v in params.items()}; adam_v={k:np.zeros_like(v) for k,v in params.items()}
        adam_steps={k:0 for k in params}
        for ep in range(local_epochs):
            _,loss,grad=_time_forward(params,active,mu,True,vv,mm)
            # Disclosed independent layer-wise schedule: input/decoder, then
            # recurrent/time gates, then joint refinement. All components train.
            phase=min(2,3*ep//local_epochs)
            for k in params:
                group1=k in ('x','w1','w2','b1','b2')
                if phase==0 and not group1: continue
                if phase==1 and group1: continue
                g=grad[k]
                adam_steps[k]+=1
                adam_m[k]=.9*adam_m[k]+.1*g
                adam_v[k]=.999*adam_v[k]+.001*g*g
                step=adam_steps[k]
                params[k]-=lr*(adam_m[k]/(1-.9**step))/(np.sqrt(adam_v[k]/(1-.999**step))+1e-8)
        trained,_,_=_flatten(params)
        # Clip against public stale snapshot; full vector l1 sensitivity <=2C.
        changes=trained-base
        l1=np.sum(abs(changes),axis=1,keepdims=True)
        clipped=changes*np.minimum(1,clip_l1/np.maximum(l1,1e-30))
        reported=base+clipped+rng.laplace(0,2*clip_l1/eps_model,clipped.shape)
        uploads+=reported.nbytes
        # Temporal inverse-overlap weighting from privatized time coverage;
        # no raw local counts or private timestamps reach the server.
        weights=(meta/np.maximum(meta.sum(axis=0,keepdims=True),1e-12)).sum(axis=1)
        weights/=weights.sum()
        global_flat=np.sum(weights[:,None]*reported,axis=0,keepdims=True)
        # Public bounded parameter domain postprocessing stabilizes noisy gates.
        bound=float(config.get('server_parameter_bound',3.0))
        global_flat=np.clip(global_flat,init_flat-bound,init_flat+bound)
        stale_models.append(global_flat.copy())
        pred=_time_forward(_unflatten(global_flat,keys,shapes),np.ones((1,nt),bool),mu)[0]
        diag=np.where(mm,pred[None]-vv,0)
        trace.append({'round':rd+1,'local_epochs':local_epochs,'offline_local_loss':float(np.mean(loss)),
                      'offline_global_loss':float(.5*np.sum(diag*diag)/max(mm.sum(),1)),
                      'epsilon_spent':eps_meta+(rd+1)*eps_model})
    return dict(predictions=np.clip(pred.ravel(),0,1),trace=trace,upload_bytes=int(uploads+meta_raw.nbytes),
                privacy_model='whole-worker-window pure LDP; FLAMF privacy-accounted MCS adaptation',
                metadata={'method_label':'FLAMF-PA (MCS adaptation, ours)', 'implementation':'numpy TIME-DMF independent adaptation',
                          'hidden':h,'local_epochs':local_epochs,'rounds':rounds,'learning_rate':lr,
                          'parameter_count':total_params,'clip_l1':clip_l1,'metadata_fraction':meta_fraction,
                          'epsilon':epsilon,'delta':0.0,'crypto_seconds':None,'wire_bytes_measured':False,
                          'upload_bytes_type':'numeric float64 payload, including privatized timestamps; no transport headers',
                          'output_scope':'global map','timestamp_metadata':'one whole-vector Laplace release, cached',
                          'asynchrony':'public simulated staleness in [0,2] rounds; all candidates transmit',
                          'architecture_choices':'learned X + LSTM + equations15-19 time gates + tanh decoder; disclosed layer-wise schedule',
                          'training_schedule_matches_article_epochs':local_epochs==30,
                          'hidden_width_matches_article':h==128})


def _legacy_dmf(values, mask, prior, epsilon, delta, seed, config, noisy=False):
    """Coordinate-DMF control with a shared coordinate choice and median aggregation.

    The local objective uses one regularizer per factor and an explicit Boolean
    observation mask. The noisy control clips gradients and uses a nominal
    privacy parameter for each upload.
    """
    n,d=values.shape; nt,ns=map(int,prior['shape'])
    if nt*ns!=d: raise ValueError('legacy matrix shape mismatch')
    rank=int(config.get('rank',5)); sweeps=int(config.get('sweeps',12))
    eta=float(config.get('learning_rate',.0005)); u_eta=float(config.get('local_learning_rate',.0005))
    lam=float(config.get('ridge',.8)); local_epochs=int(config.get('local_epochs',2))
    clip=float(config.get('gradient_clip',1000.0)); noise_b=float(config.get('noise_B',50.0))
    rng=np.random.default_rng(seed); schedule_rng=np.random.default_rng(seed+22); noise_rng=np.random.default_rng(seed+33)
    v=rng.normal(0,.1,(rank,ns)); u=rng.normal(0,.1,(n,nt,rank))
    warm=bool(config.get('public_mean_warm_start',True))
    if warm:
        a,s,b=np.linalg.svd(np.asarray(prior['mu']).reshape(nt,ns),full_matrices=False)
        k=min(rank,len(s)); v[:k]=np.sqrt(s[:k,None])*b[:k]
        u[:,:,:k]=a[:,:k]*np.sqrt(s[:k])
    yy=values.reshape(n,nt,ns); mm=mask.reshape(n,nt,ns)
    count=np.maximum(mm.sum(axis=(1,2)),1)
    trace=[]
    def diagnostic(sweep):
        err=np.where(mm,yy-u@v,0)
        f=.5*(np.sum(err*err,axis=(1,2))+lam*(np.sum(u*u,axis=(1,2))+np.sum(v*v)))
        trace.append({'round':sweep,'sweep':sweep,'offline_local_loss':float(np.mean(f/count))})
    diagnostic(0)
    for sw in range(1,sweeps+1):
        positions=[(r,c) for r in range(rank) for c in range(ns)]; schedule_rng.shuffle(positions)
        o=np.random.default_rng(seed+33+sw).exponential(1.0,(rank,ns))
        for pos,(r,c) in enumerate(positions):
            for _ in range(local_epochs):
                residual=np.where(mm,yy-u@v,0)
                gu=-residual@v.T+lam*u
                norms=np.linalg.norm(gu,axis=(1,2),keepdims=True)
                u-=u_eta*gu*np.minimum(1,clip/np.maximum(norms,1e-30))
            residual=np.where(mm,yy-u@v,0)
            gv=-np.sum(residual[:,:,c]*u[:,:,r],axis=1)+lam*v[r,c]
            gv=np.clip(gv,-clip,clip)
            if noisy:
                if epsilon<=0: raise ValueError('positive nominal epsilon required')
                tau=2*noise_b/epsilon*np.sqrt(2*o[r,c])*noise_rng.normal(0,1/n,n)
                gv=gv+tau
            update=(rank*ns-pos)*np.median(gv)
            v[r,c]-=eta*np.clip(update,-clip,clip)
        diagnostic(sw)
    predicted=np.clip((u@v).mean(axis=0).ravel(),0,1)
    label='DP-DMF (archived noise, corrected objective)' if noisy else 'DMF (corrected archived control)'
    return dict(predictions=predicted,trace=trace,upload_bytes=int(sweeps*rank*ns*n*8),
                privacy_model='historical nominal-per-update noise; no full-window DP claim' if noisy else 'non-private control',
                metadata={'method_label':label,'rank':rank,'sweeps':sweeps,'local_epochs':local_epochs,
                          'epsilon':None,'nominal_epsilon3':epsilon if noisy else None,'delta':None,
                          'source':'work/source/code/PRIME_code_bundle/01_main_project/Four/CompletionForMissingData/DMF_loss_sweep.py',
                          'objective':'.5*(observed squared error + lambda*(||U_i||^2+||V||^2)); one regularizer per factor',
                          'public_mean_warm_start':warm,'mask':'explicit bool; genuine zeros retained',
                          'crypto_seconds':None,'wire_bytes_measured':False,
                          'upload_bytes_type':'one float64 coordinate gradient per worker/update; no auxiliary/transport bytes',
                          'output_scope':'offline averaged local predictions; historical control, no output DP claim',
                          'retained_source_operations':'coordinate schedule; local U steps; median V gradient; sweep exponential scale; N^-1 Gaussian beta; clipping',
                          'corrected_operations':'consistent local regularizer; report same half-square objective; rectangular T x S interface',
                          'learning_rate':eta,'local_learning_rate':u_eta,'ridge':lam,'noise_B':noise_b})

def local_losses(u, v, y, mask, ridge):
    residual = np.where(mask, u @ v - y, 0.)
    counts = np.maximum(mask.sum(axis=(1, 2)), 1)
    return (.5*np.sum(residual**2, axis=(1, 2))/counts
            + .5*ridge*(np.sum(u*u, axis=(1, 2)) + np.sum(v*v)))


def full_gradients(u, v, y, mask, ridge):
    counts = np.maximum(mask.sum(axis=(1, 2)), 1)
    error = np.where(mask, u @ v-y, 0.) / counts[:, None, None]
    return error @ v.T + ridge*u, np.swapaxes(u, 1, 2) @ error + ridge*v


def batch_gradients(u, v, y, batch_indices, valid, ridge):
    """Each selected observed entry has weight 1/b_i; padding has weight zero."""
    n, nt, rank = u.shape; ns = v.shape[1]
    worker = np.broadcast_to(np.arange(n)[:, None], batch_indices.shape)
    row, col = batch_indices // ns, batch_indices % ns
    ub = u[worker, row]
    vb = np.moveaxis(v[:, col], 0, -1)
    target = y.reshape(n, -1)[worker, batch_indices]
    error = (np.sum(ub*vb, axis=2)-target)*valid / np.maximum(valid.sum(1), 1)[:, None]
    gu = np.zeros_like(u)
    gv = np.zeros((n, ns, rank), dtype=u.dtype)
    np.add.at(gu, (worker, row), error[:, :, None]*vb)
    np.add.at(gv, (worker, col), error[:, :, None]*ub)
    return gu+ridge*u, np.swapaxes(gv, 1, 2)+ridge*v


def fit_predict(values, mask, prior, seed, config):
    n, d = values.shape; nt, ns = map(int, prior['shape'])
    if d != nt*ns: raise ValueError('SGD control matrix shape mismatch')
    rank = int(config.get('rank', RANK)); rounds = int(config.get('rounds', ROUNDS))
    batch = int(config.get('batch_size', BATCH))
    learning_rate = float(config['learning_rate']); ridge = float(config['reg'])
    y = np.asarray(values, dtype=float).reshape(n, nt, ns)
    mm = np.asarray(mask, dtype=bool).reshape(n, nt, ns)
    a, singular, right = np.linalg.svd(np.asarray(prior['mu']).reshape(nt, ns), full_matrices=False)
    used = min(rank, len(singular))
    v = np.zeros((rank, ns))
    u = np.zeros((n, nt, rank))
    v[:used] = np.sqrt(singular[:used, None])*right[:used]
    u[:, :, :used] = a[:, :used]*np.sqrt(singular[:used])
    indices = [np.flatnonzero(row) for row in mm.reshape(n, d)]
    counts = np.array([len(row) for row in indices])
    width = max(int(counts.max()), 1)
    padded = np.zeros((n, width), dtype=int)
    for i, row in enumerate(indices): padded[i, :len(row)] = row
    available = np.arange(width)[None, :] < counts[:, None]
    k = min(batch, width)
    rng = np.random.default_rng(seed)
    trace = [float(local_losses(u, v, y, mm, ridge).mean())]
    workers = np.arange(n)[:, None]
    for _ in range(rounds):
        keys = rng.random((n, width))
        keys[~available] = np.inf
        slots = np.argpartition(keys, kth=k-1, axis=1)[:, :k]
        chosen = padded[workers, slots]
        valid = available[workers, slots]
        gu, gv = batch_gradients(u, v, y, chosen, valid, ridge)
        # Both gradients use the same pre-update (U,V), as in the source roles.
        u -= learning_rate*gu
        v -= learning_rate*gv.mean(axis=0)
        trace.append(float(local_losses(u, v, y, mm, ridge).mean()))
    prediction = np.clip((u @ v).mean(axis=0).ravel(), 0., 1.)
    if not np.isfinite(prediction).all() or not np.isfinite(trace).all():
        raise FloatingPointError('Nonfinite SGD control trajectory')
    return prediction, dict(rounds=rounds, rank=rank, batch_size=batch,
                            learning_rate=learning_rate, ridge=ridge,
                            offline_local_loss_trace=trace,
                            upload_numeric_bytes=n*rounds*rank*ns*8,
                            downlink_numeric_bytes=n*rounds*rank*ns*8,
                            zero_observation_workers=int((counts == 0).sum()))
