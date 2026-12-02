"""Paillier/Ed25519 delivery of signed fixed-point coefficients and covariance."""
import hashlib, json, math, secrets, struct, time
import numpy as np
from cryptography.hazmat.primitives.asymmetric import rsa
from .modular import modexp

class Paillier:
    def __init__(self,bits):
        tic=time.perf_counter();r=rsa.generate_private_key(public_exponent=65537,key_size=bits).private_numbers()
        self.n=r.p*r.q;self.n2=self.n*self.n;self.lam=math.lcm(r.p-1,r.q-1)
        self.mu=pow(self.lam,-1,self.n);self.bits=bits;self.width=(2*bits+7)//8
        self.key_ms=(time.perf_counter()-tic)*1000
        self.key_id=hashlib.sha256(self.n.to_bytes((bits+7)//8,'big')).hexdigest()[:24]

    def encrypt(self,m):
        if not -self.n//3 < m < self.n//3:raise OverflowError('signed fixed-point range')
        r=secrets.randbelow(self.n-1)+1
        while math.gcd(r,self.n)!=1:r=secrets.randbelow(self.n-1)+1
        return ((1+self.n*(m%self.n))*modexp(r,self.n,self.n2))%self.n2

    def decrypt(self,c):
        if not 0<c<self.n2:raise ValueError('ciphertext range')
        m=((modexp(c,self.lam,self.n2)-1)//self.n*self.mu)%self.n
        return m-self.n if m>self.n//2 else m


def pack(key,signer,theta,cov,window,model,scale=10**9):
    vals=np.r_[theta,np.asarray(cov).ravel()]
    enc=[key.encrypt(int(round(float(x)*scale))) for x in vals]
    header=json.dumps(dict(window=window,model=model,domain='fixed-public-domain',recipient=key.key_id,
        rank=len(theta),scale=scale,encoding='signed-int-v1',cipher_bytes=key.width),sort_keys=True,separators=(',',':')).encode()
    body=struct.pack('!I',len(header))+header+b''.join(x.to_bytes(key.width,'big') for x in enc)
    return body+signer.sign(body)


def unpack(key,verifier,packet,window,model):
    body,sig=packet[:-64],packet[-64:];verifier.verify(sig,body)
    n=struct.unpack('!I',body[:4])[0];h=json.loads(body[4:4+n]);r=h['rank']
    if (h['window'],h['model'],h['recipient'],h['encoding'],h['domain'])!=(window,model,key.key_id,'signed-int-v1','fixed-public-domain'):raise ValueError('packet binding')
    b=body[4+n:];assert len(b)==(r+r*r)*key.width
    vals=np.array([key.decrypt(int.from_bytes(b[i:i+key.width],'big'))/h['scale'] for i in range(0,len(b),key.width)])
    return vals[:r],vals[r:].reshape(r,r)
