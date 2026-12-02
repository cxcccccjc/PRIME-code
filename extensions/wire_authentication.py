"""Sender-row binding used by the service timing study."""
import hmac, struct
import numpy as np

def auth_reports(matrix,keys,ids=None,binding=b''):
    ids=np.arange(len(matrix)) if ids is None else np.asarray(ids)
    parts=[]
    for idx,row in zip(ids,matrix):
        b=struct.pack('!I',int(idx))+np.asarray(row,dtype='<f8').tobytes()
        parts.append(b+hmac.digest(keys[int(idx)],binding+b,'sha256'))
    return struct.pack('!I',len(binding))+binding+b''.join(parts)


def verify_reports(blob,keys,dim,n,binding=b''):
    size=struct.unpack('!I',blob[:4])[0]
    if blob[4:4+size]!=binding:raise ValueError('client window/model binding')
    blob=blob[4+size:];width=4+dim*8+32;assert len(blob)==n*width
    seen=set()
    for pos in range(0,len(blob),width):
        b=blob[pos:pos+width-32];tag=blob[pos+width-32:pos+width]
        idx=struct.unpack('!I',b[:4])[0]
        if idx in seen or not 0<=idx<len(keys):raise ValueError('duplicate or unknown client')
        seen.add(idx)
        if not hmac.compare_digest(tag,hmac.digest(keys[idx],binding+b,'sha256')):raise ValueError('client authentication')
