"""OpenSSL constant-time BIGNUM backend used by the authors' delivery benchmark."""
import ctypes
from ctypes.util import find_library
from functools import lru_cache
import os


@lru_cache(maxsize=1)
def library():
    name=os.environ.get("PRIME_LIBCRYPTO") or find_library("crypto")
    if not name:
        return None
    lib=ctypes.CDLL(name)
    ptr=ctypes.c_void_p
    for function,restype,args in [
        ("BN_bin2bn",ptr,[ptr,ctypes.c_int,ptr]),("BN_new",ptr,[]),("BN_free",None,[ptr]),
        ("BN_bn2binpad",ctypes.c_int,[ptr,ptr,ctypes.c_int]),("BN_CTX_new",ptr,[]),
        ("BN_CTX_free",None,[ptr]),("BN_mod_exp_mont_consttime",ctypes.c_int,[ptr,ptr,ptr,ptr,ptr,ptr])]:
        fn=getattr(lib,function)
        fn.restype=restype
        fn.argtypes=args
    return lib


def modexp(base, exponent, modulus):
    lib=library()
    if lib is None:
        return pow(base,exponent,modulus)
    values=[]
    ctx=lib.BN_CTX_new()
    out=lib.BN_new()
    try:
        if not ctx or not out: raise MemoryError("OpenSSL allocation failed")
        for value in (base,exponent,modulus):
            raw=value.to_bytes(max(1,(value.bit_length()+7)//8),"big")
            buf=ctypes.create_string_buffer(raw)
            bn=lib.BN_bin2bn(buf,len(raw),None)
            if not bn: raise MemoryError("BIGNUM allocation failed")
            values.append(bn)
        if lib.BN_mod_exp_mont_consttime(out,*values,ctx,None)!=1:
            raise RuntimeError("OpenSSL modular exponentiation failed")
        width=(modulus.bit_length()+7)//8
        buf=ctypes.create_string_buffer(width)
        if lib.BN_bn2binpad(out,buf,width)!=width:raise RuntimeError("BIGNUM serialization failed")
        return int.from_bytes(buf.raw,"big")
    finally:
        for ptr in values: lib.BN_free(ptr)
        if out:lib.BN_free(out)
        if ctx:lib.BN_CTX_free(ctx)

