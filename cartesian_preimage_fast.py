import argparse
import hashlib
import struct
import time
import multiprocessing as mp
import os

MASK = 0xffffffff
K = tuple(int(x,16) for x in '''428a2f98 71374491 b5c0fbcf e9b5dba5 3956c25b 59f111f1 923f82a4 ab1c5ed5 d807aa98 12835b01 243185be 550c7dc3 72be5d74 80deb1fe 9bdc06a7 c19bf174 e49b69c1 efbe4786 0fc19dc6 240ca1cc 2de92c6f 4a7484aa 5cb0a9dc 76f988da 983e5152 a831c66d b00327c8 bf597fc7 c6e00bf3 d5a79147 06ca6351 14292967 27b70a85 2e1b2138 4d2c6dfc 53380d13 650a7354 766a0abb 81c2c92e 92722c85 a2bfe8a1 a81a664b c24b8b70 c76c51a3 d192e819 d6990624 f40e3585 106aa070 19a4c116 1e376c08 2748774c 34b0bcb5 391c0cb3 4ed8aa4a 5b9cca4f 682e6ff3 748f82ee 78a5636f 84c87814 8cc70208 90befffa a4506ceb bef9a3f7 c67178f2'''.split())
IV = (0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19)

def cartesian(x):
    return tuple((x >> s) & 255 for s in (0,8,16,24))

KC = tuple(map(cartesian,K))

def collapse(kc,w):
    carry = result = 0
    for i,k in enumerate(kc):
        u = k + ((w >> (8*i)) & 255) + carry
        result |= (u & 255) << (8*i)
        carry = u >> 8
    return result

def r(x,n):
    return ((x >> n) | (x << (32-n))) & MASK

def schedule(block):
    w = list(struct.unpack('>16I',block))
    for i in range(16,64):
        x,y = w[i-15],w[i-2]
        s0 = r(x,7)^r(x,18)^(x>>3)
        s1 = r(y,17)^r(y,19)^(y>>10)
        w.append((w[i-16]+s0+w[i-7]+s1)&MASK)
    return w

def compress(state,block,mode='native'):
    w = schedule(block)
    if mode == 'native':
        residues = [(k+x)&MASK for k,x in zip(K,w)]
    elif mode == 'cartesian':
        residues = [collapse(k,x) for k,x in zip(KC,w)]
    elif mode != 'standard':
        raise ValueError('Unknown mode')
    a,b,c,d,e,f,g,h = state
    for i in range(64):
        s1 = r(e,6)^r(e,11)^r(e,25)
        ch = g^(e&(f^g))
        if mode == 'standard':
            t1 = (h+s1+ch+K[i]+w[i])&MASK
        else:
            t1 = (h+s1+ch+residues[i])&MASK
        s0 = r(a,2)^r(a,13)^r(a,22)
        maj = (a&b)|(c&(a|b))
        t2 = (s0+maj)&MASK
        a,b,c,d,e,f,g,h = (t1+t2)&MASK,a,b,c,(d+t1)&MASK,e,f,g
    return tuple((x+y)&MASK for x,y in zip(state,(a,b,c,d,e,f,g,h)))

def sha256(data,mode='native'):
    padded = data+b'\x80'+b'\0'*((55-len(data))%64)+struct.pack('>Q',len(data)*8)
    state = IV
    for i in range(0,len(padded),64):
        state = compress(state,padded[i:i+64],mode)
    return struct.pack('>8I',*state)

def digest(data, rounds):
    if len(data)>55: raise ValueError('single block only')
    w=schedule(data+b'\x80'+b'\0'*(55-len(data))+struct.pack('>Q',len(data)*8))
    a,b,c,d,e,f,g,h=IV
    for i in range(rounds):
        t=(h+(r(e,6)^r(e,11)^r(e,25))+(g^(e&(f^g)))+collapse(KC[i],w[i]))&MASK
        u=((r(a,2)^r(a,13)^r(a,22))+((a&b)|(c&(a|b))))&MASK
        a,b,c,d,e,f,g,h=(t+u)&MASK,a,b,c,(d+t)&MASK,e,f,g
    return struct.pack('>8I',*((x+y)&MASK for x,y in zip(IV,(a,b,c,d,e,f,g,h))))

def solve(prefix, size, target, rounds, timeout, mode):
    import z3 as z
    B=lambda x:z.BitVecVal(x,32)
    rot=z.RotateRight
    S0=lambda x:rot(x,2)^rot(x,13)^rot(x,22)
    S1=lambda x:rot(x,6)^rot(x,11)^rot(x,25)
    ch=lambda e,f,g:g^(e&(f^g))
    maj=lambda a,b,c:(a&b)|(c&(a|b))
    solver=z.SolverFor("QF_BV"); solver.set(timeout=timeout*1000)
    unknown=[z.BitVec('byte%d'%i,8) for i in range(size)]
    length=len(prefix)+size
    raw=[z.BitVecVal(x,8) for x in prefix]+unknown+[z.BitVecVal(x,8) for x in b'\x80'+b'\0'*(55-length)+struct.pack('>Q',length*8)]
    w=[z.Concat(*raw[i:i+4]) for i in range(0,64,4)]
    for i in range(16,rounds):
        x,y=w[i-15],w[i-2]
        w.append(w[i-16]+(rot(x,7)^rot(x,18)^z.LShR(x,3))+w[i-7]+(rot(y,17)^rot(y,19)^z.LShR(y,10)))
    residues=[]
    for i in range(rounds):
        if mode=='native': residues.append(z.simplify(w[i]+B(K[i]))); continue
        carry=z.BitVecVal(0,9); parts=[]
        for j in range(4):
            u=z.ZeroExt(1,z.Extract(8*j+7,8*j,w[i]))+z.BitVecVal(KC[i][j],9)+carry
            parts.append(z.Extract(7,0,u)); carry=z.ZeroExt(8,z.Extract(8,8,u))
        residues.append(z.Concat(*reversed(parts)))
    forward=tuple(map(B,IV)); backward=tuple(B((x-y)&MASK) for x,y in zip(struct.unpack('>8I',target),IV))
    mid=rounds//2
    for i in range(mid):
        a,b,c,d,e,f,g,h=forward
        t=h+S1(e)+ch(e,f,g)+residues[i]; u=S0(a)+maj(a,b,c)
        forward=(t+u,a,b,c,d+t,e,f,g)
    for i in reversed(range(mid,rounds)):
        A,a,b,c,E,e,f,g=backward
        t=A-S0(a)-maj(a,b,c)
        backward=(a,b,c,E-t,e,f,g,t-S1(e)-ch(e,f,g)-residues[i])
    solver.add(*[z.simplify(a==b) for a,b in zip(forward,backward)])
    start=time.perf_counter(); status=solver.check(); print('Solver:',status,'seconds:',time.perf_counter()-start)
    if status==z.sat:
        model=solver.model(); return prefix+bytes(model.eval(x,model_completion=True).as_long() for x in unknown)
    if status==z.unknown: print(solver.reason_unknown())
    return None

def scan_chunk(args):
    prefix,size,target,rounds,start,end,engine=args
    base=hashlib.sha256(prefix)
    for i in range(start,end):
        suffix=(i^(i>>1)).to_bytes(size,'big')
        if rounds==64 and engine=='compiled':
            h=base.copy(); h.update(suffix); value=h.digest()
        elif rounds==64 and engine=='native':
            value=sha256(prefix+suffix,'native')
        else:
            value=digest(prefix+suffix,rounds)
        if value==target: return i+1-start,prefix+suffix
    return end-start,None

def fast_scan(prefix,size,target,rounds,limit,workers,engine):
    end=min(limit,256**size)
    tasks=((prefix,size,target,rounds,i,min(i+8192,end),engine) for i in range(0,end,8192))
    total=0; start=time.perf_counter(); result=None
    if workers==1:
        for task in tasks:
            n,result=scan_chunk(task); total+=n
            if result is not None: break
    else:
        with mp.Pool(workers) as pool:
            for n,result in pool.imap_unordered(scan_chunk,tasks,chunksize=1):
                total+=n
                if result is not None: break
    elapsed=time.perf_counter()-start
    print(f'Completed candidate evaluations: {total:,} | {total/max(elapsed,1e-9):,.0f} H/s | {elapsed:.4f}s')
    return result

def benchmark(n):
    prefix=b'demo:'; size=4; target=b''
    for engine in ('cartesian','native','compiled'):
        start=time.perf_counter()
        count,_=scan_chunk((prefix,size,target,64,0,n,engine))
        print(f'{engine}: {count/(time.perf_counter()-start):,.0f} H/s')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prefix',default='demo:'); p.add_argument('--bytes',type=int,default=2); p.add_argument('--rounds',type=int,default=64); p.add_argument('--target'); p.add_argument('--demo',action='store_true'); p.add_argument('--test',action='store_true'); p.add_argument('--mode',choices=['native','cartesian'],default='cartesian'); p.add_argument('--timeout',type=int,default=60); p.add_argument('--scan',action='store_true'); p.add_argument('--limit',type=int,default=65536); p.add_argument('--workers',type=int,default=1); p.add_argument('--engine',choices=['compiled','native','cartesian'],default='compiled'); p.add_argument('--bench',type=int,default=0); p.add_argument('--solver',action='store_true'); a=p.parse_args()
    if a.bench: benchmark(a.bench); return
    if a.workers<1 or a.limit<1: p.error('workers and limit must be positive')
    if a.test:
        import random
        rng=random.Random(42)
        for i in range(256):
            data=rng.randbytes(i%56); assert digest(data,64)==hashlib.sha256(data).digest()
        print('PASS: 256 full digest checks'); return
    prefix=a.prefix.encode(); assert 1<=a.rounds<=64 and 1<=a.bytes and len(prefix)+a.bytes<=55 and a.timeout>0
    if a.demo: target=digest(prefix+(42%(256**a.bytes)).to_bytes(a.bytes,'big'),a.rounds)
    elif a.target: target=bytes.fromhex(a.target)
    else: p.error('provide --target or --demo')
    if len(target)!=32: p.error('target must be 32 bytes')
    print('Target:',target.hex(),flush=True)
    if a.scan or not a.solver:
        result=fast_scan(prefix,a.bytes,target,a.rounds,a.limit,a.workers,a.engine)
    else:
        try: result=solve(prefix,a.bytes,target,a.rounds,a.timeout,a.mode)
        except ImportError: p.error('Install z3-solver with python -m pip install z3-solver, or use --scan')
    if result is None: print('No preimage returned'); return
    assert digest(result,a.rounds)==target
    if a.rounds==64: assert hashlib.sha256(result).digest()==target
    print('Verified preimage HEX:',result.hex()); print('Digest:',target.hex())
if __name__=='__main__': main()
