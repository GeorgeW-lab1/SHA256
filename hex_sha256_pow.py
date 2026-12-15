"""Exact SHA256d proof-of-work miner. Python 3.10+, standard library only."""
import argparse, hashlib, multiprocessing as mp, os, struct, time
from collections import deque

HEADER=None; BASE=None; TARGET=None; VERIFY=False; ENGINE=None

def init(header,target,verify,engine):
    global HEADER,BASE,TARGET,VERIFY,ENGINE
    HEADER=header[:76]; BASE=hashlib.sha256(HEADER); TARGET=target; VERIFY=verify; ENGINE=engine

def scan(task):
    start,count=task
    sha=hashlib.sha256; pack=struct.Struct('<I').pack; copy=BASE.copy
    hits=[]; last=None
    for n in range(start,start+count):
        suffix=pack(n)
        if ENGINE=='cached':
            ctx=copy(); ctx.update(suffix); first=ctx.digest()
        else:
            first=sha(HEADER+suffix).digest()
        last=sha(first).digest()
        if VERIFY and last!=sha(sha(HEADER+suffix).digest()).digest():
            raise RuntimeError(f'Digest mismatch at {n}')
        if TARGET is not None and int.from_bytes(last,'little')<=TARGET:
            hits.append((n,last[::-1].hex()))
    return start,count,last[::-1].hex(),hits

def run(args,header,engine):
    tasks=((n,min(args.batch,args.start+args.count-n)) for n in range(args.start,args.start+args.count,args.batch))
    done=0; best=-1; last=''; matches=0; t=time.perf_counter(); report=t
    pool=None
    try:
        if args.workers==1:
            init(header,args.target,args.verify,engine); results=map(scan,tasks)
        else:
            pool=mp.Pool(args.workers,initializer=init,initargs=(header,args.target,args.verify,engine)); results=pool.imap_unordered(scan,tasks,chunksize=1)
        for start,count,digest,hits in results:
            done+=count
            if start+count-1>best: best=start+count-1; last=digest
            for n,h in hits:
                candidate=header[:76]+struct.pack('<I',n)
                proof=hashlib.sha256(hashlib.sha256(candidate).digest()).digest()
                if proof[::-1].hex()!=h or int.from_bytes(proof,'little')>args.target: raise RuntimeError('Invalid proof')
                print(f'PROOF nonce={n} (0x{n:08x}) hash={h} header={candidate.hex()}',flush=True)
            matches+=len(hits); now=time.perf_counter()
            if now-report>=1:
                print(f'{engine} | {done:,}/{args.count:,} | {done/(now-t):,.0f} H/s',flush=True); report=now
    finally:
        if pool is not None: pool.terminate(); pool.join()
    elapsed=time.perf_counter()-t
    print(f'{engine}: {done:,} hashes | {elapsed:.3f}s | {done/elapsed:,.0f} H/s | matches={matches}')
    print(f'Last nonce={best} SHA256d={last}')
    if engine=='cached': print(f'Logical compression rounds saved vs naive: {64*(done-min(args.workers,done)):,} (conservative estimate; excludes verification)')
    return done/elapsed,last

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--header',default='00'*80); p.add_argument('--start',type=lambda x:int(x,0),default=0); p.add_argument('--count',type=int,default=1000000); p.add_argument('--batch',type=int,default=50000); p.add_argument('--workers',type=int,default=min(12,os.cpu_count() or 1)); p.add_argument('--target',type=lambda x:int(x,0)); p.add_argument('--bits',type=int,default=None,help='Required leading zero bits in displayed Bitcoin hash (default 20)'); p.add_argument('--verify',action='store_true'); p.add_argument('--engine',choices=['cached','native','auto'],default='auto'); p.add_argument('--benchmark',action='store_true')
    a=p.parse_args(); header=bytes.fromhex(a.header)
    if a.bits is not None and not 0<=a.bits<=256: p.error("bits must be 0..256")
    if a.target is not None and a.bits is not None: p.error("choose --target or --bits")
    if not a.benchmark and a.target is None:
        a.bits=20 if a.bits is None else a.bits
        a.target=(1<<(256-a.bits))-1
    if a.target is not None and 0<=a.target<2**256:
        print(f"PoW target: {a.target:064x} | expected trials: {2**256/(a.target+1):,.0f}",flush=True)
    if len(header)!=80 or not 0<=a.start<2**32 or not 0<a.count<=2**32-a.start or min(a.batch,a.workers)<1 or (a.target is not None and not 0<=a.target<2**256): p.error('Invalid header, range, batch, workers or target')
    if a.benchmark:
        if a.target is not None: p.error('Benchmark without target')
        x,h=run(a,header,'native'); y,j=run(a,header,'cached'); assert h==j; print(f'Cached/native speed ratio: {y/x:.3f}x'); return
    engine=a.engine
    if engine=='auto':
        rates={}; n=min(30000,a.count)
        for mode in ('native','cached'):
            init(header,None,False,mode); t=time.perf_counter(); scan((a.start,n)); rates[mode]=n/(time.perf_counter()-t)
        engine=max(rates,key=rates.get); print('Auto calibration:',{k:round(v) for k,v in rates.items()},'selected',engine)
    run(a,header,engine)
if __name__=='__main__': mp.freeze_support(); main()
