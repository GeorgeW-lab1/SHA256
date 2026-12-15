"""25-qubit tiled SHA-256. External measured Boolean matrix; NOT coherent.
Aer is default. --backend basis is a classical gate-logic diagnostic only.
"""
import argparse, math, time
from collections import Counter

def decode(counts, width):
    total=sum(counts.values())
    ones=[sum(n for k,n in counts.items() if k[-1-i]=="1") for i in range(width)]
    return [int(2*n>total) for n in ones], min(max(n,total-n)/total for n in ones)

from contextlib import nullcontext
MASK=(1<<32)-1
K=[int(x,16) for x in '''428a2f98 71374491 b5c0fbcf e9b5dba5 3956c25b 59f111f1 923f82a4 ab1c5ed5 d807aa98 12835b01 243185be 550c7dc3 72be5d74 80deb1fe 9bdc06a7 c19bf174 e49b69c1 efbe4786 0fc19dc6 240ca1cc 2de92c6f 4a7484aa 5cb0a9dc 76f988da 983e5152 a831c66d b00327c8 bf597fc7 c6e00bf3 d5a79147 06ca6351 14292967 27b70a85 2e1b2138 4d2c6dfc 53380d13 650a7354 766a0abb 81c2c92e 92722c85 a2bfe8a1 a81a664b c24b8b70 c76c51a3 d192e819 d6990624 f40e3585 106aa070 19a4c116 1e376c08 2748774c 34b0bcb5 391c0cb3 4ed8aa4a 5b9cca4f 682e6ff3 748f82ee 78a5636f 84c87814 8cc70208 90befffa a4506ceb bef9a3f7 c67178f2'''.split()]
IV=[int(x,16) for x in '6a09e667 bb67ae85 3c6ef372 a54ff53a 510e527f 9b05688c 1f83d9ab 5be0cd19'.split()]

from functools import lru_cache

def mobius(fn):
    a=[fn(*[(s>>i)&1 for i in range(3)]) for s in range(8)]
    for i in range(3):
        for s in range(8):
            if s&(1<<i): a[s]^=a[s^(1<<i)]
    return {s for s,v in enumerate(a) if v}

class Engine:
    def __init__(self, backend, ppm, events, device=None, shots=1, instance=None, confidence=0.65, retries=2):
        self.add_width=1; self.max_jobs=100; self.jobs=0; self.confidence=confidence; self.retries=retries; self.backend=backend; self.calls=0; self.gates=0; self.shots=shots; self.session=None
        self.q=-math.expm1(events*math.log1p(-2*ppm/1e6))/2 if ppm<500000 else (0.5 if ppm==500000 and events else (1-(1-2*ppm/1e6)**events)/2)
        if backend=='aer':
            from qiskit import QuantumCircuit
            from qiskit_aer import AerSimulator
            self.QC=QuantumCircuit; self.sim=AerSimulator(method='matrix_product_state')
        if backend=='ibm':
            from qiskit import QuantumCircuit
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            self.QC=QuantumCircuit
            service=QiskitRuntimeService(**({'instance':instance} if instance else {}))
            self.device=service.backend(device) if device else service.least_busy(operational=True, simulator=False, min_num_qubits=25)
            if self.device.num_qubits<25: raise ValueError('Need at least 25 physical qubits')
            self.pm=generate_preset_pass_manager(backend=self.device, optimization_level=3)
            self.sampler=SamplerV2(mode=self.device)
            print(f'IBM hardware: {self.device.name}; shots per tile: {shots}',flush=True)
        self.anf={k:mobius(f) for k,f in [('ch',lambda x,y,z:z^(x&(y^z))),('maj',lambda x,y,z:(x&y)^(z&(x^y)))]}
        assert self.anf=={'ch':{4,3,5},'maj':{3,5,6}}
    def run(self, inputs, gates, outputs, probability=False):
        self.calls+=1; self.gates+=len(gates)+sum(inputs.values())
        if self.backend=='basis':
            if probability: raise ValueError('probability sampling requires Aer')
            b=[0]*25
            for i,v in inputs.items(): b[i]=v
            for op,*r in gates:
                if op=='x': b[r[0]]^=1
                elif op=='cx': b[r[1]]^=b[r[0]]
                else: b[r[2]]^=b[r[0]]&b[r[1]]
            return [b[i] for i in outputs]
        width=max([*inputs, *outputs, *(r for gate in gates for r in gate[1:])])+1
        qc=self.QC(width,len(outputs))
        for i,v in inputs.items():
            if v: qc.x(i)
        for op,*r in gates: getattr(qc,op)(*r)
        if probability: qc.ry(2*math.asin(math.sqrt(self.q)),24)
        qc.measure(outputs,list(range(len(outputs))))
        if self.backend=='ibm':
            isa=self.pm.run(qc)
            counts=Counter()
            for attempt in range(self.retries+1):
                if self.jobs>=self.max_jobs: raise RuntimeError("Hardware job budget reached; stopping safely")
                self.jobs+=1
                result=self.sampler.run([isa],shots=1 if probability else self.shots).result()[0]
                counts.update(result.data.c.get_counts())
                if probability:
                    return [int(v) for v in next(iter(counts))[::-1]]
                bits, confidence=decode(counts,len(outputs))
                if confidence>=self.confidence:
                    return bits
                print(f'Tile {self.calls}: weakest bit {confidence:.3f}; shots={sum(counts.values())}',flush=True)
            raise RuntimeError(f'Uncertain tile {self.calls}: weakest bit {confidence:.3f}; refusing to propagate uncertain result')
        s=self.sim.run(qc,shots=1,memory=True).result().get_memory()[0][::-1]
        return [int(v) for v in s]
    def logic(self, kind, *rows):
        out=[]
        for start in range(0,len(rows[0]),5):
            n=min(5,len(rows[0])-start); inp={}; g=[]; o=[]
            for i in range(n):
                x,y,z,t,u=range(5*i,5*i+5)
                for j,row in enumerate(rows): inp[x+j]=row[start+i]
                if kind=='xor':
                    for j in range(len(rows)): g.append(('cx',x+j,u))
                else:
                    g.extend([('cx',y,t),('cx',z,t)])
                    g.append(('cx',z,u) if kind=='ch' else ('ccx',y,z,u))
                    g.append(('ccx',x,t,u))
                o.append(u)
            out+=self.run(inp,g,o)
        return out
    def add(self,a,b):
        out=[]; carry=0
        for start in range(0,32,self.add_width):
            n=min(self.add_width,32-start); inp={0:carry}; g=[]; o=[]
            # 1 + 4*n wires: x,y,sum,next carry; previous carry reused.
            for i in range(n):
                x,y,s,c=range(1+4*i,5+4*i); prev=0 if i==0 else c-4
                inp[x]=a[start+i]; inp[y]=b[start+i]
                g.extend([('cx',x,s),('cx',y,s),('ccx',x,y,c),('ccx',prev,s,c),('cx',prev,s)])
                o.append(s)
            v=self.run(inp,g,o+[c]); out+=v[:-1]; carry=v[-1]
        return out
    def sigma(self,a,rot,shift=None):
        rows=[[a[(i+r)%32] for i in range(32)] for r in rot]
        if shift is not None: rows.append([a[i+shift] if i+shift<32 else 0 for i in range(32)])
        return self.logic('xor',*rows)
    def target(self,digest,bits):
        # AND of zero tests, tiled; flag carried between circuits.
        flag=1
        for start in range(0,bits,10):
            chunk=digest[start:min(bits,start+10)]; inp={0:flag}; g=[]
            for i,v in enumerate(chunk):
                x=1+2*i; t=x+1; inp[x]=v
                g.extend([('x',x),('ccx',0 if i==0 else x-1,x,t)])
            flag=self.run(inp,g,[2*len(chunk)])[0]
        return flag

def word(x): return [(x>>i)&1 for i in range(32)]
def hash_matrix(E,data):
    if len(data)>55: raise ValueError('single block only')
    p=data+b'\x80'+bytes(55-len(data))+(len(data)*8).to_bytes(8,'big')
    W=[word(int.from_bytes(p[i:i+4],'big')) for i in range(0,64,4)]
    A=E.add
    for i in range(16,64):
        W.append(A(A(A(W[i-16],E.sigma(W[i-15],(7,18),3)),W[i-7]),E.sigma(W[i-2],(17,19),10)))
    state=[word(v) for v in IV]
    for i in range(64):
        a,b,c,d,e,f,g,h=state
        t=A(A(A(A(h,E.sigma(e,(6,11,25))),E.logic('ch',e,f,g)),word(K[i])),W[i])
        u=A(E.sigma(a,(2,13,22)),E.logic('maj',a,b,c))
        state=[A(t,u),a,b,c,A(d,t),e,f,g]
    return [bit for r,v in zip(state,IV) for bit in reversed(A(r,word(v)))]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--message',default='georgeW2026'); p.add_argument('--bits',type=int,default=8)
    p.add_argument('--start',type=lambda x:int(x,0),default=0); p.add_argument('--limit',type=int,default=1)
    p.add_argument('--backend',choices=['aer','basis','ibm'],default='aer'); p.add_argument('--audit',action='store_true'); p.add_argument('--keep-going',action='store_true')
    p.add_argument('--ppm',type=float,default=0); p.add_argument('--events',type=int,default=250624)
    p.add_argument('--device'); p.add_argument('--instance'); p.add_argument('--shots',type=int,default=101)
    p.add_argument('--allow-full-hardware',action='store_true')
    p.add_argument('--hardware-probe',action='store_true')
    p.add_argument("--confidence",type=float,default=0.65)
    p.add_argument("--retries",type=int,default=2)
    p.add_argument('--add-width',type=int,choices=range(1,6),default=1)
    p.add_argument('--max-jobs',type=int,default=100)
    p.add_argument('--adder-probe',action='store_true')
    a=p.parse_args()
    if a.max_jobs<1: p.error('max-jobs must be positive')
    if not 0.5<a.confidence<=1 or a.retries<0: p.error("invalid confidence or retries")
    if a.shots<1: p.error('shots must be positive')
    if a.backend=='ibm' and not (a.allow_full_hardware or a.hardware_probe or a.adder_probe):
        p.error('Full hardware search requires --allow-full-hardware; thousands of paid jobs may result. Use --hardware-probe first.')
    if not 1<=a.bits<=256 or not 0<=a.ppm<=1e6 or a.events<0 or a.limit<1 or a.start<0 or a.start+a.limit>2**64: p.error('invalid parameters')
    E=Engine(a.backend,a.ppm,a.events,a.device,a.shots,a.instance,a.confidence,a.retries)
    E.add_width=a.add_width; E.max_jobs=a.max_jobs
    if a.adder_probe:
        # Test the same full-adder gates used by the hash, all eight inputs.
        for x in (0,1):
            for y in (0,1):
                for c in (0,1):
                    g=[('cx',1,3),('cx',2,3),('ccx',1,2,4),('ccx',0,3,4),('cx',0,3)]
                    got=E.run({0:c,1:x,2:y},g,[3,4])
                    expected=[(x+y+c)%2,(x+y+c)//2]
                    print(f'adder {x}{y}{c}: {got} expected={expected}',flush=True)
                    if got!=expected: raise RuntimeError('Adder probe failed')
        return
    if a.hardware_probe:
        if a.backend!='ibm': p.error('probe requires --backend ibm')
        for kind in ('ch','maj'):
            observed=E.logic(kind,[0,1,1,0,1],[1,0,1,0,1],[1,1,0,0,1])
            print(kind,observed,flush=True)
        print('Expected CH: [1,0,1,0,1]; MAJ: [1,1,1,0,1]')
        return
    t=time.perf_counter(); found=0
    for count,nonce in enumerate(range(a.start,a.start+a.limit),1):
        data=a.message.encode()+b'\0'+nonce.to_bytes(8,'big'); d=hash_matrix(E,data); valid=E.target(d,a.bits)
        digest=''.join(str(v) for v in d); hx=f'{int(digest,2):064x}'
        if a.audit:
            import hashlib
            assert hx==hashlib.sha256(data).hexdigest()
            assert valid==(int(hx,16)<2**(256-a.bits))
        parity=E.run({},[],[24],True)[0] if a.ppm else 0
        found+=valid
        print(f'nonce={nonce} hash={hx} valid={valid} parity={parity} | {count/(time.perf_counter()-t):.4f} H/s | tiles={E.calls}',flush=True)
        if valid and not a.keep_going: break
    print(f'backend={a.backend} proofs={found} gates={E.gates} tiles={E.calls} q={E.q:.9f}')
if __name__=='__main__': main()
