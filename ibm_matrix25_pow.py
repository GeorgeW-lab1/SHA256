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
def hash_prefix(E,data,bits):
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
    return [bit for r,v in zip(state[:(bits+31)//32],IV) for bit in reversed(A(r,word(v)))][:bits]


class Dynamic(Engine):
    def __init__(self, width, ppm, events):
        from qiskit import QuantumCircuit, ClassicalRegister
        self.qc=QuantumCircuit(25); self.CR=ClassicalRegister
        self.add_width=width; self.calls=0; self.gates=0
        self.q=(1-(1-2*ppm/1e6)**events)/2
    def run(self, inputs, gates, outputs, probability=False):
        self.calls+=1
        used=sorted(set(inputs)|set(outputs)|{r for g in gates for r in g[1:]})
        self.qc.reset(used)
        for i,v in inputs.items():
            if isinstance(v,int):
                if v: self.qc.x(i)
            else:
                with self.qc.if_test((v,1)):
                    self.qc.x(i)
        for op,*r in gates: getattr(self.qc,op)(*r)
        if probability: self.qc.ry(2*math.asin(math.sqrt(self.q)),24)
        reg=self.CR(len(outputs),f't{self.calls}')
        self.qc.add_register(reg)
        self.qc.measure(outputs,reg)
        return list(reg)
    def export(self, name, refs):
        reg=self.CR(len(refs),name); self.qc.add_register(reg)
        for i,v in enumerate(refs):
            self.qc.reset(0)
            if isinstance(v,int):
                if v: self.qc.x(0)
            else:
                with self.qc.if_test((v,1)): self.qc.x(0)
            self.qc.measure(0,reg[i])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--message',default='georgeW2026'); p.add_argument('--start',type=lambda x:int(x,0),default=599)
    p.add_argument('--bits',type=int,default=8); p.add_argument('--shots',type=int,default=1)
    p.add_argument('--add-width',type=int,choices=range(1,6),default=5)
    p.add_argument('--ppm',type=float,default=0); p.add_argument('--events',type=int,default=250624)
    p.add_argument('--device'); p.add_argument('--instance'); p.add_argument('--audit',action='store_true')
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--build-only',action='store_true'); p.add_argument('--submit',action='store_true')
    a=p.parse_args()
    if not (0<=a.start<2**64 and 1<=a.bits<=256 and a.shots>0 and 0<=a.ppm<=1e6 and a.events>=0): p.error('invalid parameters')
    print(f"difficulty={a.bits} leading zero bits | target: hash < 0x{2**(256-a.bits):064x} | nonce={a.start}",flush=True)
    data=a.message.encode()+b'\0'+a.start.to_bytes(8,'big')
    if a.diagnostic:
        E=Engine('basis',0,a.events); E.add_width=a.add_width
        digest=hash_prefix(E,data,256)
        valid=E.target(digest,a.bits)
        print("hash="+format(int("".join(map(str,digest)),2),"064x"))
        print(f'nonce={a.start} valid={valid} tiles={E.calls} (classical gate diagnostic)')
        if a.audit:
            import hashlib
            expected=int(int.from_bytes(hashlib.sha256(data).digest(),'big') < 2**(256-a.bits))
            assert int("".join(map(str,digest)),2)==int.from_bytes(hashlib.sha256(data).digest(),"big")
            assert valid==expected
            print(f'expected validity={expected}; target audit: True')
        return
    E=Dynamic(a.add_width,a.ppm,a.events)
    digest=hash_prefix(E,data,256); valid=E.target(digest,a.bits)
    E.export("digest",list(reversed(digest)))
    E.export('valid',[valid])
    if a.ppm: E.export('parity',E.run({},[],[24],True))
    qc=E.qc
    print(f'logical qubits={qc.num_qubits} classical bits={qc.num_clbits} tiles={E.calls} instructions={len(qc.data)}',flush=True)
    if a.build_only or not a.submit: return
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    service=QiskitRuntimeService(**({'instance':a.instance} if a.instance else {}))
    backend=service.backend(a.device) if a.device else service.least_busy(operational=True,simulator=False,min_num_qubits=25)
    print('Transpiling for',backend.name,flush=True)
    isa=generate_preset_pass_manager(backend=backend,optimization_level=1).run(qc)
    sampler=SamplerV2(mode=backend)
    # Exactly one submission; no retries or classical fallback.
    job=sampler.run([isa],shots=a.shots)
    print('Job ID:',job.job_id(),flush=True)
    r=job.result()[0].data
    expected=None
    expected_hash=None
    if a.audit:
        import hashlib
        expected=int(int.from_bytes(hashlib.sha256(data).digest(),'big') < 2**(256-a.bits))
        expected_hash=hashlib.sha256(data).hexdigest()
    for i,(v,h) in enumerate(zip(r.valid.get_bitstrings(),r.digest.get_bitstrings())):
        measured_hash=format(int(h,2),"064x")
        print(f"hash={measured_hash}")
        if expected_hash is not None: print(f"audit_hash={expected_hash} hash_match={measured_hash==expected_hash}")
        print(f'shot={i} nonce={a.start} bits={a.bits} valid={v}')
        if expected is not None: print(f'expected validity={expected}; target audit: {int(v)==expected}')
    if a.ppm: print('parity counts:',r.parity.get_counts())
if __name__=='__main__': main()
