"""Experimental 25-qubit fingerprint, NOT SHA-256. No intermediate measurements,
classical hash-state storage, or hash lookup. hashlib is audit-only.
One IBM Sampler submission per nonce. Coefficients are static gate dependencies.
"""
import argparse, math, time
from collections import Counter

def mobius(fn):
    a=[fn(s&1,(s>>1)&1,(s>>2)&1) for s in range(8)]
    for i in range(3):
        for s in range(8):
            if s&(1<<i): a[s]^=a[s^(1<<i)]
    return {s for s,v in enumerate(a) if v}

CH=mobius(lambda x,y,z: z^(x&(y^z)))
MAJ=mobius(lambda x,y,z: (x&y)^(z&(x^y)))
# Rows are static wire indices, not hash values. Eight lanes of three bits.
M=tuple(tuple((3*((r+j)%8)+b) for j in (0,1,3,5)) for r in range(8) for b in range(3))

def plan(data):
    assert CH=={3,4,5} and MAJ=={3,5,6}
    g=[]
    def mix(r):
        for j in range(8):
            for b in range(3):
                t,x,y,z=M[3*((j+r)%8)+b]
                if (j+r)&1:
                    # MAJ = xy XOR z(x XOR y); restore y afterwards.
                    g.extend([('ccx',x,y,t),('cx',x,y),('ccx',z,y,t),('cx',x,y)])
                else:
                    # CH = z XOR x(y XOR z); restore y afterwards.
                    g.extend([('cx',z,t),('cx',z,y),('ccx',x,y,t),('cx',z,y)])
        for i in range(24): g.append(('cx',i,(i+7)%24))
    # Absorb raw message bits; no digest or intermediate values computed here.
    for k,byte in enumerate(data+b'\x80'):
        for b in range(8):
            if byte>>b&1: g.append(('x',(8*k+b)%24))
        if k%3==2: mix(k//3)
    for r in range(64):
        g.append(('x',(r*7)%24)); mix(r)
    return g

def probability(ppm,n):
    p=ppm/1e6
    if n==0:return 0.0
    if p<0.5:return -math.expm1(n*math.log1p(-2*p))/2
    return (1-(1-2*p)**n)/2

def circuit(data,q):
    from qiskit import QuantumCircuit
    qc=QuantumCircuit(25,25)
    for op,*w in plan(data): getattr(qc,op)(*w)
    qc.ry(2*math.asin(math.sqrt(q)),24)
    # Independent compressed parity; deliberately does not alter fingerprint.
    qc.measure(range(25),range(25))
    return qc

def basis(g):
    # Diagnostic only, never called by IBM or Aer execution.
    x=0
    for op,*w in g:
        if op=='x' or all((x>>i)&1 for i in w[:-1]): x^=1<<w[-1]
    return x

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--message',default='georgeW2026');p.add_argument('--start',type=lambda s:int(s,0),default=599)
    p.add_argument('--bits',type=int,default=8);p.add_argument('--ppm',type=float,default=1);p.add_argument('--events',type=int,default=250624)
    p.add_argument('--shots',type=int,default=101);p.add_argument('--backend',choices=['basis','aer','ibm'],default='basis')
    p.add_argument('--device');p.add_argument('--instance');p.add_argument('--audit',action='store_true');p.add_argument('--build-only',action='store_true');p.add_argument('--submit',action='store_true')
    a=p.parse_args()
    if not(0<=a.start<2**64 and 1<=a.bits<=24 and 0<=a.ppm<=1e6 and a.events>=0 and a.shots>0):p.error('invalid parameters (fingerprint difficulty 1..24)')
    data=a.message.encode()+b'\0'+a.start.to_bytes(8,'big'); q=probability(a.ppm,a.events)
    print('EXPERIMENTAL 24-bit fingerprint; NOT SHA-256 PoW')
    print('25 qubits; coefficient matrix 24x4; parity probability',q)
    t=time.perf_counter()
    if a.backend=='basis' and not a.build_only:
        counts={format(basis(plan(data)),'025b'):1};print('Basis diagnostic: parity not sampled')
    else:
        qc=circuit(data,q);print('Logical gates:',qc.count_ops())
        if a.build_only:return
        if a.backend=='ibm':
            if not a.submit:p.error('IBM requires explicit --submit')
            from qiskit_ibm_runtime import QiskitRuntimeService,SamplerV2
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            s=QiskitRuntimeService(**({'instance':a.instance} if a.instance else {}))
            b=s.backend(a.device) if a.device else s.least_busy(operational=True,simulator=False,min_num_qubits=25)
            isa=generate_preset_pass_manager(backend=b,optimization_level=3).run(qc)
            job=SamplerV2(mode=b).run([isa],shots=a.shots)
            print('Job ID:',job.job_id(),flush=True);counts=job.result()[0].data.c.get_counts()
        else:
            from qiskit import transpile
            from qiskit_aer import AerSimulator
            sim=AerSimulator(method='matrix_product_state');counts=sim.run(transpile(qc,sim),shots=a.shots).result().get_counts()
    hist=Counter(); parity=0
    for k,n in counts.items():
        v=int(k.replace(' ',''),2);hist[v&0xffffff]+=n;parity+=(v>>24)*n
    f,n=hist.most_common(1)[0];print(f'nonce={a.start} fingerprint={f:06x} surrogate_valid={int(f<2**(24-a.bits))} modal_shots={n}/{sum(hist.values())} parity_ones={parity} elapsed={time.perf_counter()-t:.3f}s')
    if a.audit:
        import hashlib
        h=hashlib.sha256(data).hexdigest();print('Independent SHA-256:',h);print('Prefix match:',f==int(h[:6],16));print('Actual SHA-256 PoW:',int(h,16)<2**(256-a.bits))
if __name__=='__main__':main()
