"""Experimental coherent nonce generator, not a SHA256 oracle."""
import argparse, hashlib, math, random, time

N=100

def build(layers, strength, seed, uniform=False):
    from qiskit import QuantumCircuit
    q=QuantumCircuit(N,64)
    rng=random.Random(seed)
    q.h(range(N))
    if not uniform:
        for t in range(layers):
            # SHA-inspired rotation offsets, not an exact SHA phase mapping.
            for i in range(N):
                q.rz(strength*rng.uniform(-1,1),i)
            for i in range(N):
                j=(i+(2,13,22,6,11,25)[t%6])%N
                q.rzz(strength,i,j)
            for i in range(0,N-2,4):
                j,k=i+1,i+2
                q.cx(i,k); q.cx(j,k)
                q.rz(strength/2,k)
                q.cx(j,k); q.cx(i,k)
            for i in range(N):
                q.rx(math.pi/4,i)
        q.h(range(N))
    q.measure(range(64),range(64))
    return q

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['aer','ibm'],default='aer')
    p.add_argument('--device'); p.add_argument('--instance')
    p.add_argument('--message',default='georgeW2026')
    p.add_argument('--bits',type=int,default=8)
    p.add_argument('--batch',type=int,default=100)
    p.add_argument('--layers',type=int,default=1)
    p.add_argument('--strength',type=float,default=.3)
    p.add_argument('--seed',type=int,default=599)
    p.add_argument('--max-batches',type=int,default=0)
    p.add_argument('--bond',type=int,default=32)
    p.add_argument('--uniform',action='store_true')
    p.add_argument('--build-only',action='store_true')
    a=p.parse_args()
    if not (1<=a.bits<=256 and a.batch>0 and a.layers>=1 and a.bond>=1 and a.max_batches>=0 and math.isfinite(a.strength)): p.error('invalid arguments')
    q=build(a.layers,a.strength,a.seed,a.uniform)
    print('Logical qubits:',q.num_qubits,'depth:',q.depth(),'operations:',dict(q.count_ops()),flush=True)
    if a.build_only: return
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    if a.backend=='ibm':
        from qiskit_ibm_runtime import QiskitRuntimeService,SamplerV2
        service=QiskitRuntimeService(**({'instance':a.instance} if a.instance else {}))
        backend=service.backend(a.device) if a.device else service.least_busy(operational=True,simulator=False,min_num_qubits=N)
        if backend.num_qubits<N: raise ValueError('100 qubits required')
        sampler=SamplerV2(mode=backend)
    else:
        from qiskit_aer import AerSimulator
        backend=AerSimulator(method='matrix_product_state',matrix_product_state_max_bond_dimension=a.bond)
        print('Aer MPS is approximate with finite bond dimension',flush=True)
    if a.backend == 'ibm':
        isa=generate_preset_pass_manager(backend=backend,optimization_level=1,seed_transpiler=a.seed).run(q)
    else:
        # Compile only the unitary portion, without the Aer backend target.
        from qiskit import transpile
        unitary=q.remove_final_measurements(inplace=False)
        isa=transpile(unitary, basis_gates=['h','rx','rz','cx'],
                      optimization_level=1, seed_transpiler=a.seed)
        from qiskit import ClassicalRegister
        isa.add_register(ClassicalRegister(64,'c'))
        isa.measure(range(64),range(64))
    print('Compiled depth:',isa.depth(),'operations:',dict(isa.count_ops()),flush=True)
    prefix=a.message.encode()+b'\0'; target=1<<(256-a.bits)
    total=wins=unique_total=0; start=time.monotonic(); batches=0
    try:
        while not a.max_batches or batches<a.max_batches:
            if a.backend=='ibm':
                job=sampler.run([isa],shots=a.batch)
                print('Job:',job.job_id(),flush=True)
                counts=job.result()[0].data.c.get_counts()
            else:
                counts=backend.run(isa,shots=a.batch,seed_simulator=a.seed+batches).result().get_counts()
            # Volatile per-batch cache. Repeated samples are not independent discoveries.
            for s,count in counts.items():
                nonce=int(s.replace(' ',''),2)
                digest=hashlib.sha256(prefix+nonce.to_bytes(8,'big')).digest()
                if int.from_bytes(digest,'big')<target:
                    wins+=count
                    print(f'VALID nonce={nonce} hash={digest.hex()} multiplicity={count}',flush=True)
                total+=count
            unique_total+=len(counts); batches+=1
            elapsed=max(time.monotonic()-start,1e-9)
            print(f'batches={batches} samples={total} batch-distinct-sum={unique_total} verified-winning-samples={wins} samples/s={total/elapsed:.3f} checks/s={unique_total/elapsed:.3f} uniform_expected={total*2.0**(-a.bits):.4g}',flush=True)
            del counts
    except KeyboardInterrupt:
        print('Stopped. No local result files written.')

if __name__=='__main__': main()
