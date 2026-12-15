"""One irreversible dynamic SHA-256 circuit, 25 fixed physical qubits.
Intermediate measurement/reset/feed-forward are intentional. No coherent oracle.
Hardware acceptance and million-shot execution are not guaranteed.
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
def hash_prefix(E,data,bits,nonce_refs=None):
    if len(data)>55: raise ValueError('single block only')
    p=data+b'\x80'+bytes(55-len(data))+(len(data)*8).to_bytes(8,'big')
    W=[word(int.from_bytes(p[i:i+4],'big')) for i in range(0,64,4)]
    if nonce_refs is not None:
        for j in range(8):
            pos=len(data)-8+j
            for k in range(8):
                W[pos//4][(3-pos%4)*8+k]=nonce_refs[(7-j)*8+k]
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
        begin=len(self.qc.data)
        used=sorted(set(inputs)|set(outputs)|{r for g in gates for r in g[1:]})
        self.qc.barrier(*range(25))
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
        if getattr(self, 'draw_tile', None)==self.calls:
            # Preserve the actual operations, including conditional reloads.
            self.preview=self.qc.copy_empty_like()
            for instruction in self.qc.data[begin:]:
                self.preview.append(instruction.operation, instruction.qubits, instruction.clbits)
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

def show_circuit_atlas():
    """Display logical gate schematics and the execution architecture."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    def panel(ax, title, wires, gates, measured):
        ax.set_title(title, fontweight='bold'); ax.axis('off')
        end=len(gates)+1
        for i, name in enumerate(wires):
            ax.plot([0,end+.5], [i,i], color='gray', lw=1)
            ax.text(-.2,i,name,ha='right',va='center')
        for j, (controls,target) in enumerate(gates,1):
            ax.plot([j,j],[min(*controls,target),max(*controls,target)],color='teal')
            ax.scatter([j]*len(controls),controls,color='teal',s=35,zorder=3)
            ax.scatter([j],[target],facecolors='white',edgecolors='teal',s=220,zorder=3)
            ax.text(j,target,'+',ha='center',va='center',color='teal',fontsize=15,zorder=4)
        for i in measured:
            ax.text(end,i,'M',ha='center',va='center',bbox=dict(boxstyle='round',fc='white',ec='gray'))
        ax.set_xlim(-1.5,end+.8); ax.set_ylim(len(wires)-.4,-.6)
    panel(axes[0,0],'Choose: z XOR x(y XOR z)', ['x','y','z','t = 0','u = 0'], [([1],3),([2],3),([2],4),([0,3],4)],[4])
    panel(axes[0,1],'Majority: yz XOR x(y XOR z)', ['x','y','z','t = 0','u = 0'], [([1],3),([2],3),([1,2],4),([0,3],4)],[4])
    panel(axes[1,0],'Full adder: sum and carry', ['Carry in','x','y','Sum = 0','Carry = 0'], [([1],3),([2],3),([1,2],4),([0,3],4),([0],3)],[3,4])
    ax=axes[1,1]; ax.axis('off'); ax.set_title('25-qubit SHA-256 architecture',fontweight='bold')
    labels=['Hadamard nonce generator (64 bits)','Message schedule W0–W63','64 rounds: CH, MAJ, XOR, ADD','Final digest: 256 bits','PoW target comparator']
    for i,label in enumerate(labels):
        y=.9-i*.19
        ax.text(.42,y,label,ha='center',va='center',transform=ax.transAxes,bbox=dict(boxstyle='round,pad=.5',fc='#e5f5f3',ec='teal'))
        if i<4: ax.annotate('',xy=(.42,y-.14),xytext=(.42,y-.05),xycoords='axes fraction',arrowprops=dict(arrowstyle='->'))
    ax.text(.98,.52,'Measure / store / reload\nbetween tiles',ha='right',va='center',fontsize=9,transform=ax.transAxes)
    fig.suptitle('Logical quantum circuit atlas — before transpilation',fontsize=16)
    fig.tight_layout(); fig.savefig('sha256_circuit_atlas.png',dpi=180,bbox_inches='tight')
    print('Saved sha256_circuit_atlas.png',flush=True)
    plt.show(); plt.close(fig)


class CircuitView(Engine):
    """Record the same logical tiles as Dynamic, without requiring Qiskit."""
    def __init__(self,width):
        self.add_width=width; self.calls=0; self.ops=[]
    def run(self,inputs,gates,outputs,probability=False):
        self.calls+=1
        used=sorted(set(inputs)|set(outputs)|{r for g in gates for r in g[1:]})
        self.ops.append(['barrier',list(range(25)),f'Tile {self.calls}'])
        self.ops.append(['reset',used,''])
        for i,v in inputs.items():
            if isinstance(v,int):
                if v: self.ops.append(['x',[i],''])
            else: self.ops.append(['if',[i],v])
        for op,*r in gates: self.ops.append([op,r,''])
        refs=[f't{self.calls}[{i}]' for i in range(len(outputs))]
        for q,r in zip(outputs,refs): self.ops.append(['measure',[q],r])
        return refs
    def export(self,name,refs):
        for i,v in enumerate(refs):
            self.ops.append(['reset',[0],name])
            if isinstance(v,int):
                if v: self.ops.append(['x',[0],''])
            else: self.ops.append(['if',[0],v])
            self.ops.append(['measure',[0],f'{name}[{i}]'])

def show_full_circuit(prefix,bits,width):
    import json, webbrowser
    from pathlib import Path
    e=CircuitView(width); refs=[]
    for size in (25,25,14): refs.extend(e.run({},[('h',i) for i in range(size)],list(range(size))))
    digest=hash_prefix(e,prefix+bytes(8),256,refs)
    valid=e.target(digest,bits)
    e.export('nonce',refs); e.export('digest',list(reversed(digest))); e.export('valid',[valid])
    html='''<!doctype html><meta charset="utf-8"><title>Complete SHA-256 circuit</title>
<style>body{background:#101820;color:#e5eef5;font:14px system-ui;margin:16px}canvas{width:100%;height:690px;border:1px solid #506070}input[type=range]{width:65%}button,input{margin:6px} </style>
<h2>SHA-256 | continuous 25-qubit logical circuit</h2><p>H = Hadamard · R = reset · M = measurement · X? = classical conditional X · dots and plus = controlled gates. Classical register references are shown below each operation.</p>
<button id="prev">Previous</button><button id="next">Next</button><input id="pos" type="range" min="0" value="0"><input id="jump" type="number" min="0" value="0"><button id="go">Go to operation</button><p id="status"></p><canvas id="c"></canvas>
<script>const ops=DATA; const c=document.getElementById('c'),ctx=c.getContext('2d'),p=document.getElementById('pos'),j=document.getElementById('jump');let start=0,N=1; p.max=ops.length-1;j.max=p.max;
function draw(){c.width=Math.max(500,c.clientWidth);c.height=690;const w=c.width,dx=92,y=q=>45+q*24;N=Math.max(1,Math.floor((w-70)/dx));ctx.fillStyle='#101820';ctx.fillRect(0,0,w,690);ctx.font='11px monospace';for(let q=0;q<25;q++){ctx.fillStyle='#c8d7e2';ctx.fillText('q'+q,8,y(q)+4);ctx.strokeStyle='#405564';ctx.beginPath();ctx.moveTo(38,y(q));ctx.lineTo(w,y(q));ctx.stroke();}for(let k=0;k<N&&start+k<ops.length;k++){let [op,r,label]=ops[start+k],x=75+k*dx;ctx.fillStyle='#aabac6';ctx.fillText(String(start+k),x-20,16);ctx.strokeStyle='#5eead4';ctx.fillStyle='#5eead4';if(op==='cx'||op==='ccx'){ctx.beginPath();ctx.moveTo(x,y(Math.min(...r)));ctx.lineTo(x,y(Math.max(...r)));ctx.stroke();for(const q of r.slice(0,-1)){ctx.beginPath();ctx.arc(x,y(q),4,0,7);ctx.fill();}let yy=y(r[r.length-1]);ctx.beginPath();ctx.arc(x,yy,8,0,7);ctx.moveTo(x-7,yy);ctx.lineTo(x+7,yy);ctx.moveTo(x,yy-7);ctx.lineTo(x,yy+7);ctx.stroke();}else{for(const q of r){let yy=y(q);ctx.fillStyle='#183b43';ctx.fillRect(x-12,yy-9,24,18);ctx.strokeRect(x-12,yy-9,24,18);ctx.fillStyle='#e5eef5';ctx.fillText(({reset:'R',measure:'M',if:'X?',h:'H',x:'X'})[op]||op,x-8,yy+4);}}if(label){ctx.fillStyle='#fbbf24';ctx.fillText(label,x-30,650);}}p.value=start;j.value=start;document.getElementById('status').textContent=`Operations ${start+1}–${Math.min(start+N,ops.length)} of ${ops.length} | one continuous circuit`;}
function set(v){start=Math.max(0,Math.min(ops.length-1,Number(v)||0));draw();}p.oninput=()=>set(p.value);document.getElementById('go').onclick=()=>set(j.value);document.getElementById('prev').onclick=()=>set(start-N);document.getElementById('next').onclick=()=>set(start+N);window.onresize=draw;draw();</script>'''
    path=Path('sha256_complete_circuit.html').resolve(); path.write_text(html.replace('DATA',json.dumps(e.ops,separators=(',',':'))),encoding='utf-8')
    print(f'Saved {path} | {e.calls} tiles | {len(e.ops)} displayed operations',flush=True)
    webbrowser.open(path.as_uri())


def physical_layout(backend, explicit=None):
    """Select a connected set, or validate the requested set."""
    from collections import deque
    graph={i:set() for i in range(backend.num_qubits)}
    for u,v in backend.coupling_map.get_edges():
        graph[u].add(v); graph[v].add(u)
    def walk(start,allowed):
        seen={start}; queue=deque([start]); order=[]
        while queue:
            u=queue.popleft(); order.append(u)
            for v in sorted(graph[u]&allowed-seen):
                seen.add(v); queue.append(v)
        return order
    if explicit:
        ids=[int(x) for x in explicit.split(',')]
        if len(ids)!=25 or len(set(ids))!=25 or not set(ids)<=graph.keys():
            raise ValueError('Specify 25 distinct valid physical IDs')
        if len(walk(ids[0],set(ids)))!=25: raise ValueError('Physical IDs must form a connected set')
        return ids
    for start in graph:
        order=walk(start,set(graph))
        if len(order)>=25: return order[:25]
    raise RuntimeError('No connected 25-qubit subset')


def transpile_fixed(qc, backend, selected):
    """Route on a compact induced hardware target, then embed in device wires."""
    from qiskit import QuantumCircuit
    from qiskit.transpiler import Target
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    original = backend.target
    index = {physical: local for local, physical in enumerate(selected)}
    target = Target(num_qubits=len(selected), dt=original.dt)
    for name in original.operation_names:
        op = original.operation_from_name(name)
        properties = original[name]
        if None in properties:
            target.add_instruction(op, name=name)
            continue
        restricted = {tuple(index[q] for q in wires): prop
                      for wires, prop in properties.items()
                      if all(q in index for q in wires)}
        if restricted:
            target.add_instruction(op, restricted, name=name)
    compact = generate_preset_pass_manager(
        target=target, optimization_level=0,
        initial_layout=list(range(len(selected))), seed_transpiler=599).run(qc)
    if compact.num_qubits != len(selected):
        raise RuntimeError('Unexpected compact circuit width; no job submitted.')
    # Device-width ISA circuit; all other physical wires remain idle.
    isa = QuantumCircuit(backend.num_qubits, name=compact.name)
    for reg in compact.cregs:
        isa.add_register(reg)
    if len(isa.clbits) != len(compact.clbits):
        raise RuntimeError('Unexpected classical register layout; no job submitted.')
    isa.compose(compact, qubits=selected, clbits=list(isa.clbits), inplace=True)
    return isa


def verify_footprint(circuit, selected):
    """Check actual routed instructions, including nested control flow."""
    active=set()
    def visit(block, mapping):
        for inst in block.data:
            ids=[mapping[block.find_bit(q).index] for q in inst.qubits]
            active.update(ids)
            for child in getattr(inst.operation,'blocks',()):
                visit(child,ids)
    visit(circuit,list(range(circuit.num_qubits)))
    if not active<=set(selected):
        raise RuntimeError(f'Routing left fixed footprint: {sorted(active-set(selected))}. Try another --physical-qubits layout. No job submitted.')
    return active


def physical_view(circuit, selected):
    """Export actual routed gate sequence, including nested feedback blocks."""
    import json
    from pathlib import Path
    ops=[]
    def visit(block,mapping,depth=0):
        for inst in block.data:
            ids=[mapping[block.find_bit(q).index] for q in inst.qubits]
            op=inst.operation
            ops.append([depth,op.name,ids,str(getattr(op,'condition',None))])
            for child in getattr(op,'blocks',()): visit(child,ids,depth+1)
    visit(circuit,list(range(circuit.num_qubits)))
    html="""<!doctype html><meta charset=utf-8><title>Physical SHA256 circuit</title>
    <style>body{font:14px system-ui;background:#101820;color:#eee}canvas{width:100%;height:700px}input{width:65%}</style>
    <h2>Actual transpiled physical circuit — fixed 25 wires</h2><p>Measurement, reset and conditional blocks are retained. Nested gates are indented in the labels.</p>
    <button onclick=move(-1)>Previous</button><button onclick=move(1)>Next</button><input id=p type=range min=0 value=0><p id=s></p><canvas id=c></canvas>
    <script>const ops=OPS,ids=IDS;let start=0,n=1; p.max=ops.length-1;
    function draw(){c.width=Math.max(500,c.clientWidth);c.height=700;let g=c.getContext('2d'),y=q=>40+ids.indexOf(q)*25;n=Math.max(1,Math.floor((c.width-65)/100));g.font='11px monospace';for(let q of ids){g.fillStyle='#eee';g.fillText('p'+q,3,y(q));g.strokeStyle='#526474';g.beginPath();g.moveTo(45,y(q));g.lineTo(c.width,y(q));g.stroke();}for(let k=0;k<n&&start+k<ops.length;k++){let [d,o,r,cond]=ops[start+k],x=90+k*100;g.fillStyle='#ddd';g.fillText(start+k,x-20,12);g.strokeStyle='#5eead4';if(r.length){g.beginPath();g.moveTo(x,Math.min(...r.map(y)));g.lineTo(x,Math.max(...r.map(y)));g.stroke();}for(let q of r){g.fillStyle='#183b43';g.fillRect(x-24,y(q)-10,48,20);g.strokeRect(x-24,y(q)-10,48,20);g.fillStyle='#eee';g.fillText(o.slice(0,8),x-22,y(q)+4);}g.fillStyle='#fbbf24';g.fillText(' '.repeat(d)+o,x-30,675);}p.value=start;s.textContent=`Operations ${start+1}–${Math.min(start+n,ops.length)} of ${ops.length}`;}
    function move(d){start=Math.max(0,Math.min(ops.length-1,start+d*n));draw()}p.oninput=()=>{start=+p.value;draw()};onresize=draw;draw();</script>"""
    path=Path('sha256_physical.html').resolve();path.write_text(html.replace('OPS',json.dumps(ops)).replace('IDS',json.dumps(selected)),encoding='utf-8')
    print(f'Actual physical circuit viewer: {path}',flush=True)


def main():
    import csv, random
    p=argparse.ArgumentParser(description="25-qubit SHA256 random nonce batch, one IBM job")
    p.add_argument('--message',default='georgeW2026')
    p.add_argument('--batch', '--shots',dest='batch',type=int,default=1000000)
    p.add_argument('--bits',type=int,default=8)
    p.add_argument('--add-width',type=int,choices=range(1,6),default=5)
    p.add_argument('--device'); p.add_argument('--instance')
    p.add_argument('--physical-qubits',help='25 comma-separated connected physical qubit IDs')
    p.add_argument('--physical-build',action='store_true',help='Transpile, verify fixed physical footprint and export without submitting')
    p.add_argument('--audit',action='store_true'); p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--build-only',action='store_true'); p.add_argument('--submit',action='store_true')
    p.add_argument('--output',default='nonce_results.csv'); p.add_argument('--all',action='store_true')
    p.add_argument('--seed',type=int,default=599,help='diagnostic random seed only')
    p.add_argument('--draw', action='store_true', help='Display an actual circuit tile and save its text diagram')
    p.add_argument('--draw-full', action='store_true', help='Export the entire circuit as QPY (large)')
    p.add_argument('--tile', type=int, default=4, help='Tile to display, numbered from 1')
    p.add_argument('--atlas', action='store_true', help='Open complete continuous circuit in browser without IBM access')
    a=p.parse_args()
    if not (1<=a.bits<=256 and a.batch>0 and len(a.message.encode())+9<=55): p.error('invalid difficulty, batch or message length')
    if a.atlas:
        show_full_circuit(a.message.encode()+bytes(1),a.bits,a.add_width)
        if not (a.submit or a.diagnostic or a.build_only or a.draw or a.draw_full or a.physical_build): return
    if a.tile < 1: p.error('--tile must be positive')
    if a.diagnostic and (a.draw or a.draw_full): p.error('Drawing requires circuit construction; use --build-only instead of --diagnostic')
    prefix=a.message.encode()+bytes(1)
    if not (1<=a.bits<=256 and a.batch>0 and len(prefix)+8<=55): p.error('invalid difficulty, batch or message length')
    target=1<<(256-a.bits)
    print(f'batch={a.batch:,} difficulty={a.bits} target={target:064x}',flush=True)
    def report(rows):
        wins=verified=errors=count=0
        with open(a.output,'w',newline='') as f:
            w=csv.writer(f); w.writerow(['shot','nonce','hash','valid','audit_match'])
            for i,n,h,v in rows:
                count+=1; match=None
                if a.audit:
                    import hashlib
                    expected=hashlib.sha256(prefix+n.to_bytes(8,'big')).hexdigest()
                    match=(h==expected and v==int(int(expected,16)<target))
                    errors+=not match; verified+=bool(match and v)
                wins+=v
                if a.all or v or match is False: w.writerow([i,n,h,v,match])
                if v: print(f'nonce={n} hash={h} valid={v} audit={match}',flush=True)
                if count%10000==0: print(f'processed={count:,} wins={wins:,}',flush=True)
        print(f'completed={count:,} measured_wins={wins:,} verified_wins={verified:,} audit_errors={errors:,} output={a.output}')
    if a.diagnostic:
        rng=random.Random(a.seed)
        def rows():
            for i in range(a.batch):
                n=rng.getrandbits(64); E=Engine('basis',0,0); E.add_width=a.add_width
                d=hash_prefix(E,prefix+bytes(8),256,word(n&0xffffffff)+word(n>>32))
                yield i,n,format(int(''.join(map(str,d)),2),'064x'),E.target(d,a.bits)
        report(rows()); return
    E=Dynamic(a.add_width,0,0)
    E.draw_tile=a.tile if a.draw else None
    refs=[]
    for size in (25,25,14):
        refs.extend(E.run({},[('h',i) for i in range(size)],list(range(size))))
    digest=hash_prefix(E,prefix+bytes(8),256,refs)
    valid=E.target(digest,a.bits)
    E.export('nonce',refs); E.export('digest',list(reversed(digest))); E.export('valid',[valid])
    qc=E.qc
    print(f'qubits={qc.num_qubits} classical_bits={qc.num_clbits} tiles={E.calls} instructions={len(qc.data)}',flush=True)
    print(f'planned tile executions={E.calls*a.batch:,}; raw classical result lower bound={qc.num_clbits*a.batch/8/1e9:.3f} GB',flush=True)
    if a.draw:
        if not hasattr(E,'preview'): p.error(f'--tile must be between 1 and {E.calls}')
        diagram=str(E.preview.draw(output='text', fold=120, idle_wires=False))
        print(f'\nActual circuit tile {a.tile}:\n{diagram}',flush=True)
        with open('sha256_tile.txt','w',encoding='utf-8') as f: f.write(diagram+'\n')
        try:
            import matplotlib.pyplot as plt
            fig=E.preview.draw(output='mpl',idle_wires=False,fold=30)
            fig.savefig('sha256_tile.png',dpi=160,bbox_inches='tight')
            print('Saved sha256_tile.png and sha256_tile.txt',flush=True)
            plt.show()
            plt.close(fig)
        except ImportError as exc:
            print(f'Graphical drawing unavailable: {exc}. Text diagram saved.',flush=True)
    if a.draw_full:
        from qiskit import qpy
        with open('sha256_full.qpy','wb') as f: qpy.dump(qc,f)
        print('Saved complete circuit to sha256_full.qpy',flush=True)
    if a.build_only or not (a.submit or a.physical_build): return
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    service=QiskitRuntimeService(**({'instance':a.instance} if a.instance else {}))
    backend=service.backend(a.device) if a.device else service.least_busy(operational=True,simulator=False,min_num_qubits=25)
    selected=physical_layout(backend,a.physical_qubits)
    print(f'Fixed physical qubits: {selected}',flush=True)
    isa=transpile_fixed(qc,backend,selected)
    active=verify_footprint(isa,selected)
    print(f'Physical footprint verified: {sorted(active)}; instructions={len(isa.data)}',flush=True)
    from qiskit import qpy
    with open('sha256_physical.qpy','wb') as f: qpy.dump(isa,f)
    physical_view(isa,selected)
    if a.physical_build or not a.submit: return
    job=SamplerV2(mode=backend).run([isa],shots=a.batch)
    print('Job ID:',job.job_id(),flush=True)
    r=job.result()[0].data
    report((i,int(n,2),format(int(h,2),'064x'),int(v,2)) for i,(n,h,v) in enumerate(zip(r.nonce.get_bitstrings(),r.digest.get_bitstrings(),r.valid.get_bitstrings())))
if __name__=='__main__': main()
