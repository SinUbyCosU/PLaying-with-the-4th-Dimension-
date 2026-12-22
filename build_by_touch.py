"""Build a wireframe in an unknown-dimensional Euclidean world.

Run with Python 3 and numpy, scikit-learn, threadpoolctl installed.
    python build_by_touch.py
Writes construction.json in the current directory. No neural weights or
4D examples are downloaded. Training, exploration, construction and external
checks run locally. All lengths are in arbitrary units.
"""
from itertools import combinations, product
from collections import deque
import json
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

MOTORS = 8
THRESHOLD = .04      # cutoff for squared movement per unit command
NOISE = .004          # standard deviation of the single distance sensor
EXPLORE = 3000
SEED = 41

class World:
    """A resettable hand. Only read() is exposed to the builder."""
    def __init__(self, dim, rng, lock=False):
        axes = np.linalg.qr(rng.normal(size=(MOTORS, MOTORS)))[0].T[:dim]
        self.map = rng.uniform(.65, 1.5, dim)[:,None] * axes
        if lock:
            self.map[-1] = 0
        self.rng = rng

    def read(self, commands):
        # Physical endpoint from home, with an anonymous motor interface.
        r = np.linalg.norm(np.asarray(commands) @ self.map.T, axis=-1)
        return np.maximum(0, r + self.rng.normal(0, NOISE, r.shape))

def explore(read, rng):
    """Fit r(u)^2 = u^T G u from random commands. Neither d nor G is provided."""
    u = rng.normal(0, .6, (EXPLORE, MOTORS))
    i,j = np.triu_indices(MOTORS)
    phi = u[:,i]*u[:,j]*np.where(i==j,1.,2.)
    coeff = np.linalg.lstsq(phi,read(u)**2,rcond=None)[0]
    G = np.zeros((MOTORS,MOTORS))
    G[i,j] = G[j,i] = coeff
    vals, vec = np.linalg.eigh(G)
    vals, vec = vals[::-1], vec[:,::-1]
    keep = vals > THRESHOLD
    # Each row is a motor command predicted to move one physical unit.
    return (vec[:,keep]/np.sqrt(vals[keep])).T, vals

def teach():
    """Imitate forward edge decisions on a square and a cube ONLY.

    The instructor supplies the two wireframes. Candidate steps are along
    positive unit directions from a corner. The model sees just two noisy
    squared lengths, before and after each candidate step, measured from home.
    """
    rng = np.random.default_rng(17)
    samples, labels = [], []
    for d in (2,3):
        corners = set(product((0,1), repeat=d))
        for p in sorted(corners):
            for move in np.eye(d, dtype=int):
                q = np.asarray(p)+move
                obs = [np.linalg.norm(p),np.linalg.norm(q)]
                samples.extend((obs+rng.normal(0,.018,(240,2)))**2)
                labels.extend([int(tuple(q) in corners)]*240)
    model = MLPClassifier(hidden_layer_sizes=(12,),activation='tanh',
                          solver='lbfgs',alpha=.2,max_iter=600,random_state=12)
    model.fit(samples,labels)
    return model

def build(read, basis, model, limit=128):
    """No dimension-specific cases, corner list, edge count or 0/1 bound.

    Each lattice address is just an integer counter for each motor primitive.
    Reaching the same address by another route creates an edge to the existing
    node. The safety cap stops faulty policies from expanding forever.
    """
    home = (0,)*len(basis)
    ids, queue = {home:0}, deque([home])
    edges, trace = [], []
    while queue:
        p = queue.popleft()
        action = np.array(p) @ basis
        measurements = np.c_[np.full(len(basis),read(action)),read(action+basis)]**2
        scores = model.predict_proba(measurements)[:,1]
        for k,score in enumerate(scores):
            q = list(p)
            q[k]+=1
            q = tuple(q)
            yes = score >= .5
            trace.append([ids[p],k,*map(float,measurements[k]),float(score)])
            if not yes:
                continue
            if q not in ids:
                if len(ids)>=limit:
                    raise RuntimeError('Expansion cap hit. Inspect the policy.')
                ids[q] = len(ids)
                queue.append(q)
            edges.append([ids[p],ids[q],k])
    return np.array(list(ids)),edges,trace

def evaluate(world, basis, addresses, edges, expected):
    """External scoring only. This has access to the hidden simulator."""
    steps = basis @ world.map.T
    points = addresses @ steps
    gram = steps @ steps.T
    expected_nodes = set(product((0,1), repeat=expected))
    actual = set(map(tuple,addresses))
    # Compare every pair, including diagonals, against a unit hypercube.
    adjacent = {tuple(sorted((i,j))) for i,j,_ in edges}
    target = {(i,j) for i,j in combinations(range(len(points)),2)
              if np.sum((addresses[i]-addresses[j])**2)==1}
    pairs = np.linalg.norm(points[:,None,:]-points[None,:,:],axis=2)
    ideal = np.linalg.norm(addresses[:,None,:]-addresses[None,:,:],axis=2)
    worst = float(abs(pairs-ideal).max())
    passed = (actual == expected_nodes and adjacent==target and
              len(edges)==len(target) and worst < .02)
    # Display in a rigidly rotated physical frame, preserving distances.
    frame = np.linalg.qr(steps.T)[0]
    shown = points @ frame
    shown *= np.where(np.diag(steps @ frame)<0,-1,1)
    shown -= shown.mean(0)
    return dict(passed=passed,points=points.tolist(),display=shown.tolist(),
                gram=gram.tolist(),worst=worst)

def run(model,dim,seed,lock=False):
    rng = np.random.default_rng(seed)
    world = World(dim,rng,lock)
    basis, spectrum = explore(world.read,rng)
    nodes,edges,trace = build(world.read,basis,model)
    result = evaluate(world,basis,nodes,edges,dim-int(lock))
    result.update(nodes=nodes.tolist(),edges=edges,trace=trace,
                  spectrum=spectrum.tolist(),basis=basis.tolist())
    return result

def main():
    with threadpool_limits(limits=1):
        model = teach()
        data = {}
        for key,dim,lock in [('square',2,False), ('cube',3,False),
                             ('open',4,False), ('locked',4,True)]:
            trials = [run(model,dim,k,lock) for k in range(SEED,SEED+20)]
            r = trials[0]
            r['successes'] = sum(int(t['passed']) for t in trials)
            data[key] = r
            print(f"{key:8} | {len(r['basis'])} directions | {len(r['nodes'])} vertices "
                  f"| {len(r['edges'])} edges | max distance error {r['worst']:.5f}"
                  f" | {r['successes']}/{len(trials)} passed")
        Path('construction.json').write_text(json.dumps(data,indent=2))
        assert all(r['successes']==20 for r in data.values()), 'See test counts above.'
if __name__=='__main__':
    main()
