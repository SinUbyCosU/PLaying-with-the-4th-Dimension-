"""A small neuroevolution experiment in 4D statics. Requires Python 3.10+ and NumPy.
Run python perch_4d.py to write perch_run.json. All quantities are dimensionless.

A rigid payload is carried by axial springs fixed to an ideal floor. Infinitesimal
motions only. No limits on tension, compression or floor reactions. No bending,
buckling, collisions, fatigue or human anatomy. This is not a construction plan.
The learned generator proposes rods. Mechanics and the loss are hand specified.
"""
import json
from pathlib import Path
from itertools import combinations
import numpy as np

SEED, GENERATIONS, POPULATION = 371, 320, 120
VOLUME = 16.0
PLANES = list(combinations(range(4),2))
# x, y (up), z, w. These are possible contact points on the payload.
# The first two are on opposite sides in w at identical x,y,z.
PADS = np.array([[0,1.48,0,-.67],[0,1.48,0,.67],
                 [-.73,1.52,-.15,-.18],[.67,1.44,-.28,.17],
                 [.19,1.60,.65,-.19],[-.14,1.54,-.60,.08],
                 [-.41,1.57,.36,.41],[.46,1.53,.33,-.46]])
CENTER = np.array([0.,1.76,0.,0.])
SLOTS = np.repeat(np.arange(len(PADS)),4)
N = len(SLOTS)
TOP = PADS[SLOTS]
HIDDEN = 16
# Independent normalized inputs distinguish candidate struts at the same pad.
features = np.c_[TOP-CENTER,np.random.default_rng(222).normal(size=(N,5)),np.ones(N)]
FIRST = features.shape[1]*HIDDEN
SIZE = FIRST+(HIDDEN+1)*5

def wrench(r, f):
    """Generalized forces do work on translations and the six rotations."""
    torque = np.stack([r[...,i]*f[...,j]-r[...,j]*f[...,i] for i,j in PLANES],axis=-1)
    return np.concatenate((f,torque),axis=-1)

def loads(seed,count):
    rng=np.random.default_rng(seed)
    r=rng.uniform(-.34,.34,(count,4))
    r[:,1]=rng.uniform(.12,.55,count)
    f=rng.normal(size=(count,4))
    f[:,1]=0
    f *= rng.uniform(.10,.49,(count,1))/np.linalg.norm(f,axis=1,keepdims=True)
    f[:,1]=-1
    return wrench(r,f)

def generator(params):
    """Batched tanh network. Outputs x,z,w for a foot, gate and area logit."""
    b=len(params)
    hidden=np.tanh(features @ params[:,:FIRST].reshape(b,-1,HIDDEN))
    final=params[:,FIRST:].reshape(b,HIDDEN+1,5)
    out=hidden@final[:,:-1]+final[:,-1:]
    feet=np.zeros((b,N,4))
    feet[:,:,[0,2,3]]=TOP[:,[0,2,3]]+1.42*np.tanh(out[:,:,:3])
    area=(out[:,:,3]>-.55)*np.exp(np.clip(.55*out[:,:,4],-3,3))
    return feet,area

def mechanics(feet,raw,top=TOP):
    """Axial extension delta = J q. Spring stiffness K = J^T diag(A/L) J."""
    diff=top-feet
    length=np.linalg.norm(diff,axis=-1)
    area=raw*(VOLUME/np.maximum((raw*length).sum(1,keepdims=True),1e-12))
    J=wrench(top-CENTER,diff/length[...,None])
    K=J.transpose(0,2,1)@((area/length)[...,None]*J)
    return K,area,J,length

def evaluate(feet,raw,F):
    K,area,_,_=mechanics(feet,raw)
    # A tiny diagonal allows finite training scores for singular proposals.
    q=np.linalg.solve(K+1e-8*np.eye(10),np.broadcast_to(F.T,(len(K),10,len(F))))
    compliance=(q*F.T).sum(1)
    count=(area>0).sum(1)
    loss=.65*compliance.mean(1)+.35*compliance.max(1)+.006*count
    return loss

def describe(params,iteration,F,score):
    feet,raw=generator(params[None])
    K,A,J,L=mechanics(feet,raw)
    mask=A[0]>0
    # Selected candidates must also be stable without numerical regularization.
    assert np.linalg.eigvalsh(K[0]).min()>1e-6
    q=np.linalg.solve(K[0],F.T)
    c=(F.T*q).sum(0)
    return dict(iteration=int(iteration),score=float(score),mean=float(c.mean()),
                pad=SLOTS[mask].tolist(),foot=feet[0,mask].tolist(),
                area=A[0,mask].tolist(),length=L[0,mask].tolist())

def search():
    """Elitist evolution strategy. Optimize the weights for this one payload."""
    rng=np.random.default_rng(SEED)
    F=loads(15,64)
    parents=rng.normal(0,.33,(POPULATION,SIZE))
    history=[]
    for g in range(GENERATIONS+1):
        if g:
            base=parents[rng.integers(0,len(parents),POPULATION)]
            sigma=np.exp(rng.uniform(np.log(.012),np.log(.22),(POPULATION,1)))
            sigma*=.12+.88*(1-g/GENERATIONS)
            population=base+sigma*rng.normal(size=base.shape)
            population[:len(parents)]=parents
        else:
            population=parents
        scores=evaluate(*generator(population),F)
        top=np.argsort(scores)[:10]
        parents=population[top]
        if g in (0,1,2,5,10) or g%20==0 or g==GENERATIONS:
            history.append(describe(parents[0],g,F,scores[top[0]]))
    return parents[0],history

def validate(params,baseline_n=1000):
    """No weight updates or selection use the held-out load cases."""
    F=loads(9982,512)
    feet,raw=generator(params[None])
    K,A,J,L=mechanics(feet,raw)
    K=K[0]
    n=int((A>0).sum())
    q=np.linalg.solve(K,F.T)
    energy=(F.T*q).sum(0)
    assert np.max(abs(K@q-F.T))<1e-9
    assert abs((A*L).sum()-VOLUME)<1e-9
    assert np.linalg.matrix_rank(K)==10
    # Independent check with identical pad allocation, number of supports,
    # volume and relative areas. Change only the horizontal anchor locations.
    rng=np.random.default_rng(9201)
    tests=[]
    for _ in range(baseline_n//50):
        other=np.zeros((50,N,4))
        other[:,:,[0,2,3]]=TOP[:,[0,2,3]]+rng.uniform(-1.42,1.42,(50,N,3))
        kk=mechanics(other,np.broadcast_to(raw,(50,N)))[0]
        qq=np.linalg.solve(kk,np.broadcast_to(F.T,(50,10,len(F))))
        tests.extend((F.T*qq).sum(1).mean(1).tolist())
    # Collapse the entire rig into w=0 while retaining all ten 4D load modes.
    flat_top=TOP.copy()
    flat_top[:,3]=0
    flat_feet=feet.copy()
    flat_feet[:,:,3]=0
    flat=mechanics(flat_feet,raw,flat_top)[0][0]
    # Three illustrative unit loads. Two have identical 3D projections.
    f=np.array([[0.,-1,0,0],[0.,-1,0,0],[0.,-1,0,0]])
    r=np.array([[0.,0,0,0],[0.,0,0,.38],[0.,0,0,-.38]])
    F3=wrench(r,f)
    q3=np.linalg.solve(K,F3.T)
    force=(A[0]/L[0])[:,None]*(J[0]@q3)
    assert np.max(abs(J[0].T@force-F3.T))<1e-9
    assert np.max(abs(force[:,1]-force[:,2]))>.01
    return dict(count=n,modes=int(np.linalg.matrix_rank(K)),
                flatModes=int(np.linalg.matrix_rank(flat)),mean=float(energy.mean()),
                p95=float(np.quantile(energy,.95)),medianRandom=float(np.median(tests)),
                fractionBetter=float((energy.mean()<np.array(tests)).mean()),
                forces=force[A[0]>0].T.tolist(),residual=float(abs(K@q-F.T).max()))

def main():
    weights,history=search()
    test=validate(weights)
    report=dict(seed=SEED,center=CENTER.tolist(),pads=PADS.tolist(),volume=VOLUME,
                history=history,test=test,weights=weights.tolist())
    Path('perch_run.json').write_text(json.dumps(report,indent=2))
    print('First and last training scores:',history[0]['score'],history[-1]['score'])
    print({k:v for k,v in test.items() if k!='forces'})
    print('Mean compliance reduction vs median control:',
          round(100*(1-test['mean']/test['medianRandom']),2),'%')
    print('Used contact pads:',history[-1]['pad'])
if __name__=='__main__':
    main()
