"""Draws the project artworks. Usage: projects.py <output folder>"""
import sys
from multiprocessing import Pool

import numpy as np

from material import T, noise, render, save_loop, smin, ss


def arena(x,y,t):
    X=x+.012*noise(x,y,1,9); Y=y+.012*noise(x,y,2,9)
    u=X-.5; v=(Y-.36)*1.75; r=np.hypot(u,v); a=np.arctan2(v,u); q=ss(.03,.16,r)
    edge=.415+.012*np.sin(5*a+T*t)*q+.008*np.sin(9*a-T*t)*q
    disc=(r-edge)*.75
    tw=r*5+.35*np.sin(T*t)
    side=np.cos(a+tw*.55)*r                                   # two currents swirl into each other
    base=-disc
    f=base*.95+.050*np.sin(2*a+7*r+.4*np.sin(T*t))*q*ss(.0,.10,base)
    d=disc
    for k in range(3):
        for sgn in (-1,1):
            ph=.9*np.sin(T*(t+k/3)); ang=(0 if sgn>0 else np.pi)+(k-1)*.52+.10*ph
            rr=.475-.012*k%2+.018*np.cos(T*(t+k/3)); cx=.5+rr*np.cos(ang)*.93; cy=.36+rr*np.sin(ang)/1.45-.02
            d=smin(d,np.hypot(x-cx,y-cy)-.020,.030)
    return -d,f,ss(-.09,.09,side+.02*noise(x,y,22,6)),base


_w=np.random.default_rng(144)
def waves(n,f):
    d=_w.normal(size=(n,3)); d/=np.linalg.norm(d,axis=1,keepdims=True); return d*(f*_w.uniform(.7,1.3,(n,1))),_w.uniform(0,T,n)
LO,MI,HI=waves(8,4.3),waves(9,8.),waves(9,15.)
def n3(P,W): return sum(np.sin(P[0]*k[0]+P[1]*k[1]+P[2]*k[2]+p) for k,p in zip(*W))/np.sqrt(len(W[1])/2)
def lakes(x,y,t):
    RR=.272; u=(x-.5)/RR; v=(y-.33)/RR; r=np.hypot(u,v); z=np.sqrt(np.clip(1-r**2,1e-4,1))
    th=T*t; tl=.38; v2=v*np.cos(tl)-u*np.sin(tl); u2=u*np.cos(tl)+v*np.sin(tl)       # tilted axis
    P=(u2*np.cos(th)+z*np.sin(th),v2,-u2*np.sin(th)+z*np.cos(th))                    # one full turn per loop
    big=n3(P,LO); ter=big+.55*n3(P,MI)+.22*n3(P,HI)
    dep=(1-r)*RR*.9
    lake=-(ter+.80)                                                                 # above 0 is water
    wet=ss(-.03,.05,lake)
    f=dep*.75+.105*(ter+.95)
    fc=np.where(lake>0,.085+.05*np.clip(lake,0,1),f)
    land=np.clip(-lake-.02,0,1)*.42
    return dep,f,ss(.0,.10,-lake)*ss(1.012,.996,r),np.minimum(dep,land),fc,np.where(lake>0,np.minimum(dep*1.4,.05+.03*np.clip(lake,0,1)),dep)


PIECES = {"arena": (arena, 60, 100), "lakes": (lakes, 96, 125)}  # field, frames, milliseconds per frame


def frame(job):
    name, i = job
    field, count, _ = PIECES[name]
    return render(640, 422, field, i / count, freq=20, off=.0050)


if __name__ == "__main__":
    with Pool() as pool:
        for name, (_, count, ms) in PIECES.items():
            save_loop(pool.map(frame, [(name, i) for i in range(count)]), f"{sys.argv[1]}/{name}.webp", ms, 48, 80)
