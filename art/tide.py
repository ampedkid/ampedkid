"""Draws the main artwork and the avatar. Usage: tide.py <output folder>"""
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

from material import T, g, noise, render, save_loop, smin, ss

FRAMES = 72


def page(x,y,t):
    s=np.sin(T*t); c=np.cos(T*t); s2=np.sin(T*t+1.7)
    X=x+.030*noise(x,y,1,9); Y=y+.030*noise(x,y,2,9)
    ce=.13+.50*np.exp(-((X-.06-.008*s)/.25)**2)+.13*np.exp(-((X-.52+.008*c)/.13)**2)-.03*np.exp(-((X-.74)/.10)**2)+.07*np.exp(-((X-1.02)/.10)**2)+.007*np.sin(7*X-T*t)
    fl=1.10-.56*np.exp(-((X-.97+.008*c)/.27)**2)-.13*np.exp(-((X-.42-.008*s)/.14)**2)-.05*np.exp(-((X-.02)/.10)**2)+.007*np.sin(8*X+T*t)
    dx=np.gradient(x,axis=1)
    df=(fl-Y)/np.sqrt(1+.75*(np.gradient(fl,axis=1)/dx)**2); dc=(Y-ce)/np.sqrt(1+.75*(np.gradient(ce,axis=1)/dx)**2)
    d=smin(df,dc,.05)
    base=-d
    d=smin(d,np.hypot((X-.735-.010*s)*.92,Y-.335-.012*c)-.064,.07)
    d=smin(d,np.hypot(X-.235-.008*c,(Y-.885+.012*s2)*.94)-.060,.06)
    d=smin(d,np.hypot(X-.470-.012*s2,Y-.560-.016*s)-.034,.05)
    q=t; yd=-.02+1.27*(.35*q+.65*q*q); d=smin(d,np.hypot(X-.555,(Y-yd)*.88)-.024,.06)
    dep=-d; f=dep
    for A,B,h,w in ((.07,.30,.17,.14),(.24,.10,.13,.12),(.50,.06,.10,.10),(.94,.88,.17,.14),(.74,1.10,.14,.12),(.42,1.20,.10,.11),(.90,.03,.08,.09),(.06,1.23,.09,.09)):
        f=f+h*g(X,Y,A,B,w)
    f=f+.040*noise(x,y,5,15)*ss(.05,.20,dep)
    mix=ss(.38,.82,y+.07*noise(x,y,22,5)+.42*(x-.5))
    lo=1.285+.022*np.sin(7*X+1.0+T*t)+.016*np.sin(15*X+.4-T*t)+.010*np.sin(27*X+T*t)
    e=lo-Y; rim=smin(dep,e*2.6,.05)
    return np.minimum(dep,e),f,mix,np.minimum(base,e*1.5),np.minimum(f,rim*1.1),rim


def avatar(x,y,t):
    X=x+.055*noise(x,y,12,8); Y=y+.055*noise(x,y,13,8)
    u=X-.5; v=Y-.5; r2=u*u+v*v; r=np.sqrt(r2+.0009)
    f=.63-.86*np.sqrt((u*.92+v*.30)**2+(v*1.12-u*.26)**2+.0012)+1.1*(u*v)*np.cos(6*r)+.030*noise(x,y,31,11)
    f=f+.09*g(X,Y,.22,.30,.13)-.07*g(X,Y,.78,.27,.12)+.10*g(X,Y,.77,.74,.13)-.07*g(X,Y,.25,.78,.12)
    mix=ss(.34,.66,.5+.75*v+.55*u+.08*noise(x,y,22,7))
    return np.clip(f,.1,2),f,mix


def frame(i):
    return render(1000, 1370, page, i / FRAMES)


if __name__ == "__main__":
    out = sys.argv[1]
    with Pool() as pool:
        frames = pool.map(frame, range(FRAMES), chunksize=1)
    frames[0].save(f"{out}/tide-still.png", optimize=True)
    save_loop([f.resize((800, 1096), Image.LANCZOS) for f in frames], f"{out}/tide.webp", 83, 40, 80)
    render(1000, 1000, avatar, freq=17, off=.0055, cs=1.05, co=-.17, rgba=False, wd=.20).save(f"{out}/avatar.png")
