"""Shared look for the profile art: molten palettes, ink bands, misprint fringes and glow."""
import numpy as np
from PIL import Image

T = 2 * np.pi


def ss(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)


def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)


def noise(x,y,seed,f):
    r=np.random.default_rng(seed); z=0
    for i in range(6):
        a=r.uniform(0,T); q=f*r.uniform(.6,1.4); z=z+np.sin(q*(x*np.cos(a)+y*np.sin(a))+r.uniform(0,T))
    return z/3.4


def pal(st):
    P=np.array([s[0] for s in st]); C=np.array([[int(s[1][i:i+2],16)/255 for i in (0,2,4)] for s in st])
    return lambda v: np.stack([np.interp(v,P,C[:,i]) for i in range(3)],-1)


HOT=pal([(0,"d3122f"),(.02,"ff3a1f"),(.05,"ff8a1c"),(.085,"ffc23a"),(.125,"ff6a5a"),(.17,"ff45b8"),(.25,"ff6be6"),(.33,"a04df5"),(.42,"2b7fe0"),(.55,"0f7f8c")])
COLD=pal([(0,"3a1fd6"),(.02,"3d5bff"),(.05,"1fb6ff"),(.085,"4ff5e0"),(.125,"5a9bff"),(.17,"8a5bff"),(.25,"e04df5"),(.33,"ff4f9a"),(.42,"ff7a3a"),(.55,"ffb52e")])


def g(x,y,a,b,w): return np.exp(-((x-a)**2+(y-b)**2)/w**2)


def render(W,H,field,t=0,S=2,freq=25,off=.0036,cs=1.,rgba=True,co=0.,wd=.235):
    w,h=W*S,H*S; m=20; y,x=np.mgrid[-m:h+m,-m:w+m].astype(np.float32); x/=w; y/=w
    r=field(x,y,t); dep,f,mix=r[:3]; ind=r[3] if len(r)>3 else dep; fc,dc=(r[4],r[5]) if len(r)>4 else (f,dep); px=1/w
    gm=np.hypot(*np.gradient(f*freq))+1e-6; ph=f*freq-2*t
    tri=np.abs((ph%1)-.5)*2; wid=np.clip(wd+.10*noise(x,y,8,9),.12,.5)*2*ss(.038,.095,ind)
    ink=np.clip((tri-1+wid)/(2*gm)+.5,0,1)*ss(.03,.07,wid)
    k=max(1,int(off*w)); sh=lambda a,i,j: np.roll(np.roll(a,i,1),j,0); fr=ss(.05,.3,wid)
    red=(sh(ink,k,k//2)*fr)[...,None]; cy=(sh(ink,-k,-k//2)*fr)[...,None]*(1-red)
    v=np.clip((fc*.45+dc*.55)*cs+co+.02*noise(x,y,9,6)*ss(.03,.1,dep),0,1); M=mix[...,None]
    col=COLD(v)*(1-M)+HOT(v)*M
    gl=(np.exp(-(((ph+.22)%1-.5)/.05)**2)*ss(.25,.7,noise(x,y,10,14))*ss(.07,.13,ind)*.8)[...,None]
    col=col+(np.array([1,.93,.97])-col)*gl
    col=col+(np.array([.96,.05,.12])-col)*red; col=col+(np.array([.25,.78,1.])-col)*cy; col=col+(np.array([.035,.02,.05])-col)*ink[...,None]
    body=np.clip(dep/(1.6*px)+.5,0,1)
    halo=np.exp(-np.clip(-dep,0,None)/.022)*.38; hc=np.array([.25,.35,1.])*(1-M)+np.array([1.,.25,.12])*M
    A=body+halo*(1-body); rgb=(col*body[...,None]+hc*(halo*(1-body))[...,None])
    pm=np.concatenate([rgb,A[...,None]],-1)[m:-m,m:-m].reshape(H,S,W,S,4).mean((1,3))
    al=pm[...,3:]; out=np.concatenate([np.where(al>.004,pm[...,:3]/np.maximum(al,1e-4),0),np.where(al>.012,al,0)],-1)
    im=Image.fromarray((np.clip(out,0,1)*255+.5).astype(np.uint8),"RGBA")
    return im if rgba else im.convert("RGB")


def save_loop(frames, path, ms, quality, alpha_quality):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, quality=quality, alpha_quality=alpha_quality, method=4, background=(0, 0, 0, 0))
