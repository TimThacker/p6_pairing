import numpy as np, json, esearch as es
from acmodel import ACCase
from study import setup
name="case_ACTIVSg2000.m"
c=ACCase(1.0,name=name); m=es.build(c,True); d=setup(name)
ok=~d["island"]; K,J=d["K"][ok],d["J"][ok]
bad=[]
for a in range(0,len(K),200000):
    _,v=es.pair_solve(m,K[a:a+200000],J[a:a+200000]); bad+=list(np.where(~v)[0]+a)
cg=es.coupling(m,K[bad],J[bad])
out=[]
for n,g in zip(bad,cg):
    k,j=int(K[n]),int(J[n]); Y,_,_=c.ybus((k,j)); x,conv,it=c.newton(Y,c.x_of(c.V0).copy())
    out.append((k,j,int(c.f[k])+1,int(c.t[k])+1,int(c.f[j])+1,int(c.t[j])+1,float(g),bool(conv)))
    print(out[-1],flush=True)
json.dump(out,open("coll2000.json","w"))
