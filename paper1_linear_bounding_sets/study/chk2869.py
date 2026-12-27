import numpy as np, esearch as es, time
from acmodel import ACCase
from study import setup
R=4
c=ACCase(1.0,name="case2869pegase"); m=es.build(c,True); d=setup("case2869pegase")
ok=~d["island"]; K,J=d["K"][ok],d["J"][ok]
cG=es.coupling(m,K,J)
ssn=np.sqrt(m["sn"][K]**2+m["sn"][J]**2); fac=cG/(1-cG); w=fac*ssn
sel=np.where(w<1e-6)[0]; print('pairs with fac*ssn<1e-6:',len(sel),flush=True)
X,v_=es.pair_solve(m,K[sel],J[sel]); Ks,Js=K[sel],J[sel]
found=0
for i in range(len(m["V0"])):
    P=m["PsiU"][i]
    v=np.einsum('ns,ns->n',P[Ks],X[:,:R])+np.einsum('ns,ns->n',P[Js],X[:,R:])
    inter=v-m["single"][i,Ks]-m["single"][i,Js]
    bnd=np.sqrt(m["gn"][i,Ks]**2+m["gn"][i,Js]**2)*w[sel]
    bad=np.where(np.abs(inter)>bnd*(1+1e-9)+1e-13)[0]
    for b in bad:
        found+=1; n=sel[b]
        print('bus',i,'pair',K[n],J[n],'inter',inter[b],'bound',bnd[b],'c',cG[n],'pair value',v[b],'singles',m["single"][i,K[n]],m["single"][i,J[n]],flush=True)
print('found',found)
