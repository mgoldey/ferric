import sys, time, numpy as np
import dualcert as dc, systems as S, opt
name=sys.argv[1]; x=float(sys.argv[2])
s=S.system(name,x); prob=S.problem(s)
t=time.time()
YQ,YG,b,h=opt.maximize(prob, trace=lambda r: print("  mu %.0e bound %.9f nit %d t=%.1f"%(r[0],r[1],r[2],time.time()-t)))
print(name,x,"E_FCI",s["e_fci"],"opt bound",b,"gap mEh",1e3*(s["e_fci"]-b),"viol",b-s["e_fci"])
