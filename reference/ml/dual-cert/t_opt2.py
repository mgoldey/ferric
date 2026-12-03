import sys, time, numpy as np
import dualcert as dc, systems as S, opt
s=S.system("H4",1.0); prob=S.problem(s)
t=time.time()
YQ,YG,b,h=opt.maximize(prob, mus=(1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6), maxiter=3000, trace=lambda r: print("  mu %.0e bound %.9f nit %d t=%.1f"%(r[0],r[1],r[2],time.time()-t)))
print("ref E_DQG -2.168602649")
