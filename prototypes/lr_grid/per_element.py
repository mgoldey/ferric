"""Which atom carries the error? Vary one element's shell counts, others fixed."""
import sys, json, tempfile
import ferric
from lr_basis import FixedDensity, raw_exponents
X0, R = 0.9, 1.2
def basis(spec):
    el={}
    for z,nl in spec.items():
        sh=[]
        for l,n in enumerate(nl):
            for a in raw_exponents(X0,R,n):
                sh.append({"function_type":"gto_spherical","angular_momentum":[l],"exponents":[repr(a)],"coefficients":[["1.0"]]})
        el[str(z)]={"electron_shells":sh}
    with tempfile.NamedTemporaryFile("w",suffix=".json",delete=False) as fh: json.dump({"name":"x","elements":el},fh)
    return ferric.BasisSet.from_bse_json(fh.name)
base={1:[2,1],6:[4,3,2,1],17:[4,3,2,1],35:[4,3,2,1],9:[4,3,2,1],8:[4,3,2,1]}
for name,z in (("ch3br",35),("hcl",17),("ch3br",6),("ch3br",1)):
    fx=FixedDensity(name)
    for nl in ([4,3,2,1],[5,3,2,1],[4,4,2,1],[4,3,3,1],[4,3,2,2],[5,4,3,2],[6,5,4,3]):
        if z==1: nl=nl[:2] if nl!=[4,3,2,1] else [2,1]
        spec={k:base[k] for k in set(fx.mol.atomic_numbers())}; spec[z]=nl
        e,f=fx.err(basis(spec)); print(name,'Z',z,nl,f'{e:.3f} uEh @ {f:.3f}',flush=True)
