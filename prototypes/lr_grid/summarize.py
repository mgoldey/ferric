import collections, re, sys
rows=collections.defaultdict(dict)
for l in open(sys.argv[1]):
    m=re.search(r'(\S+) nl=\s*(\S+) H=\s*(\S+) x0=(\S+)\s+r=(\S+)\s+(?:SCF )?dE=\s*(\S+) uEh frac=(\S+)',l)
    if not m: continue
    rows[m.group(2,3,4,5)][m.group(1)]=(float(m.group(6)),float(m.group(7)))
for k,v in rows.items():
    print(' '.join(k), ' | '.join(f"{n}:{e:.3f}@{f:.2f}" for n,(e,f) in v.items()), ' max=%.3f'%max(e for e,f in v.values()))
