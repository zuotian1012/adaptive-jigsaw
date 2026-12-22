"""Single worker, sequential, CPU. Measures actual review code without network, disk or frontend."""
from solve20 import *
from measure20 import location
from undo20 import undo
def main():
 demo=features(PARTS['dev'][0])
 undo(demo['k'],reason.relative_costs(learned(demo)))
 sub=list(TEST)
 import random;random.Random(41017).shuffle(sub)
 buf=[]
 for i,r in enumerate(sub):
  orig=read(location('test')/(key(r)+'.json'));z=features(r)
  t=time.perf_counter()
  quick=initial(z)
  part=(time.perf_counter()-t)*1000
  b=quick[2]
  assert np.array_equal(b,board(orig,'fast')),key(r)
  elapsed=0.
  if orig['diag']['trigger']:
   # A stand-alone deployment call, including fresh computation of the initial search.
   t=time.perf_counter()
   a,tr=decode(z,'joint_undo')
   elapsed=(time.perf_counter()-t)*1000
   ext=read(OUT/'undo/test'/(key(r)+'.json'))['boards']['joint_undo']
   assert np.array_equal(a,ext),key(r)
  buf.append(dict(id=key(r),grid=r['grid'],initial_ms=round(part,5),full_including_initial_ms=round(elapsed,5)))
  if i%250==0:print(i,flush=True)
 writecsv(OUT/'profile.csv',buf)
 print('verified',len(buf))
if __name__=='__main__':main()

