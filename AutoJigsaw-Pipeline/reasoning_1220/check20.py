"""Exercise production mix_undo on the triggered population and check decision invariants."""
from solve20 import *
from measure20 import location
def run(shard,count):
 tab=rows(OUT/'test_final.csv')
 assert len(tab)==len(TEST)==1500
 records=[]
 for v in tab[shard::count]:
  if int(v['trigger'])==0:
   assert v['fast']==v['mix_undo']==v['joint_undo']
   continue
  f=key(v)+'.json';z=features(v)
  pred=read(OUT/'undo/test'/f)
  b,tr=decode(z,'mix_undo')
  assert np.array_equal(b,pred['boards']['mix_undo']),f
  assert b is None or legal(b,z['kt'])
  h=0 if b is None else int((b==truth({'grid':int(v['grid']),'source':v['source']})).sum())
  assert h==int(v['mix_undo'])
  records.append(key(v))
 save(OUT/('check_'+str(shard)+'.json'),dict(verified=records,n=len(records),shards=count))
 print(len(records),'verified')
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))

