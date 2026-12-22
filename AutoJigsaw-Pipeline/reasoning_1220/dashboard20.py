"""Static, offline, numeric visualizations only. Frozen board -> compare with answer at evaluation time."""
from data20 import *
from collections import Counter
from measure20 import metrics,ci
def make():
 results=rows(OUT/'test_final.csv')
 methods=['fast','gate_undo','mix_quick','mix_L1B1S1','mix_noundo','mix_undo','joint_undo']
 phase=methods+['old_replay','old_review'] if HALF else methods
 rs=[];examples=[]; remaining=[]
 for a in results:
  r={k:(a[k] if k=='source' else int(a[k])) for k in ['source','grid','n','valid','trigger']+phase}
  rs.append(r)
  if r['mix_undo']!=r['n']:remaining.append(r)
  if not r['trigger']:continue
  f=key(r)+'.json'
  p=read(OUT/'pred/test'/f)
  ext=read(OUT/'undo/test'/f)
  board=lambda k:ext['boards'][k] if k in ext['boards'] else (None if p['codes'][k]<0 else p['boards'][p['codes'][k]])
  gt=truth(r)
  boards=[]
  for k in methods:
   b=board(k)
   assert (0 if b is None else int(np.sum(gt==b)))==r[k]
   boards.append(None if b is None else np.ravel(b).tolist())
  def label():
   if r['mix_undo']==r['n'] and r['mix_noundo']<r['n']:return '回退成功'
   if r['valid'] and r['fast']<r['n'] and r['mix_undo']==r['n']:return '纠正错位'
   if r['mix_undo']!=r['n']:return '仍未全对'
   if r['fast']==r['n']:return '初拼正确'
   if r['gate_undo']==r['n']:return '原分数恢复'
   if r['mix_quick']==r['n']:return '重看恢复'
   return '组合恢复'
  examples.append(dict(id=key(r),g=r['grid'],gt=gt.ravel().tolist(),b=boards,h=[r[k] for k in methods],
                       tag=label(),undo=ext['traces']['mix'],comp=r['components'] if 'components' in r else p['diag']['components'],conf=p['diag']['conflicts']))
 if remaining:writecsv(OUT/'remaining.csv',remaining)
 blocks=[dict(g=str(g) if g else '全部',data=[metrics([r for r in rs if not g or r['grid']==g],m) for m in methods]) for g in [0,4,8,16]]
 cases=sorted(examples,key=lambda e: (e['tag']!='回退成功',e['g'],e['id']))
 print({k:v for k,v in Counter(e['tag'] for e in cases).items()})
 print([(e['id'],e['h'],e['undo']) for e in cases[:2]])
 delta={}
 for m in phase:
  if m=='mix_undo':continue
  delta[m]=dict(**metrics(rs,'mix_undo',m),**ci(rs,'mix_undo',m))
 save(OUT/'paired_mix.json',delta)
 if not HALF:return
 obj=dict(blocks=blocks,examples=cases,policy=read(OUT/'test_policy.json')['runs'])
 html=(ROOT/'view.html.template').read_text(encoding='utf-8-sig').replace('DATA_HERE',json.dumps(obj,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
 (OUT/'results.html').write_text(html,encoding='utf8')
if __name__=='__main__':make()

