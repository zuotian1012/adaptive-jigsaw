from study import rows,save,out,ref,em,key,read
import numpy as np
r=rows(out/'rotation.csv')
a=rows(out/'cross.csv')
assert len(r)==2176 and len(a)==2720
ids={key(x) for x in rows(out/'five.csv')}
def check(b):
    assert len(b)==544 and {key(x) for x in b}==ids
rot=[]
for m in ['upright','blind','search','aug']:
    b=[x for x in r if x['mode']==m]
    check(b)
    for g in ['all','4','8','16']:
        t=[x for x in b if g=='all' or x['grid']==g]
        n=np.array([int(x['grid'])**2 for x in t])
        y=np.array([int(x['joint']) for x in t])
        rot.append(dict(mode=m,grid=g,n=len(t),complete=sum(int(x['complete']) for x in t),exact=sum(y==n),EM=round(100*(y==n).mean(),2),joint_PA=round(100*(y/n).mean(),2)))
save('rotation_summary.csv',rot)
e=[];pol=[]
for m in read(out.parent/'weights/separated/manifest.json'):
    b=[x for x in a if x['model']==m]
    check(b)
    def score(x,h):return int(int(x[h])==int(x['grid'])**2)
    for h in ['fast','search','strip','strip_search']+(['color','cnn','fixed','sum','mlp','transformer'] if m=='100%' else []):
        y=sum(score(x,h) for x in b)
        e.append(dict(model=m,method=h,exact=y,EM=round(y*100/544,2)))
    pool=[x for x in b if int(x['trigger'])]
    base=sum(score(x,'fast') for x in b)
    diff=lambda x:score(x,'search')-score(x,'fast')
    for q in [15,30,60,len(pool)]:
        z=dict(model=m,quota=q,pool=len(pool),fast=base,random=round(base+q*sum(map(diff,pool))/len(pool),2))
        for h in ['rule','risk','benefit','hybrid']:
            def order(x):
                valid=int(x['valid'])
                if h=='rule':return valid,-int(x['conflicts'])
                if h=='hybrid':return valid,-float(x['conflicts'] if valid else x['benefit'])
                return 0,-float(x[h])
            z[h]=base+sum(map(diff,sorted(pool,key=order)[:q]))
        pol.append(z)
save('cross_summary.csv',e);save('transfer.csv',pol)
t=read(out/'trace.json')
board=[-1]*t['grid']**2
for op,i,u in t['events']:
    assert board[i]==(-1 if op==1 else u)
    board[i]=u if op==1 else -1
assert board==sum(t['board'],[])
print('verified',t['source'],t['stats'])
b=rows(ref/'test_final.csv')
print('E3',[(h,sum(em(x,h) for x in b)) for h in ['mix_quick','mix_L1B0S0','mix_L0B1S0','mix_L1B1S0','mix_L1B1S1','mix_noundo','mix_undo']])
c=rows(ref.parent/'intervention/trials.csv')
print('E4',[(h,sum(int(x['exact']) for x in c if x['group']=='nearest' and x['method']==h)) for h in ['north','east','south','west','gate4','agree4']])
