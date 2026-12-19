"""Render three real decision traces as an offline, self-contained classroom demo."""
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
RAW = HERE.parent/'baseline-local/data/raw/JigShape'


def example(name):
    row = json.loads((OUT/'comparison'/f'{name}.json').read_bytes())
    spec = row['spec']
    g = spec['grid']
    with Image.open(RAW/spec['split']/f'grid_{g}x{g}'/spec['source']/'layout.png') as original:
        image = np.asarray(original.convert('RGB'))
    step = (image.shape[1]-12)//g
    edge = (step-128)//2
    frames = []
    for method in ('quick','controller'):
        assert row['scores'][method]['valid']
        board = [None]*(g*g)
        rgb = np.full((128*g+2*edge,128*g+2*edge,3),240,dtype=np.uint8)
        for piece in row['predictions'][method]['pieces']:
            i,r,c = int(piece['piece_id']),piece['row'],piece['col']
            board[r*g+c] = i
            y,x = (i//g)*step,(i%g)*step
            tile = image[y+6:y+step-6,x+6:x+step-6]
            region = rgb[r*128+6:r*128+step-6,c*128+6:c*128+step-6]
            visible = (tile!=image[0,0]).any(2)
            region[visible] = tile[visible]
        stream = BytesIO()
        picture = Image.fromarray(rgb[edge:-edge,edge:-edge])
        picture.thumbnail((1100,1100),Image.Resampling.LANCZOS)
        picture.save(stream,'JPEG',quality=92)
        frames.append(dict(board=board,hits=row['scores'][method]['hits'],
                           photo='data:image/jpeg;base64,'+b64encode(stream.getvalue()).decode('ascii')))
    cells = [i for i,(a,b) in enumerate(zip(frames[0]['board'],frames[1]['board'])) if a!=b]
    assert len(cells)==2 and frames[1]['hits']==g*g==frames[0]['hits']+2
    trace = row['trace']
    assert trace['winner']=='revised'
    return dict(g=g,name=spec['source'],split='开发验证' if spec['split']=='validation' else '固定训练',
                frames=frames,cells=cells,conflicts=trace['conflicts'],costs=dict(trace['hypotheses']))


PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoJigsaw · 一次自我纠错</title><style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f1;color:#192c38;font:16px/1.65 'Microsoft YaHei',sans-serif}main{max-width:1150px;margin:auto;padding:3vh 3vw}header,nav,.metrics{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}header{border-bottom:1px solid #ccd3d0;padding-bottom:14px}strong{letter-spacing:2px}button{cursor:pointer;font:inherit;border:1px solid #b4c2be;background:#fff;color:inherit;padding:6px 16px;border-radius:6px}button[aria-pressed=true]{background:#164e49;color:white;border-color:#164e49}h1{font-size:clamp(24px,3vw,38px);margin:18px 0}article{display:grid;grid-template-columns:1.25fr 1fr;gap:4vw;align-items:start}figure{margin:0}#board{position:relative;aspect-ratio:1;border:1px solid #36474a}img{width:100%;display:block}#layer{position:absolute;inset:0;display:grid}#layer div{border:1px solid #fff3;display:grid;place-items:center}#layer span{font:bold clamp(10px,1.1vw,17px) monospace;background:#102831ba;color:white;border-radius:3px;padding:2px}#layer .hot{outline:3px solid #ffb344;outline-offset:-2px;background:#ffb34438}#layer .resolved{outline:3px solid #67e8c2;outline-offset:-2px;background:#27a9842b}#layer .hot span{background:#ffb344;color:#202831}#layer .resolved span{background:#67e8c2;color:#122725}figcaption,small,footer{font-size:13px;color:#506267}figcaption{margin-top:8px;overflow-wrap:anywhere}section nav{display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px}section button{font-size:15px;padding:7px 3px}.metrics{border-block:1px solid #c4cfca;margin-top:18px;padding:14px 0}b{display:block;font-size:25px;font-variant-numeric:tabular-nums}h2{font-size:22px;margin-bottom:6px}p{margin:8px 0 14px}#list{max-height:190px;overflow:auto;font:14px/1.8 'Microsoft YaHei',sans-serif}footer{padding-top:18px}label{display:block;margin:12px 0}input{accent-color:#164e49}@media(max-width:760px){article{display:block}section{margin-top:12px}header nav{gap:5px}button{padding:4px 10px}#layer span{font-size:10px;padding:0 1px}}
</style><main><header><strong>AUTOJIGSAW　/　认知推理</strong><nav id="sizes"></nav></header>
<h1>拼图已经填满，为什么还要再检查？</h1><article><figure><div id="board"><img alt="按预测坐标还原的拼图"><div id="layer"></div></div><figcaption></figcaption></figure>
<section><nav id="steps"></nav><div class="metrics"><div><small>正确位置 · 事后核验</small><b id="hits"></b></div><div><small>接缝总代价 ↓</small><b id="cost"></b></div></div><h2></h2><p id="text"></p><div id="list"></div><label><input type="checkbox" checked> 显示碎片编号</label><small id="note"></small></section></article>
<footer>三例均来自本机自然错题的成功修正记录，未人为调换。仅用接缝代价和形状约束作决定，标准答案仅用于事后计分。图像按预测坐标近似合成，背景同色像素可能出现细小空隙。</footer></main>
<script>const cases=__DATA__;
const $=s=>document.querySelector(s);let current=2,step=1;
function buttons(where,names,active,choose){const nav=$(where);nav.replaceChildren();names.forEach((n,i)=>{let b=document.createElement('button');b.textContent=n;b.setAttribute('aria-pressed',String(active===i));b.onclick=()=>{choose(i);render()};nav.append(b)})}
function render(){const d=cases[current],g=d.g,after=step===2,f=d.frames[+after], ids=d.cells.map(i=>d.frames[0].board[i]);
buttons('#sizes',cases.map(x=>`${x.g} × ${x.g}`),current,i=>current=i);buttons('#steps',['① 快速拼接','② 发现冲突','③ 重新判断'],step,i=>step=i);
$('img').src=f.photo;$('figcaption').textContent=`${d.split}　/　${d.name}　/　${g} × ${g}`;
$('#hits').textContent=`${f.hits} / ${g*g}`;$('#cost').textContent=(after?d.costs.revised:d.costs.initial).toFixed(2);
const layer=$('#layer');layer.replaceChildren();layer.style.gridTemplateColumns=`repeat(${g},1fr)`;layer.style.gridTemplateRows=`repeat(${g},1fr)`;
const suspect=new Set(d.conflicts.flatMap(([a,s,b,c])=>[a,b,c]));f.board.forEach((id,i)=>{let cell=document.createElement('div');if(step===1&&suspect.has(id))cell.className='hot';if(after&&d.cells.includes(i))cell.className='resolved';if($('input').checked||cell.className){let span=document.createElement('span');span.textContent=id;cell.append(span)}layer.append(cell)});
$('h2').textContent=['每块都有位置，但可能有错',`发现 ${d.conflicts.length} 处邻接冲突`,`交换 ${ids[0]} 号与 ${ids[1]} 号`][step];
$('#text').textContent=[`CNN 给出候选接缝的代价，系统优先连接相互支持的碎片。现在 ${g*g} 个位置都已填满。只在缺块时重试的策略会在这里停止。`,'分别为水平和垂直邻接寻找总代价最低的一一匹配。橙色标出当前布局与匹配意见不一致的相关碎片。冲突只是线索，不能直接判定哪一块错了。',`系统沿相邻行或列绕行三步，形成另一种布局，并与原搜索候选比较。绿色两格发生互换，接缝总代价降低 ${(d.costs.initial-d.costs.revised).toFixed(2)}，其余位置保持原样。`][step];
$('#list').replaceChildren();if(step===1)d.conflicts.forEach(([a,s,b,c])=>{let p=document.createElement('div');p.textContent=`${a} 号的${s===1?'右侧':'下方'}现在是 ${b} 号，匹配建议 ${c} 号`;$('#list').append(p)});
$('#note').textContent=after?'本题门控全搜索也能拼对。这个例子展示了复核如何修正初判。':'上方正确位置数供演示核验，推理时系统看不到它。'}$('input').onchange=render;render();</script></html>'''


if __name__=='__main__':
    cases = [example(name) for name in ('train-4-Unsplash_Og_MdHmMUjM','train-8-DIV8K_0177','validation-16-Unsplash_7K8x29GnBOU')]
    (OUT/'demo.html').write_text(PAGE.replace('__DATA__',json.dumps(cases)),encoding='utf-8')
