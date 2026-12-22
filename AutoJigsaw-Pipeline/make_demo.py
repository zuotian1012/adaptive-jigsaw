from pathlib import Path
p=Path(__file__).resolve().parent/'study'
(p/'backtrack.html').write_text("""<!doctype html><html lang="zh"><meta charset="utf-8"><title>未名组 · 回溯演示</title>
<style>body{font:17px Arial,"Microsoft Yahei";color:#21212a;background:#faf8f5;max-width:850px;margin:2vh auto}h1{color:#a61930}main{display:grid;grid-template-columns:repeat(16,1fr);gap:3px}span{text-align:center;background:white;line-height:clamp(18px,3.4vh,36px);font-size:1.7vh;border:1px solid #ddd}button{background:#a61930;color:white;border:0;padding:10px 15px;margin-right:8px;cursor:pointer}input{width:100%;accent-color:#a61930}#msg{font-size:21px;font-weight:bold}small{color:#555}</style>
<h1>一次死路，两次撤销</h1><p>16 × 16 拼图　10% 权重　Unsplash_7_h1c6Zd7lQ</p>
<main></main><p id="msg"></p><input type=range min=0 max=260 value=251><p>
<button onclick="show(0)">起点</button><button onclick="show(251)">跳到关键选择</button><button onclick="show(+bar.value-1)">上一步</button><button onclick="show(+bar.value+1)">下一步</button><button onclick="clearInterval(timer);timer=setInterval(()=>show(+bar.value+1),850)">播放</button><button onclick="clearInterval(timer)">暂停</button></p>
<small>数字是碎片编号，行列从 1 开始。红色标出刚撤销的位置，绿色标出刚放入的碎片。回放记录的是初拼未完成后，深度优先搜索分支的实际操作。</small>
<script>const data=DATA,bar=document.querySelector('input');let timer;
function show(n){bar.value=n;n=+bar.value;let b=Array(256).fill(''),op,pos,id;
for(let e of data.events.slice(0,n)){[op,pos,id]=e;b[pos]=op>0?id:''}
document.querySelector('main').innerHTML=b.map((v,i)=>'<span style="background:'+(i===pos?(op>0?'#a0e2c1':'#ffb2b2'):v===''?'#e3dfda':'white')+'">'+v+'</span>').join('');
document.querySelector('#msg').textContent=n+' / 260　'+(n?'第 '+(1+Math.floor(pos/16))+' 行第 '+(1+pos%16)+' 列'+(op>0?'放入':'撤销')+'碎片 '+id:'开始搜索')+(n===253?'，遇到死路':n===260?'，256 块全部正确':'');if(n===260)clearInterval(timer)}
bar.oninput=()=>show(bar.value);show(251)</script></html>""".replace('DATA',(p/'trace.json').read_text()),encoding='utf8')
