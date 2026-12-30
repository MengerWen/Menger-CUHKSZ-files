import fs from 'node:fs';import path from 'node:path';import {unified} from 'unified';import parse from 'remark-parse';import math from 'remark-math';import gfm from 'remark-gfm';import katex from 'katex';
const [root,tmp]=process.argv.slice(2), files=JSON.parse(fs.readFileSync(tmp+'/products.json','utf8')),parser=unified().use(parse).use(gfm).use(math);
let errors=[],stats={},formula={};
for(const file of Object.keys(files).filter(f=>f.endsWith('.md'))){
 let src=tmp+'/stage/'+file;
 let body=fs.readFileSync(src,'utf8'),stat={math:0,inlineMath:0,heading:0,image:0,listItem:0,link:0,code:0},links=new Set();
 function walk(n){
  const line=n.position.start.line;
  const issue=(msg,context='')=>errors.push([file,line,msg,context.slice(0,180)]);
  if(n.type in stat)stat[n.type]++;
  if(n.type==='inlineMath'||n.type==='math'){
   const block=n.type==='math',raw=body.slice(n.position.start.offset,n.position.end.offset);
   try{formula[raw]=katex.renderToString(n.value,{output:'mathml',displayMode:block,throwOnError:true,strict:'ignore',trust:false})}catch(e){issue('TeX '+e.message.slice(0,100),n.value)}
  }
  if(n.type==='text'&&/\$|\[\[FIG|\*\*|\\(?:frac|mu|beta|alpha|sum|tag|sigma)/.test(n.value))issue('raw',n.value)
  if(n.type==='html'&&!/^<(?:\/?span\b|br\b|\/?su[bp]\b|\/?em\b|\/?strong\b)/.test(n.value))issue('html',n.value);
  if(n.type==='image'||n.type==='link'){
   if(!n.url.match(/^https?:|^mailto:|^#/)){
    const u=decodeURIComponent(n.url.split('#')[0]);
    const rel=path.posix.normalize(path.posix.join(path.posix.dirname(file),u));
    if(rel.startsWith('../')||(!files[rel]&&!fs.existsSync(root+'/'+rel)))issue('broken',n.url)
   }else if(n.type==='image')issue('external image',n.url)
  }
  if(n.type==='code'&&!file.includes('代码')&&!file.includes('辅助')&&/\$\$|\\begin|[\u4e00-\u9fff]{12}/.test(n.value))issue('code?',n.value)
  for(const c of n.children||[])walk(c)
 }
 walk(parser.parse(body));stats[file]=stat;
}
fs.writeFileSync(tmp+'/qa.json',JSON.stringify({errors,stats},null,1));

console.log('Parsed notes',Object.keys(stats).length,'flags',errors.length);