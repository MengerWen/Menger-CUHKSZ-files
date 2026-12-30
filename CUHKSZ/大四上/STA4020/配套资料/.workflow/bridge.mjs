import {professionalStyle} from './src/translation-policy.mjs';
import {invoke} from './src/translate.mjs';
import fs from 'node:fs/promises';
let [dir]=process.argv.slice(2), {prompt,images}=JSON.parse(await fs.readFile(dir+'/request.json','utf8'));
let schema={type:'object',additionalProperties:false,properties:{pages:{type:'array',items:{type:'object',properties:{page:{type:'integer'},md:{type:'string'}},required:['page','md'],additionalProperties:false}}},required:['pages']};
let {result}=await invoke(professionalStyle+'\n'+prompt,dir,'output','medium',schema,1200000,{images});
console.log(result.pages.map(p=>[p.page,p.md.length]))