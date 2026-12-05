// Check the generated site, including relative links, hash anchors and image/video references.
import { readFile, readdir, stat } from 'node:fs/promises';
import { resolve, dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..', 'site-dist');
async function files(dir) { const out=[];for(const e of await readdir(dir,{withFileTypes:true})){const p=join(dir,e.name);if(e.isDirectory())out.push(...await files(p));else out.push(p);}return out; }
const all=await files(root);const html=all.filter(x=>x.endsWith('.html'));const errors=[];let links=0;
for(const file of html){
  const content=await readFile(file,'utf8');
  for(const match of content.matchAll(/(?:href|src)="([^"]+)"/g)){
    const url=match[1].replaceAll('&amp;','&');
    if(/^(?:https?:|mailto:|data:)/.test(url))continue;
    links++;
    const [path,hash]=url.split('#');
    let target=path?resolve(dirname(file),decodeURIComponent(path)):file;
    try{
      if((await stat(target)).isDirectory())target=join(target,'index.html');
      await stat(target);
      if(hash && !hash.startsWith('/') && target.endsWith('.html')){
        const page=await readFile(target,'utf8');
        if(!page.includes(`id="${decodeURIComponent(hash)}"`))errors.push(`${relative(root,file)}: missing anchor ${url}`);
      }
    }catch{errors.push(`${relative(root,file)}: missing target ${url}`);}
  }
  for(const tag of content.matchAll(/<img\b[^>]*>/g))if(!/\balt="[^"]*"/.test(tag[0]))errors.push(`${relative(root,file)}: image has no alt text`);
}
if(errors.length){console.error(errors.join('\n'));process.exitCode=1;}else console.log(`Checked ${html.length} HTML pages and ${links} local references; all targets and anchors exist, all images have alt text.`);
