// Dependency-free publisher for this repository's documentation syntax.
// Run from any directory: node scripts/build-pages.mjs
import { readFile, writeFile, mkdir, cp, readdir, rm } from 'node:fs/promises';
import { dirname, resolve, relative, join, extname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const output = join(root, 'site-dist');
// Only this script's fixed, generated output directory is replaced.
await rm(output, { recursive: true, force: true });
await mkdir(output, { recursive: true });
await cp(join(root, 'docs/site'), output, { recursive: true });
for (const folder of ['media', 'evidence']) {
  await cp(join(root, 'docs', folder), join(output, 'docs', folder), { recursive: true });
}
await mkdir(join(output, 'app'), { recursive: true });
for (const name of ['index.html', 'src', 'css']) {
  await cp(join(root, name), join(output, 'app', name), { recursive: true });
}
await writeFile(join(output, '.nojekyll'), '');

const escape = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const slug = s => s.toLowerCase().replace(/<[^>]+>/g, '').replace(/[`*_]/g, '').replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s/g, '-');
const guides = [
  ['README', 'Documentation home'], ['getting-started', 'Your first tiny AI'], ['how-it-works', 'How it works'],
  ['user-guide', 'Screen guide'], ['experiments', 'Results and evidence'], ['whats-next', "What's next?"],
  ['faq', 'FAQ and glossary'], ['architecture', 'Developer guide'], ['cli', 'Command-line guide'],
  ['model-format', 'Models and storage'], ['technical-reference', 'Technical reference'], ['explainer', 'Video transcript'],
  ['publishing', 'Publishing and media'],
];

function destination(url, source) {
  if (/^(?:https?:|mailto:|#)/.test(url)) return url;
  const [path, hash] = url.split('#');
  const absolute = resolve(dirname(source), path);
  const rel = relative(root, absolute).replaceAll('\\', '/');
  if (/^(?:src|scripts)\//.test(rel)) return `https://github.com/rflora214/Nano-AI-Lab/blob/phase-7/${rel}${hash ? '#' + hash : ''}`;
  if (rel === 'docs/evidence' || rel === 'docs/evidence/') return 'experiments.html#evidence-files';
  if (rel === 'README.md') return '../index.html';
  return path.replace(/\.md$/, '.html') + (hash ? '#' + hash : '');
}

function inline(text, source) {
  const tokens = [];
  const hold = html => `\u0001${tokens.push(html)-1}\u0002`;
  text = text.replace(/`([^`]+)`/g, (_, code) => hold(`<code>${escape(code)}</code>`));
  text = text.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt, url) => hold(`<img src="${escape(destination(url, source))}" alt="${escape(alt)}" loading="lazy">`));
  text = text.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => hold(`<a href="${escape(destination(url, source))}">${escape(label)}</a>`));
  text = escape(text).replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>').replace(/\*([^*]+)\*/g, '<em>$1</em>');
  return text.replace(/\u0001(\d+)\u0002/g, (_, i) => tokens[Number(i)]);
}

function markdown(text, source) {
  const lines = text.split('\n');
  const out = [];
  const ids = new Map();
  let i = 0;
  const isBlock = line => /^\s*(?:#{1,6} |```|>|[-*] |\d+\. |\|)/.test(line);
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if (line.startsWith('```')) {
      const lang = line.slice(3).trim(); const code = []; i++;
      while (i < lines.length && !lines[i].startsWith('```')) code.push(lines[i++]);
      i++; out.push(`<pre><code class="language-${escape(lang)}">${escape(code.join('\n'))}</code></pre>`); continue;
    }
    const heading = /^(#{1,6}) (.+)/.exec(line);
    if (heading) {
      const base = slug(heading[2]); const count = ids.get(base) ?? 0; ids.set(base,count+1);
      const id = count ? `${base}-${count}` : base;
      out.push(`<h${heading[1].length} id="${id}">${inline(heading[2],source)}</h${heading[1].length}>`); i++; continue;
    }
    if (line.startsWith('|') && /^\|[\s:|-]+\|$/.test(lines[i+1] ?? '')) {
      const cells = s => s.trim().replace(/^\||\|$/g,'').split(/(?<!\\)\|/).map(c => inline(c.trim().replaceAll('\\|','|'),source));
      out.push(`<div class="table-wrap"><table><thead><tr>${cells(line).map(c=>`<th scope="col">${c}</th>`).join('')}</tr></thead><tbody>`); i+=2;
      while (i<lines.length && lines[i].startsWith('|')) out.push(`<tr>${cells(lines[i++]).map(c=>`<td>${c}</td>`).join('')}</tr>`);
      out.push('</tbody></table></div>'); continue;
    }
    if (/^>/.test(line)) {
      const quote=[]; while(i<lines.length && /^>/.test(lines[i])) quote.push(lines[i++].replace(/^> ?/,''));
      out.push(`<blockquote>${markdown(quote.join('\n'),source)}</blockquote>`); continue;
    }
    if (/^\s*(?:[-*] |\d+\. )/.test(line)) {
      // Preserve nested lists through indentation, without swallowing following paragraphs.
      const stack=[];
      while(i<lines.length && /^\s*(?:[-*] |\d+\. )/.test(lines[i])) {
        const m=/^(\s*)([-*]|\d+\.) (.*)/.exec(lines[i++]);
        const indent=m[1].length; const type=/\d/.test(m[2])?'ol':'ul';
        while(stack.length && indent<stack.at(-1).indent) { out.push(`</li></${stack.pop().type}>`); }
        if (!stack.length || indent>stack.at(-1).indent) {out.push(`<${type}><li>`);stack.push({indent,type});}
        else {out.push('</li><li>');}
        out.push(inline(m[3],source));
        while(i<lines.length && /^\s+\S/.test(lines[i]) && !/^\s*(?:[-*] |\d+\. )/.test(lines[i])) out.push(' '+inline(lines[i++].trim(),source));
      }
      while(stack.length) out.push(`</li></${stack.pop().type}>`);
      continue;
    }
    const p=[line];i++;
    while(i<lines.length && lines[i].trim() && !isBlock(lines[i])) p.push(lines[i++]);
    out.push(`<p>${inline(p.join(' '),source)}</p>`);
  }
  return out.join('\n');
}

const sources = [...(await readdir(join(root,'docs'))).filter(x=>extname(x)==='.md').map(x=>join(root,'docs',x)), join(root,'CONTRIBUTING.md'), join(root,'SPEC.md')];
for (const source of sources) {
  const text=await readFile(source,'utf8');
  const title=text.match(/^# (.+)$/m)?.[1] ?? 'Nano AI Lab';
  const inDocs=dirname(source)===join(root,'docs');
  const prefix=inDocs?'../':'';
  const current=relative(join(root,'docs'),source).replace(/\.md$/,'');
  const nav=guides.map(([file,label])=>`<a href="${inDocs?'':'docs/'}${file}.html"${current===file?' aria-current="page"':''}>${escape(label)}</a>`).join('');
  const html=`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${escape(title)} · Nano AI Lab</title><link rel="stylesheet" href="${prefix}styles.css"><link rel="icon" href="${prefix}favicon.svg"></head><body><a class="skip" href="#main">Skip to content</a><header class="header wrap"><a class="brand" href="${prefix}index.html"><img src="${prefix}favicon.svg" width="30" height="30" alt="">Nano AI Lab</a><nav aria-label="Main navigation"><a href="${prefix}index.html">The project</a><a href="${prefix}app/#/arena">Open the lab</a><a href="https://github.com/rflora214/Nano-AI-Lab">GitHub</a></nav></header><div class="wrap doc-layout"><nav class="doc-nav" aria-label="Documentation"><strong>Explore the lab</strong>${nav}</nav><main id="main" class="prose"><p class="doc-topline">Nano AI Lab / Documentation</p>${markdown(text,source)}</main></div><footer class="wrap footer"><p>Real experiments. Small models. Clear explanations.</p><a href="${prefix}docs/README.html">Documentation index</a></footer></body></html>`;
  const target=join(output,relative(root,source).replace(/\.md$/,'.html'));
  await mkdir(dirname(target),{recursive:true}); await writeFile(target,html);
}
console.log(`Built ${sources.length} documentation pages, landing page, media and browser demo in site-dist/`);
