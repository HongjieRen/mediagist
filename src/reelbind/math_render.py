"""Zero-dependency offline LaTeX math renderer for exported HTML and Workspace."""

from __future__ import annotations

MATH_CSS = """
.math-inline { font-family: "Cambria Math", "STIX Two Math", "Times New Roman", serif; padding: 0 2px; cursor: pointer; }
.math-block { display: block; text-align: center; margin: 10px 0; padding: 8px 12px; background: #f8faf9; border-radius: 8px; font-family: "Cambria Math", "STIX Two Math", "Times New Roman", serif; font-size: 16px; overflow-x: auto; cursor: pointer; }
.math-frac { display: inline-flex; flex-direction: column; vertical-align: middle; text-align: center; margin: 0 2px; font-size: 0.9em; }
.math-frac > .math-num { border-bottom: 1px solid currentColor; padding: 0 3px 1px; line-height: 1.1; }
.math-frac > .math-den { padding: 1px 3px 0; line-height: 1.1; }
.math-sqrt { display: inline-flex; align-items: baseline; }
.math-sqrt > .math-radic { font-size: 1.05em; margin-right: 1px; }
.math-sqrt > .math-radicand { border-top: 1px solid currentColor; padding: 0 2px; }
"""

MATH_JS = r"""
function renderMath(root) {
  if (!root) return;
  const SYMBOLS = {
    alpha:'α', beta:'β', gamma:'γ', delta:'δ', epsilon:'ε', zeta:'ζ', eta:'η', theta:'θ',
    iota:'ι', kappa:'κ', lambda:'λ', mu:'μ', nu:'ν', xi:'ξ', pi:'π', rho:'ρ',
    sigma:'σ', tau:'τ', upsilon:'υ', phi:'φ', chi:'χ', psi:'ψ', omega:'ω',
    Gamma:'Γ', Delta:'Δ', Theta:'Θ', Lambda:'Λ', Xi:'Ξ', Pi:'Π', Sigma:'Σ', Phi:'Φ', Psi:'Ψ', Omega:'Ω',
    times:'×', div:'÷', cdot:'·', pm:'±', mp:'∓', leq:'≤', geq:'≥', neq:'≠', approx:'≈',
    equiv:'≡', sim:'∼', infty:'∞', partial:'∂', nabla:'∇', sum:'∑', prod:'∏', int:'∫',
    rightarrow:'→', leftarrow:'←', Rightarrow:'⇒', Leftarrow:'⇐', to:'→', in:'∈', notin:'∉',
    subset:'⊂', subseteq:'⊆', cup:'∪', cap:'∩', forall:'∀', exists:'∃', ldots:'…', cdots:'⋯'
  };
  const SKIP = new Set(['SCRIPT','STYLE','PRE','CODE','TEXTAREA','INPUT','SELECT','OPTION','SVG']);
  function readGroup(s, idx) {
    while (idx < s.length && s[idx] === ' ') idx++;
    if (idx >= s.length) return ['', idx];
    if (s[idx] === '{') {
      let depth = 1, j = idx + 1;
      while (j < s.length && depth > 0) {
        if (s[j] === '{') depth++;
        else if (s[j] === '}') depth--;
        j++;
      }
      return [s.slice(idx + 1, j - 1), j];
    }
    if (s[idx] === '\\') {
      const m = s.slice(idx + 1).match(/^[A-Za-z]+/);
      if (m) return ['\\' + m[0], idx + 1 + m[0].length];
    }
    return [s[idx], idx + 1];
  }
  function buildExpr(tex) {
    const frag = document.createDocumentFragment();
    let i = 0;
    while (i < tex.length) {
      const ch = tex[i];
      if (ch === '\\') {
        const m = tex.slice(i + 1).match(/^[A-Za-z]+/);
        if (m) {
          const cmd = m[0];
          i += 1 + cmd.length;
          if (cmd === 'frac') {
            const [num, i1] = readGroup(tex, i);
            const [den, i2] = readGroup(tex, i1);
            i = i2;
            const wrap = document.createElement('span');
            wrap.className = 'math-frac';
            const nEl = document.createElement('span');
            nEl.className = 'math-num';
            nEl.appendChild(buildExpr(num));
            const dEl = document.createElement('span');
            dEl.className = 'math-den';
            dEl.appendChild(buildExpr(den));
            wrap.appendChild(nEl);
            wrap.appendChild(dEl);
            frag.appendChild(wrap);
            continue;
          }
          if (cmd === 'sqrt') {
            const [rad, i1] = readGroup(tex, i);
            i = i1;
            const wrap = document.createElement('span');
            wrap.className = 'math-sqrt';
            const r = document.createElement('span');
            r.className = 'math-radic';
            r.textContent = '√';
            const body = document.createElement('span');
            body.className = 'math-radicand';
            body.appendChild(buildExpr(rad));
            wrap.appendChild(r);
            wrap.appendChild(body);
            frag.appendChild(wrap);
            continue;
          }
          if (cmd === 'text' || cmd === 'mathrm' || cmd === 'mathbf') {
            const [txt, i1] = readGroup(tex, i);
            i = i1;
            const span = document.createElement('span');
            span.textContent = txt;
            frag.appendChild(span);
            continue;
          }
          frag.appendChild(document.createTextNode(SYMBOLS[cmd] || cmd));
          continue;
        }
        frag.appendChild(document.createTextNode(tex[i + 1] || '\\'));
        i += 2;
        continue;
      }
      if (ch === '^' || ch === '_') {
        const [grp, i1] = readGroup(tex, i + 1);
        i = i1;
        const el = document.createElement(ch === '^' ? 'sup' : 'sub');
        el.appendChild(buildExpr(grp));
        frag.appendChild(el);
        continue;
      }
      if (ch === '{' || ch === '}') { i++; continue; }
      frag.appendChild(document.createTextNode(ch));
      i++;
    }
    return frag;
  }
  function makeMathNode(tex, display) {
    const el = document.createElement(display ? 'div' : 'span');
    el.className = display ? 'math-block' : 'math-inline';
    el.dataset.tex = tex;
    el.title = '点击复制 LaTeX：' + tex;
    el.appendChild(buildExpr(tex.trim()));
    el.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const raw = display ? `$$${tex}$$` : `$${tex}$`;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(raw).catch(() => {});
      }
    });
    return el;
  }
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      if (!node.nodeValue || node.nodeValue.indexOf('$') === -1) return NodeFilter.FILTER_REJECT;
      let p = node.parentElement;
      while (p && p !== root.parentElement) {
        if (SKIP.has(p.tagName) || p.classList.contains('quote') || p.classList.contains('math-inline') || p.classList.contains('math-block') || p.id === 'transcript') {
          return NodeFilter.FILTER_REJECT;
        }
        p = p.parentElement;
      }
      return NodeFilter.FILTER_ACCEPT;
    }
  });
  const nodes = [];
  let cur;
  while ((cur = walker.nextNode())) nodes.push(cur);
  const RE = /\$\$([^$\n]+?)\$\$|\$([^$\s][^$\n]*?)\$/g;
  for (const node of nodes) {
    const text = node.nodeValue;
    RE.lastIndex = 0;
    let match, last = 0, changed = false;
    const frag = document.createDocumentFragment();
    while ((match = RE.exec(text)) !== null) {
      const tex = (match[1] ?? match[2] ?? '').trim();
      if (!tex || /^\d[\d,.]*$/.test(tex)) continue;
      changed = true;
      if (match.index > last) frag.appendChild(document.createTextNode(text.slice(last, match.index)));
      frag.appendChild(makeMathNode(tex, Boolean(match[1])));
      last = RE.lastIndex;
    }
    if (!changed) continue;
    if (last < text.length) frag.appendChild(document.createTextNode(text.slice(last)));
    if (node.parentNode) node.parentNode.replaceChild(frag, node);
  }
}
"""
