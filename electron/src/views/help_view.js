'use strict';

// 交互式操作指南（S1-B）。
//
// 契约（app.js / --smoke 依赖，勿改）：
//   - window.Views.help = { init, render, load }
//   - #help-search 搜索框
//   - 每个词条渲染为 .stage[data-stage="help"] 内的 <details>（烟雾测试据此计数）
//
// CSP：index.html 的 style-src 'self' 禁止内联样式。本文件只建 DOM 节点、
// 切 class 与 [hidden]，不写 innerHTML、不写 style 属性、不碰 element.style。

(function () {
  window.Views = window.Views || {};

  let sections = [];
  let query = '';
  let activeSection = 'all';
  let expandedAll = false;
  let error = '';
  let ctx = {};
  let refs = {};
  // help.topics 在途请求代次：离开帮助页后迟到的词条不得重绘页面。
  let loadGeneration = 0;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function clearChildren(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  // 把 `code` 包成可复制的胶囊。副本只放 dataset，不拼 HTML 字符串。
  function buildCodePill(code) {
    const pill = el('span', 'help-code-pill');
    const codeEl = el('code', null, code);
    const btn = el('button', 'help-copy-btn', '复制');
    btn.type = 'button';
    btn.setAttribute('aria-label', '复制');
    btn.dataset.helpCopy = code;
    pill.appendChild(codeEl);
    pill.appendChild(btn);
    return pill;
  }

  // 安全行内排版：**粗体** -> <strong>，`代码` -> 可复制胶囊，其余一律文本节点。
  function appendFormatted(parent, text) {
    let i = 0;
    let plain = '';
    const flush = () => {
      if (plain) { parent.appendChild(document.createTextNode(plain)); plain = ''; }
    };
    while (i < text.length) {
      const rest = text.slice(i);
      const strong = /^\*\*([^\n]+?)\*\*/.exec(rest);
      const code = /^`([^`\n]+)`/.exec(rest);
      if (strong) {
        flush();
        parent.appendChild(el('strong', null, strong[1]));
        i += strong[0].length;
      } else if (code) {
        flush();
        parent.appendChild(buildCodePill(code[1]));
        i += code[0].length;
      } else {
        plain += text[i];
        i += 1;
      }
    }
    flush();
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_) { /* 退回 execCommand */ }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      return true;
    } catch (_) { return false; }
  }

  function words() {
    return query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  }

  function itemMatches(item, terms) {
    if (!terms.length) return true;
    const hay = `${item.title || ''}\n${item.body || ''}`.toLowerCase();
    return terms.every((word) => hay.includes(word));
  }

  function filteredSections() {
    const terms = words();
    const result = [];
    let total = 0;
    sections.forEach((section) => {
      const items = (section.items || []).filter((item) => itemMatches(item, terms));
      total += items.length;
      result.push({ id: section.id, title: section.title, items });
    });
    return { sections: result, total };
  }

  function makeCatButton(id, title, count) {
    const btn = el('button', `help-cat-btn${activeSection === id ? ' active' : ''}`);
    btn.type = 'button';
    btn.dataset.helpCat = id;
    const label = el('span', 'help-cat-label', title);
    const badge = el('span', 'help-cat-count', String(count));
    btn.appendChild(label);
    btn.appendChild(badge);
    btn.addEventListener('click', () => {
      activeSection = id;
      paintResults();
    });
    refs.catButtons[id] = { btn, badge };
    return btn;
  }

  function buildShell(stage) {
    refs = { catButtons: {} };

    const shell = el('div', 'help-shell');

    const sidebar = el('aside', 'help-sidebar');
    sidebar.appendChild(el('div', 'help-sidebar-head', '分类'));
    const catList = el('div', 'help-cat-list');
    catList.appendChild(makeCatButton('all', '全部', 0));
    sections.forEach((section) => {
      const count = (section.items || []).length;
      catList.appendChild(makeCatButton(section.id, section.title || section.id, count));
    });
    sidebar.appendChild(catList);

    const main = el('div', 'help-main');
    const toolbar = el('div', 'help-toolbar');

    const searchField = el('label', 'help-search-field');
    const input = el('input');
    input.type = 'search';
    input.id = 'help-search';
    input.placeholder = '搜索标题和内容';
    input.value = query;
    input.addEventListener('input', (event) => {
      query = event.target.value;
      paintResults();
    });
    searchField.appendChild(input);
    toolbar.appendChild(searchField);
    refs.search = input;

    const clear = el('button', 'help-clear-btn', '清除');
    clear.type = 'button';
    clear.addEventListener('click', () => {
      query = '';
      refs.search.value = '';
      paintResults();
      refs.search.focus();
    });
    toolbar.appendChild(clear);
    refs.clear = clear;

    const badge = el('span', 'help-match-badge', '0 条');
    toolbar.appendChild(badge);
    refs.badge = badge;

    const expand = el('button', 'btn small', '展开全部');
    expand.type = 'button';
    expand.id = 'help-expand-toggle';
    expand.addEventListener('click', () => {
      expandedAll = !expandedAll;
      paintResults();
    });
    toolbar.appendChild(expand);
    refs.expand = expand;

    main.appendChild(toolbar);

    const content = el('div', 'help-content');
    content.addEventListener('click', (event) => {
      const btn = event.target.closest('.help-copy-btn');
      if (!btn) return;
      const text = btn.dataset.helpCopy || '';
      const original = btn.textContent;
      void copyText(text).then((ok) => {
        btn.textContent = ok ? '已复制' : '复制失败';
        setTimeout(() => { btn.textContent = original; }, 1300);
      });
    });
    main.appendChild(content);
    refs.content = content;

    shell.appendChild(sidebar);
    shell.appendChild(main);
    stage.appendChild(shell);
  }

  function paintResults() {
    if (!refs.content) return;
    const { sections: filtered, total } = filteredSections();
    const terms = words();

    refs.badge.textContent = `${total} 条`;
    refs.clear.hidden = !query;
    refs.expand.textContent = expandedAll ? '收起全部' : '展开全部';

    // 左侧计数随搜索实时变化；激活态用 class 切换，不碰 style。
    Object.keys(refs.catButtons).forEach((id) => {
      const entry = refs.catButtons[id];
      const section = filtered.find((s) => s.id === id);
      const count = id === 'all' ? total : (section ? section.items.length : 0);
      entry.badge.textContent = String(count);
      entry.btn.classList.toggle('active', activeSection === id);
    });

    clearChildren(refs.content);
    const visible = activeSection === 'all'
      ? filtered
      : filtered.filter((s) => s.id === activeSection);
    const hasItems = visible.some((s) => s.items.length);

    if (!hasItems) {
      refs.content.appendChild(el('div', 'empty-line',
        terms.length ? '没有匹配的词条' : '暂无帮助内容'));
      return;
    }

    visible.forEach((section) => {
      if (!section.items.length) return;
      const card = el('section', 'help-card');
      const head = el('div', 'help-card-head');
      head.appendChild(el('h3', 'help-card-title', section.title || section.id));
      head.appendChild(el('span', 'help-card-count', `${section.items.length} 条`));
      card.appendChild(head);

      section.items.forEach((item) => {
        const details = el('details', 'help-entry');
        details.open = expandedAll;
        const summary = el('summary', 'help-entry-summary');
        summary.appendChild(el('span', 'help-entry-title', item.title || ''));
        summary.appendChild(el('span', 'help-section-tag', section.title || section.id));
        details.appendChild(summary);
        const body = el('div', 'help-body');
        appendFormatted(body, String(item.body || ''));
        details.appendChild(body);
        card.appendChild(details);
      });
      refs.content.appendChild(card);
    });
  }

  function render() {
    const stage = document.querySelector('.stage[data-stage="help"]');
    if (!stage) return;
    clearChildren(stage);
    if (error) {
      const alert = el('div', 'form-error');
      alert.setAttribute('role', 'alert');
      alert.appendChild(el('span', null, error));
      stage.appendChild(alert);
    }
    buildShell(stage);
    paintResults();
  }

  // 只在首次/进入页面时取全量词条；搜索在前端做，保证"输入即过滤"。
  async function load() {
    const gen = loadGeneration;
    try {
      const result = await window.shell.daemonCall('help.topics', { query: '' });
      if (gen !== loadGeneration) return;
      if (!result?.ok) throw new Error(result?.error?.message || '帮助内容读取失败');
      sections = result.data.sections || [];
      error = '';
    } catch (exc) {
      sections = [];
      error = String(exc.message || exc);
    }
    render();
  }

  window.Views.help = {
    init(viewCtx) { ctx = viewCtx || {}; void load(); },
    render,
    load,
    deactivate() { loadGeneration += 1; },
  };
})();
