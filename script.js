(() => {
  document.addEventListener('DOMContentLoaded', () => init());

  function init() {
    initCopyButtons();
    initTableOfContent();
    initHeadingAnchors();
    initPostChrome();
    initLongCodeBlocks();
  }

  // Code blocks over 50 lines start collapsed (about 20 lines visible, faded),
  // with a button to expand / collapse. Copy still copies the whole block.
  function initLongCodeBlocks() {
    const MAX_LINES = 50;
    document.querySelectorAll('article .content .highlight').forEach((block) => {
      const pre = block.querySelector('pre');
      if (!pre) return;
      const lines = pre.innerText.replace(/\n$/, '').split('\n').length;
      if (lines <= MAX_LINES) return;

      block.classList.add('collapsible', 'collapsed');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn-expand';
      const label = () => (btn.textContent = block.classList.contains('collapsed') ? `Show all ${lines} lines ↓` : 'Collapse ↑');
      label();
      btn.addEventListener('click', () => {
        const wasCollapsed = block.classList.toggle('collapsed') === false;
        label();
        // when collapsing, keep the block's top in view instead of leaving the reader far below
        if (!wasCollapsed && block.getBoundingClientRect().top < 0) block.scrollIntoView({block: 'start'});
      });
      block.appendChild(btn);
    });
  }

  // Article chrome (replaces the theme's jQuery main.js):
  // - while scrolling down, the back arrow fades out and the mobile bottom bar slides away; both return on scroll up
  //   (the bar stays while its TOC or Share panel is open)
  // - mobile bottom bar: TOC / Share each toggle their own panel
  // - "copy link" in the share panel
  function initPostChrome() {
    const backIcon = document.querySelector('#header-post #menu-icon');
    const bar = document.getElementById('footer-post');
    if (backIcon || bar) {
      const panelOpen = () => Array.from(document.querySelectorAll('.tog-footer')).some((el) => el.style.display !== 'none');
      let lastTop = window.scrollY;
      window.addEventListener('scroll', () => {
        const top = window.scrollY;
        const down = top > lastTop + 10;
        const up = top <= lastTop;
        if (backIcon && down) backIcon.style.opacity = '0';
        else if (backIcon && up) backIcon.style.opacity = '1';
        if (bar && down && top > 0 && !panelOpen() && !bar.contains(document.activeElement)) bar.classList.add('away');
        else if (bar && up) bar.classList.remove('away');
        if (down || up) lastTop = top;
      }, {passive: true});
    }

    document.querySelectorAll('#actions-footer [data-toggle]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        ev.preventDefault();
        const target = document.getElementById(btn.dataset.toggle);
        const open = target.style.display === 'none';
        document.querySelectorAll('.tog-footer').forEach((el) => (el.style.display = 'none'));
        if (open) target.style.display = 'block';
      });
    });
    // tapping a TOC entry closes the panel
    document.querySelectorAll('#toc-footer a').forEach((a) =>
      a.addEventListener('click', () => (document.getElementById('toc-footer').style.display = 'none')),
    );

    document.querySelectorAll('.js-copy-link').forEach((a) => {
      a.addEventListener('click', async (ev) => {
        ev.preventDefault();
        try {
          await navigator.clipboard.writeText(a.href);
          a.classList.add('copied');
          setTimeout(() => a.classList.remove('copied'), 1500);
        } catch (err) {
          console.error('Failed to copy:', err);
        }
      });
    });
  }

  // Append a '#' anchor to each content heading. It is revealed on hover and,
  // when clicked, copies the heading's full URL (with hash) to the clipboard.
  function initHeadingAnchors() {
    const headings = document.querySelectorAll(
      'article .content h2[id], article .content h3[id], article .content h4[id]',
    );
    headings.forEach((h) => {
      const id = h.id;
      const anchor = document.createElement('a');
      anchor.className = 'heading-anchor';
      anchor.href = '#' + id;
      anchor.textContent = '#';
      anchor.setAttribute('aria-label', 'Copy link to this section');
      h.appendChild(anchor);

      let timeoutId = null;
      anchor.addEventListener('click', async (ev) => {
        ev.preventDefault();
        const url = location.origin + location.pathname + '#' + id;
        try {
          await navigator.clipboard.writeText(url);
          anchor.classList.add('copied');
        } catch (err) {
          console.error('Failed to copy:', err);
        }
        // reflect in the address bar without scrolling or polluting history
        history.replaceState(null, '', '#' + id);

        if (timeoutId) clearTimeout(timeoutId);
        timeoutId = setTimeout(() => anchor.classList.remove('copied'), 1500);
      });
    });
  }

  function initCopyButtons() {
    let blocks = document.querySelectorAll('.content .highlight');
    blocks.forEach((block) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn-copy';
      btn.textContent = 'Copy';
      btn.setAttribute('aria-live', 'polite'); // announce "Copied!"
      block.prepend(btn);
      let timeoutId = null;

      btn.addEventListener('click', async () => {
        let content = block.querySelector('pre').innerText;

        try {
          await navigator.clipboard.writeText(content);
          btn.textContent = 'Copied!';
        } catch (err) {
          console.error('Failed to copy:', err);
          btn.textContent = 'Copy failed';
        }

        if (timeoutId) clearTimeout(timeoutId);
        timeoutId = setTimeout(() => {
          btn.textContent = 'Copy';
        }, 5000);
      });
    });
  }

  function initTableOfContent() {
    const toc$ = document.querySelector('#header-toc');
    const hx$ = Array.from(document.querySelectorAll('.content h2, .content h3'));
    if (!toc$ || hx$.length === 0) return;

    // add data-id to toc li
    const tocLi$ = Array.from(toc$.querySelectorAll('li'));
    tocLi$.forEach((li$) => {
      let href = li$.querySelector('a[href]').href;
      let id = href.split('#')[1];
      li$.dataset.id = id;

      li$.addEventListener('click', (ev) => {
        li$.querySelector('a[href]')?.click();
        ev.stopPropagation();
      });
    });

    let lastTimeoutId;
    let lastProcessTime = 0;

    const observer = new IntersectionObserver(
      (entries) => {
        let hasActive = false;
        entries.forEach((entry) => {
          if (entry.isIntersecting) hasActive = true;
        });
        if (!hasActive) return;

        if (Date.now() - lastProcessTime > 500) {
          processObserver(entries);
          lastProcessTime = Date.now();
          return;
        }

        if (lastTimeoutId) {
          clearTimeout(lastTimeoutId);
          lastTimeoutId = undefined;
        }
        lastTimeoutId = setTimeout(() => {
          processObserver(entries);
          lastProcessTime = Date.now();
        }, 500);
      },
      {threshold: 0.5},
    );
    hx$.forEach((hx) => {
      observer.observe(hx);
    });

    let lastActiveId;

    function processObserver(entries) {
      // check if any h2 or h3 is intersecting
      let [h2, h3] = [false, false];
      let mapActive = {};

      // set h2, h3
      entries.forEach((entry) => {
        let isActive = entry.isIntersecting;
        if (isActive && entry.target.tagName === 'H2') h2 = true;
        if (isActive && entry.target.tagName === 'H3') h3 = true;
      });

      // set mapActive
      entries.forEach((entry) => {
        let id = entry.target.id;
        let isActive = entry.isIntersecting;
        if (entry.target.tagName === 'H2' && h3) {
          isActive = false;
        }
        if (isActive) {
          lastActiveId = id;
          mapActive[id] = true;
        }
      });

      // if there is no active li, use lastActiveId
      if (Object.keys(mapActive).length === 0) {
        if (lastActiveId) mapActive[lastActiveId] = true;
      }

      // only one active section: the topmost visible heading
      const topId = hx$.map((h) => h.id).find((id) => mapActive[id]);
      if (topId) mapActive = {[topId]: true};

      // update toc li.active
      tocLi$.forEach((li) => {
        let id = li.dataset.id;
        if (mapActive[id]) {
          if (!li.classList.contains('active')) li.classList.add('active');
        } else {
          if (li.classList.contains('active')) li.classList.remove('active');
        }
      });

      // keep the active dot in view when the TOC is taller than the screen
      // (not while the reader is hovering it: don't move the list under the cursor)
      const active$ = toc$.querySelector('li.active');
      if (active$ && !toc$.matches(':hover')) {
        const r = active$.getBoundingClientRect();
        const t = toc$.getBoundingClientRect();
        if (r.top < t.top + 20 || r.bottom > t.bottom - 20) {
          toc$.scrollTo({top: toc$.scrollTop + (r.top - t.top) - t.height / 2, behavior: 'smooth'});
        }
      }
    }
  }
})();
