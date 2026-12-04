/* =============================================================================
   page-toc.js — builds the brand-page jump-nav by scanning the ACTUAL
   headings that rendered for this brand (both the structured template
   sections and whatever Hugo's markdown renderer auto-ID'd inside the
   free-form Content block). Nothing is hardcoded per-brand, so every
   section present always shows up, and nothing extra shows for brands
   missing a given section (e.g. no guidelines, no websites).
   ============================================================================= */
(function () {
    'use strict';

    var ICONS = {
        'official-websites': '🌐',
        'brand-guidelines': '📋',
        'promotion-insights': '📊',
        'additional-properties': '📈',
        'full-profile': '📄'
    };

    function resolveId(heading) {
        if (heading.id) return heading.id;
        var withId = heading.closest('[id]');
        return withId ? withId.id : null;
    }

    function collectSections(article) {
        var heads = article.querySelectorAll('h2');
        var items = [];
        heads.forEach(function (h) {
            var id = resolveId(h);
            if (!id) return;
            var text = h.textContent.trim();
            var hasEmoji = /^\p{Emoji}/u.test(text);
            var label = hasEmoji ? text : (ICONS[id] ? ICONS[id] + ' ' + text : text);
            items.push({ id: id, label: label });
        });
        return items;
    }

    function init() {
        var nav = document.querySelector('[data-toc-root]');
        var article = document.querySelector('article.brand-page');
        if (!nav || !article) return;

        var items = collectSections(article);
        if (!items.length) return;

        nav.classList.add('toc-nav--pills');
        items.forEach(function (item) {
            var a = document.createElement('a');
            a.href = '#' + item.id;
            a.className = 'toc-link';
            a.textContent = item.label;
            nav.appendChild(a);
        });
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
