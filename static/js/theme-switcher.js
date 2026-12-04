/**
 * Brand Genome - Theme Switcher
 *
 * Lets visitors pick between 8 complete visual themes for the whole site.
 * Every theme is pure CSS (see static/css/themes.css) selected via a
 * `data-theme` attribute on <html>; this script only persists the choice
 * (localStorage) and renders the floating picker control.
 *
 * The attribute itself is applied as early as possible by a small inline
 * script in layouts/_default/baseof.html's <head> (before any stylesheet
 * loads) to avoid a flash of the wrong theme; this file only needs to build
 * the UI and wire up the click handlers.
 */
(function () {
    'use strict';

    var STORAGE_KEY = 'brandGenomeTheme';
    var DEFAULT_THEME = 'warm';

    var THEMES = [
        { id: 'warm', label: 'Warm Minimal', dot: '#c76f4a' },
        { id: 'saas', label: 'Modern SaaS', dot: '#6366f1' },
        { id: 'graph', label: 'Dark Knowledge-Graph', dot: '#63f1ff' },
        { id: 'editorial', label: 'Editorial', dot: '#8a2e2e' },
        { id: 'gradient', label: 'Gradient Glass', dot: '#db2777' },
        { id: 'brutalist', label: 'Neo-Brutalist', dot: '#ff6bd6' },
        { id: 'linear', label: 'Mono + Neon', dot: '#d6ff3f' },
        { id: 'dna', label: 'Genome Lab', dot: '#0d9488' }
    ];

    function isValidTheme(id) {
        return THEMES.some(function (t) { return t.id === id; });
    }

    function currentTheme() {
        var attr = document.documentElement.getAttribute('data-theme');
        if (attr && isValidTheme(attr)) return attr;
        try {
            var stored = localStorage.getItem(STORAGE_KEY);
            if (stored && isValidTheme(stored)) return stored;
        } catch (e) { /* localStorage unavailable (private mode, etc.) */ }
        return DEFAULT_THEME;
    }

    function applyTheme(id) {
        document.documentElement.setAttribute('data-theme', id);
        try { localStorage.setItem(STORAGE_KEY, id); } catch (e) { /* ignore */ }
    }

    function setActive(menu, id) {
        menu.querySelectorAll('.theme-option').forEach(function (btn) {
            btn.classList.toggle('active', btn.dataset.themeId === id);
        });
    }

    function buildSwitcher() {
        var wrap = document.createElement('div');
        wrap.className = 'theme-switcher';

        var toggle = document.createElement('button');
        toggle.type = 'button';
        toggle.className = 'theme-switcher-toggle';
        toggle.setAttribute('aria-haspopup', 'true');
        toggle.setAttribute('aria-label', 'Change site theme');
        toggle.innerHTML = '\uD83C\uDFA8 <span>Theme</span>';

        var menu = document.createElement('div');
        menu.className = 'theme-switcher-menu';
        menu.setAttribute('role', 'menu');

        THEMES.forEach(function (t) {
            var btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'theme-option';
            btn.setAttribute('role', 'menuitemradio');
            btn.dataset.themeId = t.id;

            var dot = document.createElement('span');
            dot.className = 'theme-dot';
            dot.style.background = t.dot;

            btn.appendChild(dot);
            btn.appendChild(document.createTextNode(t.label));

            btn.addEventListener('click', function () {
                applyTheme(t.id);
                setActive(menu, t.id);
                wrap.classList.remove('open');
            });

            menu.appendChild(btn);
        });

        toggle.addEventListener('click', function (e) {
            e.stopPropagation();
            wrap.classList.toggle('open');
        });

        document.addEventListener('click', function () {
            wrap.classList.remove('open');
        });

        menu.addEventListener('click', function (e) {
            e.stopPropagation();
        });

        wrap.appendChild(toggle);
        wrap.appendChild(menu);
        document.body.appendChild(wrap);

        setActive(menu, currentTheme());
    }

    function init() {
        // The <head> inline script already set data-theme before first paint;
        // this just builds the picker UI and marks the active entry.
        buildSwitcher();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
