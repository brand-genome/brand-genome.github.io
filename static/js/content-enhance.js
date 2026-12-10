/**
 * Brand Genome - Content Enhancements
 *
 * Progressively upgrades three sections of the (markdown-rendered) brand page
 * body into richer visuals, using only what's already in the DOM — no changes
 * to the data pipeline or generated markdown are required:
 *   1. "Color Analysis" table      -> real color swatches + percentage bars
 *   2. "Tone Distribution" table   -> a single warm/neutral/cool stacked bar
 *   3. "Sample Images" image list  -> a responsive photo grid with hover captions
 *
 * Every enhancer is defensive: if the expected heading/structure isn't found
 * (e.g. brands with no Promotion data), it simply does nothing and the
 * original markdown output is left untouched.
 */
(function () {
    'use strict';

    // Same 34-value palette used for the .color-swatch pills in style.css,
    // keyed by the human-readable "Title Case" names shown in the markdown table.
    var COLOR_HEX = {
        'black': '#1a1a1a', 'blue': '#2563eb', 'brown': '#6b4226', 'cream': '#f5e9d3',
        'cyan': '#06b6d4', 'dark blue': '#1a2a4a', 'dark brown': '#3d2317', 'dark gray': '#4a4a4a',
        'dark green': '#1f3d26', 'dark pink': '#a83e6c', 'dark red': '#7a1f1f', 'emerald': '#10b779',
        'gold': '#d4af37', 'gray': '#9a9a9a', 'green': '#2f7a3d', 'lavender': '#b8a4d4',
        'light blue': '#a8c8e8', 'light green': '#b8e0a8', 'lilac': '#c9a8d4', 'maroon': '#6b1f2e',
        'mud green': '#5a5a2e', 'mustard': '#c9a84a', 'off white': '#f0ebe0', 'olive': '#6b6b2e',
        'orange': '#e3772f', 'pink': '#e3a8c0', 'purple': '#7c3aed', 'red': '#c62828',
        'royal blue': '#2a4ea8', 'tan': '#c9a876', 'turquoise': '#30c9b0', 'violet': '#8b5cf6',
        'white': '#dedede', 'yellow': '#e8c547'
    };

    var TONE_COLORS = { warm: '#c7813a', neutral: '#b8a88f', cool: '#4a6a8a' };

    function findHeading(text) {
        var found = null;
        document.querySelectorAll('.content-section h3').forEach(function (h) {
            if (h.textContent.trim() === text) found = h;
        });
        return found;
    }

    function tableRows(table) {
        var rows = table.querySelectorAll('tbody tr');
        return rows.length ? rows : table.querySelectorAll('tr');
    }

    function enhanceColorAnalysis() {
        var heading = findHeading('Color Analysis');
        if (!heading) return;

        var el = heading.nextElementSibling;
        var caption = null;
        if (el && el.tagName === 'P') {
            caption = el;
            el = el.nextElementSibling;
        }
        if (!el || el.tagName !== 'TABLE') return;
        var table = el;

        var data = [];
        tableRows(table).forEach(function (row) {
            var cells = row.querySelectorAll('td');
            if (cells.length < 2) return;
            var name = cells[0].textContent.trim();
            var pct = parseFloat(cells[1].textContent);
            if (isNaN(pct)) return;
            data.push({ name: name, pct: pct, hex: COLOR_HEX[name.toLowerCase()] || '#b5b5b5' });
        });
        if (!data.length) return;

        var wrap = document.createElement('div');
        wrap.className = 'color-analysis-chart';

        data.forEach(function (d) {
            var row = document.createElement('div');
            row.className = 'swatch-row';

            var dot = document.createElement('div');
            dot.className = 'swatch-dot';
            dot.style.background = d.hex;

            var meta = document.createElement('div');
            meta.className = 'swatch-meta';

            var nameRow = document.createElement('div');
            nameRow.className = 'swatch-name';
            var nameSpan = document.createElement('span');
            nameSpan.textContent = d.name;
            var pctSpan = document.createElement('span');
            pctSpan.textContent = d.pct + '%';
            nameRow.appendChild(nameSpan);
            nameRow.appendChild(pctSpan);

            var track = document.createElement('div');
            track.className = 'swatch-bar-track';
            var fill = document.createElement('div');
            fill.className = 'swatch-bar-fill';
            fill.style.width = Math.min(d.pct, 100) + '%';
            fill.style.background = d.hex;
            track.appendChild(fill);

            meta.appendChild(nameRow);
            meta.appendChild(track);
            row.appendChild(dot);
            row.appendChild(meta);
            wrap.appendChild(row);
        });

        heading.insertAdjacentElement('afterend', wrap);
        if (caption) heading.insertAdjacentElement('afterend', caption);
        table.remove();
    }

    function enhanceToneDistribution() {
        var heading = findHeading('Tone Distribution');
        if (!heading) return;

        var table = heading.nextElementSibling;
        if (!table || table.tagName !== 'TABLE') return;

        var segments = [];
        tableRows(table).forEach(function (row) {
            var cells = row.querySelectorAll('td');
            if (cells.length < 2) return;
            var tone = cells[0].textContent.trim();
            var pct = parseFloat(cells[1].textContent);
            if (isNaN(pct)) return;
            segments.push({ tone: tone, pct: pct, color: TONE_COLORS[tone.toLowerCase()] || '#999' });
        });
        if (!segments.length) return;

        var bar = document.createElement('div');
        bar.className = 'tone-bar';
        var legend = document.createElement('div');
        legend.className = 'tone-legend';

        segments.forEach(function (seg) {
            var seg_el = document.createElement('div');
            seg_el.className = 'tone-seg';
            seg_el.style.width = Math.min(seg.pct, 100) + '%';
            seg_el.style.background = seg.color;
            seg_el.textContent = seg.pct + '%';
            bar.appendChild(seg_el);

            var item = document.createElement('span');
            var dot = document.createElement('i');
            dot.style.background = seg.color;
            item.appendChild(dot);
            item.appendChild(document.createTextNode(seg.tone));
            legend.appendChild(item);
        });

        heading.insertAdjacentElement('afterend', legend);
        heading.insertAdjacentElement('afterend', bar);
        table.remove();
    }

    function listField(ul, prefix) {
        if (!ul) return '';
        var lis = ul.querySelectorAll('li');
        for (var i = 0; i < lis.length; i++) {
            var text = lis[i].textContent.trim();
            if (text.toLowerCase().indexOf(prefix.toLowerCase()) === 0) {
                return text.slice(prefix.length).trim();
            }
        }
        return '';
    }

    function enhanceSampleImages() {
        var heading = findHeading('Sample Images');
        if (!heading) return;

        var clusters = [];
        var current = null;
        var node = heading.nextElementSibling;

        while (node && !/^H[23]$/.test(node.tagName)) {
            var next = node.nextElementSibling;
            if (node.tagName === 'H4') {
                current = { nodes: [node], img: null, blockquote: null, ul: null };
                clusters.push(current);
            } else if (current) {
                current.nodes.push(node);
                if (node.tagName === 'IMG' && !current.img) current.img = node;
                if (node.tagName === 'BLOCKQUOTE' && !current.blockquote) current.blockquote = node;
                if (node.tagName === 'UL' && !current.ul) current.ul = node;
            }
            node = next;
        }
        if (!clusters.length) return;

        var grid = document.createElement('div');
        grid.className = 'photo-grid';

        clusters.forEach(function (c) {
            if (!c.img) return;
            var caption = listField(c.ul, 'Caption:');
            if (!caption && c.blockquote) {
                caption = c.blockquote.textContent.replace('<hyperlink>', '').trim();
            }
            var keywords = listField(c.ul, 'Keywords:');

            var card = document.createElement('div');
            card.className = 'photo-card';

            var imgWrap = document.createElement('div');
            imgWrap.className = 'photo-img-wrap';
            var img = c.img.cloneNode(true);
            img.removeAttribute('style');
            imgWrap.appendChild(img);
            card.appendChild(imgWrap);

            if (caption || keywords) {
                var info = document.createElement('div');
                info.className = 'photo-info';
                if (caption) {
                    var cap = document.createElement('p');
                    cap.className = 'photo-caption';
                    cap.textContent = caption;
                    info.appendChild(cap);
                }
                if (keywords) {
                    var kwWrap = document.createElement('div');
                    kwWrap.className = 'photo-keywords';
                    keywords.split(',').forEach(function (kw) {
                        kw = kw.trim();
                        if (!kw) return;
                        var tag = document.createElement('span');
                        tag.className = 'photo-keyword';
                        tag.textContent = kw;
                        kwWrap.appendChild(tag);
                    });
                    info.appendChild(kwWrap);
                }
                card.appendChild(info);
            }
            grid.appendChild(card);
        });

        heading.insertAdjacentElement('afterend', grid);
        clusters.forEach(function (c) {
            c.nodes.forEach(function (n) {
                if (n.parentNode) n.parentNode.removeChild(n);
            });
        });
    }

    function enhanceBrandGuidelines() {
        var heading = null;
        document.querySelectorAll('.content-section h2').forEach(function (h) {
            if (h.textContent.trim() === 'Brand Guidelines') heading = h;
        });
        if (!heading) return;

        var wrap = document.createElement('div');
        wrap.className = 'guideline-wrap';

        var toRemove = [];
        var yearBlock = null;
        var cardGrid = null;
        var node = heading.nextElementSibling;

        while (node && node.tagName !== 'H2') {
            var next = node.nextElementSibling;
            toRemove.push(node);

            if (node.tagName === 'H3') {
                yearBlock = document.createElement('div');
                yearBlock.className = 'guideline-year-block';
                var yearTitle = document.createElement('h3');
                yearTitle.className = 'guideline-year-title';
                yearTitle.textContent = node.textContent;
                yearBlock.appendChild(yearTitle);
                wrap.appendChild(yearBlock);
                cardGrid = null;
            } else if (node.tagName === 'H4' && yearBlock) {
                var groupLabel = document.createElement('h4');
                groupLabel.className = 'guideline-group-label';
                groupLabel.textContent = node.textContent;
                yearBlock.appendChild(groupLabel);
                cardGrid = document.createElement('div');
                cardGrid.className = 'guideline-card-grid';
                yearBlock.appendChild(cardGrid);
            } else if (node.tagName === 'H5') {
                // A lone H5 with no preceding H4 still gets its own grid,
                // rather than being silently dropped.
                if (!yearBlock) {
                    yearBlock = document.createElement('div');
                    yearBlock.className = 'guideline-year-block';
                    wrap.appendChild(yearBlock);
                }
                if (!cardGrid) {
                    cardGrid = document.createElement('div');
                    cardGrid.className = 'guideline-card-grid';
                    yearBlock.appendChild(cardGrid);
                }
                var card = document.createElement('div');
                card.className = 'guideline-card';
                var cardTitle = document.createElement('h5');
                cardTitle.className = 'guideline-card-title';
                cardTitle.textContent = node.textContent;
                card.appendChild(cardTitle);

                // Pull in everything until the next heading — usually one
                // <ul>, but this works just as well for plain paragraphs.
                var content = next;
                while (content && !/^H[2-5]$/.test(content.tagName)) {
                    var contentNext = content.nextElementSibling;
                    card.appendChild(content);
                    content = contentNext;
                }
                cardGrid.appendChild(card);
                next = content;
            }
            node = next;
        }

        heading.insertAdjacentElement('afterend', wrap);
        toRemove.forEach(function (n) {
            if (n.parentNode) n.parentNode.removeChild(n);
        });
    }

    function init() {
        enhanceColorAnalysis();
        enhanceToneDistribution();
        enhanceSampleImages();
        enhanceBrandGuidelines();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
