// Client-side MLIR highlighting.
// GitHub Pages pins Rouge 3.30, which has no MLIR lexer, so ```mlir fences are
// emitted as a bare <pre><code class="language-mlir">. This script tokenizes
// them and rewraps them in the same markup Rouge produces, so the theme's
// existing syntax colors and code-block styling apply.
(function () {
  var TYPES = /^(?:[fiu]\d+|bf16|tf32|index|none|tensor|memref|vector|complex|tuple)$/;
  var KEYWORDS = /^(?:func|module|return|loc|true|false|attributes|to|step|iter_args|ins|outs|dense)$/;

  var rules = [
    [/^\/\/[^\n]*/, 'c1'],                                   // comment
    [/^"(?:[^"\\]|\\.)*"/, 's2'],                             // string
    [/^%[\w$.\-]+(?:#\d+)?/, 'nv'],                           // SSA value
    [/^@[\w$.\-]+/, 'nf'],                                    // symbol
    [/^\^[\w$.\-]+/, 'nl'],                                   // block label
    [/^#[\w$.\-]+/, 'na'],                                    // attribute alias / dialect attr
    [/^![\w$.\-]+/, 'kt'],                                    // dialect type
    [/^-?(?:0x[0-9a-fA-F]+|\d+\.\d*(?:[eE][+-]?\d+)?|\d+)/, 'm'], // number
    [/^[A-Za-z_][\w$]*(?:\.[\w$]+)+/, 'k'],                   // dialect.op
    [/^[A-Za-z_][\w$]*/, null],                               // identifier (classified below)
    [/^(?:->|[=:,()<>\[\]{}*])/, 'p'],                       // punctuation
  ];

  function esc(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function highlight(src) {
    var out = '';
    while (src.length) {
      var matched = false;
      for (var i = 0; i < rules.length; i++) {
        var m = rules[i][0].exec(src);
        if (!m) continue;
        var tok = m[0], cls = rules[i][1];
        if (cls === null) cls = TYPES.test(tok) ? 'kt' : KEYWORDS.test(tok) ? 'k' : '';
        out += cls ? '<span class="' + cls + '">' + esc(tok) + '</span>' : esc(tok);
        src = src.slice(tok.length);
        matched = true;
        break;
      }
      if (!matched) { out += esc(src[0]); src = src.slice(1); }
    }
    return out;
  }

  document.querySelectorAll('pre > code.language-mlir').forEach(function (code) {
    var pre = code.parentNode;
    var outer = document.createElement('div');
    outer.className = 'language-mlir highlighter-rouge';
    var inner = document.createElement('div');
    inner.className = 'highlight';
    pre.className = 'highlight';
    code.innerHTML = highlight(code.textContent);
    pre.parentNode.replaceChild(outer, pre);
    inner.appendChild(pre);
    outer.appendChild(inner);
  });
})();
