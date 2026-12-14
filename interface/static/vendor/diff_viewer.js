/**
 * Vendored Zero-Build Side-by-Side Diff Renderer (Phase 4 Wave D — Item D3).
 * Zero external dependencies; escapes all HTML entities before rendering.
 */
(function (global) {
  "use strict";

  function escapeHtml(text) {
    return String(text == null ? "" : text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderSideBySideDiff(rows, options) {
    var opts = options || {};
    var leftTitle = escapeHtml(opts.leftTitle || "Baseline");
    var rightTitle = escapeHtml(opts.rightTitle || "Candidate");
    var out = [
      '<div class="sbs-diff-wrap"><table class="sbs-diff"><thead><tr>',
      '<th class="ln">#</th><th>' + leftTitle + "</th>",
      '<th class="ln">#</th><th>' + rightTitle + "</th>",
      "</tr></thead><tbody>",
    ];
    if (!rows || !rows.length) {
      out.push('<tr><td colspan="4" class="muted">No lines to compare.</td></tr>');
    } else {
      for (var i = 0; i < rows.length; i++) {
        var r = rows[i];
        var cls = "diff-" + escapeHtml(r.kind || "same");
        var lCls = r.kind === "removed" || r.kind === "changed" ? "cell-rem" : "";
        var rCls = r.kind === "added" || r.kind === "changed" ? "cell-add" : "";
        out.push(
          '<tr class="' + cls + '">' +
            '<td class="ln">' + (r.left_no != null ? r.left_no : "") + "</td>" +
            '<td class="code ' + lCls + '"><pre>' + escapeHtml(r.left || "") + "</pre></td>" +
            '<td class="ln">' + (r.right_no != null ? r.right_no : "") + "</td>" +
            '<td class="code ' + rCls + '"><pre>' + escapeHtml(r.right || "") + "</pre></td>" +
          "</tr>"
        );
      }
    }
    out.push("</tbody></table></div>");
    return out.join("");
  }

  global.EvalDiffViewer = {
    escapeHtml: escapeHtml,
    renderSideBySideDiff: renderSideBySideDiff,
  };
})(window);
