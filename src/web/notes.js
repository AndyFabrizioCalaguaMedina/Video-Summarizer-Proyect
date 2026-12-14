/**
 * Pure Markdown formatter for exporting the active Q&A conversation.
 * Zero dependencies; runs in both browser (embedded inline) and Node (tests).
 */

function neutralizeMarkdownAndHtml(text) {
  return String(text || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/([\\`*_[\]~#])/g, '\\$1');
}

function neutralizeInline(text) {
  const collapsed = String(text || '').replace(/\r?\n+/g, ' ').trim();
  return neutralizeMarkdownAndHtml(collapsed);
}

function neutralizeBlock(text) {
  const normalized = String(text || '').replace(/\r\n/g, '\n').trim();
  if (!normalized) return '';
  return normalized
    .split('\n')
    .map((line) => {
      const safe = neutralizeMarkdownAndHtml(line);
      return safe.replace(/^(\s*)([-+])(\s+)/, '$1\\$2$3');
    })
    .join('\n');
}

function isExportableEntry(entry) {
  if (!entry || typeof entry !== 'object') return false;
  if (entry.pending === true) return false;
  if (entry.status === 'pending' || entry.status === 'error') return false;
  if (entry.error) return false;
  const question = typeof entry.question === 'string' ? entry.question.trim() : '';
  const answer = typeof entry.answer === 'string' ? entry.answer.trim() : '';
  return Boolean(question && answer);
}

function formatQaNotesMarkdown(entries) {
  if (!Array.isArray(entries)) return '';
  const exportable = entries.filter(isExportableEntry);
  if (exportable.length === 0) return '';

  const sections = ['# Notas de preguntas'];

  for (const entry of exportable) {
    const lines = [];
    lines.push('## ' + neutralizeInline(entry.question));
    lines.push('');

    if (entry.found === false) {
      lines.push('No aparece en el video.');
      lines.push('');
    }
    if (entry.grounding === 'summary') {
      lines.push('Basado en el resumen del video.');
      lines.push('');
    }

    lines.push(neutralizeBlock(entry.answer));
    lines.push('');

    const rawCitations = Array.isArray(entry.citations) ? entry.citations : [];
    const validCitations = rawCitations.filter((c) => {
      if (!c || typeof c !== 'object') return false;
      const t = typeof c.time === 'string' ? c.time.trim() : '';
      const q = typeof c.quote === 'string' ? c.quote.trim() : '';
      return Boolean(t || q);
    });

    if (validCitations.length > 0) {
      for (const cite of validCitations) {
        const time = neutralizeInline(cite.time);
        const quote = neutralizeInline(cite.quote);
        if (time && quote) {
          lines.push('- ' + time + ' — «' + quote + '»');
        } else if (time) {
          lines.push('- ' + time);
        } else {
          lines.push('- «' + quote + '»');
        }
      }
    } else {
      lines.push('Sin citas en el video.');
    }

    sections.push(lines.join('\n'));
  }

  return sections.join('\n\n') + '\n';
}

if (typeof globalThis !== 'undefined') {
  globalThis.formatQaNotesMarkdown = formatQaNotesMarkdown;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    formatQaNotesMarkdown,
    neutralizeInline,
    neutralizeBlock,
  };
}
