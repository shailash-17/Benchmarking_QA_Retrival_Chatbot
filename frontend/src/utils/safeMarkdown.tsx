/**
 * Pure React Markdown renderer with zero `dangerouslySetInnerHTML`.
 * Safely renders headings, paragraphs, lists, tables, blockquotes, inline code,
 * bold/italic, horizontal rules, and fenced code blocks without executing HTML/scripts.
 */

import React from 'react';

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  let i = 0;
  let key = 0;
  let buf = '';

  const flush = () => {
    if (buf) {
      nodes.push(buf);
      buf = '';
    }
  };

  while (i < text.length) {
    // 1) Inline code span (`...`)
    if (text[i] === '`') {
      const end = text.indexOf('`', i + 1);
      if (end !== -1) {
        flush();
        nodes.push(
          <code
            key={key++}
            className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[0.85em] text-slate-800"
          >
            {text.slice(i + 1, end)}
          </code>,
        );
        i = end + 1;
        continue;
      }
    }

    // 2) Bold span (**...**) — skips `*` inside backtick code spans
    if (text.startsWith('**', i) && text[i + 2] && text[i + 2] !== ' ') {
      let j = i + 2;
      let end = -1;
      while (j < text.length) {
        if (text[j] === '`') {
          const ce = text.indexOf('`', j + 1);
          if (ce !== -1) {
            j = ce + 1;
            continue;
          }
        }
        if (text.startsWith('**', j) && text[j - 1] !== ' ') {
          end = j;
          break;
        }
        j++;
      }
      if (end !== -1) {
        flush();
        nodes.push(
          <strong key={key++} className="font-semibold text-slate-900">
            {renderInline(text.slice(i + 2, end))}
          </strong>,
        );
        i = end + 2;
        continue;
      }
    }

    // 3) Italic span (*...*) — skips `*` inside backtick code spans (handles *`code`*!)
    if (text[i] === '*' && text[i + 1] && text[i + 1] !== ' ' && text[i + 1] !== '*') {
      let j = i + 1;
      let end = -1;
      while (j < text.length) {
        if (text[j] === '`') {
          const ce = text.indexOf('`', j + 1);
          if (ce !== -1) {
            j = ce + 1;
            continue;
          }
        }
        if (text[j] === '*' && text[j - 1] !== ' ') {
          end = j;
          break;
        }
        j++;
      }
      if (end !== -1) {
        flush();
        nodes.push(
          <em key={key++} className="italic">
            {renderInline(text.slice(i + 1, end))}
          </em>,
        );
        i = end + 1;
        continue;
      }
    }

    buf += text[i];
    i++;
  }
  flush();
  return nodes;
}

export function SafeMarkdown({ markdown }: { markdown: string }): React.ReactElement {
  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  const elements: React.ReactNode[] = [];
  let i = 0;
  let key = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (line.trim().startsWith('```')) {
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i++;
      }
      i++;
      elements.push(
        <pre
          key={key++}
          className="my-3 overflow-x-auto rounded-lg bg-slate-900 p-3 font-mono text-xs leading-relaxed text-slate-100"
        >
          <code>{codeLines.join('\n')}</code>
        </pre>,
      );
      continue;
    }

    if (line.trim() === '') {
      i++;
      continue;
    }

    if (/^---+$/.test(line.trim())) {
      elements.push(<hr key={key++} className="my-5 border-slate-200" />);
      i++;
      continue;
    }

    const headingMatch = line.match(/^(#{1,4})\s+(.*)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = renderInline(headingMatch[2]);
      if (level === 1) {
        elements.push(
          <h1 key={key++} className="mb-3 mt-2 text-xl font-bold text-slate-900">
            {content}
          </h1>,
        );
      } else if (level === 2) {
        elements.push(
          <h2 key={key++} className="mb-2 mt-6 border-b border-slate-200 pb-1 text-base font-semibold text-slate-900">
            {content}
          </h2>,
        );
      } else if (level === 3) {
        elements.push(
          <h3 key={key++} className="mb-1.5 mt-4 text-sm font-semibold text-slate-800">
            {content}
          </h3>,
        );
      } else {
        elements.push(
          <h4 key={key++} className="mb-1 mt-3 text-xs font-semibold uppercase tracking-wide text-slate-700">
            {content}
          </h4>,
        );
      }
      i++;
      continue;
    }

    if (line.startsWith('>')) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].startsWith('>')) {
        quoteLines.push(lines[i].replace(/^>\s?/, ''));
        i++;
      }
      elements.push(
        <blockquote
          key={key++}
          className="my-3 border-l-4 border-accent-500 bg-accent-50/60 px-4 py-2 text-sm text-slate-700"
        >
          {renderInline(quoteLines.join(' '))}
        </blockquote>,
      );
      continue;
    }

    // Markdown table
    if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      const parseRow = (rowLine: string): string[] =>
        rowLine
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((c) => c.trim());
      const header = parseRow(line);
      i += 2;
      const body: string[][] = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
        body.push(parseRow(lines[i]));
        i++;
      }
      elements.push(
        <div key={key++} className="table-scroll my-3 rounded-lg border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50">
              <tr>
                {header.map((cell, ci) => (
                  <th key={ci} className="px-3 py-2 text-left font-semibold text-slate-700">
                    {renderInline(cell)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {body.map((row, ri) => (
                <tr key={ri}>
                  {row.map((cell, ci) => (
                    <td key={ci} className="px-3 py-2 text-slate-700">
                      {renderInline(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ''));
        i++;
      }
      elements.push(
        <ul key={key++} className="my-2 list-disc space-y-1 pl-5 text-sm leading-relaxed text-slate-700">
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
        i++;
      }
      elements.push(
        <ol key={key++} className="my-2 list-decimal space-y-1.5 pl-5 text-sm leading-relaxed text-slate-700">
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !lines[i].startsWith('#') &&
      !lines[i].startsWith('>') &&
      !lines[i].trim().startsWith('```') &&
      !/^\s*[-*]\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i++;
    }
    elements.push(
      <p key={key++} className="my-2 text-sm leading-relaxed text-slate-700">
        {renderInline(paraLines.join(' '))}
      </p>,
    );
  }

  return <div className="space-y-0.5">{elements}</div>;
}
