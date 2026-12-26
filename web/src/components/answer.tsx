// web/src/components/answer.tsx
"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Source } from "@/lib/api";
import { linkCitations } from "@/lib/citations";

export function sourceLabel(source: Source): string {
  return `Source ${source.n}: ${source.source} lines ${source.start_line} to ${source.end_line}`;
}

type Props = { text: string; sources: Source[]; onCite: (source: Source) => void };

export function Answer({ text, sources, onCite }: Props) {
  return (
    <div className="answer">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a({ href, children }) {
            const source = href?.startsWith("#cite-") ? sources[Number(href.slice(6)) - 1] : undefined;
            if (!source) {
              return (
                <a href={href} target="_blank" rel="noreferrer">
                  {children}
                </a>
              );
            }
            return (
              <button type="button" className="cite" aria-label={sourceLabel(source)} onClick={() => onCite(source)}>
                {children}
              </button>
            );
          },
          // An image in a model's reply would be fetched from wherever it points, so show its text only.
          img: ({ alt }) => <span>{alt}</span>,
        }}
      >
        {linkCitations(text, sources.length)}
      </ReactMarkdown>
    </div>
  );
}
