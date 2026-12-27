// web/src/lib/highlight.ts
// Shiki loads grammars on demand, so only the languages that are opened are downloaded.

import type { CSSProperties } from "react";
import { bundledLanguages, codeToTokens, type BundledLanguage } from "shiki";

export type HighlightedLine = { text: string; style?: CSSProperties }[];

// Names the API uses that Shiki knows under another one.
const ALIASES: Record<string, string> = { sol: "solidity", shell: "bash", latex: "tex" };

export async function highlight(code: string, language: string): Promise<HighlightedLine[]> {
  const name = ALIASES[language] ?? language;
  const lang = name in bundledLanguages ? (name as BundledLanguage) : "text";
  const { tokens } = await codeToTokens(code, {
    lang: lang as BundledLanguage,
    themes: { light: "github-light-default", dark: "github-dark-default" },
    defaultColor: false,
  });
  return tokens.map((line) =>
    line.map((token) => ({ text: token.content, style: token.htmlStyle as CSSProperties | undefined })),
  );
}
