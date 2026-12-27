// web/src/lib/citations.ts

// Code is matched first so that an index such as a[1] is never read as a citation.
const CODE_OR_CITATION = /(```[\s\S]*?(?:```|$)|`[^`\n]*`)|\[(\d+)\]/g;

export function linkCitations(text: string, sourceCount: number): string {
  return text.replace(CODE_OR_CITATION, (match, code: string | undefined, number: string | undefined) => {
    const n = Number(number);
    return code === undefined && n >= 1 && n <= sourceCount ? `[${n}](#cite-${n})` : match;
  });
}
