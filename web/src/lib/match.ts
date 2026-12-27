// web/src/lib/match.ts

function inOrder(needle: string, haystack: string): boolean {
  let at = 0;
  for (const char of haystack) if (char === needle[at] && ++at === needle.length) return true;
  return false;
}

/**
 * Paths matching what was typed, best first: a file name starting with it, then a file name containing it,
 * then a path containing it, then a path holding its letters in order. Shorter paths win ties.
 */
export function matchFiles(query: string, paths: string[], limit = 20): string[] {
  const needle = query.trim().toLowerCase();
  if (!needle) return paths.slice(0, limit);
  const ranked: [number, string][] = [];
  for (const path of paths) {
    const lower = path.toLowerCase();
    const name = lower.slice(lower.lastIndexOf("/") + 1);
    const rank = name.startsWith(needle)
      ? 0
      : name.includes(needle)
        ? 1
        : lower.includes(needle)
          ? 2
          : inOrder(needle, lower)
            ? 3
            : -1;
    if (rank >= 0) ranked.push([rank, path]);
  }
  ranked.sort((a, b) => a[0] - b[0] || a[1].length - b[1].length || a[1].localeCompare(b[1]));
  return ranked.slice(0, limit).map(([, path]) => path);
}
