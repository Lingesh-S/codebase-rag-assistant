// web/src/lib/languages.ts

// One colour per common language, for the dot beside each file in the tree.
const COLORS: Record<string, string> = {
  py: "#4f8cff",
  ipynb: "#4f8cff",
  js: "#d4a72c",
  jsx: "#d4a72c",
  mjs: "#d4a72c",
  ts: "#2f9e9e",
  tsx: "#2f9e9e",
  json: "#a371f7",
  yaml: "#a371f7",
  yml: "#a371f7",
  toml: "#a371f7",
  md: "#8b949e",
  rst: "#8b949e",
  go: "#3fb9d8",
  rs: "#de7b4a",
  java: "#e5704b",
  kt: "#b07cf0",
  rb: "#e0525c",
  php: "#7d7fd6",
  c: "#7d8fa8",
  h: "#7d8fa8",
  cpp: "#e25c9a",
  hpp: "#e25c9a",
  cs: "#57a64a",
  html: "#e5704b",
  css: "#4f8cff",
  sh: "#57a64a",
  sql: "#d4a72c",
};

export function languageColor(path: string): string {
  const name = path.split("/").at(-1) ?? "";
  const ext = name.includes(".") ? name.split(".").at(-1)!.toLowerCase() : "";
  return COLORS[ext] ?? "var(--faint)";
}
