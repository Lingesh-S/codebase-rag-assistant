// @vitest-environment node
import { describe, expect, it } from "vitest";
import { highlight } from "@/lib/highlight";

describe("highlight", () => {
  it("keeps one entry per line with the text intact", { timeout: 30000 }, async () => {
    const code = "def add(a, b):\n\n    return a + b";
    for (const language of ["python", "sol", "no-such-language"]) {
      const lines = await highlight(code, language);
      expect(lines.map((line) => line.map((token) => token.text).join(""))).toEqual(code.split("\n"));
    }
  });
});
