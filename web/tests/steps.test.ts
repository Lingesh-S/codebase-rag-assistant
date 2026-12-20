import { describe, expect, it } from "vitest";
import { stepKind, stepSummary } from "@/lib/steps";

describe("stepKind", () => {
  it.each([
    ["Searching: password hashing", "search"],
    ["Searching the codebase", "search"],
    ["Reading api/app.py lines 40-80", "read"],
    ["Listing the repository root", "list"],
    ["Searching for /hash_\\w+/", "grep"],
    ["Finding callers of verify_password", "graph"],
    ["Finding references to Signer", "graph"],
    ["Rewriting the follow-up question", "rewrite"],
    ["Writing the answer", "write"],
    ["Answering with a single search instead", "write"],
    ["Something new", "other"],
  ])("%s is a %s step", (label, kind) => {
    expect(stepKind(label)).toBe(kind);
  });
});

describe("stepSummary", () => {
  it("counts each file read once", () => {
    const labels = ["Searching: x", "Reading a.py lines 1-9", "Reading a.py lines 20-30", "Reading b.py lines 1-5"];
    expect(stepSummary(labels)).toBe("Searched the code and read 2 files");
  });

  it("says one file in the singular", () => {
    expect(stepSummary(["Searching: x", "Reading a.py lines 1-9"])).toBe("Searched the code and read 1 file");
  });

  it("says only that it searched when nothing was read", () => {
    expect(stepSummary(["Searching the codebase", "Writing the answer"])).toBe("Searched the code");
  });
});
