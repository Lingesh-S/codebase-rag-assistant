import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Segmented } from "@/components/ui/segmented";
import { StatusDot } from "@/components/ui/status-dot";

afterEach(cleanup);

const modes = [
  { value: "agent", label: "Agent" },
  { value: "oneshot", label: "Quick" },
] as const;

describe("Segmented", () => {
  it("marks the chosen option and reports a new choice", () => {
    const change = vi.fn();
    render(<Segmented label="Answer mode" value="agent" options={[...modes]} onChange={change} />);
    expect(screen.getByRole("radio", { name: "Agent" }).getAttribute("aria-checked")).toBe("true");
    expect(screen.getByRole("radio", { name: "Quick" }).getAttribute("aria-checked")).toBe("false");
    fireEvent.click(screen.getByRole("radio", { name: "Quick" }));
    expect(change).toHaveBeenCalledWith("oneshot");
  });

  it("moves the choice with the arrow keys", () => {
    const change = vi.fn();
    render(<Segmented label="Answer mode" value="agent" options={[...modes]} onChange={change} />);
    fireEvent.keyDown(screen.getByRole("radio", { name: "Agent" }), { key: "ArrowRight" });
    expect(change).toHaveBeenCalledWith("oneshot");
  });
});

describe("StatusDot", () => {
  it("names each index state for screen readers", () => {
    render(
      <>
        <StatusDot status="ready" />
        <StatusDot status="failed" />
        <StatusDot status="indexing" />
        <StatusDot status="not_indexed" />
      </>,
    );
    for (const label of ["Ready", "Index failed", "Indexing", "Not indexed"]) expect(screen.getByText(label)).toBeTruthy();
  });
});
