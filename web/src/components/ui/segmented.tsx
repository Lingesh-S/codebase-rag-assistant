// web/src/components/ui/segmented.tsx
"use client";

import type { KeyboardEvent } from "react";

type Option<T extends string> = { value: T; label: string };

type Props<T extends string> = {
  label: string;
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
  disabled?: boolean;
};

/** A small radio group drawn as joined buttons, for choices with two or three options. */
export function Segmented<T extends string>({ label, value, options, onChange, disabled }: Props<T>) {
  function move(event: KeyboardEvent, step: number) {
    event.preventDefault();
    const at = options.findIndex((option) => option.value === value);
    onChange(options[(at + step + options.length) % options.length].value);
  }

  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-lg border bg-background p-0.5">
      {options.map((option) => {
        const chosen = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={chosen}
            tabIndex={chosen ? 0 : -1}
            disabled={disabled}
            onClick={() => onChange(option.value)}
            onKeyDown={(event) => {
              if (event.key === "ArrowRight" || event.key === "ArrowDown") move(event, 1);
              if (event.key === "ArrowLeft" || event.key === "ArrowUp") move(event, -1);
            }}
            className="rounded-md px-2.5 py-0.5 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-2 disabled:opacity-50 aria-checked:bg-panel-2 aria-checked:text-foreground"
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}
