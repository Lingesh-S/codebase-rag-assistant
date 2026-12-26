// web/src/components/brand.tsx

/** The product's mark and name; a button back to the start page when onHome is given. */
export function Brand({ onHome }: { onHome?: () => void }) {
  const content = (
    <>
      <span aria-hidden className="brand-mark" />
      <span className="font-semibold tracking-tight">Codebase RAG</span>
    </>
  );
  if (!onHome) return <div className="flex shrink-0 items-center gap-2">{content}</div>;
  return (
    <button
      type="button"
      onClick={onHome}
      title="Back to the start page"
      className="flex shrink-0 items-center gap-2 rounded-md focus-visible:outline-2 focus-visible:outline-offset-2"
    >
      {content}
    </button>
  );
}
