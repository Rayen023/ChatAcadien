import { CollapsibleCard } from "@chatacadien/ui";
import { BookOpen, FileText, Search, X } from "lucide-react";
import { useRef, useState } from "react";
import { type AppStrings, COVERED_FAMILIES } from "../i18n";

interface RecordsPanelProps {
  strings: AppStrings;
  defaultOpen?: boolean;
}

export function RecordsPanel({
  strings,
  defaultOpen = false,
}: RecordsPanelProps) {
  const search = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState("");

  const normalized = query.trim().toLowerCase();
  const matches = COVERED_FAMILIES.filter((name) =>
    name.toLowerCase().includes(normalized),
  );

  return (
    <CollapsibleCard
      title={strings.documents}
      icon={<BookOpen className="h-4 w-4" />}
      defaultOpen={defaultOpen}
      bodyClassName="space-y-3 border-t border-[var(--border-subtle)] p-3 text-xs"
    >
      <div className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-[0.68rem] font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
            {strings.records}
          </h2>
          <span
            role="status"
            className="tabular-nums shrink-0 rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[0.68rem] font-medium text-[var(--text-secondary)]"
          >
            {normalized
              ? `${matches.length}/${COVERED_FAMILIES.length}`
              : COVERED_FAMILIES.length}
          </span>
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            ref={search}
            name="surname"
            autoComplete="off"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={strings.surname + " (LeBlanc)…"}
            aria-label={strings.surname}
            className="w-full rounded border border-[var(--border-strong)] bg-[var(--bg-page)] py-1.5 pr-7 pl-8 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] transition-[border-color] duration-150 ease-out focus:border-[var(--accent)]"
          />
          {query && (
            <button
              type="button"
              onClick={() => {
                search.current?.focus();
                setQuery("");
              }}
              aria-label={strings.clearSurname}
              className="absolute top-1/2 right-1.5 -translate-y-1/2 rounded p-1 text-[var(--text-muted)] transition-[background-color,color] duration-150 ease-out hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
            >
              <X className="h-3 w-3" />
            </button>
          )}
        </div>

        {matches.length > 0 ? (
          <div className="max-h-40 overflow-y-auto rounded border border-[var(--border-subtle)] bg-[var(--bg-page)] p-2">
            <div className="flex flex-wrap gap-1.5">
              {matches.map((family) => (
                <span
                  key={family}
                  className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-0.5 text-[0.72rem] font-medium text-[var(--text-secondary)]"
                >
                  {family}
                </span>
              ))}
            </div>
          </div>
        ) : (
          <p className="py-1 text-xs text-[var(--text-muted)]">
            {strings.noSurname}
          </p>
        )}

        <p className="text-[0.7rem] leading-snug italic text-[var(--text-muted)]">
          {strings.recordsCaption}
        </p>
      </div>

      <div className="space-y-1.5 border-t border-[var(--border-subtle)] pt-3">
        <h2
          lang="fr"
          className="text-[0.68rem] font-semibold uppercase tracking-wide text-[var(--text-secondary)]"
        >
          Centre d’études acadiennes Anselme-Chiasson (CEAAC)
        </h2>
        <ul className="space-y-1">
          {strings.centreDocuments.map((doc) => (
            <li
              key={doc}
              className="flex items-center gap-2 rounded bg-[var(--bg-subtle)]/60 px-2.5 py-1.5 text-xs text-[var(--text-secondary)]"
            >
              <FileText className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
              <span>{doc}</span>
            </li>
          ))}
        </ul>
      </div>
    </CollapsibleCard>
  );
}
