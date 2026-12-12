import { CollapsibleCard } from "@chatacadien/ui";
import { BookOpen } from "lucide-react";
import { useState } from "react";
import { type AppStrings, COVERED_FAMILIES } from "../i18n";

interface RecordsPanelProps {
  strings: AppStrings;
  defaultOpen?: boolean;
}

export function RecordsPanel({ strings, defaultOpen = false }: RecordsPanelProps) {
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
      bodyClassName="space-y-3.5 border-t border-[var(--border-subtle)] px-4 py-3.5 text-sm"
    >
      <div className="space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
            {strings.records}
          </h3>
          <span className="tabular-nums rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 text-[0.7rem] font-medium text-[var(--text-secondary)]">
            {normalized
              ? `${matches.length} / ${COVERED_FAMILIES.length}`
              : COVERED_FAMILIES.length}
          </span>
        </div>
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={strings.surname}
          aria-label={strings.surname}
          className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-page)] px-3 py-1.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] transition-[border-color,box-shadow] duration-150 ease-out focus:border-[var(--accent)] focus:outline-none"
        />
        {matches.length > 0 ? (
          <div className="flex flex-wrap gap-1.5">
            {matches.map((family) => (
              <span
                key={family}
                className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-page)] px-2 py-0.5 text-xs font-medium text-[var(--text-secondary)]"
              >
                {family}
              </span>
            ))}
          </div>
        ) : (
          <p className="text-xs text-[var(--text-muted)]">{strings.noSurname}</p>
        )}
        <p className="text-xs italic text-[var(--text-muted)]">
          {strings.recordsCaption}
        </p>
      </div>

      <div className="space-y-1.5 border-t border-[var(--border-subtle)] pt-3">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
          Centre d’études acadiennes Anselme-Chiasson (CEAAC)
        </h3>
        <ul className="list-disc space-y-1 pl-4 text-xs text-[var(--text-secondary)]">
          {strings.centreDocuments.map((doc) => (
            <li key={doc}>{doc}</li>
          ))}
        </ul>
      </div>
    </CollapsibleCard>
  );
}
