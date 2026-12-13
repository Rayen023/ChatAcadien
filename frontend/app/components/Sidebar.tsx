import {
  CollapsibleCard,
  ConfirmButton,
  type Language,
  NEW_CHAT_COPY,
  RelatedAppsPanel,
} from "@chatacadien/ui";
import { Calendar, Mail, X } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import type { AppStrings } from "../i18n";
import { RecordsPanel } from "./RecordsPanel";

interface SidebarContentProps {
  language: Language;
  strings: AppStrings;
  hasMessages: boolean;
  yearsLimit: number | null;
  onYearsLimitChange: (year: number | null) => void;
  onResetChat: () => void;
  onOpenContact: () => void;
  onCloseMobile: () => void;
}

const MIN_YEAR = 1901;
const MAX_YEAR = new Date().getFullYear();

export function SidebarContent({
  language,
  strings,
  hasMessages,
  yearsLimit,
  onYearsLimitChange,
  onResetChat,
  onOpenContact,
  onCloseMobile,
}: SidebarContentProps) {
  const input = useRef<HTMLInputElement>(null);
  const hint = useId();
  const [yearInput, setYearInput] = useState(yearsLimit?.toString() ?? "");
  const yearError =
    !!yearInput &&
    (Number(yearInput) < MIN_YEAR || Number(yearInput) > MAX_YEAR);
  useEffect(() => {
    setYearInput((current) => {
      if (yearsLimit !== null) return String(yearsLimit);
      // Keep incomplete input visible when the applied filter is removed.
      return Number(current) >= MIN_YEAR && Number(current) <= MAX_YEAR
        ? ""
        : current;
    });
  }, [yearsLimit]);
  const handleYearChange = (raw: string) => {
    const digits = raw.replace(/\D/g, "").slice(0, 4);
    const year = Number(digits);
    const valid = year >= MIN_YEAR && year <= MAX_YEAR;
    setYearInput(digits);
    const next = valid ? year : null;
    if (next !== yearsLimit) onYearsLimitChange(next);
  };
  const handleClearYear = () => handleYearChange("");

  return (
    <div className="space-y-4">
      <ConfirmButton
        {...NEW_CHAT_COPY[language]}
        disabled={!hasMessages}
        onConfirm={() => {
          onResetChat();
          onCloseMobile();
        }}
      />

      <hr className="border-[var(--border-subtle)]" />

      <RecordsPanel strings={strings} />

      <button
        type="button"
        onClick={() => {
          onOpenContact();
          onCloseMobile();
        }}
        className="flex w-full items-center justify-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-sm font-medium text-[var(--text-primary)] shadow-[var(--shadow-xs)] transition-[background-color,border-color,transform] duration-150 ease-out hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)] active:scale-[0.98]"
      >
        <Mail className="h-4 w-4 text-[var(--accent)]" />
        <span>{strings.contact}</span>
      </button>

      <CollapsibleCard
        defaultOpen={yearsLimit !== null}
        title={strings.year}
        icon={<Calendar className="h-4 w-4" />}
        badge={
          yearsLimit ? (
            <span className="tabular-nums rounded bg-[var(--accent-soft)] px-2 py-0.5 text-[0.7rem] font-semibold text-[var(--accent)]">
              {yearsLimit}
            </span>
          ) : undefined
        }
        bodyClassName="space-y-2 border-t border-[var(--border-subtle)] p-3"
      >
        <div className="relative">
          <input
            ref={input}
            name="year"
            autoComplete="off"
            aria-describedby={hint}
            type="text"
            inputMode="numeric"
            maxLength={4}
            value={yearInput}
            onChange={(e) => handleYearChange(e.target.value)}
            placeholder={strings.yearPlaceholder}
            aria-label={strings.year}
            aria-invalid={yearError}
            className={`tabular-nums w-full rounded border bg-[var(--bg-page)] px-3 py-1.5 pr-8 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] transition-[border-color,box-shadow] duration-150 ease-out ${
              yearError
                ? "border-[var(--danger-border)] focus:border-[var(--danger-text)]"
                : "border-[var(--border-strong)] hover:border-[var(--accent-border)] focus:border-[var(--accent)]"
            }`}
          />
          {yearInput && (
            <button
              type="button"
              onClick={() => {
                input.current?.focus();
                handleClearYear();
              }}
              aria-label={strings.clearYear}
              title={strings.clearYear}
              className="absolute top-1/2 right-2 -translate-y-1/2 rounded p-1 text-[var(--text-muted)] transition-[background-color,color] duration-150 ease-out hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
        <div id={hint} role="status">
          {yearError ? (
            <p className="text-[0.74rem] text-[var(--danger-text)]">
              {strings.yearRangeError} {MAX_YEAR}.
            </p>
          ) : (
            <p className="text-[0.74rem] leading-snug text-[var(--text-muted)]">
              {strings.yearScope}
            </p>
          )}
        </div>
      </CollapsibleCard>

      <RelatedAppsPanel currentApp="chatacadien" language={language} />
    </div>
  );
}
