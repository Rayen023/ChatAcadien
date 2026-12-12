import {
  CollapsibleCard,
  ConfirmButton,
  type Language,
  NEW_CHAT_COPY,
  RelatedAppsPanel,
} from "@chatacadien/ui";
import { Calendar, Mail, X } from "lucide-react";
import { useEffect, useState } from "react";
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
  const [yearInput, setYearInput] = useState(
    yearsLimit ? String(yearsLimit) : "",
  );
  const [yearError, setYearError] = useState(false);

  useEffect(() => {
    setYearInput(yearsLimit ? String(yearsLimit) : "");
    setYearError(false);
  }, [yearsLimit]);

  const handleYearChange = (raw: string) => {
    const digitsOnly = raw.replace(/\D/g, "").slice(0, 4);
    setYearInput(digitsOnly);

    if (digitsOnly === "") {
      setYearError(false);
      onYearsLimitChange(null);
      return;
    }

    if (digitsOnly.length < 4) {
      setYearError(false);
      return;
    }

    const parsed = Number(digitsOnly);
    if (parsed >= MIN_YEAR && parsed <= MAX_YEAR) {
      setYearError(false);
      onYearsLimitChange(parsed);
    } else {
      setYearError(true);
    }
  };

  const handleClearYear = () => {
    setYearInput("");
    setYearError(false);
    onYearsLimitChange(null);
  };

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
        className="flex w-full items-center justify-center gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-sm font-medium text-[var(--text-primary)] shadow-[var(--shadow-xs)] transition-[background-color,border-color,transform] duration-150 ease-out hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)] active:scale-[0.98]"
      >
        <Mail className="h-4 w-4 text-[var(--accent)]" />
        <span>{strings.contact}</span>
      </button>

      <CollapsibleCard
        title={strings.year}
        icon={<Calendar className="h-4 w-4" />}
        badge={
          yearsLimit ? (
            <span className="tabular-nums rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[0.7rem] font-semibold text-[var(--accent)]">
              {yearsLimit}
            </span>
          ) : undefined
        }
        bodyClassName="space-y-2 border-t border-[var(--border-subtle)] p-3"
      >
        <div className="relative">
          <input
            id="years-limit-input"
            type="text"
            inputMode="numeric"
            maxLength={4}
            value={yearInput}
            onChange={(e) => handleYearChange(e.target.value)}
            placeholder={strings.yearPlaceholder}
            aria-label={strings.year}
            aria-invalid={yearError}
            className={`tabular-nums w-full rounded-lg border bg-[var(--bg-page)] px-3 py-1.5 pr-8 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] transition-[border-color,box-shadow] duration-150 ease-out focus:outline-none ${
              yearError
                ? "border-[var(--danger-border)] focus:border-[var(--danger-text)]"
                : "border-[var(--border-strong)] hover:border-[var(--accent-border)] focus:border-[var(--accent)]"
            }`}
          />
          {yearInput && (
            <button
              type="button"
              onClick={handleClearYear}
              aria-label={strings.clearYear}
              title={strings.clearYear}
              className="absolute top-1/2 right-2 -translate-y-1/2 rounded-md p-1 text-[var(--text-muted)] transition-[background-color,color] duration-150 ease-out hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
        {yearError ? (
          <p className="text-[0.74rem] text-[var(--danger-text)]">
            {strings.yearRangeError} {MAX_YEAR}.
          </p>
        ) : (
          <p className="text-[0.74rem] leading-snug text-[var(--text-muted)]">
            {strings.yearScope}
          </p>
        )}
      </CollapsibleCard>

      <RelatedAppsPanel currentApp="chatacadien" language={language} />
    </div>
  );
}
