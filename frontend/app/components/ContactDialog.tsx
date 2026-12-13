import { type Language, ModalDialog } from "@chatacadien/ui";
import { ChevronDown, Mail } from "lucide-react";
import { useEffect, useState } from "react";
import { STRINGS, SUBJECT_TO_EMAIL } from "../i18n";

interface ContactDialogProps {
  open: boolean;
  onClose: () => void;
  language: Language;
}

export function ContactDialog({ open, onClose, language }: ContactDialogProps) {
  const strings = STRINGS[language];
  const subjectMap = SUBJECT_TO_EMAIL[language];
  const subjects = Object.keys(subjectMap).sort((a, b) => a.localeCompare(b));
  const [selectedSubject, setSelectedSubject] = useState<string | null>(null);

  useEffect(() => {
    setSelectedSubject(null);
  }, [language, open]);

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title={strings.contact}
      closeLabel={strings.close}
      bodyClassName="p-6 pt-4"
    >
      <p className="mb-3 text-sm text-[var(--text-secondary)]">
        {strings.subject}
      </p>

      <div className="max-h-[60vh] space-y-2 overflow-y-auto overscroll-contain pr-0.5">
        {subjects.map((subject) => {
          const isSelected = selectedSubject === subject;
          const addresses = subjectMap[subject]?.split(" ou ") ?? [];
          return (
            <div
              key={subject}
              className={`overflow-hidden rounded-md border transition-[border-color,background-color] duration-150 ease-out ${
                isSelected
                  ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                  : "border-[var(--border-subtle)] bg-[var(--bg-page)] hover:border-[var(--border-strong)]"
              }`}
            >
              <button
                type="button"
                aria-expanded={isSelected}
                onClick={() => setSelectedSubject(isSelected ? null : subject)}
                className="focus-visible:-outline-offset-2 flex w-full items-center justify-between gap-3 px-3.5 py-2.5 text-left text-sm font-medium text-[var(--text-primary)]"
              >
                <span>{subject}</span>
                <ChevronDown
                  className={`h-4 w-4 shrink-0 text-[var(--text-muted)] transition-transform duration-150 ease-out ${
                    isSelected ? "rotate-180 text-[var(--accent)]" : ""
                  }`}
                />
              </button>

              {isSelected && addresses.length > 0 && (
                <div className="space-y-1.5 border-t border-[var(--accent-border)]/40 bg-[var(--bg-surface)] px-3.5 py-2.5">
                  {addresses.map((address) => (
                    <a
                      key={address}
                      href={`mailto:${address}`}
                      className="flex items-center gap-2 text-sm font-medium text-[var(--accent)] hover:underline"
                    >
                      <Mail className="h-4 w-4 shrink-0" />
                      <span className="min-w-0 wrap-anywhere" translate="no">
                        {address}
                      </span>
                    </a>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </ModalDialog>
  );
}
