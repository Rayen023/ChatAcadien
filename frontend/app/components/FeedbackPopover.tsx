import { Loader2, CheckCircle2, ThumbsDown, X } from "lucide-react";
import { type FormEvent, useId, useRef, useState } from "react";
import type { ChatMessage } from "@chatacadien/ui";
import type { AppStrings } from "../i18n";

interface FeedbackPopoverProps {
  lastPair: ChatMessage[];
  strings: AppStrings;
}

export function FeedbackPopover({ lastPair, strings }: FeedbackPopoverProps) {
  const trigger = useRef<HTMLButtonElement>(null);
  const statusId = useId();
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [status, setStatus] = useState<"idle" | "sent" | "error">("idle");

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (submitting) return;

    setSubmitting(true);
    setStatus("idle");

    try {
      const payloadMessages = lastPair
        .filter((m) => !m.error && m.content.trim().length > 0)
        .map((m) => ({ role: m.role, content: m.content }));

      const response = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: payloadMessages,
          feedback_msg: text,
        }),
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      setText("");
      setStatus("sent");
    } catch {
      setStatus("error");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="relative min-w-0 max-w-full"
      onKeyDown={(event) => {
        if (open && event.key === "Escape") {
          setOpen(false);
          trigger.current?.focus();
        }
      }}
    >
      <button
        ref={trigger}
        aria-expanded={open}
        type="button"
        onClick={() => {
          setOpen((prev) => !prev);
          setStatus("idle");
        }}
        className="inline-flex items-center gap-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] shadow-[var(--shadow-xs)] transition-[background-color,border-color,color,transform] duration-150 ease-out hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)] active:scale-[0.96]"
      >
        <ThumbsDown className="h-3.5 w-3.5" />
        <span>{strings.feedbackHelp}</span>
      </button>

      {open && (
        <div className="mt-2 max-w-full w-72 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] p-3.5 shadow-[var(--shadow-md)] sm:w-80">
          <div className="mb-2.5 flex items-center justify-between">
            <span className="text-xs font-semibold text-[var(--text-primary)]">
              {strings.feedbackHelp}
            </span>
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                trigger.current?.focus();
              }}
              aria-label={strings.close}
              className="rounded p-1 text-[var(--text-muted)] transition-[background-color,color] duration-150 ease-out hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-2.5">
            <input
              type="text"
              name="feedback"
              autoComplete="off"
              aria-label={strings.feedbackHelp}
              aria-describedby={statusId}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder={strings.feedbackPlaceholder}
              className="w-full rounded border border-[var(--border-strong)] bg-[var(--bg-page)] px-3 py-1.5 text-sm text-[var(--text-primary)] focus:border-[var(--accent)]"
            />
            <button
              type="submit"
              disabled={submitting}
              className="w-full rounded bg-[var(--accent)] px-3 py-1.5 text-xs font-medium text-white transition-[background-color,opacity,transform] duration-150 ease-out hover:bg-[var(--accent-hover)] active:scale-[0.98] disabled:opacity-50"
            >
              {submitting && (
                <Loader2 className="inline size-4 motion-safe:animate-spin" />
              )}{" "}
              {strings.submitFeedback}
            </button>
          </form>

          <div role="status" id={statusId}>
            {status === "sent" && (
              <p className="mt-2.5 flex items-center gap-1.5 text-xs font-medium text-emerald-700">
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>{strings.feedback}</span>
              </p>
            )}
            {status === "error" && (
              <p className="mt-2.5 text-xs text-[var(--danger-text)]">
                {strings.feedbackFailed}
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
