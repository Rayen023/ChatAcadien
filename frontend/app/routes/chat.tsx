import {
  APP_ICONS,
  AppShell,
  COMMON_UI_COPY,
  Composer,
  type Language,
  LanguageToggle,
  Transcript,
  WelcomeView,
  buildTranscriptLabels,
  useChat,
} from "@chatacadien/ui";
import { ShieldCheck } from "lucide-react";
import { useState } from "react";
import { ContactDialog } from "../components/ContactDialog";
import { FeedbackPopover } from "../components/FeedbackPopover";
import { SidebarContent } from "../components/Sidebar";
import { STRINGS } from "../i18n";

export default function ChatRoute() {
  const [language, setLanguage] = useState<Language>("fr");
  const [yearsLimit, setYearsLimit] = useState<number | null>(null);
  const [contactOpen, setContactOpen] = useState(false);
  const [privacyOpen, setPrivacyOpen] = useState(false);

  const strings = STRINGS[language];
  const common = COMMON_UI_COPY[language];

  const {
    messages,
    draft,
    setDraft,
    phase,
    isStreaming,
    sendMessage,
    stop,
    regenerate,
    reviseLastFailed,
    reset,
  } = useChat({
    endpoint: "/api/chat",
    buildRequestBody: (payload) => ({
      ...payload,
      language,
      years_limit: yearsLimit,
    }),
  });

  return (
    <>
      <AppShell
        brandTitle="ChatAcadien"
        logoSrc={APP_ICONS.chatacadien}
        openMenuLabel={common.openMenu}
        closeMenuLabel={common.close}
        storageKey="chatacadien.sidebarWidth"
        sidebarContent={(closeMobile) => (
          <SidebarContent
            language={language}
            strings={strings}
            hasMessages={messages.length > 0}
            yearsLimit={yearsLimit}
            onYearsLimitChange={setYearsLimit}
            onResetChat={reset}
            onOpenContact={() => setContactOpen(true)}
            onCloseMobile={closeMobile}
          />
        )}
        sidebarFooter={strings.copyright}
        headerRight={<LanguageToggle language={language} onChange={setLanguage} />}
        footer={
          <div className="mx-auto max-w-3xl space-y-2">
            <div className="relative flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
              <span>{strings.recording}</span>
              <button
                type="button"
                onClick={() => setPrivacyOpen((prev) => !prev)}
                className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-medium text-[var(--text-secondary)] underline underline-offset-2 transition-[color,background-color] duration-150 ease-out hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
              >
                <ShieldCheck className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span>{strings.privacy}</span>
              </button>

              {privacyOpen && (
                <div className="absolute right-0 bottom-8 z-30 w-80 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-4 text-xs text-[var(--text-secondary)] shadow-[var(--shadow-md)]">
                  <p className="leading-relaxed">{strings.privacyDetails}</p>
                  <div className="mt-3 flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setPrivacyOpen(false);
                        setContactOpen(true);
                      }}
                      className="font-medium text-[var(--accent)] hover:underline"
                    >
                      {strings.contact}
                    </button>
                    <button
                      type="button"
                      onClick={() => setPrivacyOpen(false)}
                      className="rounded-md px-2 py-1 text-[var(--text-muted)] transition-[background-color,color] duration-150 ease-out hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
                    >
                      {common.close}
                    </button>
                  </div>
                </div>
              )}
            </div>

            <Composer
              value={draft}
              onChange={setDraft}
              onSubmit={sendMessage}
              onStop={stop}
              isStreaming={isStreaming}
              placeholder={strings.question}
              sendLabel={common.send}
              stopLabel={common.stop}
            />
          </div>
        }
      >
        {messages.length === 0 ? (
          <WelcomeView
            title="ChatAcadien"
            logoSrc={APP_ICONS.chatacadien}
            intro={strings.intro}
            starterPrompt={common.starterPrompt}
            starters={[
              {
                label: strings.genealogyExample,
                question: strings.genealogyExample,
              },
              {
                label: strings.centreExample,
                question: strings.centreExample,
              },
            ]}
            onSelectStarter={setDraft}
          />
        ) : (
          <Transcript
            messages={messages}
            phase={phase}
            isStreaming={isStreaming}
            labels={buildTranscriptLabels(language, {
              verification: strings.verification,
              contact: strings.contact,
              responseEmpty: strings.responseEmpty,
              responseFailed: strings.responseFailed,
            })}
            assistantAvatarSrc={APP_ICONS.chatacadien}
            userAvatarSrc={APP_ICONS.user}
            assistantName="ChatAcadien"
            onRetry={regenerate}
            onRevise={reviseLastFailed}
            onContact={() => setContactOpen(true)}
            renderFeedbackAction={(lastPair) => (
              <FeedbackPopover lastPair={lastPair} strings={strings} />
            )}
          />
        )}
      </AppShell>

      <ContactDialog
        open={contactOpen}
        onClose={() => setContactOpen(false)}
        language={language}
      />
    </>
  );
}
