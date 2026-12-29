import { useSearchParams } from "react-router";
import {
  APP_ICONS,
  AppShell,
  COMMON_UI_COPY,
  Composer,
  ComposerNoticeBar,
  type Language,
  LanguageToggle,
  Transcript,
  WelcomeView,
  buildTranscriptLabels,
  useChat,
} from "@chatacadien/ui";
import { useEffect, useState } from "react";
import { ContactDialog } from "../components/ContactDialog";
import { FeedbackPopover } from "../components/FeedbackPopover";
import { SidebarContent } from "../components/Sidebar";
import { STRINGS } from "../i18n";

export default function ChatRoute() {
  const [params, setParams] = useSearchParams();
  const language: Language = params.get("lang") === "en" ? "en" : "fr";
  const updateParam = (key: string, value: string) => {
    const updated = new URLSearchParams(params);
    if (value) updated.set(key, value);
    else updated.delete(key);
    setParams(updated, { preventScrollReset: true });
  };
  useEffect(() => {
    document.documentElement.lang = language;
  }, [language]);
  const year = Number(params.get("year"));
  const yearsLimit =
    Number.isInteger(year) && year >= 1901 && year <= new Date().getFullYear()
      ? year
      : null;
  const setYearsLimit = (next: number | null) =>
    updateParam("year", next ? String(next) : "");
  const [contactOpen, setContactOpen] = useState(false);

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
      years_limit: yearsLimit,
    }),
  });

  const insertQuestion = (question: string) => {
    setDraft((current) =>
      current.trim() ? current + "\n" + question : question,
    );
  };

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
        headerRight={
          <LanguageToggle
            language={language}
            onChange={(next) => updateParam("lang", next)}
          />
        }
        footer={
          <div className="mx-auto max-w-3xl space-y-2">
            <ComposerNoticeBar
              language={language}
              contactLabel={strings.contact}
              onOpenContact={() => setContactOpen(true)}
            />

            <Composer
              value={draft}
              onChange={setDraft}
              onSubmit={sendMessage}
              onStop={stop}
              isStreaming={isStreaming}
              placeholder={strings.question}
              sendLabel={common.send}
              stopLabel={common.stop}
              language={language}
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
            onSelectStarter={insertQuestion}
          />
        ) : (
          <Transcript
            messages={messages}
            phase={phase}
            isStreaming={isStreaming}
            labels={buildTranscriptLabels(language, {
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
