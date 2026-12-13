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
import { useState } from "react";
import { ContactDialog } from "../components/ContactDialog";
import { FeedbackPopover } from "../components/FeedbackPopover";
import { SidebarContent } from "../components/Sidebar";
import { STRINGS } from "../i18n";

export default function ChatRoute() {
  const [language, setLanguage] = useState<Language>("fr");
  const [yearsLimit, setYearsLimit] = useState<number | null>(null);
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
