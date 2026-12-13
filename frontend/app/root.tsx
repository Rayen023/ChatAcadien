import { ACADIAN_APPS, APP_ICONS } from "@chatacadien/ui";
import { Links, Meta, Outlet, Scripts, ScrollRestoration } from "react-router";
import "@chatacadien/ui/theme.css";

export function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="fr">
      <head>
        <meta name="theme-color" content="#ffffff" />
        <meta charSet="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>ChatAcadien</title>
        <link rel="icon" type="image/png" href={APP_ICONS.chatacadien} />
        {ACADIAN_APPS.filter((app) => app.id !== "chatacadien").map((app) => (
          <link key={app.id} rel="preload" as="image" href={app.iconSrc} />
        ))}
        <Meta />
        <Links />
      </head>
      <body>
        {children}
        <ScrollRestoration />
        <Scripts />
      </body>
    </html>
  );
}

export default function App() {
  return <Outlet />;
}
