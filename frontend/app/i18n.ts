import type { Language } from "@chatacadien/ui";

export const COVERED_FAMILIES: readonly string[] = [
  "Allain",
  "Arsenault",
  "Babin",
  "Babineau",
  "Bastarache",
  "Belliveau",
  "Bordage",
  "Boucher",
  "Boudreau",
  "Bourgeois",
  "Bourque",
  "Caissie",
  "Collette",
  "Cormier",
  "Daigle",
  "Devarennes",
  "Doiron",
  "Gaudet",
  "Gautreau",
  "Girouard",
  "Goguen",
  "Gosselin",
  "Hache",
  "Landry",
  "Leblanc",
  "Leger",
  "Maillet",
  "Martin",
  "Melanson",
  "Petitpas",
  "Poirier",
  "Richard",
  "Robichaud",
  "Savoie",
  "Surette",
  "Thibodeau",
  "Vautour",
];

export const SUBJECT_TO_EMAIL: Record<Language, Record<string, string>> = {
  fr: {
    "Généalogie, Arbre de famille": "nadine.morin@umoncton.ca",
    "Numérisation, Bibliothèque, Livre, Don de livre": "nadine.morin@umoncton.ca",
    "Archives privées, Archives institutionnelles":
      "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    "Fonds, Don": "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    Subvention: "francois.j.leblanc@umoncton.ca",
    "Folklore, Ethnologie, Conte, Légende, Musique, Tradition, Faits de folklore":
      "robert.richard@umoncton.ca",
    "Facebook, Médias sociaux, Événements": "erika.basque@umoncton.ca",
  },
  en: {
    "Genealogy, Family tree": "nadine.morin@umoncton.ca",
    "Scan, Scanning, Library, Book, Donation of book": "nadine.morin@umoncton.ca",
    "Private archives, Institutional archives":
      "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    "Funds, Donation": "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    Grant: "francois.j.leblanc@umoncton.ca",
    "Folklore, Ethnology, Tale, Legend, Music, Tradition, Folklore facts":
      "robert.richard@umoncton.ca",
    "Facebook, Social media, Events": "erika.basque@umoncton.ca",
  },
};

export interface AppStrings {
  documents: string;
  centreDocuments: string[];
  records: string;
  recordsCaption: string;
  surname: string;
  noSurname: string;
  year: string;
  yearPlaceholder: string;
  yearRangeError: string;
  clearYear: string;
  yearScope: string;
  intro: string;
  genealogyExample: string;
  centreExample: string;
  recording: string;
  privacy: string;
  privacyDetails: string;
  verification: string;
  question: string;
  responseEmpty: string;
  responseFailed: string;
  close: string;
  contact: string;
  subject: string;
  feedback: string;
  submitFeedback: string;
  feedbackPlaceholder: string;
  feedbackFailed: string;
  feedbackHelp: string;
  copyright: string;
}

export const STRINGS: Record<Language, AppStrings> = {
  fr: {
    documents: "Registres, noms et documents",
    centreDocuments: [
      "Politique d’accès (2020)",
      "Renseignements sur le site Web",
      "Grille tarifaire",
    ],
    records: "Registres généalogiques (1700–1900)",
    recordsCaption:
      "La généalogie des trente-sept familles hôtesses des « Retrouvailles 94 »",
    surname: "Chercher un nom de famille",
    noSurname: "Aucun nom de famille couvert ne correspond à cette recherche.",
    year: "Résultats Web depuis",
    yearPlaceholder: "ex. 2015 (1901–2026)",
    yearRangeError: "Entrez une année entre 1901 et",
    clearYear: "Effacer l’année",
    yearScope:
      "Ce filtre s’applique aux résultats Web. Les registres généalogiques couvrent la période de 1700 à 1900.",
    intro:
      "Explorez des registres généalogiques acadiens (1700–1900) ou posez une question sur le Centre d’études acadiennes Anselme-Chiasson (CEAAC).",
    genealogyExample: "Trouver les LeBlanc au XIXe siècle",
    centreExample: "Comment consulter les archives du CEAAC ?",
    recording: "Clavardage enregistré. Évitez les détails privés sur les personnes vivantes.",
    privacy: "Confidentialité",
    privacyDetails:
      "ChatAcadien conserve l’historique des conversations pour améliorer le service. Les signalements incluent l’échange concerné. Pour connaître la durée de conservation d’un échange ou d’un signalement, contactez le centre.",
    verification:
      "Vérifiez les renseignements importants à l’aide des sources citées ou auprès du centre.",
    question: "Posez une question à ChatAcadien",
    responseEmpty:
      "Cette question n’a pas reçu de réponse. Ajoutez un nom, un lieu ou une date et réessayez.",
    responseFailed:
      "ChatAcadien n’a pas pu terminer la réponse. Réessayez ou modifiez votre question.",
    close: "Fermer",
    contact: "Contacter le centre",
    subject: "Veuillez sélectionner le sujet de votre demande.",
    feedback: "Merci pour votre retour!",
    submitFeedback: "Soumettre le retour",
    feedbackPlaceholder: "Dites-nous en plus...",
    feedbackFailed:
      "Le signalement n’a pas été envoyé. Votre texte est toujours disponible. Réessayez.",
    feedbackHelp: "Signaler un problème",
    copyright:
      "© 2024 Rayen Ghali et Sid Ahmed Selouani. Tous droits réservés. Soutien technique du Centre Anselme Chiasson de la bibliothèque Champlain de l’Université de Moncton, financement de Mitacs et du Service expérientiel de l’Université de Moncton, et soutien administratif d’Assomption.",
  },
  en: {
    documents: "Records, surnames and documents",
    centreDocuments: [
      "Access policy (2020)",
      "Website information",
      "Fee schedule",
    ],
    records: "Genealogical records (1700–1900)",
    recordsCaption:
      "La généalogie des trente-sept familles hôtesses des « Retrouvailles 94 »",
    surname: "Find a surname",
    noSurname: "No covered surname matches this search.",
    year: "Web results since",
    yearPlaceholder: "e.g. 2015 (1901–2026)",
    yearRangeError: "Enter a year between 1901 and",
    clearYear: "Clear year",
    yearScope: "Applies to web results. The genealogical collection covers 1700–1900.",
    intro:
      "Explore Acadian genealogical records (1700–1900) or ask about the Centre d’études acadiennes Anselme-Chiasson (CEAAC).",
    genealogyExample: "Find LeBlanc records from the 1800s",
    centreExample: "How can I consult records at the CEAAC?",
    recording: "Chats are recorded. Omit private details about living people.",
    privacy: "Privacy",
    privacyDetails:
      "ChatAcadien saves conversation history for improvement. Issue reports include the surrounding exchange. Ask the centre how long conversations and reports are kept.",
    verification: "Verify important details against the cited sources or contact the centre.",
    question: "Ask ChatAcadien",
    responseEmpty:
      "There was no answer to this question. Add a name, place, or date and try again.",
    responseFailed:
      "ChatAcadien could not finish this response. Retry or edit your question.",
    close: "Close",
    contact: "Contact the centre",
    subject: "Please select the subject of your request.",
    feedback: "Thanks for your feedback!",
    submitFeedback: "Submit feedback",
    feedbackPlaceholder: "Tell us more...",
    feedbackFailed:
      "Your report couldn’t be sent. Your text is still here. Try again.",
    feedbackHelp: "Report an issue",
    copyright:
      "© 2024 Rayen Ghali and Sid Ahmed Selouani. All rights reserved. Technical support from the Anselme Chiasson Centre at the Université de Moncton’s Champlain Library, funding from Mitacs and the university’s Experiential Learning Service, and administrative support from Assomption.",
  },
};
