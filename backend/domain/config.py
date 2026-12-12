"""ChatAcadien domain constants and environment configuration."""

from pathlib import Path

from backend.core.config import get_env_float, get_env_int, get_env_str

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CLIENT_BUILD_DIR = REPO_ROOT / "frontend" / "build" / "client"

DEFAULT_MODEL_FALLBACK = "deepseek/deepseek-v4.1-flash-1017"

COVERED_FAMILIES: tuple[str, ...] = (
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
)

SUBJECT_TO_EMAIL_FR: dict[str, str] = {
    "Généalogie, Arbre de famille": "nadine.morin@umoncton.ca",
    "Numérisation, Bibliothèque, Livre, Don de livre": "nadine.morin@umoncton.ca",
    "Archives privées, Archives institutionnelles": (
        "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca"
    ),
    "Fonds, Don": "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    "Subvention": "francois.j.leblanc@umoncton.ca",
    "Folklore, Ethnologie, Conte, Légende, Musique, Tradition, Faits de folklore": (
        "robert.richard@umoncton.ca"
    ),
    "Facebook, Médias sociaux, Événements": "erika.basque@umoncton.ca",
}

SUBJECT_TO_EMAIL_EN: dict[str, str] = {
    "Genealogy, Family tree": "nadine.morin@umoncton.ca",
    "Scan, Scanning, Library, Book, Donation of book": "nadine.morin@umoncton.ca",
    "Private archives, Institutional archives": (
        "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca"
    ),
    "Funds, Donation": "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    "Grant": "francois.j.leblanc@umoncton.ca",
    "Folklore, Ethnology, Tale, Legend, Music, Tradition, Folklore facts": (
        "robert.richard@umoncton.ca"
    ),
    "Facebook, Social media, Events": "erika.basque@umoncton.ca",
}


def get_default_model() -> str:
    return get_env_str("DEFAULT_MODEL", DEFAULT_MODEL_FALLBACK) or DEFAULT_MODEL_FALLBACK


def get_fallback_model() -> str | None:
    return get_env_str("FALLBACK_MODEL")


def get_chat_max_output_tokens() -> int:
    return get_env_int("CHAT_MAX_OUTPUT_TOKENS", 32768, minimum=1)


def get_openrouter_timeout() -> float:
    return get_env_float("OPENROUTER_TIMEOUT_SECONDS", 45.0, minimum=1.0)


def get_openrouter_max_retries() -> int:
    return get_env_int("OPENROUTER_MAX_RETRIES", 1, minimum=0)
