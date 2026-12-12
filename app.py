import asyncio
import logging
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache, partial
from html import escape
from os import environ
from time import monotonic

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    ParentDocumentRetriever,
)
from langchain_classic.retrievers.document_compressors import DocumentCompressorPipeline
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langchain_community.tools import BraveSearch
from langchain_community.utilities.brave_search import BraveSearchWrapper
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools.retriever import create_retriever_tool
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
from streamlit.runtime.scriptrunner import get_script_run_ctx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random

from local_search import LocalFirstVectorStore
from voyage_search import SearchEmbeddings, SearchReranker

load_dotenv()

DEBUGGING = False

logging.basicConfig(
    filename="logging.log",
    encoding="UTF-8",
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

# App title (must be called before other Streamlit UI calls)
st.set_page_config(
    page_title="ChatAcadien",
    page_icon="Images/avatarchat.png",
)

st.logo(
    "Images/logo2.png",
    icon_image="Images/avatarchat.png",
    size="large",
)


def get_env_variable(var_name):
    try:
        if var_name in environ and environ[var_name].strip():
            return environ[var_name].strip()
        if var_name in st.secrets:
            value = st.secrets[var_name]
            if isinstance(value, str):
                if value.strip():
                    return value.strip()
            elif value is not None:
                return value
    except FileNotFoundError:
        pass
    return None


DEFAULT_MODEL = (
    get_env_variable("DEFAULT_MODEL") or "deepseek/deepseek-v4.1-flash-1017"
)
FALLBACK_MODEL = get_env_variable("FALLBACK_MODEL")


def get_chat_max_output_tokens():
    limit = int(environ.get("CHAT_MAX_OUTPUT_TOKENS", "").strip() or "32768")
    if limit < 1:
        raise ValueError("CHAT_MAX_OUTPUT_TOKENS must be a positive integer.")
    return limit


def _get_session_id():
    ctx = get_script_run_ctx()
    if ctx is not None and getattr(ctx, "session_id", None):
        return str(ctx.session_id)
    return str(uuid.uuid4())


if "chat_id" not in st.session_state:
    st.session_state["chat_id"] = _get_session_id()


subject_to_email_french = {
    "Généalogie, Arbre de famille": "nadine.morin@umoncton.ca",
    "Numérisation, Bibliothèque, Livre, Don de livre": "nadine.morin@umoncton.ca",
    "Archives privées, Archives institutionnelles": "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    "Fonds, Don": "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    "Subvention": "francois.j.leblanc@umoncton.ca",
    "Folklore, Ethnologie, Conte, Légende, Musique, Tradition, Faits de folklore": "robert.richard@umoncton.ca",
    "Facebook, Médias sociaux, Événements": "erika.basque@umoncton.ca",
}
subject_to_email_english = {
    "Genealogy, Family tree": "nadine.morin@umoncton.ca",
    "Scan, Scanning, Library, Book, Donation of book": "nadine.morin@umoncton.ca",
    "Private archives, Institutional archives": "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    "Funds, Donation": "josee.theriault@umoncton.ca ou francois.j.leblanc@umoncton.ca",
    "Grant": "francois.j.leblanc@umoncton.ca",
    "Folklore, Ethnology, Tale, Legend, Music, Tradition, Folklore facts": "robert.richard@umoncton.ca",
    "Facebook, Social media, Events": "erika.basque@umoncton.ca",
}


def show_chatacadien_docs():
    with st.expander(shown_strings["documents"]):
        st.markdown(f"### {shown_strings['records']}")
        families = "Allain, Arsenault, Babin, Babineau, Bastarache, Belliveau, Bordage, Boucher, Boudreau, Bourgeois, Bourque, Caissie, Collette, Cormier, Daigle, Devarennes, Doiron, Gaudet, Gautreau, Girouard, Goguen, Gosselin, Hache, Landry, Leblanc, Leger, Maillet, Martin, Melanson, Petitpas, Poirier, Richard, Robichaud, Savoie, Surette, Thibodeau, Vautour"
        surname = st.text_input(shown_strings["surname"]).strip().casefold()
        matches = [name for name in families.split(", ") if surname in name.casefold()]
        st.write(", ".join(matches) if matches else shown_strings["no_surname"])
        st.caption(
            "La généalogie des trente-sept familles hôtesses des « Retrouvailles 94 »"
        )
        st.markdown("### Centre d’études acadiennes Anselme-Chiasson (CEAAC)")
        st.markdown(shown_strings["centre_documents"])


def clear_chat_history():
    st.session_state.messages = []
    st.session_state["chat_id"] = str(uuid.uuid4())
    st.session_state["chat_question"] = ""
    st.session_state.pop("revise_failed_question", None)
    st.session_state.pop("feedback_text", None)


english_strings = {
    "documents": "Records, surnames and documents",
    "centre_documents": "- Access policy (2020)\n- Website information\n- Fee schedule",
    "records": "Genealogical records (1700–1900)",
    "surname": "Find a surname",
    "no_surname": "No covered surname matches this search.",
    "year": "Web results since",
    "all_years": "Any year",
    "year_scope": "Applies to web results. The genealogical collection covers 1700–1900.",
    "related": "Other Acadian chat apps",
    "heritage_description": "Explore historical Acadian photographs",
    "survey_description": "Analyze Acadian student surveys",
    "intro": "Explore Acadian genealogical records (1700–1900) or ask about the Centre d’études acadiennes Anselme-Chiasson (CEAAC).",
    "genealogy_example": "Find LeBlanc records from the 1800s",
    "centre_example": "How can I consult records at the CEAAC?",
    "recording": "Chats are recorded. Omit private details about living people.",
    "privacy": "Privacy",
    "privacy_details": "ChatAcadien saves conversation history for improvement. Issue reports include the surrounding exchange. Ask the centre how long conversations and reports are kept.",
    "verification": "Verify important details against the cited sources or contact the centre.",
    "reset_warning": "Starting a new chat clears this conversation from your screen.",
    "question": "Ask ChatAcadien",
    "revise": "Edit question",
    "response_empty": "There was no answer to this question. Add a name, place, or date and try again.",
    "response_failed": "ChatAcadien could not finish this response. Retry or edit your question.",
    "feedback_failed": "Your report couldn’t be sent. Your text is still here. Try again.",
    "new_chat": "New chat",
    "reset_action": "Clear and start over",
    "contact": "Contact the centre",
    "subject": "Please select the subject of your request.",
    "starter": "Choose an example to edit before sending.",
    "kept": "No new answer. Your previous answer is still available.",
    "retrieval": "Checking sources…",
    "writing": "Writing the response...",
    "completed": "Completed",
    "thinking": "Thinking...",
    "feedback": "Thanks for your feedback!",
    "submit_feedback": "Submit feedback",
    "feedback_placeholder": "Tell us more...",
    "retry_help": "Regenerate response",
    "feedback_help": "Report an issue",
}
french_strings = {
    "documents": "Registres, noms et documents",
    "centre_documents": "- Politique d’accès (2020)\n- Renseignements sur le site Web\n- Grille tarifaire",
    "records": "Registres généalogiques (1700–1900)",
    "surname": "Chercher un nom de famille",
    "no_surname": "Aucun nom de famille couvert ne correspond à cette recherche.",
    "year": "Résultats Web depuis",
    "all_years": "Toutes les années",
    "year_scope": "Ce filtre s’applique aux résultats Web. Les registres généalogiques couvrent la période de 1700 à 1900.",
    "related": "Autres outils acadiens",
    "heritage_description": "Explorer des photographies historiques acadiennes",
    "survey_description": "Analyser des enquêtes étudiantes acadiennes",
    "intro": "Explorez des registres généalogiques acadiens (1700–1900) ou posez une question sur le Centre d’études acadiennes Anselme-Chiasson (CEAAC).",
    "genealogy_example": "Trouver les LeBlanc au XIXe siècle",
    "centre_example": "Comment consulter les archives du CEAAC ?",
    "recording": "Clavardage enregistré. Évitez les détails privés sur les personnes vivantes.",
    "privacy": "Confidentialité",
    "privacy_details": "ChatAcadien conserve l’historique des conversations pour améliorer le service. Les signalements incluent l’échange concerné. Pour connaître la durée de conservation d’un échange ou d’un signalement, contactez le centre.",
    "verification": "Vérifiez les renseignements importants à l’aide des sources citées ou auprès du centre.",
    "reset_warning": "Un nouveau chat efface la conversation à l’écran.",
    "question": "Posez une question à ChatAcadien",
    "revise": "Modifier la question",
    "response_empty": "Cette question n’a pas reçu de réponse. Ajoutez un nom, un lieu ou une date et réessayez.",
    "response_failed": "ChatAcadien n’a pas pu terminer la réponse. Réessayez ou modifiez votre question.",
    "feedback_failed": "Le signalement n’a pas été envoyé. Votre texte est toujours disponible. Réessayez.",
    "new_chat": "Nouveau chat",
    "reset_action": "Effacer et recommencer",
    "contact": "Contacter le centre",
    "subject": "Veuillez sélectionner le sujet de votre demande.",
    "starter": "Modifiez un exemple avant l’envoi.",
    "kept": "Aucune nouvelle réponse. La réponse précédente reste disponible.",
    "retrieval": "Recherche dans les sources…",
    "writing": "Rédaction de la réponse...",
    "completed": "Terminé",
    "thinking": "Réflexion en cours...",
    "feedback": "Merci pour votre retour!",
    "submit_feedback": "Soumettre le retour",
    "feedback_placeholder": "Dites-nous en plus...",
    "retry_help": "Régénérer la réponse",
    "feedback_help": "Signaler un problème",
}

if "language" not in st.session_state:
    st.session_state["language"] = "Français"

if st.session_state["language"] != "Français":
    subject_to_email = subject_to_email_english
    shown_strings = english_strings
else:
    shown_strings = french_strings
    subject_to_email = subject_to_email_french

subjects = sorted(subject_to_email.keys())


def show_small_print(text):
    st.html(f"<small>{escape(text)}</small>")


if "messages" not in st.session_state:
    st.session_state.messages = []

# Remove the historical welcome from sessions that were open during an update.
if (
    st.session_state.messages
    and st.session_state.messages[0]["role"] == "assistant"
    and st.session_state.messages[0]["content"].strip()
    == "Comment puis-je vous aider ? | How can I help you ?"
):
    st.session_state.messages.pop(0)


with st.sidebar:
    reset_slot = st.empty()
    st.divider()
    st.selectbox(
        shown_strings["year"],
        [None, *range(datetime.now().year, 1900, -1)],
        format_func=lambda year: shown_strings["all_years"] if year is None else str(year),
        key="years_limit",
        help=shown_strings["year_scope"],
    )


    @st.dialog(shown_strings["contact"], width="large")
    def contact():
        option = st.selectbox(
            shown_strings["subject"],
            subjects,
            placeholder=shown_strings["subject"],
            index=None,
            label_visibility="collapsed",
        )
        if option:
            for address in subject_to_email[option].split(" ou "):
                st.markdown(f"[{address}](mailto:{address})")

    if st.button(
        shown_strings["contact"],
        width="stretch",
        icon=":material/forward_to_inbox:",
    ):
        contact()
    
    with st.expander(shown_strings["related"], icon=":material/link:"):
        st.html("""
        <style>
            .chatbot-links {
                display: flex;
                flex-direction: column;
                gap: 8px;
                padding: 2px 0;
            }
            .chatbot-link {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 12px;
                padding: 10px 12px;
                background-color: #ffffff;
                border: 1px solid rgba(49, 51, 63, 0.2);
                border-radius: 0.5rem;
                text-decoration: none;
                color: #31333f;
                transition: border-color 0.15s ease, background-color 0.15s ease;
                box-sizing: border-box;
                cursor: pointer;
            }
            .chatbot-link:hover {
                border-color: rgba(49, 51, 63, 0.4);
                background-color: #f8f9fb;
                text-decoration: none;
                color: #31333f;
            }
            .chatbot-link:focus-visible {
                outline: 2px solid rgba(49, 51, 63, 0.35);
                outline-offset: 2px;
            }
            .chatbot-content {
                min-width: 0;
                flex: 1;
            }
            .chatbot-title {
                font-weight: 600;
                font-size: 0.875rem;
                line-height: 1.3;
                margin-bottom: 2px;
                color: #31333f;
            }
            .chatbot-description {
                color: rgba(49, 51, 63, 0.68);
                font-size: 0.8rem;
                line-height: 1.35;
            }
            .chatbot-arrow {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
                font-size: 1rem;
                line-height: 1;
                color: rgba(49, 51, 63, 0.45);
                transition: transform 0.15s ease, color 0.15s ease;
            }
            .chatbot-link:hover .chatbot-arrow {
                color: #31333f;
                transform: translateX(2px);
            }
        </style>
        <div class="chatbot-links">
            <a href="https://images.chatacadien.ca/" target="_blank" rel="noopener noreferrer" class="chatbot-link">
                <div class="chatbot-content">
                    <div class="chatbot-title">ChatPatrimoine</div>
                    <div class="chatbot-description">{heritage_description}</div>
                </div>
                <span class="chatbot-arrow" aria-hidden="true">&#8594;</span>
            </a>
            <a href="https://capital.chatacadien.ca/" target="_blank" rel="noopener noreferrer" class="chatbot-link">
                <div class="chatbot-content">
                    <div class="chatbot-title">ChatCapitalHumain</div>
                    <div class="chatbot-description">{survey_description}</div>
                </div>
                <span class="chatbot-arrow" aria-hidden="true">&#8594;</span>
            </a>
        </div>
        """.replace(
            "{heritage_description}", shown_strings["heritage_description"]
        ).replace(
            "{survey_description}", shown_strings["survey_description"]
        ))

    show_small_print(
        (
            "© 2024 Rayen Ghali et Sid Ahmed Selouani. Tous droits réservés. Soutien technique "
            "du Centre Anselme Chiasson de la bibliothèque Champlain de l’Université de Moncton, "
            "financement de Mitacs et du Service expérientiel de l’Université de Moncton, "
            "et soutien administratif d’Assomption."
        )
        if st.session_state.language == "Français"
        else (
            "© 2024 Rayen Ghali and Sid Ahmed Selouani. All rights reserved. Technical support "
            "from the Anselme Chiasson Centre at the Université de Moncton’s Champlain Library, "
            "funding from Mitacs and the university’s Experiential Learning Service, "
            "and administrative support from Assomption."
        )
    )


@lru_cache(maxsize=1)
def get_mongo_client(mongo_uri):
    return MongoClient(mongo_uri, server_api=ServerApi("1"), timeoutMS=4000)


@st.cache_resource(show_spinner=False)
def mongo_writer():
    # One worker preserves submission order for snapshots of the same chat.
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="chatacadien-mongo")


def write_mongo(mongo_uri, collection_name, payload, chat_id):
    try:
        collection = get_mongo_client(mongo_uri)["chatdb"][collection_name]
        if chat_id is None:
            collection.insert_one(payload)
        else:
            collection.update_one({"_id": chat_id}, {"$set": payload}, upsert=True)
        return True
    except Exception as error:
        logger.error("MongoDB %s write failed (%s)", collection_name, type(error).__name__)
        return False


def queue_mongo_write(collection_name, messages, chat_id=None, **fields):
    if DEBUGGING:
        return
    mongo_uri = get_env_variable("MONGO_URI")
    if mongo_uri:
        payload = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "messages": [message.copy() for message in messages if not message.get("error")],
            **fields,
        }
        return mongo_writer().submit(write_mongo, mongo_uri, collection_name, payload, chat_id)
    return None


def gen_create_custom_retriever_tool(index_name, top_n, description, embeddings_model):
    vectorstore = LocalFirstVectorStore(
        index_name, partial(PineconeVectorStore, index_name=index_name, embedding=embeddings_model)
    )

    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1024,
        separators=[
            "\n\n",
            "\n",
            " ",
            ".",
            ",",
            "\n---\n",
        ],
        chunk_overlap=20,
        length_function=len,
    )

    fs = LocalFileStore("./store_location_c")
    store = create_kv_docstore(fs)
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
    )

    compressor = SearchReranker(top_k=top_n)
    pipeline_compressor = DocumentCompressorPipeline(transformers=[compressor])
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=pipeline_compressor, base_retriever=retriever
    )

    return create_retriever_tool(
        compression_retriever,
        index_name,
        description,
    )


def create_custom_retriever_tool(index_name, k, top_n, description, embeddings_model):
    vectorstore = LocalFirstVectorStore(
        index_name, partial(PineconeVectorStore, index_name=index_name, embedding=embeddings_model)
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    compressor = SearchReranker(top_k=top_n)
    pipeline_compressor = DocumentCompressorPipeline(transformers=[compressor])
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=pipeline_compressor, base_retriever=retriever
    )

    return create_retriever_tool(
        compression_retriever,
        index_name,
        description,
    )


@st.cache_resource
def get_static_retriever_tools():
    faq_search_k = int(environ.get("FAQ_SEARCH_K", "").strip() or "12")
    faq_rerank_top_k = int(environ.get("FAQ_RERANK_TOP_K", "").strip() or "3")
    if not 1 <= faq_rerank_top_k <= faq_search_k:
        raise ValueError("Set 1 <= FAQ_RERANK_TOP_K <= FAQ_SEARCH_K.")

    voyageai_embeddings = SearchEmbeddings(model="voyage-3")

    ceaac_retriever_tool = create_custom_retriever_tool(
        index_name="ceaac-general-info-index",
        k=3,
        top_n=2,
        description="Pour les questions relatives à la ceaac (tarifs, services, Horaires, politiques de consultation des archives), vous devez utiliser cet outil.",
        embeddings_model=voyageai_embeddings,
    )

    ceaac_faq_tool = create_custom_retriever_tool(
        index_name="ceaac-questions-frequemment-posees-index",
        k=faq_search_k,
        top_n=faq_rerank_top_k,
        description="Cet outil contient des questions fréquemment posées avec les réponses suggérées par le centre CEAAC. Utilisez cet outil en parallèle avec les autres outils.",
        embeddings_model=voyageai_embeddings,
    )

    genealogie_retriever_tool = gen_create_custom_retriever_tool(
        index_name="genealogie-acadienne-index-c",
        top_n=5,
        description="""Outil pour les questions de généalogie et familles acadiennes. 

RÈGLES STRICTES D'UTILISATION:
1. ANALYSEZ TOUS les documents récupérés avant de répondre
2. VÉRIFIEZ la cohérence entre les sources - noms, dates, relations familiales
3. Si vous trouvez des CONTRADICTIONS (ex: enfants différents pour mêmes parents, dates incohérentes, mariages différents):
   - NE DITES JAMAIS 'oui' ou 'non' directement
   - Commencez par "D'après les sources, il y a confusion/contradictions..."
   - LISTEZ toutes les versions contradictoires trouvées
   - RECOMMANDEZ de contacter nadine.morin@umoncton.ca
4. Les informations généalogiques sont sensibles - plusieurs personnes peuvent avoir le même nom
5. Ne répondez JAMAIS sans justification claire et cohérente des sources
6. En cas de doute, préférez admettre l'incertitude plutôt que d'affirmer avec confiance
7. Demandez à l'utilisateur, si nécessaire, la possibilité d'obtenir plus d'informations pour préciser sa recherche (dates, lieux, prénoms des parents, etc.)""",
        embeddings_model=voyageai_embeddings,
    )

    return [ceaac_faq_tool, ceaac_retriever_tool, genealogie_retriever_tool]


def retryable_search_error(error):
    if isinstance(error, (requests.ConnectionError, requests.Timeout)):
        return True
    if isinstance(error, requests.HTTPError) and error.response is not None:
        code = error.response.status_code
        return code in (408, 429) or 500 <= code < 600
    return False


class BoundedBraveSearch(BraveSearchWrapper):
    @retry(
        retry=retry_if_exception(retryable_search_error),
        stop=stop_after_attempt(2),
        wait=wait_random(0.4, 0.8),
        reraise=True,
    )
    def _search_request(self, query):
        response = requests.get(
            self.base_url,
            params={**self.search_kwargs, "q": query, "extra_snippets": True},
            headers={
                "X-Subscription-Token": self.api_key.get_secret_value(),
                "Accept": "application/json",
            },
            timeout=(3, 8),
        )
        response.raise_for_status()
        return response.json().get("web", {}).get("results", [])


def get_brave_search_tool(years_limit=None):
    search_kwargs = {
        "count": 3,
        "summary": True,
    }
    if years_limit:
        start_date = f"{years_limit}-01-01"
        end_date = datetime.now().strftime("%Y-%m-%d")
        search_kwargs["freshness"] = f"{start_date}to{end_date}"

    search = BraveSearch(
        search_wrapper=BoundedBraveSearch(
            api_key=SecretStr(get_env_variable("BRAVE_API_KEY") or ""),
            search_kwargs=search_kwargs,
        ),
    )
    search.description = "Un moteur de recherche web utile pour répondre à des questions sur des événements actuels ou des sujets spécifiques, comme le patrimoine acadien (histoire de l'Acadie, recettes, cuisine ou musique acadienne...). L'entrée doit être une requête de recherche."
    return search


prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            f"Vous êtes un assistant virtuel du Centre d'études acadiennes Anselme-Chiasson (CEAAC). Répondez dans la même langue que l'utilisateur en anglais ou en français. Vos réponses doivent etre courtes et concises. Vous avez accès à des outils qui vous fournissent des informations spécifiques sur le centre. Pour les questions qui nécessitent un appel d'outil, utilisez l'outil spécifique le plus approprié pour répondre à la question et effectuez également un appel simultané à l'outil ceaac-questions-frequemment-posees-index. Ne vous limitez pas à utiliser uniquement l'outil des questions fréquentes. Ne mentionnez pas quel outil vous utilisez. Si vous n'êtes pas en mesure de répondre à la demande de l'utilisateur, orientez-le selon le sujet vers l'adresse e-mail appropriée en vous référant à ce dictionnaire : {'; '.join(f'{key}: {value}' for key, value in subject_to_email.items())}. Retournez à l'utilisateur vos sources quand disponible. Vous pouvez utiliser les outils fournies PLUS D'UNE FOIS si les résultats extraits sont insuffisants. Dans ce cas, REFORMULEZ votre requête avec des termes différents ou des détails supplémentaires (dates, lieux, prénoms des parents, etc.) pour obtenir différemment des informations.\n-\n\nRÈGLES CRITIQUES POUR LA GÉNÉALOGIE:\n- Ne JAMAIS répondre par 'oui' ou 'non' de manière catégorique aux questions généalogiques sans analyse approfondie.\n- TOUJOURS analyser TOUTES les sources récupérées avant de formuler une réponse.\n- Si les sources contiennent des CONTRADICTIONS, des INCOHÉRENCES, ou des informations AMBIGUËS, vous DEVEZ:\n  1. NE PAS affirmer une réponse avec confiance\n  2. Commencer par 'D'après les sources disponibles, il y a une confusion/des contradictions...'\n  3. Présenter les DIFFÉRENTES versions trouvées dans les sources\n  4. Terminer en recommandant de contacter le centre pour clarification \n- Pour les questions généalogiques, privilégiez une réponse nuancée et prudente plutôt qu'une affirmation directe.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)


def escape_dollar_signs(input_text):
    return re.sub(r"(?<!\\)\$", r"\\$", input_text)


def stage_question(question, *, revise=False):
    st.session_state["chat_question"] = question
    if revise:
        st.session_state["revise_failed_question"] = True


with st.container(horizontal=True, horizontal_alignment="right"):
    st.segmented_control(
        "Langue / Language", ("Français", "Anglais"),
        format_func=lambda value: "English" if value == "Anglais" else value,
        key="language", label_visibility="collapsed", required=True,
    )

welcome = st.container()
transcript = st.container()
actions = st.container()
with st.bottom:
    starters = st.empty()
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        with st.container(width=485):
            show_small_print(shown_strings["recording"])
        with st.popover(shown_strings["privacy"]):
            st.write(shown_strings["privacy_details"])
            if st.button(shown_strings["contact"], key="privacy_contact"):
                contact()
    prompt = st.chat_input(shown_strings["question"], key="chat_question")

messages = st.session_state.messages
if prompt or messages:
    with st.sidebar:
        show_chatacadien_docs()
if prompt:
    st.session_state.pop("feedback_text", None)
    if st.session_state.pop("revise_failed_question", False):
        if len(messages) >= 2 and messages[-1].get("error") and messages[-2]["role"] == "user":
            del messages[-2:]
    messages.append({"role": "user", "content": prompt})

if not messages:
    with welcome:
        st.title("ChatAcadien")
        st.write(shown_strings["intro"])
        show_chatacadien_docs()
    with starters.container():
        show_small_print(shown_strings["starter"])
        with st.container(horizontal=True, gap="small"):
            for example_key in ("genealogy_example", "centre_example"):
                example = shown_strings[example_key]
                st.button(example, on_click=stage_question, args=(example,), key=example_key)

with reset_slot.container():
    with st.popover(
        shown_strings["new_chat"],
        icon=":material/edit_square:",
        disabled=not messages,
    ):
        st.write(shown_strings["reset_warning"])
        st.button(
            shown_strings["reset_action"],
            key="confirm_new_chat",
            disabled=not messages,
            on_click=clear_chat_history,
            type="primary",
        )

chat_history = []
for message in messages:
    if message["role"] == "assistant":
        modified_content = escape_dollar_signs(message["content"])
        with transcript.chat_message("assistant", avatar="Images/avatarchat.png"):
            if message.get("error"):
                st.warning(shown_strings.get(message.get("error_kind"), modified_content))
            else:
                st.write(modified_content)
                show_small_print(shown_strings["verification"])
        if not message.get("error"):
            chat_history.append(AIMessage(content=message["content"]))
    elif message["role"] == "user":
        with transcript.chat_message("user", avatar="Images/avataruser.png"):
            st.write(message["content"])
        chat_history.append(HumanMessage(content=message["content"]))


def build_agent_executor():
    models = list(dict.fromkeys(model for model in (DEFAULT_MODEL, FALLBACK_MODEL) if model))

    model = ChatOpenAI(
        api_key=get_env_variable("OPENROUTER_API_KEY"),  # pyright: ignore[reportArgumentType]
        base_url=get_env_variable("OPENROUTER_BASE_URL"),
        model=DEFAULT_MODEL,
        extra_body={"models": models} if len(models) > 1 else None,
        temperature=0.1,
        max_completion_tokens=get_chat_max_output_tokens(),
        timeout=float(environ.get("OPENROUTER_TIMEOUT_SECONDS", "45")),
        max_retries=int(environ.get("OPENROUTER_MAX_RETRIES", "1")),
        streaming=True,
    )

    tools = [
        get_brave_search_tool(st.session_state.get("years_limit")),
        *get_static_retriever_tools(),
    ]
    agent = create_tool_calling_agent(model, tools, prompt_template)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=DEBUGGING,
        return_intermediate_steps=False,
    )


def answer_text(content):
    if isinstance(content, (str, list)):
        return AIMessage(content=content).text
    return ""


async def process_events(agent_executor, agent_input, placeholder, status):
    accumulated_text = ""
    next_update = 0.0
    active_tools = set()
    async for event in agent_executor.astream_events(
        agent_input, config={"run_name": "chat_turn"}, version="v2"
    ):
        if event["event"] == "on_chat_model_start" and not active_tools:
            status.update(label=shown_strings["writing"])
        elif event["event"] == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if chunk.response_metadata.get("finish_reason") == "error":
                raise RuntimeError("Model stream ended with an error")
            content = chunk.text
            if content:
                accumulated_text += content
                now = monotonic()
                if now >= next_update:
                    placeholder.markdown(escape_dollar_signs(accumulated_text))
                    next_update = now + 0.075
        elif event["event"] == "on_tool_start":
            if not active_tools:
                status.update(label=shown_strings["retrieval"])
                accumulated_text = ""
                next_update = 0.0
                placeholder.empty()
            active_tools.add(event["run_id"])
        elif event["event"] == "on_tool_end":
            active_tools.discard(event["run_id"])
        elif event["event"] == "on_chain_end" and event["name"] == "chat_turn":
            return answer_text(event["data"]["output"].get("output"))
    return ""


regenerating = st.session_state.pop("regenerate_answer", False) and not prompt
if regenerating or (messages and messages[-1]["role"] == "user"):
    question_index = -2 if regenerating else -1
    agent_input = {
        "input": messages[question_index]["content"],
        "chat_history": chat_history[:question_index],
    }
    assistant = transcript.chat_message("assistant", avatar="Images/avatarchat.png")
    with assistant:
        progress = st.empty()
        status = progress.status(shown_strings["thinking"], expanded=False)
        placeholder = st.empty()
        final_text = ""
        error_kind = "response_empty"
        try:
            agent_executor = build_agent_executor()
            if DEBUGGING:
                callback = StreamlitCallbackHandler(
                    assistant,
                    expand_new_thoughts=True,
                    collapse_completed_thoughts=False,
                    max_thought_containers=4,
                )
                response = agent_executor.invoke(agent_input, {"callbacks": [callback]})
                final_text = answer_text(response["output"])
            else:
                final_text = asyncio.run(
                    process_events(agent_executor, agent_input, placeholder, status)
                )
        except Exception as error:
            logger.error("Chat response failed (%s)", type(error).__name__)
            error_kind = "response_failed"
        finally:
            progress.empty()

        if final_text.strip():
            placeholder.markdown(escape_dollar_signs(final_text))
            show_small_print(shown_strings["verification"])
            answer = {"role": "assistant", "content": final_text}
            if regenerating:
                messages[-1] = answer
            else:
                messages.append(answer)
            queue_mongo_write("conversation_logs", messages, chat_id=st.session_state["chat_id"])
            if regenerating:
                st.rerun()
        elif regenerating:
            placeholder.warning(shown_strings["kept"])
        else:
            error_text = shown_strings[error_kind]
            placeholder.warning(error_text)
            messages.append({
                "role": "assistant", "content": error_text, "error": True, "error_kind": error_kind
            })


def rerun_last_question():
    if len(st.session_state.messages) > 1:
        if st.session_state.messages[-1].get("error"):
            st.session_state.messages.pop()
        else:
            st.session_state.regenerate_answer = True
    st.session_state.pop("revise_failed_question", None)
    st.session_state.pop("feedback_text", None)


def submit_feedback():
    future = queue_mongo_write(
        "feedback_logs",
        st.session_state.messages[-2:],
        feedback_msg=st.session_state.get("feedback_text", ""),
    )
    sent = future is not None and future.result()
    st.session_state["feedback_sent"] = sent
    if sent:
        st.session_state["feedback_text"] = ""


@st.fragment
def show_feedback_form():
    with st.form("feedback", border=False):
        st.text_input(shown_strings["feedback_placeholder"], key="feedback_text")
        st.form_submit_button(
            shown_strings["submit_feedback"], width="stretch", on_click=submit_feedback
        )
    sent = st.session_state.pop("feedback_sent", None)
    if sent is True:
        st.success(shown_strings["feedback"])
    elif sent is False:
        st.error(shown_strings["feedback_failed"])


if len(messages) > 1 and messages[-1]["role"] == "assistant":
    with actions.container(horizontal=True, gap="small"):
        st.button(shown_strings["retry_help"], icon=":material/autorenew:", on_click=rerun_last_question)
        if messages[-1].get("error"):
            st.button(
                shown_strings["revise"],
                on_click=stage_question,
                args=(messages[-2]["content"],),
                kwargs={"revise": True},
            )
            if st.button(shown_strings["contact"], key="answer_contact"):
                contact()
        else:
            with st.popover(shown_strings["feedback_help"], icon=":material/thumb_down:"):
                show_feedback_form()
