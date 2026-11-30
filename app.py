import asyncio
import logging
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache, partial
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
    with st.expander("Documents ChatAcadien", expanded=False):
        st.markdown("### Documents Centre d'études acadiennes Anselme-Chiasson (CEAAC)")
        st.markdown(
            """
        - Politique accès 2020
        - Infos-Site-Web
        - Grille tarifaire
        """
        )

        st.markdown("### Registres généalogiques (1700-1900)")

        families = "Allain, Arsenault, Babin, Babineau, Bastarache, Belliveau, Bordage, Boucher, Boudreau, Bourgeois, Bourque, Caissie, Collette, Cormier, Daigle, Devarennes, Doiron, Gaudet, Gautreau, Girouard, Goguen, Gosselin, Hache, Landry, Leblanc, Leger, Maillet, Martin, Melanson, Petitpas, Poirier, Richard, Robichaud, Savoie, Surette, Thibodeau, Vautour"

        st.markdown("**Noms de familles :** " + families)
        st.markdown(
            "*Source : La généalogie des trente-sept familles hôtesses des « Retrouvailles 94 »*"
        )


def clear_chat_history():
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Comment puis-je vous aider ? | How can I help you ? ",
        }
    ]
    st.session_state["chat_id"] += "1"


english_strings = {
    "new_chat": "New chat",
    "contact": "For more information, Contact us :",
    "subject": "Please select the subject of your request.",
    "contact_options": "For the subject of {option}, Please contact : {subject_to_email}",
    "retrieval": "Retrieving relevant documents...",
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
    "new_chat": "Nouveau chat ",
    "contact": "Pour plus d'informations, Contactez-nous :",
    "subject": "Veuillez sélectionner le sujet de votre demande.",
    "contact_options": "Pour le sujet de {option}, Veuillez contactez : {subject_to_email}",
    "retrieval": "Récupération des documents pertinents...",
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

sidebar_style = """
<style>
.sidebar-main {
    padding-bottom: min(18vmax, 400px); /* Responsive padding with max limit */
    min-height: 20px; /* Minimum height to ensure visibility */
}
.st-emotion-cache-1gwvy71 {
    padding-bottom: 0vh !important;
}
@media (max-height: 600px) {
    .sidebar-main {
        padding-bottom: min(10vmax, 100px); /* Smaller padding on short screens */
    }
}
@media (max-height: 400px) {
    .sidebar-main {
        padding-bottom: min(5vmax, 50px); /* Even smaller on very short screens */
    }
}
</style>
"""

st.markdown(sidebar_style, unsafe_allow_html=True)

with st.sidebar:

    st.button(
        shown_strings["new_chat"],
        on_click=clear_chat_history,
        icon=":material/edit_square:",
    )

    st.divider()
    language = st.selectbox(
        label="language",
        options=("Français", "Anglais"),
        key="language",
        label_visibility="collapsed",
    )

    st.selectbox(
        " ",
        range(datetime.now().year, 1900, -1),
        index=None,
        key="years_limit",
        label_visibility="collapsed",
        placeholder="Filtrer recherche web depuis :",
    )

    show_chatacadien_docs()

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
            st.write(
                shown_strings["contact_options"].format(
                    option=option, subject_to_email=subject_to_email[option]
                )
            )

    if st.button(
        shown_strings["contact"],
        width="stretch",
        icon=":material/forward_to_inbox:",
    ):
        contact()
    
    with st.expander("Autres chatbots acadiens", icon=":material/link:", expanded=False):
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
                    <div class="chatbot-description">Agent pour explorer des images historiques acadiennes</div>
                </div>
                <span class="chatbot-arrow" aria-hidden="true">&#8594;</span>
            </a>
            <a href="https://capital.chatacadien.ca/" target="_blank" rel="noopener noreferrer" class="chatbot-link">
                <div class="chatbot-content">
                    <div class="chatbot-title">ChatCapitalHumain</div>
                    <div class="chatbot-description">Agent pour analyser les données d'enquêtes étudiantes</div>
                </div>
                <span class="chatbot-arrow" aria-hidden="true">&#8594;</span>
            </a>
        </div>
        """)
    st.markdown(
        "<h6 style='text-align: center; color: gray; font-size: 13px;'>⚠️ ChatAcadien peut faire des erreurs. Vérifiez les informations importantes.</h6>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-main"> </div>', unsafe_allow_html=True)

    st.markdown(
        "<h6 style='text-align: center; color: gray; font-size: 9px;'>© 2024 Rayen Ghali et Sid Ahmed Selouani. Tous droits réservés. Ce projet a bénéficié du soutien technique du Centre Anselme Chiasson de la bibliothèque Champlain de l'Université de Moncton, d'un financement conjoint de Mitacs et du Service expérientiel de l'Université de Moncton et d'un soutien administratif de Assomption. </h6>",
        unsafe_allow_html=True,
    )

prompt = st.chat_input("Message ChatAcadien...")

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
    except Exception as error:
        logger.error("MongoDB %s write failed (%s)", collection_name, type(error).__name__)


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
        mongo_writer().submit(write_mongo, mongo_uri, collection_name, payload, chat_id)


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


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Comment puis-je vous aider ? | How can I help you ?",
        }
    ]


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


chat_history = []
for message in st.session_state.messages:
    if message["role"] == "assistant":
        modified_content = escape_dollar_signs(message["content"])

        with st.chat_message(message["role"], avatar="Images/avatarchat.png"):
            if message.get("error"):
                st.warning(modified_content)
            else:
                st.write(modified_content)
        if not message.get("error"):
            chat_history.append(AIMessage(content=message["content"]))

    elif message["role"] == "user":
        with st.chat_message(message["role"], avatar="Images/avataruser.png"):
            st.write(message["content"])
        chat_history.append(HumanMessage(content=message["content"]))


if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="Images/avataruser.png"):
        st.write(prompt)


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


async def process_events(agent_executor, agent_input, placeholder):
    accumulated_text = ""
    next_update = 0.0
    async for event in agent_executor.astream_events(
        agent_input, config={"run_name": "chat_turn"}, version="v2"
    ):
        if event["event"] == "on_chat_model_stream":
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
        elif event["event"] == "on_tool_end":
            accumulated_text = ""
            next_update = 0.0
            placeholder.empty()
        elif event["event"] == "on_chain_end" and event["name"] == "chat_turn":
            return answer_text(event["data"]["output"].get("output"))
    return ""


if st.session_state.messages[-1]["role"] == "user":
    agent_input = {
        "input": st.session_state.messages[-1]["content"],
        "chat_history": chat_history if prompt else chat_history[:-1],
    }
    assistant = st.chat_message("assistant", avatar="Images/avatarchat.png")
    with assistant:
        placeholder = st.empty()
        try:
            with st.spinner(shown_strings["thinking"]):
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
                        process_events(agent_executor, agent_input, placeholder)
                    )
                if not final_text.strip():
                    raise ValueError("Agent produced no response")
        except Exception as error:
            logger.error("Chat response failed (%s)", type(error).__name__)
            final_text = (
                "La réponse n'a pas pu être générée. Veuillez réessayer."
                if st.session_state["language"] == "Français"
                else "The response could not be generated. Please try again."
            )
            placeholder.warning(final_text)
            st.session_state["messages"].append(
                {"role": "assistant", "content": final_text, "error": True}
            )
        else:
            placeholder.markdown(escape_dollar_signs(final_text))
            st.session_state.messages.append({"role": "assistant", "content": final_text})
            queue_mongo_write(
                "conversation_logs",
                st.session_state.messages,
                chat_id=st.session_state["chat_id"],
            )


def rerun_last_question():
    if len(st.session_state["messages"]) > 1:
        st.session_state["messages"].pop(-1)


def log_feedback():
    st.toast(shown_strings["feedback"], icon=":material/thumbs_up_down:")


def save_to_db(feedback_msg):
    if DEBUGGING:
        return
    log_feedback()
    queue_mongo_write(
        "feedback_logs",
        st.session_state.messages[-2:],
        feedback_msg=str(feedback_msg) if feedback_msg else "",
    )


@st.fragment
def n_feedback():
    instr = shown_strings["feedback_placeholder"]
    with st.form("feedback", clear_on_submit=True, border=False):
        feedback_msg = st.text_input(
            instr,
            placeholder=instr,
            label_visibility="collapsed",
        )

        if st.form_submit_button(
            shown_strings["submit_feedback"], width="stretch"
        ):
            save_to_db(feedback_msg)


def feedback():
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.button(
            "",
            icon=":material/autorenew:",
            on_click=rerun_last_question,
            key="rerun_last_question",
            help=shown_strings["retry_help"],
        )
        with st.popover(
            "",
            icon=":material/thumb_down:",
            help=shown_strings["feedback_help"],
        ):
            n_feedback()



if len(st.session_state.messages) > 1 and st.session_state.messages[-1]["role"] == "assistant":
    if st.session_state.messages[-1].get("error"):
        st.button(
            shown_strings["retry_help"],
            icon=":material/autorenew:",
            on_click=rerun_last_question,
        )
    else:
        feedback()


if len(st.session_state["messages"]) == 1:
    st.info(
        """‎ **Français :** Cette conversation sera enregistrée afin d'améliorer davantage les capacités de ChatAcadien. Vous pouvez cliquer sur 👎 pour fournir des commentaires sur la qualité des réponses. Note : ChatAcadien peut faire des erreurs. Vérifiez en ligne pour des informations importantes ou contactez-nous.\n\n"""
        + """‎ **Anglais :** This conversation will be recorded in order to further improve ChatAcadien's capabilities. You can click 👎 to provide feedback on the quality of the responses. Note: ChatAcadien may make mistakes. Check online for important information or contact us.""",
        icon="💡",
    )
