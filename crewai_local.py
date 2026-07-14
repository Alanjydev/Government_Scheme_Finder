import os
from dotenv import load_dotenv
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)

import json
import re
import requests
import bs4
import urllib3
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool  # type: ignore

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
SERPER_API_KEY = os.environ.get("SERPER_API_KEY")

# Explicitly instantiate LLM objects to guarantee the correct API key is passed
EXTRACTOR_LLM = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY
)
SEARCH_LLM = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY
)


def parse_ai_exception(exc):
    message = str(exc)
    code = getattr(exc, "code", None)
    if "quota" in message.lower() or "insufficient_quota" in message.lower() or "rate limit" in message.lower() or "429" in message:
        return {
            "error": "AI quota exceeded or billing issue. Check your plan, billing, and API key.",
            "code": code or "insufficient_quota",
            "details": message,
        }
    return {"error": message, "code": code, "details": message}


def extract_json_candidate(text):
    stack = []
    start = None
    for index, char in enumerate(text):
        if char in '{[':
            if start is None:
                start = index
            stack.append(char)
        elif char in ']}' and stack:
            opening = stack.pop()
            if (opening == '{' and char != '}') or (opening == '[' and char != ']'):
                stack = []
                start = None
                continue
            if not stack and start is not None:
                return text[start:index + 1]
    return None


def parse_json_response(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        parts = cleaned.split("```", 2)
        if len(parts) >= 3:
            cleaned = parts[1].strip()
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    if cleaned.startswith("{") or cleaned.startswith("["):
        try:
            return json.loads(cleaned[: cleaned.rfind(cleaned[-1]) + 1])
        except json.JSONDecodeError:
            pass
    candidate = extract_json_candidate(cleaned)
    if candidate:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    raise json.JSONDecodeError("Unable to parse JSON from assistant response.", text, 0)


def filter_official_govt_results(results):
    if not isinstance(results, dict) or "organic" not in results:
        return results
    filtered = []
    for item in results.get("organic", []):
        link = item.get("link", "") or ""
        if re.search(r"\.(gov|nic)\.(in|[a-z]{2})/|/gov\.|/nic\.in|\.gov/", link, re.IGNORECASE):
            filtered.append(item)
    if filtered:
        results = dict(results)
        results["organic"] = filtered
    return results


def normalize_list_field(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [item for item in value if item is not None]
    if isinstance(value, dict):
        return [f"{k}: {v}" for k, v in value.items()]
    if isinstance(value, str):
        parts = [part.strip() for part in re.split(r"[\n;•\-–,]", value) if part.strip()]
        return parts
    return [value]


def normalize_scheme_entry(scheme):
    if not isinstance(scheme, dict):
        return scheme
    if "eligibility_score" not in scheme and "confidence_score" in scheme:
        scheme["eligibility_score"] = scheme["confidence_score"]
    if "required_documents" not in scheme:
        if "documents" in scheme:
            scheme["required_documents"] = scheme["documents"]
        else:
            scheme["required_documents"] = []
    scheme["required_documents"] = normalize_list_field(scheme.get("required_documents"))
    scheme["benefits"] = normalize_list_field(scheme.get("benefits") or scheme.get("benefit") or [])
    scheme["eligibility_criteria"] = normalize_list_field(scheme.get("eligibility_criteria") or scheme.get("eligibility") or scheme.get("eligibility_requirements") or [])
    scheme["application_procedure"] = scheme.get("application_procedure") or scheme.get("application_process") or scheme.get("how_to_apply") or ""
    scheme["more_info"] = scheme.get("more_info") or scheme.get("notes") or scheme.get("extra_info") or ""
    if isinstance(scheme["application_procedure"], list):
        scheme["application_procedure"] = "\n".join(str(item) for item in scheme["application_procedure"])
    if isinstance(scheme["more_info"], list):
        scheme["more_info"] = "\n".join(str(item) for item in scheme["more_info"])
    return scheme


def scrape_url(url):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        response = requests.get(url, headers=headers, timeout=10, verify=False)
        response.raise_for_status()

        content_type = response.headers.get('Content-Type', '')
        if 'text/html' not in content_type and 'application/xhtml+xml' not in content_type:
            return ""

        soup = bs4.BeautifulSoup(response.text, 'html.parser')

        for element in soup(["script", "style", "nav", "footer", "header", "aside"]):
            element.decompose()

        text = soup.get_text(separator=' ')

        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)

        return text[:4000]
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Real CrewAI tools — these let the search agent decide when to search and
# when to scrape, instead of Python hardcoding that sequence.
# ---------------------------------------------------------------------------

class SerperGovSearchTool(BaseTool):
    name: str = "serper_gov_search"
    description: str = (
        "Search Google, via the Serper API, restricted to Indian government domains "
        "(gov.in, nic.in, gov.kerala.gov.in). Input is a plain search query string. "
        "Returns a JSON list of results, each with title, link, and snippet."
    )

    def _run(self, query: str) -> str:
        if not SERPER_API_KEY:
            return json.dumps({"error": "SERPER_API_KEY is not configured."})

        headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
        payload = {
            "q": f"{query} site:gov.in OR site:nic.in OR site:gov.kerala.gov.in",
            "gl": "in",
            "hl": "en",
            "num": 10,
        }
        try:
            response = requests.post("https://google.serper.dev/search", headers=headers, json=payload, timeout=20)
            response.raise_for_status()
            results = response.json()
        except Exception as exc:
            return json.dumps({"error": f"Search failed: {exc}"})

        results = filter_official_govt_results(results)
        organic = results.get("organic", [])[:8] if isinstance(results, dict) else []
        snippets = [
            {"title": item.get("title", ""), "link": item.get("link", ""), "snippet": item.get("snippet", "")}
            for item in organic
        ]
        return json.dumps(snippets)


class ScrapeGovPageTool(BaseTool):
    name: str = "scrape_gov_page"
    description: str = (
        "Fetch a government webpage and extract its visible text content. "
        "Input is a full URL (should be a .gov.in or .nic.in link, and should not end in .pdf). "
        "Returns up to 4000 characters of cleaned text, or an empty result if the page could not be read."
    )

    def _run(self, url: str) -> str:
        if url.lower().endswith(".pdf"):
            return "Skipped: PDF links are not scraped."
        content = scrape_url(url)
        return content or "No content could be extracted from this page."


# ---------------------------------------------------------------------------
# Real CrewAI agents
# ---------------------------------------------------------------------------

profile_extractor_agent = Agent(
    role="Profile extraction specialist",
    goal=(
        "Convert a citizen's free-text profile description into clean, structured JSON "
        "data (age, occupation, income, category, location, land holding) for downstream "
        "eligibility checks."
    ),
    backstory=(
        "You are a meticulous data analyst working on an Indian government scheme "
        "recommendation portal. You have years of experience turning messy, informal "
        "citizen descriptions into clean structured records."
    ),
    llm=EXTRACTOR_LLM,
    verbose=True,
    allow_delegation=False,
)

eligibility_checker_agent = Agent(
    role="Eligibility checker",
    goal=(
        "Given a structured citizen profile, identify up to 10 Indian government schemes "
        "the citizen is likely eligible for, each with a confidence score above 60."
    ),
    backstory=(
        "You are an expert on Indian central and state government welfare schemes, with "
        "deep knowledge of eligibility rules across income, category, occupation, and "
        "location criteria."
    ),
    llm=EXTRACTOR_LLM,
    verbose=True,
    allow_delegation=False,
)

search_retriever_agent = Agent(
    role="Government scheme search retriever",
    goal=(
        "Find and summarize authoritative, current details about Indian government schemes "
        "using live web search and scraping of official government sites."
    ),
    backstory=(
        "You are a careful research agent who prioritizes official .gov.in and .nic.in "
        "sources. For well-known schemes, you supplement missing details from live sources "
        "with your own general knowledge rather than leaving fields blank."
    ),
    tools=[SerperGovSearchTool(), ScrapeGovPageTool()],
    llm=SEARCH_LLM,
    verbose=True,
    allow_delegation=False,
)


# ---------------------------------------------------------------------------
# Public functions — same names/signatures as the old hand-rolled version,
# so app.py does not need to change.
# ---------------------------------------------------------------------------

def run_crewai_agent(agent_name, user_input):
    if agent_name == "profile_extractor":
        task = Task(
            description=(
                "Extract structured profile data from this citizen description:\n\n"
                f"{user_input}\n\n"
                "Return ONLY valid JSON with keys: age, occupation, income, category, "
                "location, land_holding. Use null for missing values."
            ),
            expected_output="A JSON object with keys age, occupation, income, category, location, land_holding.",
            agent=profile_extractor_agent,
        )
        crew = Crew(agents=[profile_extractor_agent], tasks=[task], process=Process.sequential, verbose=False)
        try:
            result = crew.kickoff()
        except Exception as exc:
            return parse_ai_exception(exc)

        text = str(result).strip()
        try:
            return parse_json_response(text)
        except json.JSONDecodeError:
            return {
                "age": None,
                "occupation": None,
                "income": None,
                "category": None,
                "location": None,
                "land_holding": None,
            }

    if agent_name == "eligibility_checker":
        task = Task(
            description=(
                "Given this structured citizen profile:\n\n"
                f"{user_input}\n\n"
                "Identify up to 10 relevant Indian government schemes the person is likely "
                "eligible for, with a confidence score above 60. Return ONLY valid JSON in "
                "this format:\n"
                "{\"schemes\": [{\"name\": \"...\", \"eligibility_reason\": \"...\", "
                "\"confidence_score\": 75, \"required_documents\": [\"...\"], "
                "\"application_link\": \"https://...\", \"near_miss_criteria\": \"...\"}]}. "
                "Use null or empty arrays if values are missing."
            ),
            expected_output="A JSON object with a 'schemes' array as specified.",
            agent=eligibility_checker_agent,
        )
        crew = Crew(agents=[eligibility_checker_agent], tasks=[task], process=Process.sequential, verbose=False)
        try:
            result = crew.kickoff()
        except Exception as exc:
            return parse_ai_exception(exc)

        text = str(result).strip()
        try:
            parsed = parse_json_response(text)
            if isinstance(parsed, dict):
                return parsed
            return {"schemes": parsed}
        except json.JSONDecodeError:
            return {"error": text}

    raise ValueError(f"Unknown agent: {agent_name}")


def run_crewai_search(query):
    if not SERPER_API_KEY:
        return {"error": "SERPER_API_KEY is not configured."}

    task = Task(
        description=(
            f"Search for Indian government schemes matching this query: {query}\n\n"
            "Use the serper_gov_search tool to find official results, then use "
            "scrape_gov_page on the two or three most relevant .gov.in/.nic.in links to "
            "pull real details. For well-known national/state schemes (such as Rashtriya "
            "Gokul Mission, National Livestock Mission, PM-KISAN, Animal Husbandry "
            "Infrastructure Development Fund, etc.), if the sources you find lack detail, "
            "supplement with your own general knowledge to supply real, correct, and typical "
            "eligibility criteria, benefits, and required documents. Never return empty "
            "arrays or 'not available' text for well-known schemes.\n\n"
            "Return ONLY valid JSON with keys 'summary' and 'schemes'. Each scheme must have: "
            "name, description, application_link, last_date, source, authoritative, "
            "eligibility_score (0-100), required_documents, benefits, eligibility_criteria, "
            "and application_procedure. If you cannot verify an application link, set it to null."
        ),
        expected_output="A JSON object with 'summary' and a 'schemes' array as specified.",
        agent=search_retriever_agent,
    )
    crew = Crew(agents=[search_retriever_agent], tasks=[task], process=Process.sequential, verbose=False)

    try:
        result = crew.kickoff()
    except Exception as exc:
        ai_error = parse_ai_exception(exc)
        return {
            "query": query,
            "summary": f"Unable to summarize search results: {ai_error['details']}",
            "schemes": None,
            "error": ai_error["error"],
            "code": ai_error.get("code"),
            "details": ai_error.get("details"),
        }

    text = str(result).strip()
    schemes = None
    summary_text = None
    try:
        parsed = parse_json_response(text)
        if isinstance(parsed, dict):
            schemes = parsed.get("schemes")
            summary_text = parsed.get("summary")
        elif isinstance(parsed, list):
            schemes = parsed
    except json.JSONDecodeError:
        summary_text = text

    if isinstance(schemes, list):
        schemes = [normalize_scheme_entry(s) for s in schemes if isinstance(s, dict)]

    return {
        "query": query,
        "summary": summary_text,
        "schemes": schemes,
    }