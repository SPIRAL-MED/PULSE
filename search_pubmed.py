# -*- coding: utf-8 -*-

import json
import os

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# API configuration
BASE_URL = os.environ.get("PUBMED_API_BASE_URL", "")
DEFAULT_HEADERS = {
    "Authorization": f"Bearer {os.environ.get('PUBMED_API_TOKEN', '')}",
    "Client-Id": os.environ.get("PUBMED_CLIENT_ID", ""),
    "Content-Type": "application/json",
    "User-Agent": "PythonRequestsWithRetry/1.0",
}


def _create_retry_session(max_retries=3):
    """Create a requests session with automatic retry on transient errors.

    Args:
        max_retries: Maximum number of retry attempts.

    Returns:
        A configured requests.Session instance.
    """
    retry_strategy = Retry(
        total=max_retries,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["POST"],
        backoff_factor=1,
        raise_on_status=False,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _post_request(endpoint, payload, max_retries=3):
    """Send a POST request to the given API endpoint with retry logic.

    Args:
        endpoint: API endpoint path (appended to BASE_URL).
        payload: Dictionary to send as JSON body.
        max_retries: Maximum number of retry attempts.

    Returns:
        Parsed JSON response as a dict, or an error dict on failure.
    """
    url = f"{BASE_URL}/{endpoint}"
    session = _create_retry_session(max_retries)

    try:
        response = session.post(
            url,
            headers=DEFAULT_HEADERS,
            data=json.dumps(payload),
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as e:
        error_msg = f"Request failed: {type(e).__name__}"
        if hasattr(e, "response") and e.response is not None:
            error_msg += f", status: {e.response.status_code}"
            try:
                error_detail = e.response.json()
                error_msg += f", detail: {error_detail}"
            except Exception:
                error_msg += f", response: {e.response.text[:200]}"
        return {"error": error_msg}

    except json.JSONDecodeError:
        return {"error": "Failed to parse JSON response"}


def post_query_doc(term_value, max_retries=3):
    """Search PubMed for documents matching the given term.

    Args:
        term_value: Search query string.
        max_retries: Maximum number of retry attempts.

    Returns:
        Parsed JSON response containing document search results.
    """
    payload = {
        "term": term_value,
        "pageSize": 10,
        "pageIndex": "0",
        "textAvailability": [],
        "articleType": [],
        "yearWithin": 10,
    }
    return _post_request("pubmed", payload, max_retries)


def post_query_content(pm_ids, max_retries=3):
    """Fetch document summaries for the given PubMed IDs.

    Args:
        pm_ids: List of PubMed ID strings.
        max_retries: Maximum number of retry attempts.

    Returns:
        Parsed JSON response containing document summaries.
    """
    payload = {
        "pmIds": pm_ids,
        "hasSimilar": False,
    }
    return _post_request("summary", payload, max_retries)


def extract_ids(response):
    """Extract the list of PubMed IDs from a search response.

    Args:
        response: JSON response dict from post_query_doc.

    Returns:
        List of PubMed ID strings, or an empty list on failure.
    """
    try:
        return response["data"]["idList"]
    except Exception:
        return []


def extract_content(docs):
    """Extract abstracts and formatted references from document summaries.

    Args:
        docs: JSON response dict from post_query_content.

    Returns:
        Dict with keys:
            - aggregatedString: All abstracts joined by separators.
            - markdownReferences: Markdown-formatted reference links.
    """
    if not isinstance(docs, dict) or not isinstance(docs.get("data"), list):
        print("Invalid input: Expected an object with a 'data' array property.")
        return {"aggregatedString": "", "markdownReferences": ""}

    data = docs["data"]

    # Collect non-null abstracts
    abstracts = []
    for item in data:
        if isinstance(item, dict) and "docAbstract" in item:
            abstract = item["docAbstract"]
            if abstract is not None:
                abstracts.append(abstract)
    aggregated_string = "\n\n-----------------------\n\n".join(abstracts)

    # Build markdown reference links
    references = []
    for item in data:
        if not isinstance(item, dict):
            continue
        pm_id = item.get("pmId")
        title = item.get("title")
        if not pm_id or not title:
            continue
        clean_title = title.strip()
        url = f"https://pubmed.ncbi.nlm.nih.gov/{pm_id}/"
        references.append(f"- [{clean_title}]({url})")
    markdown_references = "\n".join(references)

    return {
        "aggregatedString": aggregated_string,
        "markdownReferences": markdown_references,
    }


if __name__ == "__main__":
    term_value = "diabetes"
    response = post_query_doc(term_value)
    id_list = extract_ids(response)
    content_response = post_query_content(id_list)
    pmc_content = extract_content(content_response)
    print(pmc_content)
