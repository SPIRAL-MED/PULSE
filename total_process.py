# -*- coding: utf-8 -*-

import ast
import json
import multiprocessing
import os
import re
from functools import partial

import jsonlines  # noqa: F401 — kept for downstream compatibility
from openai import OpenAI
from tqdm import tqdm

from search_pubmed import (
    extract_content,
    extract_ids,
    post_query_content,
    post_query_doc,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SAVE_ROOT = "results"
os.makedirs(SAVE_ROOT, exist_ok=True)

client = OpenAI(
    base_url=os.environ.get("LLM_API_BASE_URL", ""),
    api_key=os.environ.get("LLM_API_KEY", ""),
)

MIN_PARALLEL_NUM = 8

MODEL_NAME = client.models.list().data[0].id

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

# Step 1: Ask the model to produce a primary diagnosis for the patient.
DIAGNOSIS_PROMPT = """{case_info}

# Requirements

Please consider all possible scenarios as thoroughly as possible during your reasoning.

# Question

Based on the information above, please provide the patient's primary diagnosis."""

# Step 2: Summarize multiple reasoning traces into the top-10 diagnoses.
SUMMARIZE_REASONING_PROMPT = """{reasoning_summary}

-----------------------

Please summarize the reasoning processes above and extract the 10 most likely primary diagnoses for the patient (including those that were ruled out during reasoning). Return the results in the following JSON format:
```json
[
    {{
        "diagnosis_name": "aaaa",
        "reason": "xxxxx"
    }},
    {{
        "diagnosis_name": "bbb",
        "reason": "xxxxx"
    }},
    ...
]
```
"""

# Step 3: Generate English PubMed search keywords for each diagnosis.
KEYWORD_GENERATION_PROMPT = """## Patient's Information
{case_info}

## Diagnosis
{diagnosis}

Based on the patient's clinical information, primary diagnoses, and supporting reasons, generate a high-quality English PubMed search keyword for each diagnosis.
**Output format**:
```json
[
    {{
        "diagnosis_name": "aaaa",
        "search_keyword": "xxxxx"
    }},
    {{
        "diagnosis_name": "bbb",
        "search_keyword": "xxxxx"
    }},
    ...
]
```"""

# Step 4: Extract incremental diagnostic info from PubMed abstracts.
EXTRACT_INFO_PROMPT = """You are an AI assistant specializing in differential diagnosis. I will provide you with the following information:

* Patient information: a complex clinical scenario that requires literature-supported differential diagnosis.
* A possible diagnosis and its supporting reasons: this diagnosis needs to be confirmed or further differentiated based on multiple diagnostic possibilities present in the patient information.
* Related literature abstracts from PubMed.

Your task is to carefully read the provided literature abstracts and extract any information that is **helpful for the diagnosis**, to assist in differential diagnosis. You only need to collect information that provides **new or supplementary** value to the existing content. You may moderately summarize the information while preserving the original details.

Your response should follow this format:
* Place the extracted new information within `<extracted_info>` tags.
* Place a brief summary of the extracted information within `<short_summary>` tags. Keep it as concise and informative as possible, as this content will be used to show progress to the user.

**Important**: The language of `<short_summary>` should match the language of the user's main question. For example, if the main question is in Chinese, the summary should also be in Chinese.

<patient_information>
{case_info}
</patient_information>

<possible_diagnosis>
{possible_diagnosis}
</possible_diagnosis>

<abstract>
{pmc_content}
</abstract>

Now, please carefully analyze and extract incremental information relevant to differential diagnosis."""

# Step 5: Re-rank diagnoses and produce final primary + differential diagnoses.
RERANK_PROMPT = """<patient_information>
{case_info}
</patient_information>

<possible_diagnoses>
{possible_diagnosis}
</possible_diagnoses>

You are an AI assistant specializing in differential diagnosis. I will provide you with:

- Detailed patient information describing a complex clinical scenario.
- Possible diagnoses with supporting reasons and related literature from PubMed.

Your task is to determine the patient's primary diagnosis and three differential diagnoses based on the patient information, references, and possible diagnoses. Provide a concise reason for each diagnosis. The differential diagnoses should be ranked from most to least likely. Return the results strictly in the following JSON format:
```json
[
    {{
        "primary_diagnosis": "aaaa",
        "reason": "xxxxx"
    }},
    {{
        "differential_diagnosis": "aaaa",
        "reason": "xxxxx"
    }},
    {{
        "differential_diagnosis": "bbb",
        "reason": "xxxxx"
    }},
    {{
        "differential_diagnosis": "ccc",
        "reason": "xxxxx"
    }}
]
```"""

# System message used across all LLM calls
SYSTEM_MESSAGE = {"role": "system", "content": "Use English in your thinking process."}


# ---------------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------------

def _chat(messages, temperature=0.6, timeout=6000):
    """Send a chat completion request and return reasoning + content.

    Args:
        messages: List of message dicts for the chat API.
        temperature: Sampling temperature.
        timeout: Request timeout in seconds.

    Returns:
        Dict with 'reason' (reasoning content) and 'pred' (model output).
    """
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        stream=False,
        temperature=temperature,
        timeout=timeout,
    )
    return {
        "reason": response.choices[0].message.reasoning_content,
        "pred": response.choices[0].message.content,
    }


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def process_item(case_info):
    """Run a single diagnosis reasoning call (used in multiprocessing pool).

    Args:
        case_info: Patient case information string.

    Returns:
        Dict with 'reason' and 'pred' keys.
    """
    input_text = DIAGNOSIS_PROMPT.format(case_info=case_info)
    messages = [SYSTEM_MESSAGE, {"role": "user", "content": input_text}]
    return _chat(messages)


def diagnosis_reasoning(agent_num, case_info):
    """Run multiple parallel diagnosis reasoning calls.

    Args:
        agent_num: Number of parallel reasoning agents.
        case_info: Patient case information string.

    Returns:
        List of result dicts from each agent.
    """
    input_data = [case_info] * agent_num
    with multiprocessing.Pool(processes=min(agent_num, MIN_PARALLEL_NUM)) as pool:
        results = list(
            tqdm(pool.imap(partial(process_item), input_data), total=len(input_data))
        )
    return results


def summarize_reasoning(llm_client, diagnosis_results):
    """Summarize multiple reasoning traces into top-10 candidate diagnoses.

    Args:
        llm_client: OpenAI client instance (unused but kept for interface consistency).
        diagnosis_results: List of dicts with 'reason' keys.

    Returns:
        Dict with 'reason' and 'pred' keys.
    """
    reasoning_list = [result["reason"] for result in diagnosis_results]
    reasoning_summary = "\n\n-----------------------\n\n".join(reasoning_list)
    input_text = SUMMARIZE_REASONING_PROMPT.format(reasoning_summary=reasoning_summary)
    messages = [SYSTEM_MESSAGE, {"role": "user", "content": input_text}]
    return _chat(messages)


def generate_keywords(llm_client, case_info, diagnosis_results):
    """Generate English PubMed search keywords for each candidate diagnosis.

    Args:
        llm_client: OpenAI client instance (unused but kept for interface consistency).
        case_info: Patient case information string.
        diagnosis_results: Dict with 'pred' key containing summarized diagnoses.

    Returns:
        Dict with 'reason' and 'pred' keys.
    """
    input_text = KEYWORD_GENERATION_PROMPT.format(
        case_info=case_info, diagnosis=diagnosis_results["pred"]
    )
    messages = [SYSTEM_MESSAGE, {"role": "user", "content": input_text}]
    return _chat(messages)


def extract_json(input_str):
    """Extract and parse a JSON block from a markdown-fenced code block.

    Args:
        input_str: String potentially containing ```json ... ```.

    Returns:
        Parsed Python object, or None if extraction fails.
    """
    code_match = re.search(r"```json\n(.*?)```", input_str, re.DOTALL)
    if code_match:
        return ast.literal_eval(code_match.group(1))
    return None


def construct_keywords(diagnosis_results, keyword_results):
    """Merge diagnosis names/reasons with their English search keywords.

    Args:
        diagnosis_results: Dict with 'pred' containing JSON diagnoses.
        keyword_results: Dict with 'pred' containing JSON keywords.

    Returns:
        List of dicts, each with diagnosis_name, reason, and search_keyword.
    """
    json_diagnosis = extract_json(diagnosis_results["pred"])
    json_keywords = extract_json(keyword_results["pred"])

    keywords = []
    for diagnosis, kw in zip(json_diagnosis, json_keywords):
        keywords.append(
            {
                "diagnosis_name": diagnosis["diagnosis_name"],
                "reason": diagnosis["reason"],
                "search_keyword": kw["search_keyword"],
            }
        )
    return keywords


def search_process(keyword):
    """Search PubMed and fetch content for a single keyword entry.

    Args:
        keyword: Dict containing 'search_keyword' key.

    Returns:
        List of [pmc_content_dict, keyword_dict].
    """
    response = post_query_doc(keyword["search_keyword"])
    id_list = extract_ids(response)
    content_response = post_query_content(id_list)
    pmc_content = extract_content(content_response)
    return [pmc_content, keyword]


def extract_new_info(args):
    """Extract incremental diagnostic info from PubMed abstracts.

    Args:
        args: Tuple of (case_info, keyword_dict, pmc_content_dict).

    Returns:
        Dict with 'reason', 'pred', 'keyword', and 'ref_doc' keys.
    """
    case_info, keyword, pmc_content = args

    if pmc_content["aggregatedString"] == "":
        return {"reason": "", "pred": "", "keyword": keyword, "ref_doc": []}

    input_text = EXTRACT_INFO_PROMPT.format(
        case_info=case_info,
        possible_diagnosis=keyword["diagnosis_name"],
        pmc_content=pmc_content["aggregatedString"],
    )
    messages = [SYSTEM_MESSAGE, {"role": "user", "content": input_text}]
    result = _chat(messages)
    result["keyword"] = keyword
    result["ref_doc"] = pmc_content["markdownReferences"]
    return result


def search_summarize(keywords, case_info):
    """Search PubMed for each keyword and extract new diagnostic info.

    Args:
        keywords: List of keyword dicts.
        case_info: Patient case information string.

    Returns:
        List of result dicts from extract_new_info.
    """
    # Phase 1: parallel PubMed search
    with multiprocessing.Pool(processes=min(len(keywords), 2)) as pool:
        search_results = list(
            tqdm(pool.imap(search_process, keywords), total=len(keywords))
        )

    keyword_list = [res[-1] for res in search_results]
    pmc_content_list = [res[0] for res in search_results]

    # Phase 2: parallel info extraction
    args_list = [
        (case_info, kw, pmc)
        for kw, pmc in zip(keyword_list, pmc_content_list)
    ]
    with multiprocessing.Pool(processes=min(len(args_list), MIN_PARALLEL_NUM)) as pool:
        new_info_results = list(
            tqdm(pool.imap(extract_new_info, args_list), total=len(args_list))
        )

    return new_info_results


def process_info(params):
    """Parse extracted_info and short_summary tags from LLM output.

    Args:
        params: Dict with 'pred' (LLM output) and 'ref_doc' keys.

    Returns:
        Dict with 'keyword', 'extracted_info', 'short_summary', and 'ref_doc'.
    """
    input_text = params.get("pred", "")
    ref_doc = params.get("ref_doc", None)

    extracted_info_match = re.search(
        r"<extracted_info>([\s\S]*?)</extracted_info>", input_text
    )
    extracted_info = (
        extracted_info_match.group(1).strip() if extracted_info_match else ""
    )

    short_summary_match = re.search(
        r"<short_summary>([\s\S]*?)</short_summary>", input_text
    )
    short_summary = (
        short_summary_match.group(1).strip() if short_summary_match else ""
    )

    return {
        "keyword": params["keyword"],
        "extracted_info": extracted_info,
        "short_summary": short_summary,
        "ref_doc": ref_doc,
    }


def rerank(info_results, case_info):
    """Re-rank candidate diagnoses using literature evidence.

    Args:
        info_results: List of dicts from extract_new_info.
        case_info: Patient case information string.

    Returns:
        Tuple of (rerank_result_dict, ref_doc_list).
    """
    extracted_info_list = [process_info(item) for item in info_results]

    input_info = [
        {
            "diagnosis_name": item["keyword"]["diagnosis_name"],
            "reason": item["keyword"]["reason"],
            "references": item["extracted_info"],
        }
        for item in extracted_info_list
    ]
    ref_doc_list = [item["ref_doc"] for item in extracted_info_list]

    input_info_str = json.dumps(input_info, ensure_ascii=False)
    input_text = RERANK_PROMPT.format(
        case_info=case_info, possible_diagnosis=input_info_str
    )
    messages = [SYSTEM_MESSAGE, {"role": "user", "content": input_text}]
    result = _chat(messages)

    return result, ref_doc_list


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def agent_flow(case_info, agent_num=1, case_id=None):
    """Run the full diagnostic agent pipeline.

    Steps:
        1. Diagnosis reasoning (multi-agent)
        2. Summarize reasoning into top-10 diagnoses
        3. Generate English search keywords
        4. Construct keyword list
        5. Search PubMed and extract supporting info
        6. Re-rank diagnoses with literature evidence

    Each intermediate result is cached to disk so the pipeline can resume
    from the last completed step.

    Args:
        case_info: Patient case information string.
        agent_num: Number of parallel reasoning agents.
        case_id: Optional identifier used for the output subdirectory.

    Returns:
        Tuple of (reranked_diagnosis_list, ref_doc_list).
    """
    save_dir = os.path.join(SAVE_ROOT, case_id) if case_id else SAVE_ROOT
    os.makedirs(save_dir, exist_ok=True)

    # Step 1: Diagnosis reasoning
    diagnosis_path = os.path.join(save_dir, "diagnosis_results.json")
    if os.path.exists(diagnosis_path):
        with open(diagnosis_path, "r", encoding="utf-8") as f:
            diagnosis_results = json.load(f)
    else:
        diagnosis_results = diagnosis_reasoning(agent_num, case_info)
        with open(diagnosis_path, "w", encoding="utf-8") as f:
            json.dump(diagnosis_results, f, ensure_ascii=False, indent=4)

    # Step 2: Summarize reasoning
    summarized_path = os.path.join(save_dir, "summarized_reasoning.json")
    if os.path.exists(summarized_path):
        with open(summarized_path, "r", encoding="utf-8") as f:
            summarized_reasoning = json.load(f)
    else:
        summarized_reasoning = summarize_reasoning(client, diagnosis_results)
        with open(summarized_path, "w", encoding="utf-8") as f:
            json.dump(summarized_reasoning, f, ensure_ascii=False, indent=4)

    # Step 3: Generate English keywords
    keyword_results = generate_keywords(client, case_info, summarized_reasoning)
    keyword_gen_path = os.path.join(save_dir, "keyword_generation_results.json")
    with open(keyword_gen_path, "w", encoding="utf-8") as f:
        json.dump(keyword_results, f, ensure_ascii=False, indent=4)

    # Step 4: Construct keyword list
    keywords_path = os.path.join(save_dir, "keywords.json")
    if os.path.exists(keywords_path):
        with open(keywords_path, "r", encoding="utf-8") as f:
            keywords = json.load(f)
    else:
        keywords = construct_keywords(summarized_reasoning, keyword_results)
        with open(keywords_path, "w", encoding="utf-8") as f:
            json.dump(keywords, f, ensure_ascii=False, indent=4)

    # Step 5: Search PubMed and summarize
    search_path = os.path.join(save_dir, "search_results.json")
    if os.path.exists(search_path):
        with open(search_path, "r", encoding="utf-8") as f:
            search_results = json.load(f)
    else:
        search_results = search_summarize(keywords, case_info)
        with open(search_path, "w", encoding="utf-8") as f:
            json.dump(search_results, f, ensure_ascii=False, indent=4)

    # Step 6: Re-rank with literature evidence
    reranked_results, ref_doc_list = rerank(search_results, case_info)
    reranked_diagnosis = extract_json(reranked_results["pred"])
    reranked_path = os.path.join(save_dir, "reranked_diagnosis.json")
    with open(reranked_path, "w", encoding="utf-8") as f:
        json.dump(reranked_diagnosis, f, ensure_ascii=False, indent=4)

    return reranked_diagnosis, ref_doc_list


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    agent_num = 8
    case_root = os.environ.get("CASE_ROOT", "./Cases")
    case_files = [
        os.path.join(case_root, f)
        for f in os.listdir(case_root)
        if f.endswith(".json")
    ]

    for i in range(10):
        case_map = {}
        for case_file in case_files:
            with open(case_file, "r") as f:
                case_data = json.load(f)
            case_name = os.path.basename(case_file).replace(".json", "")
            reranked_path = os.path.join(SAVE_ROOT, case_name, "reranked_diagnosis.json")
            if case_name in os.listdir(SAVE_ROOT) and os.path.exists(reranked_path):
                continue
            case_map[case_name] = case_data["case_info"]

        for case_id in tqdm(case_map):
            try:
                print(case_id)
                case_info = case_map[case_id]
                reranked_diagnosis, ref_doc_list = agent_flow(
                    case_info, agent_num, case_id
                )
                print("Reranked Diagnosis:", reranked_diagnosis)
            except Exception as e:
                print(e)
                continue
