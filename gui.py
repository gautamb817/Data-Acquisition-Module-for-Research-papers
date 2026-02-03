import asyncio
import aiohttp
import os
import re
import json
import fitz  # PyMuPDF
from urllib.parse import quote
from datetime import datetime
from tqdm.asyncio import tqdm
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter
import nltk
import streamlit as st
from dotenv import load_dotenv
load_dotenv()




nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)


CROSSREF_URL = "https://api.crossref.org/works"
UNPAYWALL_API = "https://api.unpaywall.org/v2/"
UNPAYWALL_EMAIL = os.getenv("UNPAYWALL_EMAIL")
OUTPUT_DIR = "outputs"


ROWS_PER_REQUEST = 100
CONCURRENT_LIMIT = 30
CHECKPOINT_INTERVAL = 100
TOTAL_LIMIT = 500

SEM_LIMIT = 5
RETRIES = 3
CHECKPOINT_EVERY = 10

# STEP 1: CROSSREF + UNPAYWALL FETCHING


async def fetch_crossref_batch(session, keyword, start_year, end_year, cursor):
    """Fetch a single batch from Crossref"""
    url = (
        f"{CROSSREF_URL}?query={quote(keyword)}"
        f"&filter=from-pub-date:{start_year}-01-01,until-pub-date:{end_year}-12-31"
        f"&rows={ROWS_PER_REQUEST}&cursor={cursor}"
    )

    headers = {"User-Agent": f"FastCrossrefFetcher/1.0 (mailto:{UNPAYWALL_EMAIL})"}

    try:
        async with session.get(url, headers=headers, timeout=15) as r:
            if r.status != 200:
                return None, None
            data = await r.json()
            items = data.get("message", {}).get("items", [])
            next_cursor = data["message"].get("next-cursor")
            return items, next_cursor
    except Exception:
        return None, None


async def resolve_pdf_unpaywall(session, doi):
    try:
        async with session.get(f"{UNPAYWALL_API}{doi}?email={UNPAYWALL_EMAIL}", timeout=8) as r:
            if r.status != 200:
                return None
            data = await r.json()
            pdf = (
                data.get("best_oa_location", {}).get("url_for_pdf")
                or (data.get("oa_locations", [{}])[0].get("url_for_pdf") if data.get("oa_locations") else None)
            )
            if pdf:
                return {
                    "pdf_link": pdf,
                    "oa_status": "open-access" if data.get("is_oa", False) else "unknown"
                }
    except Exception:
        return None
    return None


async def process_paper_crossref(session, item):
   
    doi = item.get("DOI")
    if not doi:
        return None

    pdf_data = await resolve_pdf_unpaywall(session, doi)
    if not pdf_data:
        return None

    title = " ".join(item.get("title", []))
    authors = [a.get("family", "") for a in item.get("author", [])] if "author" in item else []
    year = item.get("issued", {}).get("date-parts", [[None]])[0][0]
    publisher = item.get("publisher", "")
    url = item.get("URL", "")

    return {
        "title": title,
        "year": year,
        "DOI": doi,
        "pdf_link": pdf_data.get("pdf_link"),
        "publisher": publisher,
        "authors": authors,
        "source_url": url,
        "oa_status": pdf_data.get("oa_status")
    }


async def process_crossref_batches(session, keyword, start_year, end_year, total_limit, progress_bar, status_text):
    
    all_papers = []
    cursor = "*"
    batch_no = 0

    while len(all_papers) < total_limit:
        status_text.text(f"📡 Fetching batch {batch_no + 1}...")
        items, next_cursor = await fetch_crossref_batch(session, keyword, start_year, end_year, cursor)
        if not items:
            break

        sem = asyncio.Semaphore(CONCURRENT_LIMIT)

        async def process_item(item):
            async with sem:
                return await process_paper_crossref(session, item)

        results = await asyncio.gather(*[process_item(it) for it in items])
        valid_results = [r for r in results if r]
        all_papers.extend(valid_results)

        batch_no += 1
        progress_bar.progress(min(len(all_papers) / total_limit, 1.0))
        status_text.text(f"✓ Found {len(all_papers)} papers with open-access PDFs")

        if not next_cursor or len(all_papers) >= total_limit:
            break

        cursor = next_cursor

    return all_papers[:total_limit]


async def fetch_all_crossref(keyword, start_year, end_year, progress_bar, status_text):
    
    async with aiohttp.ClientSession() as session:
        results = await process_crossref_batches(session, keyword, start_year, end_year, TOTAL_LIMIT, progress_bar, status_text)
    return results



# STEP 2: PDF PARSING


async def fetch_pdf_content(session, url):
    """Fetch raw PDF bytes with retry logic."""
    for attempt in range(RETRIES):
        try:
            async with session.get(url, timeout=20) as resp:
                if resp.status != 200:
                    continue
                ctype = resp.headers.get("content-type", "").lower()
                if not ("pdf" in ctype or "octet-stream" in ctype):
                    continue
                return await resp.read()
        except asyncio.TimeoutError:
            await asyncio.sleep(1)
        except Exception:
            await asyncio.sleep(1)
    return None


def extract_text_from_pdf_bytes(pdf_bytes):
    
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            text = ""
            for page in doc:
                text += page.get_text("text") + "\n"
            return text.strip()
    except Exception:
        return None


async def process_paper_pdf(session, paper, sem):
    
    async with sem:
        pdf_url = paper.get("pdf_link") or paper.get("url")
        if not pdf_url:
            return None

        pdf_bytes = await fetch_pdf_content(session, pdf_url)
        if not pdf_bytes:
            return None

        text = extract_text_from_pdf_bytes(pdf_bytes)
        if text and len(text) > 500:
            paper["parsed_text"] = text[:50000]
            return paper
        return None


async def process_all_papers(papers, progress_bar, status_text):
    
    sem = asyncio.Semaphore(SEM_LIMIT)
    results = []
    total = len(papers)

    async with aiohttp.ClientSession() as session:
        tasks = []
        for paper in papers:
            tasks.append(process_paper_pdf(session, paper, sem))

        for i, result in enumerate(asyncio.as_completed(tasks)):
            res = await result
            if res:
                results.append(res)
            progress_bar.progress((i + 1) / total)
            status_text.text(f"⚡ Parsed {len(results)}/{i+1} PDFs successfully")

    return results


# STEP 3: TEXT STRUCTURING


def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9.,;:?!()\-\'" ]', '', text)
    return text.strip()


def split_sections(text):
    lower = text.lower()
    intro_idx = lower.find("introduction")
    concl_idx = lower.find("conclusion")
    ref_idx = lower.find("references")

    if intro_idx == -1: intro_idx = 0
    if concl_idx == -1: concl_idx = int(len(text) * 0.8)
    if ref_idx == -1: ref_idx = len(text)

    intro = text[intro_idx:concl_idx].strip()
    conclusion = text[concl_idx:ref_idx].strip()
    body = text[concl_idx:ref_idx].strip()

    return intro, body, conclusion


def extract_keywords(text, top_n=10):
    words = word_tokenize(text.lower())
    stop_words = set(stopwords.words("english"))
    words = [w for w in words if w.isalpha() and w not in stop_words]
    freq = Counter(words)
    return [w for w, _ in freq.most_common(top_n)]


def build_structured_json(papers, progress_bar, status_text):
    structured = []
    total = len(papers)

    for i, paper in enumerate(papers):
        text = paper.get("parsed_text") or ""
        if not text or len(text) < 500:
            continue

        clean = clean_text(text)
        intro, body, conclusion = split_sections(clean)
        key_terms = extract_keywords(clean)

        structured.append({
            "title": paper.get("title"),
            "year": paper.get("year"),
            "DOI": paper.get("DOI"),
            "pdf_url": paper.get("pdf_link"),
            "publisher": paper.get("publisher"),
            "authors": paper.get("authors"),
            "source_url": paper.get("source_url"),
            "oa_status": paper.get("oa_status", "open-access"),
            "simple_text_cleaned_up": clean,
            "introduction": intro,
            "body": body,
            "conclusion": conclusion,
            "key_terms_related_to_it": key_terms
        })

        progress_bar.progress((i + 1) / total)
        status_text.text(f"🧩 Structured {len(structured)}/{i+1} papers")

    return structured


# STREAMLIT UI


def main():
    st.set_page_config(
        page_title="Research Paper Pipeline",
        page_icon="🔬",
        layout="wide"
    )

    st.title("Research Paper Acquisition Pipeline")
    st.markdown("Fetch, Parse, and Structure Academic Papers from Crossref + Unpaywall")

    # Sidebar inputs
    with st.sidebar:
        st.header("⚙️ Configuration")
        keyword = st.text_input("🔍 Search Keyword", placeholder="e.g., machine learning")
        
        col1, col2 = st.columns(2)
        with col1:
            start_year = st.selectbox("📅 Start Year", range(2025, 1899, -1), index=5)
        with col2:
            end_year = st.selectbox("📅 End Year", range(2025, 1899, -1), index=0)
        
        st.markdown("---")
        run_button = st.button("🚀 Start Pipeline", type="primary", use_container_width=True)

    # Main content area
    if run_button:
        if not keyword:
            st.error("Please enter a keyword")
            return

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Initialize session state for results
        if 'pipeline_results' not in st.session_state:
            st.session_state.pipeline_results = None

        # Stage 1: Fetch papers
        st.header("📚 Stage 1: Fetching Papers from Crossref + Unpaywall")
        progress_bar_1 = st.progress(0)
        status_text_1 = st.empty()
        
        with st.spinner("Fetching papers..."):
            crossref_data = asyncio.run(fetch_all_crossref(keyword, start_year, end_year, progress_bar_1, status_text_1))
        
        step1_file = f"{OUTPUT_DIR}/step1_crossref_{keyword}_{start_year}_{end_year}_{ts}.json"
        with open(step1_file, "w", encoding="utf-8") as f:
            json.dump(crossref_data, f, ensure_ascii=False, indent=2)
        
        st.success(f"✅ Stage 1 Complete: {len(crossref_data)} papers found with PDF links")
        
        # Stage 2: Parse PDFs
        st.header("⚡ Stage 2: Parsing PDFs")
        progress_bar_2 = st.progress(0)
        status_text_2 = st.empty()
        
        with st.spinner("Downloading and parsing PDFs..."):
            parsed_data = asyncio.run(process_all_papers(crossref_data, progress_bar_2, status_text_2))
        
        step2_file = f"{OUTPUT_DIR}/step2_parsed_{keyword}_{start_year}_{end_year}_{ts}.json"
        with open(step2_file, "w", encoding="utf-8") as f:
            json.dump(parsed_data, f, ensure_ascii=False, indent=2)
        
        st.success(f"✅ Stage 2 Complete: {len(parsed_data)} PDFs parsed successfully")
        
        # Stage 3: Structure data
        st.header("🧩 Stage 3: Structuring and Cleaning Text")
        progress_bar_3 = st.progress(0)
        status_text_3 = st.empty()
        
        with st.spinner("Structuring data..."):
            structured_data = build_structured_json(parsed_data, progress_bar_3, status_text_3)
        
        step3_file = f"{OUTPUT_DIR}/step3_final_{keyword}_{start_year}_{end_year}_{ts}.json"
        with open(step3_file, "w", encoding="utf-8") as f:
            json.dump(structured_data, f, ensure_ascii=False, indent=2)
        
        st.success(f"✅ Stage 3 Complete: {len(structured_data)} papers structured")
        
        # Store results in session state
        st.session_state.pipeline_results = {
            'data': structured_data,
            'file': step3_file,
            'stats': {
                'fetched': len(crossref_data),
                'parsed': len(parsed_data),
                'structured': len(structured_data)
            }
        }

    # Display results if available
    if st.session_state.get('pipeline_results'):
        results = st.session_state.pipeline_results
        
        st.header("📊 Pipeline Results")
        
        # Statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Papers Fetched", results['stats']['fetched'])
        with col2:
            st.metric("PDFs Parsed", results['stats']['parsed'])
        with col3:
            st.metric("Final Structured", results['stats']['structured'])
        
        st.markdown("---")
        
        # Download button
        json_str = json.dumps(results['data'], ensure_ascii=False, indent=2)
        st.download_button(
            label="💾 Download Final JSON",
            data=json_str,
            file_name=f"research_papers_{datetime.now().strftime('%Y%m%d')}.json",
            mime="application/json",
            type="primary"
        )
        
        # Preview
        st.subheader("📄 Preview (First 3 Papers)")
        preview_data = results['data'][:3]
        st.json(preview_data)
        
        # Full data in expander
        with st.expander("🔍 View All Papers"):
            st.json(results['data'])


if __name__ == "__main__":
    main()