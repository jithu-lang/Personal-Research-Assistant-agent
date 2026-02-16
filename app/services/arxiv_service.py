# app/services/arxiv_service.py
import arxiv
import time
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

def fetch_papers(query: str, max_results: int = 10, sleep_between: float = 1.0) -> List[Dict]:
    """
    Robust wrapper around arxiv.Search with retry/backoff and simple rate-handling.
    Returns list of dicts: {title, summary, pdf_url, published}
    """
    attempt = 0
    max_attempts = 4
    wait = 1.0

    while attempt < max_attempts:
        try:
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.SubmittedDate
            )
            results = []
            for result in search.results():
                results.append({
                    "title": result.title,
                    "summary": (result.summary or "").strip(),
                    "pdf_url": result.pdf_url,
                    "published": result.published
                })
            # gentle rate limiting
            time.sleep(sleep_between)
            return results
        except arxiv.HTTPError as e:
            # 429/503 etc. exponential backoff
            attempt += 1
            logger.warning("arXiv HTTPError attempt %d/%d: %s", attempt, max_attempts, str(e))
            time.sleep(wait)
            wait *= 2
        except Exception as e:
            logger.exception("Unexpected arXiv error: %s", e)
            # return empty so caller can gracefully handle
            return []
    # all attempts failed
    return []
