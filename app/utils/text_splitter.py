# app/utils/text_splitter.py
def split_text(text: str, chunk_size: int = 800, overlap: int = 100):
    """
    Very simple deterministic splitter. Adjust for your use-case.
    """
    if not text:
        return []
    text = text.strip()
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap if end < n else end
    return chunks
