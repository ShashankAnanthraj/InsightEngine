"""Text processing utilities for document cleaning and chunking."""
import re


def clean_text(text: str) -> str:
    """Normalize text: strip HTML, fix whitespace, remove control chars."""
    if not text:
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    text = re.sub(r'`([^`]+)`', r'\1', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def semantic_chunk(text: str, title: str = "", chunk_size: int = 512, overlap: int = 64) -> list:
    """Split document into semantic chunks."""
    if not text:
        return []
    
    chunks = []
    sections = re.split(r'\n(?=\w)', text)
    current_header = title or "Introduction"
    current_chunk = ""
    chunk_idx = 0
    
    for section in sections:
        header_match = re.match(r'^([A-Z][^\n]{3,50})\n', section)
        if header_match:
            current_header = header_match.group(1).strip()
        
        if len(current_chunk.split()) + len(section.split()) <= chunk_size:
            current_chunk += " " + section
        else:
            if current_chunk.strip():
                chunks.append({
                    "chunk_index": chunk_idx,
                    "chunk_text": current_chunk.strip()[:2000],
                    "section_header": current_header,
                    "chunk_length": len(current_chunk.strip()),
                })
                chunk_idx += 1
            overlap_words = current_chunk.split()[-overlap:]
            current_chunk = " ".join(overlap_words) + " " + section
    
    if current_chunk.strip():
        chunks.append({
            "chunk_index": chunk_idx,
            "chunk_text": current_chunk.strip()[:2000],
            "section_header": current_header,
            "chunk_length": len(current_chunk.strip()),
        })
    
    return chunks or [{"chunk_index": 0, "chunk_text": text[:2000], "section_header": title, "chunk_length": len(text[:2000])}]


def classify_doc_type(title: str) -> str:
    """Classify document type from title."""
    if not title:
        return "unknown"
    t = title.lower()
    if any(w in t for w in ["runbook", "troubleshoot", "incident"]):
        return "runbook"
    elif any(w in t for w in ["architecture", "adr", "design"]):
        return "architecture"
    elif any(w in t for w in ["api", "endpoint", "rest"]):
        return "api_docs"
    elif any(w in t for w in ["onboarding", "guide"]):
        return "onboarding"
    elif any(w in t for w in ["pipeline", "ingestion", "etl"]):
        return "pipeline_docs"
    return "general"
