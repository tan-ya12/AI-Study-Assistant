def create_chunks(pages, chunk_size=1000, overlap=200):
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        text = page["text"]
        page_number = page["page_number"]

        for start in range(0, len(text), step):
            chunk_text = text[start:start + chunk_size]
            if not chunk_text.strip():
                continue

            chunks.append({
                "text": chunk_text,
                "page_number": page_number,
            })

            if start + chunk_size >= len(text):
                break

    return chunks
