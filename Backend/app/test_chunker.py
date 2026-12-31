from chunker import create_chunks


def test_chunks_respect_size_and_overlap():
    text = "".join(str(index % 10) for index in range(2200))

    chunks = create_chunks([{"text": text, "page_number": 1}])

    assert all(len(chunk["text"]) <= 1000 for chunk in chunks)
    assert all(
        first["text"][-200:] == second["text"][:200]
        for first, second in zip(chunks, chunks[1:])
    )
    assert "".join(
        chunk["text"] if index == 0 else chunk["text"][200:]
        for index, chunk in enumerate(chunks)
    ) == text


def test_chunks_pages_independently():
    chunks = create_chunks([
        {"text": "A" * 1100, "page_number": 1},
        {"text": "B" * 1100, "page_number": 2},
    ])

    assert [chunk["page_number"] for chunk in chunks] == [1, 1, 2, 2]
    assert chunks[0]["text"][-200:] != chunks[2]["text"][:200]
