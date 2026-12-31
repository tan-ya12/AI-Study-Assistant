# RAG Evaluation Test Set

`testset.json` contains example questions for evaluating retrieval and answer
quality. Add each new question as an object with these fields:

- `id`: a unique integer within the test set.
- `question`: the question to send to the study assistant.
- `type`: `factual` for questions answered by the PDFs, or `off_topic` for
  questions whose answers are not in the study material.
- `expected_doc`: the exact PDF filename for factual questions; use `null` for
  off-topic questions.
- `expected_pages`: the one-based PDF page numbers that contain the answer;
  use an empty list for off-topic questions.
- `reference_answer`: a concise answer supported by the expected pages. For an
  off-topic question, use exactly `NOT_FOUND`.

Keep the file valid JSON: use double quotes, commas between entries, and no
trailing comma after the final entry. When adding factual entries, verify the
document name, page numbers, and answer against the PDF before saving.
