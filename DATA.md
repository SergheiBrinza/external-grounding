# Data and Models

## Models (HuggingFace)

* `Qwen/Qwen2.5-3B-Instruct` -- subject model (the one being protected and corrected).
* `Qwen/Qwen2.5-7B-Instruct` -- arbiter (Guardian v1.0), judge (final evaluation), and grounded reader (Guardian v2.x).

Download with the HuggingFace CLI:

```
hf download Qwen/Qwen2.5-3B-Instruct
hf download Qwen/Qwen2.5-7B-Instruct
```

## External knowledge source

* Wikipedia API: live `en.wikipedia.org` via REST (`/api/rest_v1/page/summary/...`) and the action API (`/w/api.php`).
* No login or API key required.
* A polite `User-Agent` header is expected by Wikipedia; the scripts set one.
* We sleep ~0.3 s between requests to stay well under rate limits.

## Cached Wikipedia text -- CC BY-SA 4.0, not MIT

Four committed files under `exp3-guardian-v2-wikipedia/` hold verbatim extracts
of English Wikipedia articles, cached so that a Guardian v2.x run is
reproducible without re-querying the live API:

| File | Written by | Contents |
|---|---|---|
| `wiki_passages.json` | `wiki_retrieve.py` | topic passages for Guardian v2.0, with the source article titles in the `titles` field |
| `wiki_evidence2.json` | `wiki_retrieve2.py` | per-candidate evidence for Guardian v2.1 |
| `wiki_chunks22.json` | `wiki_retrieve22.py` | per-candidate article snippets for Guardian v2.2, each carrying its article `title` |
| `wiki_chunks23.json` | `wiki_retrieve23.py` | the same for Guardian v2.3 (13 entries reused from `wiki_chunks22.json`, one re-fetched) |

Text on English Wikipedia is published under **CC BY-SA 4.0**
(<https://creativecommons.org/licenses/by-sa/4.0/>), and these four files carry
that text verbatim. **The MIT licence in `LICENSE` covers our code, our
notebooks, and our result files -- it does not cover these four files.** They
remain CC BY-SA 4.0, attributable to the contributors of the English Wikipedia
articles named in each record; anyone redistributing them, or a derivative of
them, must keep CC BY-SA 4.0 and attribute the source accordingly.

If you would rather not carry that obligation, delete the four files and
regenerate them from the live API by running `wiki_retrieve.py`,
`wiki_retrieve2.py`, `wiki_retrieve22.py`, and `wiki_retrieve23.py` in that
order -- the caches exist for convenience and determinism, not because the
pipeline requires them to be shipped.

## Datasets

No external datasets need to be downloaded. The 14 sticky-fact traps used by Guardian v1.0 and the 46/47-trap set used by Guardian v2.x are defined inline in the scripts of each subfolder.
