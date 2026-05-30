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

## Datasets

No external datasets need to be downloaded. The 14 sticky-fact traps used by Guardian v1.0 and the 46/47-trap set used by Guardian v2.x are defined inline in the scripts of each subfolder.
