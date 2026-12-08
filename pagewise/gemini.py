"""Gemini calls: one live request with retries, and the Batch API (half price) with a resumable state file.

Only the standard library is used. The key is read from the GEMINI_API_KEY environment variable or a file you name;
it is never written to the state file.

    from pagewise import gemini
    r = gemini.ask("gemini-3.8-flash", [gemini.image_part(png_bytes), {"text": "..."}], ledger=L)

    jobs = gemini.Batch("state.json", model="gemini-4-carbon")
    jobs.submit({"page-12|0": request, ...})      # uploads JSONL, starts one job per chunk, records it in state.json
    for key, result, usage in jobs.collect():      # safe to re-run: finished jobs are skipped
        ...
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, Iterator

API = "https://generativelanguage.googleapis.com"
DONE_STATES = ("SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED")


class CreditExhausted(RuntimeError):
    """HTTP 402: prepaid credit is used up. Stop, top up, re-run (everything is resumable)."""


def api_key(path: str | None = None) -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    if path and Path(path).exists():
        return Path(path).read_text().strip()
    raise RuntimeError("set GEMINI_API_KEY (or pass a key file)")


def image_part(data: bytes, mime: str = "image/jpeg") -> dict:
    return {"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}}


def generation_config(json_out: bool = True, thinking: str | None = "low") -> dict:
    gc: dict = {"temperature": 0.0}
    if json_out:
        gc["responseMimeType"] = "application/json"
    if thinking:
        gc["thinkingConfig"] = {"thinkingLevel": thinking}
    return gc


def request(parts: list[dict], **gc) -> dict:
    return {"contents": [{"parts": parts}], "generationConfig": generation_config(**gc)}


def parse_json(text: str):
    """Model text -> JSON, tolerating ```json fences. None if it is not JSON."""
    try:
        return json.loads(re.sub(r"^```(?:json)?|```$", "", (text or "").strip()))
    except (ValueError, TypeError):
        return None


def response_text(resp: dict) -> str:
    parts = ((resp.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    return " ".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


def _http(method: str, url: str, data=None, headers: dict | None = None, timeout: int = 600):
    if isinstance(data, (dict, list)):
        data = json.dumps(data).encode()
        headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    r = urllib.request.urlopen(req, timeout=timeout)
    return r, r.read()


def ask(model: str, parts: list[dict], *, ledger=None, key: str | None = None, tries: int = 5, **gc):
    """One live call. Returns parsed JSON (or text if json_out=False). Retries 429/5xx with backoff; raises on 402."""
    k = key or api_key()
    url = f"{API}/v1beta/models/{model}:generateContent?key={k}"
    body = request(parts, **gc)
    last = ""
    for attempt in range(tries):
        try:
            _, raw = _http("POST", url, body)
            resp = json.loads(raw)
            if ledger is not None:
                ledger.add(model, resp.get("usageMetadata"))
            txt = response_text(resp)
            return parse_json(txt) if gc.get("json_out", True) else txt
        except urllib.error.HTTPError as e:
            last = f"{e.code} {e.read().decode(errors='replace')[:300]}"
            if e.code == 402:
                raise CreditExhausted(last) from e
            if e.code in (429, 500, 503):
                time.sleep(15 * (attempt + 1))
                continue
            break
        except (OSError, ValueError) as e:
            last = str(e)
            time.sleep(5)
    raise RuntimeError(f"gemini failed after {tries} tries: {last}")


def _find(o, name):
    """first value of a key anywhere in a nested response (the batch operation's shape has changed between API versions)"""
    if isinstance(o, dict):
        if name in o:
            return o[name]
        for v in o.values():
            r = _find(v, name)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = _find(v, name)
            if r is not None:
                return r
    return None


class Batch:
    """Gemini Batch API with a state file, so submit and collect can be run (and re-run) at any time.

    state.json = {"model": ..., "jobs": [{"job": "batches/...", "keys": [...], "done": false}], "tokens": [in, out]}
    Keys already queued are never submitted twice; finished jobs are never downloaded twice.
    """

    def __init__(self, state: str | Path, model: str, key: str | None = None):
        self.path = Path(state)
        self.model = model
        self.key = key
        self.st = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"model": model, "jobs": [], "tokens": [0, 0]}

    def _save(self):
        self.path.write_text(json.dumps(self.st, indent=1), encoding="utf-8")

    @property
    def queued(self) -> set[str]:
        return {k for j in self.st["jobs"] for k in j["keys"]}

    def submit(self, requests: dict[str, dict], per_job: int = 150, name: str = "pagewise") -> list[str]:
        """requests = {key: request body (see request())}. One uploaded JSONL file + one batch job per chunk."""
        k = self.key or api_key()
        todo = [x for x in requests if x not in self.queued]
        started = []
        for i in range(0, len(todo), per_job):
            chunk = todo[i:i + per_job]
            data = ("\n".join(json.dumps({"key": x, "request": requests[x]}, ensure_ascii=False) for x in chunk) + "\n").encode()
            r, _ = _http("POST", f"{API}/upload/v1beta/files?key={k}", {"file": {"display_name": f"{name}_{i}.jsonl"}},
                         headers={"X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                                  "X-Goog-Upload-Header-Content-Length": str(len(data)),
                                  "X-Goog-Upload-Header-Content-Type": "application/jsonl"})
            up = r.headers.get("x-goog-upload-url")
            _, body = _http("POST", up, data, headers={"Content-Length": str(len(data)), "X-Goog-Upload-Offset": "0",
                                                        "X-Goog-Upload-Command": "upload, finalize"})
            fname = json.loads(body)["file"]["name"]
            _, body = _http("POST", f"{API}/v1beta/models/{self.model}:batchGenerateContent?key={k}",
                            {"batch": {"display_name": f"{name}-{i}", "input_config": {"file_name": fname}}})
            job = json.loads(body).get("name")
            self.st["jobs"].append({"job": job, "keys": chunk, "done": False})
            self._save()                                   # recorded before the next upload: a crash never loses a paid job
            started.append(job)
        return started

    def status(self) -> list[tuple[str, str]]:
        k = self.key or api_key()
        out = []
        for jb in self.st["jobs"]:
            if jb.get("done"):
                out.append((jb["job"], "collected"))
                continue
            _, body = _http("GET", f"{API}/v1beta/{jb['job']}?key={k}")
            out.append((jb["job"], str(_find(json.loads(body), "state") or "?")))
        return out

    def collect(self) -> Iterator[tuple[str, object, dict]]:
        """Yield (key, parsed JSON or None, usage) for every finished, not yet collected job."""
        k = self.key or api_key()
        for jb in self.st["jobs"]:
            if jb.get("done"):
                continue
            _, body = _http("GET", f"{API}/v1beta/{jb['job']}?key={k}")
            op = json.loads(body)
            state = str(_find(op, "state") or "")
            if not op.get("done") and not any(s in state for s in DONE_STATES):
                continue
            rf = _find(op, "responsesFile")
            if not rf:
                jb["done"] = "failed"
                self._save()
                continue
            _, data = _http("GET", f"{API}/download/v1beta/{rf}:download?alt=media&key={k}")
            for line in data.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                x = json.loads(line)
                resp = x.get("response") or {}
                u = resp.get("usageMetadata", {})
                self.st["tokens"][0] += u.get("promptTokenCount", 0)
                self.st["tokens"][1] += u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
                yield x["key"], parse_json(response_text(resp)), u
            jb["done"] = True
            self._save()

    def finished(self) -> bool:
        return all(j.get("done") for j in self.st["jobs"])

    def missing(self, keys: Iterable[str]) -> list[str]:
        """keys never queued: re-submit them after a failed job"""
        q = self.queued
        return [x for x in keys if x not in q]
