# Security

Status: **approved strategy (Phase 0)**. Controls are implemented in the phases listed in
[roadmap.md](roadmap.md) and verified by tests.

The system processes business documents that can contain personal and financial data.
Security is designed in from the first phase, not added at the end.

## Threat model (STRIDE summary)

| Threat | Example | Controls |
|---|---|---|
| **Spoofing** | Stolen credentials or tokens | argon2id hashing, short-lived access tokens, refresh rotation with reuse detection, login rate limiting |
| **Tampering** | Malicious upload, altered field values | Content-based file validation, isolated parsing in the worker, audited corrections |
| **Repudiation** | "I never changed that total" | Append-only `audit_log` for uploads, corrections, deletions and logins |
| **Information disclosure** | Accessing another user's documents; data in logs | `owner_id` scoping in services, 404 for foreign resources, no document content in logs, local LLM |
| **Denial of service** | Huge files, decompression bombs, upload floods | Streaming size limits, page and pixel limits, job timeouts, rate limits |
| **Elevation of privilege** | Normal user reaching admin endpoints | Role checks in dependencies, tests for every admin route |

## Authentication and sessions

- Passwords hashed with **argon2id**; never logged or returned.
- **Access token:** JWT, 15 minutes, held in frontend memory only (not `localStorage`).
- **Refresh token:** random, 7 days, stored server-side as a SHA-256 hash; delivered in an
  `httpOnly`, `Secure`, `SameSite=Strict` cookie; rotated on every use. Reuse of a rotated
  token revokes the whole token family.
- Login: after repeated failures for the same email and client address the API answers `429`
  until the window passes; identical error for unknown email, wrong password and disabled
  account, and the same hashing work in each case so response times match. The failure
  counter lives in the API process; running several API replicas will need a shared store.
- Password hashing runs in a worker thread so slow hashing never blocks other requests.
- Security events (registration, login, failed login, logout, refresh token reuse) are written
  to `audit_log` with the user id and client address only.
- The application refuses to start without a sufficiently long JWT secret.

## Authorization and isolation

- Every service method that reads or writes user data takes the current user and filters by
  `owner_id`; routes cannot bypass it.
- Foreign resources return `404`.
- API tests attempt cross-user access on every document, field, search and Q&A endpoint.
- Admin-only endpoints require `role = admin`.

## File uploads

| Risk | Control |
|---|---|
| Disguised file types | Magic-byte detection; extension ignored |
| Oversized files | Size enforced while streaming (reject above 20 MB) |
| Decompression bombs | Maximum page count before rendering; maximum pixels per page |
| Malicious PDFs | Parsed only in the worker with time and memory limits |
| Path traversal | Files stored under random keys; original names only displayed, after sanitising |
| Content sniffing on download | `Content-Disposition: attachment`, `X-Content-Type-Options: nosniff` |

Implementation notes:

- Size is checked twice: the request is refused from its `Content-Length` before reading,
  and the stream is cut off at the limit when there is no length (chunked uploads). Other
  endpoints accept at most 1 MB.
- At upload only headers and metadata are read (page count with pdfium, image header and
  structure with Pillow), in a worker thread. Rendering pages happens in the worker.
- A failed upload never leaves files behind: the temporary file and any stored copy are
  removed if validation or the database write fails.

## Data protection

- Logs contain IDs, counts, durations and error codes — never document text or field values.
- Job errors are sanitised before storage.
- Retention: soft-deleted documents are purged (database rows and files) after a configurable
  period; deleting an account removes all its data.
- At rest (development): rely on OS disk encryption (e.g. BitLocker) where available.
- In transit (deployment): TLS terminated by a reverse proxy (Caddy).

## Injection

- SQL: SQLAlchemy with bound parameters only; no string-built SQL. Search input uses
  `websearch_to_tsquery`.
- Output: the frontend renders text, never raw HTML from documents or the LLM.

## LLM-specific controls

- **Prompt injection:** document text is placed in the prompt as delimited data with
  instructions to ignore commands inside it. The LLM has no tools and cannot take actions.
- **Citation integrity:** citations in answers are checked against retrieved chunk IDs;
  unknown citations are dropped.
- **Extraction:** LLM-proposed field values pass the same validation rules as any other value.
- **Privacy:** the LLM runs locally; document content is not sent to third parties.

## Secrets and configuration

- Secrets only in environment variables; `.env` is git-ignored; `.env.example` documents every
  variable without values.
- Secret scanning (gitleaks) in pre-commit and CI.
- Different secrets per environment.

## Supply chain and runtime

- Locked dependencies (`uv.lock`, `package-lock.json`).
- `pip-audit`, `npm audit` and Dependabot alerts.
- Container images: slim base, non-root user, no secrets baked in.
- Browser: CORS allowlist; security headers including a Content Security Policy.

## Verification

Security controls are covered by automated tests (see [testing.md](testing.md)): token
rotation and reuse, cross-user access, upload rejection cases, rate limits, and log redaction.
