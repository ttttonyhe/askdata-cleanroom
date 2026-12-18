# AskData clean room

This is the code that runs inside a Tinfoil Container, a confidential virtual machine on AMD SEV-SNP hardware, for the Ask (TEE) tab and the Private search page of AskData. In Ask (TEE), a buyer asks questions about a dataset they cannot see, and a seller agent answers them by measuring the seller's data. The platform that starts the enclave and the cloud host cannot read the enclave's memory or the request bodies sent to it. Everything in this repository is public so both sides can check what the enclave does.

## Who sees what

| Party | Gives the enclave | Can see |
| --- | --- | --- |
| Seller | A read-only database credential, after checking the enclave's hardware measurement | The queries the agent sends to its database |
| Buyer | Questions and, for a comparison, a fingerprint of each prompt and a sample of up to 1,000 rows | Answers, counts, estimates, preview rows and query results, up to 200 rows a query |
| Platform | Starts and stops the enclave | No request bodies: buyers and the seller send them straight to the enclave, encrypted to its key. The platform serves the demo page's code, and it can ask questions like any buyer. |
| Tinfoil | Hardware and model hosting | No enclave memory, which the CPU encrypts. Model prompts go only to an enclave that runs a signed release of Tinfoil's public router, `tinfoilsh/confidential-model-router`, so Tinfoil could read them only by publishing a release that does. Request sizes and timing are visible to the host. |

The seller's credential never touches the platform. The seller's client verifies the enclave's attestation, checks that its launch measurement equals the one the seller audited, and only then sends the credential, encrypted to a key that exists only inside the enclave. The credential lives in enclave memory and is gone after a restart.

## What runs here

- `src/main.ts` serves seven routes. `GET /health` stays inside the enclave; the shim exposes only `/api/*`.
  - `POST /api/status` reports whether the seller has connected and what the enclave verified about the model's enclave.
  - `POST /api/seller/connect` takes the seller's token and credential.
  - `POST /api/ask` streams an answer from the agent.
  - `POST /api/compare` compares a buyer's dataset with the seller's.
  - `POST /api/room` and `POST /api/provision` belong to Private search, handed to `private-search/http.mjs`.
- The agent is `gpt-oss-120b` through Tinfoil's private inference. Its tools measure the data with read-only SQL, search preview rows, and estimate semantic counts with a labeling model that reads a stratified sample.
- Queries and buyer rows are embedded on the enclave's CPU with `onnx-community/embeddinggemma-2-ONNX` at q8, the model the seller's stored vectors came from, in a worker thread so that answers keep streaming while a comparison runs. The weights are pinned to one commit and checked byte for byte when the image is built.

## Hardening

- The entrypoint starts node with an empty environment plus the one secret it needs, so per-instance variables the measurement does not cover, such as `NODE_OPTIONS`, cannot change the program. The health check runs the same way.
- Outbound traffic is limited to Tinfoil's attestation and inference hosts and the seller's database pooler. The database certificate is checked against Supabase's root, which ships in `certs/`.
- The seller token's hash and every limit are constants in `src/settings.ts`, measured with the image. The allowed browser origins and paths are in `tinfoil-config.yml`, which is measured too.
- The agent's SQL runs read only as `askdata_room_reader`, which reads this dataset's `data` table and nothing else, with a 15 second timeout. A query that calls `set_config` or a function that runs a query string is refused, because either could undo those limits from inside one SELECT.
- HTTP errors leave the enclave as fixed codes. A SQL syntax or name error, SQLSTATE class 42, returns its first line to the agent so it can fix the query; other database errors are withheld because they can quote row values. Logs never contain rows, questions or credentials.
- Each release records build provenance, so the image digest in the measured config traces back to a commit in this repository.

## Private search

`private-search/` runs a second room in the same enclave, ported from Brickroad's private search and trimmed to the four operations its page uses. A buyer describes the data they need, an agent searches a catalog of sellers, and the buyer can then compare one column of their own sample with a seller's approved rows. It runs in the same Node process as Ask (TEE), so the two share the inference key, its spending cap, a restart and the release measurement, but none of the seller's database state.

- **Catalog grant.** The AskData server signs each session's catalog with Ed25519: the listings' ids, titles, suppliers and descriptions, the site's origin, the time and a one-use id. The room checks the signature against the issuer key in `private-search/policy.json`, accepts a grant within 60 seconds of signing, and gives the browser a session token that lasts 10 minutes or 120 requests. At 48 sessions the room drops the oldest, whose page then asks for a fresh grant.
- **Seller snapshots.** Each seller signs the rows they approve for one dataset, with a key that `policy.json` binds to that dataset, and posts them to `POST /api/provision` after checking the enclave the same way the seller of Ask (TEE) does. A newer snapshot replaces the older one, an empty one revokes it, and every snapshot expires after an hour and is gone after a restart. In the demo the AskData server plays the six sellers with public Stanford Alpaca rows.
- **What leaves.** `search_catalog`, `read_dataset`, `count_rows`, `compare_sample` and `submit_answer` are the agent's only tools, defined by `private-search/skills/public-index-search/SKILL.md`, which the room reads at boot so it is measured too. A count leaves only when at least five distinct rows stand behind it and five others do not. Overlap is exact after normalizing case, spacing and Unicode, or near by a 12 of 16 trigram MinHash rule. The room checks every number in an answer against the tool results the answer cites. Rows never leave, and the model sees only listings, the question, the last four turns and released counts.
- **Changing it.** `policy.json` holds the site's origin, the catalog key and the sellers' public keys. A new seller, a new key or a new origin needs a release, because the image measures the file. The image build refuses a malformed policy or SKILL.
