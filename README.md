# AskData clean room

This is the code that runs inside a Tinfoil Container, a confidential virtual machine on AMD SEV-SNP hardware, for the Ask (TEE) tab and the Private search page of AskData. In Ask (TEE), a buyer asks questions about a dataset they cannot see, and a seller agent answers them by measuring the seller's data. The platform that starts the enclave and the cloud host cannot read the enclave's memory or the request bodies sent to it. Everything in this repository is public so both sides can check what the enclave does.

## Who sees what

| Party | Gives the enclave | Can see |
| --- | --- | --- |
| Seller | A read-only database credential, after checking the enclave's hardware measurement | The queries the agent sends to its database |
| Buyer | Questions and, for a comparison, a fingerprint of each prompt and a sample of up to 1,000 rows | Answers, counts, estimates, preview rows and query results, up to 200 rows a query |
| Platform | Starts and stops the enclave | No request bodies: buyers and the seller send them straight to the enclave, encrypted to its key. The platform serves the demo page's code, and it can ask questions like any buyer. |
| Tinfoil | Hardware and the hosting of `gpt-oss-120b` | No enclave memory, which the CPU encrypts. Prompts for `gpt-oss-120b` go only to an enclave that runs a signed release of Tinfoil's public router, `tinfoilsh/confidential-model-router`, so Tinfoil could read them only by publishing a release that does. Request sizes and timing are visible to the host. |
| Anthropic and OpenAI, and the gateway in front of them | The closed models, when a buyer picks one | That buyer's questions and everything the agent's tools return. In Ask (TEE) that includes preview rows and query results. In Private search it never includes a row. |

The seller's credential never touches the platform. The seller's client verifies the enclave's attestation, checks that its launch measurement equals the one the seller audited, and only then sends the credential, encrypted to a key that exists only inside the enclave. The credential lives in enclave memory and is gone after a restart.

## What runs here

```
src/
  main.ts           the server: routes, limits and replies
  models.ts         the models, and this enclave's check of the enclave behind gpt-oss-120b
  text.ts           how an answer should read, and what is taken out of it on its way to the page
  helpers.ts        refusing, sharing, taking turns
  ask/              Ask (TEE)
    seller.ts       the seller's database and the one connection to it
    embedder.ts     EmbeddingGemma on the enclave's CPU
    tools.ts        what the agent can measure and show
    estimate.ts     counts by sampling and labeling
    compare.ts      a buyer's dataset against the seller's
    answer.ts       one question, answered in a stream
  search/           Private search
    room.ts         who may send what, and the operations
    catalog.ts      finding datasets by words
    rows.ts         overlap, repeats and the release rule
    quality.ts      random rows, figures and labels
    classifier.ts   DCLM's quality classifier
    agent.ts        the agent, which follows SKILL.md
    policy.json     the site and the sellers it trusts
```

- `src/main.ts` serves seven routes. `GET /health` stays inside the enclave; the shim exposes only `/api/*`.
  - `POST /api/status` reports whether the seller has connected, which models the agent can use, and what the enclave verified about the enclave of `gpt-oss-120b`.
  - `POST /api/seller/connect` takes the seller's token and credential.
  - `POST /api/ask` streams an answer from the agent.
  - `POST /api/compare` compares a buyer's dataset with the seller's.
  - `POST /api/room` answers buyers in Private search, and `POST /api/provision` takes its sellers' rows.
- `src/models.ts` lists the models a buyer can pick for the agent, in both features. The default, `gpt-oss-120b`, runs in Tinfoil's inference enclave, and this enclave verifies that one before it sends a prompt. The others are closed models from Anthropic and OpenAI, called through one gateway over ordinary TLS. Their providers are trusted rather than attested, and both pages say so. They are on offer only when the `MODEL_GATEWAY_KEY` secret is set. A new model is one line in that file and a release.
- The agent's tools measure the data with read-only SQL, search preview rows, and estimate semantic counts with a labeling model that reads a stratified sample. The labeler is always `gpt-oss-120b`, whichever model writes the answer.
- Ask (TEE)'s queries and buyer rows are embedded on the enclave's CPU with `onnx-community/embeddinggemma-2-ONNX` at q8, the model the seller's stored vectors came from, in a worker thread so that answers keep streaming while a comparison runs. The weights are pinned to one commit and checked byte for byte when the image is built.

## Hardening

- The entrypoint starts node with an empty environment plus the two model keys it needs, so per-instance variables the measurement does not cover, such as `NODE_OPTIONS`, cannot change the program. The health check runs the same way.
- Outbound traffic is limited to Tinfoil's inference host, the closed models' gateway and the seller's database pooler. The database certificate is checked against Supabase's root, which ships in `certs/`.
- The seller token's hash and every limit are constants in the code, measured with the image. The allowed browser origins and paths are in `tinfoil-config.yml`, which is measured too.
- The agent's SQL runs read only as `askdata_room_reader`, which reads this dataset's `data` table and nothing else, with a 15 second timeout. A query that calls `set_config` or a function that runs a query string is refused, because either could undo those limits from inside one SELECT.
- HTTP errors leave the enclave as fixed codes. A SQL syntax or name error, SQLSTATE class 42, returns its first line to the agent so it can fix the query; other database errors are withheld because they can quote row values. Logs never contain rows, questions or credentials.
- Each release records build provenance, so the image digest in the measured config traces back to a commit in this repository.

## Private search

`src/search/` is a second room in the same enclave, ported from Brickroad's private search and trimmed to the six operations its page uses. A buyer describes the data they need, an agent searches a catalog of sellers, and the buyer can then compare one column of their own sample with a seller's approved rows, or check the quality of either. It runs in the same Node process as Ask (TEE), so the two share the models, their keys and spending caps, a restart and the release measurement, but none of the seller's database state.

- **Catalog grant.** The AskData server signs each session's catalog with Ed25519: the listings' ids, titles, suppliers and descriptions, the site's origin, the time and a one-use id. The room checks the signature against the issuer key in `src/search/policy.json`, accepts a grant within 60 seconds of signing, and gives the browser a session token that lasts 10 minutes or 120 requests. At 48 sessions the room drops the oldest, whose page then asks for a fresh grant.
- **Seller snapshots.** Each seller signs the rows they approve for one dataset, with a key that `policy.json` binds to that dataset, and posts them to `POST /api/provision` after checking the enclave the same way the seller of Ask (TEE) does. A snapshot can list up to 200 rows in `reviewIndices` that a buyer may read and have reviewed. The rest only ever count. A newer snapshot replaces the older one, an empty one revokes it, and every snapshot expires after an hour and is gone after a restart. In the demo the AskData server plays the six sellers with public Stanford Alpaca rows.
- **What leaves.** `search_catalog`, `read_dataset`, `count_rows`, `compare_sample` and `submit_answer` are the agent's only tools, defined by `src/search/SKILL.md`, which the room reads at boot so it is measured too. A count leaves only when at least five distinct rows stand behind it and five others do not. Rows in `reviewIndices` do not count toward either five, because a buyer can read them and subtract them. A seller who lists every row has nothing left to withhold. The rule judges one answer at a time and is not differential privacy: a buyer who already holds five rows that match hidden ones can compare two files that differ by one row, and the difference tells whether the seller has it. A snapshot that changes one row gives that row away as well: the figures before and after tell whether it is a repeat and how the classifier labels it. Overlap is exact after normalizing case, spacing and Unicode, or near at 75% Jaccard similarity on character trigrams. 128 MinHash values in 32 bands propose the candidates, and each one is then checked on its full trigram sets. The room checks every number in an answer against the tool results the answer cites. The agent's model sees only listings, the question, the last four turns and released counts. A seller's row leaves only through a quality check, and only if the seller listed it in `reviewIndices`.
- **Quality checks.** `quality` draws up to 100 random rows from a seller's preview rows or from the buyer's own column, and measures the whole column: distinct values, exact and near repeats, and how many values a classifier labels high quality. A seller's figures follow the rule of five, and the buyer's own are exact. `review` sends up to 12 of those rows to `gpt-oss-120b`, whichever model the buyer picked for the agent, and returns a grade, a category and a code language for each row with a sentence on why. The classifier is DataComp-LM's `mlfoundations/fasttext-oh-eli5` (MIT license) at a pinned revision. The image build reduces its 2.4 GB to a 27 MB table in `scripts/fetch-models.ts`.
- **Changing it.** `policy.json` holds the site's origin, the catalog key and the sellers' public keys. A new seller, a new key or a new origin needs a release, because the image measures the file. The image build refuses a malformed policy or SKILL.
