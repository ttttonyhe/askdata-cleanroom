# AskData clean room

This is the code that runs inside a Tinfoil Container, a confidential virtual machine on AMD SEV-SNP hardware, for the Ask (TEE) tab of AskData. A buyer asks questions about a dataset they cannot see, and a seller agent answers them by measuring the seller's data. Neither the platform that runs the enclave nor Tinfoil can read the seller's data, the buyer's questions or the buyer's files. Everything in this repository is public so both sides can check what the enclave does.

## Who sees what

| Party | Gives the enclave | Can see |
| --- | --- | --- |
| Seller | A read-only database credential, after checking the enclave's hardware measurement | The queries the agent sends to its database |
| Buyer | Questions and, for a comparison, their own rows | Answers, counts, estimates and preview rows |
| Platform | Starts and stops the enclave | Nothing that passes through it: request bodies are encrypted to the enclave |
| Tinfoil | Hardware and model hosting | Nothing: memory is encrypted by the CPU, and model prompts are encrypted to the model's own enclave |

The seller's credential never touches the platform. The seller's client verifies the enclave's attestation, checks that its launch measurement equals the one the seller audited, and only then sends the credential, encrypted to a key that exists only inside the enclave. The credential lives in enclave memory and is gone after a restart.

## What runs here

- `src/main.ts` serves five routes. `GET /health` stays inside the enclave; the shim exposes only `/api/*`.
  - `POST /api/status` reports whether the seller has connected and what the enclave verified about the model's enclave.
  - `POST /api/seller/connect` takes the seller's token and credential.
  - `POST /api/ask` streams an answer from the agent.
  - `POST /api/compare` compares a buyer's dataset with the seller's.
- The agent is `gpt-oss-120b` through Tinfoil's private inference. Its tools measure the data with read-only SQL, search preview rows, and estimate semantic counts with a labeling model that reads a stratified sample.
- Queries and buyer rows are embedded on the enclave's CPU with `onnx-community/embeddinggemma-2-ONNX` at q8, the model the seller's stored vectors came from. The weights are pinned to one commit and checked byte for byte when the image is built.

## Hardening

- The entrypoint starts node with an empty environment plus the one secret it needs, so per-instance variables the measurement does not cover, such as `NODE_OPTIONS`, cannot change the program. The health check runs the same way.
- Outbound traffic is limited to Tinfoil's attestation and inference hosts and the seller's database pooler. The database certificate is checked against Supabase's root, which ships in `certs/`.
- The seller token's hash, the allowed browser origins and every limit are constants in `src/settings.ts`, measured with the image.
- Errors leave the enclave as fixed codes only. Logs never contain rows, questions or credentials.
- Each release records build provenance, so the image digest in the measured config traces back to a commit in this repository.

## Verify it yourself

```bash
tinfoil attestation verify -e <enclave-host> -r ttttonyhe/askdata-cleanroom
gh attestation verify oci://ghcr.io/ttttonyhe/askdata-cleanroom@<digest> --repo ttttonyhe/askdata-cleanroom
```

## Limitations of this version

- The agent reads the rows its queries return, and the only rule that keeps it from writing them out is in its system prompt. Release rules and differential privacy come in a later version.
- In the demo, the platform's server plays the seller and holds the seller's credential. In production that client runs on the seller's machine.
- The seller's database sees the agent's queries.
- The demo page's JavaScript comes from the platform, so a buyer who does not trust the platform should verify with the SDK or the CLI.

## Release

Run the **Tinfoil Release** workflow with a version such as `v0.1.0`. It builds and attests the image, pins its digest in `tinfoil-config.yml` on a release commit, tags it, and dispatches the measurement.
