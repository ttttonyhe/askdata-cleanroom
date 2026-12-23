FROM node:26.14.0-slim@sha256:0266f6c9d930c7e62881a56f737231ea23fc02b0e96703da0784a09032f71389 AS build
WORKDIR /app
COPY package.json package-lock.json .npmrc ./
RUN npm ci --omit=dev --no-audit --no-fund \
 && rm -rf node_modules/onnxruntime-node/bin/napi-v6/darwin \
           node_modules/onnxruntime-node/bin/napi-v6/win32 \
           node_modules/onnxruntime-node/bin/napi-v6/linux/arm64
COPY scripts/fetch-model.ts scripts/
RUN node scripts/fetch-model.ts
# A 2.4 GB classifier streams through this step and leaves a 27 MB table.
COPY private-search/classifier.mjs private-search/fetch-classifier.mjs private-search/
RUN node private-search/fetch-classifier.mjs

FROM node:26.14.0-slim@sha256:0266f6c9d930c7e62881a56f737231ea23fc02b0e96703da0784a09032f71389
WORKDIR /app
COPY --from=build /app/node_modules node_modules
COPY --from=build /app/models models
COPY package.json ./
COPY certs certs
COPY src src
COPY private-search private-search
COPY --from=build /app/private-search/models private-search/models
USER 1000:1000
# Fail the build instead of the boot when private search's trust policy, SKILL or classifier table is malformed.
RUN node -e "Promise.all([import('/app/private-search/http.mjs'), import('/app/src/models.ts')]).then(([room, models]) => room.createPrivateSearch(models))"
EXPOSE 8080
# env -i drops every variable the measured config did not name, so unmeasured instance variables such as
# NODE_OPTIONS never reach node; SIGUSR1 would otherwise open an inspector inside the enclave.
ENTRYPOINT ["/bin/sh", "-c", "exec /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/tmp TINFOIL_API_KEY=\"$TINFOIL_API_KEY\" MODEL_GATEWAY_KEY=\"$MODEL_GATEWAY_KEY\" /usr/local/bin/node --disable-sigusr1 /app/src/main.ts"]
