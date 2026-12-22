import type { IncomingMessage, ServerResponse } from "node:http";
import type * as Models from "../src/models.ts";

export function createPrivateSearch(
  models: Pick<typeof Models, "MODELS" | "callSettings" | "verifyInference">,
): (request: IncomingMessage, response: ServerResponse) => Promise<void>;
