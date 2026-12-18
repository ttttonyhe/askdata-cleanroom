import type { IncomingMessage, ServerResponse } from "node:http";

export function createPrivateSearch(apiKey: string | undefined): (request: IncomingMessage, response: ServerResponse) => Promise<void>;
