// Client REST minimal. Toutes les erreurs HTTP sont converties en ApiError(message, diagnostics).
export class ApiError extends Error {
  constructor(message, diagnostics = [], status = 0) {
    super(message);
    this.diagnostics = diagnostics;
    this.status = status;
  }
}

async function request(method, url, body) {
  const res = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail;
    try { detail = (await res.json()).detail; } catch { detail = res.statusText; }
    if (Array.isArray(detail)) detail = detail.map((e) => `${(e.loc || []).slice(1).join(".")} : ${e.msg}`).join("; ");
    if (typeof detail === "string") throw new ApiError(detail, [], res.status);
    throw new ApiError(detail?.message || "Erreur", detail?.diagnostics || [], res.status);
  }
  return res;
}

const post = async (url, body) => (await request("POST", url, body)).json();

export const api = {
  validate: (g) => post("/api/grammar/validate", g),
  compile: (g) => post("/api/grammar/compile", g),
  graph: (g) => post("/api/grammar/graph", g),
  init: (p) => post("/api/transition/init", p),
  actions: (p) => post("/api/transition/actions", p),
  step: (p) => post("/api/transition/step", p),
  generate: (p) => post("/api/generate", p),
  examples: async () => (await request("GET", "/api/examples")).json(),
  async exportDataset(params, format) {
    const res = await request("POST", "/api/export", { ...params, format });
    const name = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") || "")?.[1] || `dataset.${format}`;
    return { blob: await res.blob(), name };
  },
};
