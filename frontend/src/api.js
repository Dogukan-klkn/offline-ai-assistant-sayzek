// Backend REST istemcisi. Hata durumunda backend'in Türkçe açıklamasını (detail) fırlatır.

async function request(method, path, body) {
  const res = await fetch(`/api${path}`, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join(", ") : data.detail;
    throw new Error(detail || `İstek başarısız (${res.status})`);
  }
  return data;
}

export const api = {
  health: () => request("GET", "/health"),
  config: () => request("GET", "/config"),
  start: (source, startFrame = null) =>
    request("POST", "/pipeline/start", { source: source || null, start_frame: startFrame }),
  stop: () => request("POST", "/pipeline/stop"),
  setEnhance: (enabled) => request("PUT", "/pipeline/enhance", { enabled }),
  events: (limit = 50) => request("GET", `/events?limit=${limit}`),
  timeseries: (minutes, bucket) => request("GET", `/stats/timeseries?minutes=${minutes}&bucket_s=${bucket}`),
  ask: (question) => request("POST", "/assistant/query", { question }),
};

export function liveUrl() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${window.location.host}/api/live`;
}
