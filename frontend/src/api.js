const base = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
export async function api(path, method = "GET", data) {
  const multipart = data instanceof FormData;
  const res = await fetch(base + path, {
    method,
    headers: data && !multipart ? { "Content-Type": "application/json" } : {},
    body: data ? (multipart ? data : JSON.stringify(data)) : undefined,
  });
  if (!res.ok)
    throw new Error(
      (await res.json().catch(() => ({}))).error ||
        "Request failed (" + res.status + ")",
    );
  return res.json();
}
export async function stream(path, body, onEvent) {
  const res = await fetch(base + path + "/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok)
    throw new Error(
      (await res.json().catch(() => ({}))).error || "Unable to open stream",
    );
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "",
    result;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let end;
    while ((end = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, end);
      buffer = buffer.slice(end + 1);
      if (!line.trim()) continue;
      const event = JSON.parse(line);
      if (event.type === "error") throw new Error(event.value);
      if (event.type === "complete") result = event.value;
      else onEvent(event);
    }
  }
  if (!result)
    throw new Error("Connection interrupted. Retry to recover this turn.");
  return result;
}
export function read(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem("folio:" + key)) ?? fallback;
  } catch {
    return fallback;
  }
}
export function save(key, value) {
  localStorage.setItem("folio:" + key, JSON.stringify(value));
}
