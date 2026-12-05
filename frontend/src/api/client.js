const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!res.ok) {
    let detail = `Request failed with status ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) {
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // Keep fallback message when body is not JSON
    }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }

  return res.json();
}

export const apiClient = {
  getHealth: () => request("/api/health"),
  getSamples: () => request("/api/samples"),
  predictSession: (session, threshold = 0.22) =>
    request("/api/predict", {
      method: "POST",
      body: JSON.stringify({ session, threshold }),
    }),
  getMisclassified: (errorType = "ALL") =>
    request(`/api/misclassified?error_type=${encodeURIComponent(errorType)}`),
  getModelInfo: () => request("/api/model-info"),
  getHoldoutPredictions: () => request("/api/holdout-predictions"),
};