// Frontend/js/apiClient.js
// Small, robust API client used by frontend pages.
// Sekarang default: selalu pakai origin yang sama dengan halaman (http://127.0.0.1:8000).

// Basis URL backend: pakai origin halaman yang sedang dibuka
const API_BASE = window.location.origin.replace(/\/+$/, "");

function _buildUrl(path) {
  if (!path) path = "";
  if (path.startsWith("/")) {
    return `${API_BASE}${path}`;
  }
  return `${API_BASE}/${path}`;
}

async function apiPost(path, body) {
  const url = _buildUrl(path);
  console.log("[apiPost] URL:", url, "BODY:", body);

  let res;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
  } catch (err) {
    console.error("[apiPost] network/fetch error:", err);
    throw new Error("Network error (failed to reach backend) — " + err.message);
  }

  let json;
  try {
    json = await res.json();
  } catch (err) {
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} ${res.statusText}`);
    }
    throw err;
  }

  if (!res.ok) {
    throw new Error(json.error || json.message || `HTTP ${res.status}`);
  }
  return json;
}

async function apiGet(path) {
  const url = _buildUrl(path);
  console.log("[apiGet] URL:", url);

  let res;
  try {
    res = await fetch(url);
  } catch (err) {
    console.error("[apiGet] network error:", err);
    throw new Error("Network error (failed to reach backend) — " + err.message);
  }

  const json = await res.json();
  if (!res.ok) throw new Error(json.error || `HTTP ${res.status}`);
  return json;
}

// Convenience helpers khusus endpoint kita
async function apiFeatures() {
  // GET /api/features
  return apiGet("/api/features");
}

async function apiPredict(payload) {
  // POST /api/predict
  return apiPost("/api/predict", payload);
}

async function apiModelInfo() {
  // GET /api/model-info
  return apiGet("/api/model-info");
}

// // Export untuk dipakai sebagai ES module
// export { apiGet, apiPost, apiFeatures, apiPredict, apiModelInfo };

// Taruh ke window untuk script lain (quizHandler, resultHandler, dll)
window.apiPost = apiPost;
window.apiGet = apiGet;
window.apiFeatures = apiFeatures;
window.apiPredict = apiPredict;
window.apiModelInfo = apiModelInfo;
