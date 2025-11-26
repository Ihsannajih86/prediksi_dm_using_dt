// Frontend/js/apiClient.js
const BASE = (window.APP_CONFIG && window.APP_CONFIG.API_BASE) || location.origin;

async function safeFetch(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(()=> ({}));
  if (!res.ok) throw new Error(data.error || data.message || `HTTP ${res.status}`);
  return data;
}

export function apiFeatures() { return safeFetch(`${BASE}/api/features`); }
export function apiPredict(payload) { return safeFetch(`${BASE}/api/predict`, { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(payload) }); }
export function apiModelInfo() { return safeFetch(`${BASE}/api/model-info`); }
export function apiTrain(opts={}) { return safeFetch(`${BASE}/api/train`, { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(opts)}); }
export function apiHealth() { return safeFetch(`${BASE}/api/health`); }
