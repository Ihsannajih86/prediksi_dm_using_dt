// Frontend/js/formHandler.js

// pakai fungsi global dari apiClient.js
const apiFeatures = () => window.apiGet("/api/features");
const apiPredict = (payload) => window.apiPost("/api/predict", payload);

const form = document.getElementById("predictForm");
const resetBtn = document.getElementById("resetBtn");

const DEFAULT_FEATURES = [
  "age","gender","pulse_rate","systolic_bp","diastolic_bp","glucose",
  "height","weight","bmi","family_diabetes","hypertensive","family_hypertension",
  "cardiovascular_disease","stroke"
];

function buildInputHtml(f) {
  const numeric = ["age","pulse_rate","systolic_bp","diastolic_bp","glucose","height","weight","bmi"];
  const isNum = numeric.includes(f);
  const placeholder = isNum ? "mis. 45" : "mis. male / female / yes / no / 0 / 1";
  const type = isNum ? "number" : "text";
  return `
    <div class="field">
      <label for="${f}">${f}</label>
      <input type="${type}" id="${f}" name="${f}" step="any" placeholder="${placeholder}" required />
    </div>
  `;
}

async function renderForm() {
  let feats;
  try {
    const data = await apiFeatures();
    feats = data?.features || DEFAULT_FEATURES;
  } catch (err) {
    console.warn("Falling back to default features.", err);
    feats = DEFAULT_FEATURES;
  }

  // pakai hanya fitur yang kita dukung di frontend
  feats = feats.filter(f => DEFAULT_FEATURES.includes(f));
  sessionStorage.setItem("hc_features", JSON.stringify(feats));

  form.innerHTML = feats.map(buildInputHtml).join("");
  form.insertAdjacentHTML("beforeend", `
    <div class="field" style="grid-column:1/-1">
      <small>Pastikan semua field diisi. Field non-numerik dapat diisi "male"/"female" atau "yes"/"no".</small>
    </div>
  `);

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {};
    let ok = true;

    feats.forEach(f => {
      const el = document.getElementById(f);
      if (!el) { ok = false; return; }
      const v = el.value;
      if (v === "" || v === null) ok = false;
      payload[f] = v;
    });

    if (!ok) {
      alert("Isi semua field.");
      return;
    }

    try {
      const out = await apiPredict(payload);
      sessionStorage.setItem("predict_features", JSON.stringify(payload));
      sessionStorage.setItem("predict_result", JSON.stringify(out));
      window.location.href = "result.html";
    } catch (err) {
      alert("Gagal memproses prediksi: " + (err.message || err));
      console.error(err);
    }
  });
}

resetBtn?.addEventListener("click", () => {
  form.reset();
  sessionStorage.removeItem("predict_features");
  sessionStorage.removeItem("predict_result");
});

document.addEventListener("DOMContentLoaded", renderForm);
