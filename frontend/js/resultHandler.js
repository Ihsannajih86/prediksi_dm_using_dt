// Frontend/js/resultHandler.js
(function () {
  const el = id => document.getElementById(id);
  const safeJSON = s => { try { return JSON.parse(s || "{}"); } catch { return {}; } };
  const result = safeJSON(sessionStorage.getItem("predict_result"));
  const features = safeJSON(sessionStorage.getItem("predict_features"));

  if (!result || result.prediction === undefined) {
    location.replace("quiz.html");
    return;
  }

  const p = Number(result.probability || 0);
  const probPct = Math.round(p * 10000) / 100;
  const isPositive = result.prediction === 1;

  el("statusTitle").textContent = isPositive ? "Berpotensi Diabetes Mellitus" : "Tidak Terdeteksi Diabetes Mellitus";
  el("statusTitle2").textContent = isPositive ? "Berpotensi Diabetes Mellitus" : "Tidak Terdeteksi Diabetes Mellitus";
  el("probText").textContent = `${probPct}%`;
  el("riskText").textContent = `Tingkat risiko: ${isPositive ? "Tinggi" : "Rendah"}`;
  el("answersList").innerHTML = Object.keys(features).map(k => `<li><strong>${k}:</strong> ${features[k]}</li>`).join("");

  fetch(`${(window.APP_CONFIG&&window.APP_CONFIG.API_BASE)||location.origin}/api/model-info`)
    .then(r => r.json()).then(meta => {
      el("acc").textContent = `Akurasi Model: ${meta.test_accuracy ? (meta.test_accuracy*100).toFixed(2) + "%" : "--"}`;
      el("ver").textContent = `Versi Model: ${meta.model_version || meta.model || "v1"}`;
      if (meta.feature_importances) {
        const fi = Object.entries(meta.feature_importances).sort((a,b)=>b[1]-a[1]);
        const fiHtml = fi.map(([k,v])=>`<li>${k}: ${Math.round(v*100000)/1000}</li>`).join("");
        el("solutions").insertAdjacentHTML("beforebegin", `<div class="card"><h3>Feature Importance</h3><ul>${fiHtml}</ul></div>`);
      }
    }).catch(()=>{});
  const sol = el("solutions");
  if (isPositive) {
    sol.innerHTML = `
      <h3>Rekomendasi Klinis</h3>
      <ul>
        <li>Monitor kadar gula darah dan cek HbA1c.</li>
        <li>Konsultasi ke dokter / endokrinologis untuk pemeriksaan lanjutan.</li>
        <li>Perbaiki pola makan dan aktivitas fisik; periksa obat dan riwayat keluarga.</li>
      </ul>
    `;
  } else {
    sol.innerHTML = `<h3>Status Kesehatan</h3><p>Hasil bukan diagnosis definitif. Pertahankan gaya hidup sehat.</p>`;
  }
  // (download PDF code tetap sama)
})();
