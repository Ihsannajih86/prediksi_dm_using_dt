// Frontend/js/quizHandler.js
document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predictForm");
  const msg = document.getElementById("msg");
  const btnPredict = document.getElementById("btnPredict");
  const btnReset = document.getElementById("btnReset");

  const isEmpty = v => v === null || v === undefined || v === "" || (typeof v === "number" && Number.isNaN(v));
  const toNum = v => {
    if (v === null || v === undefined || v === "") return null;
    const n = Number(String(v).trim());
    return Number.isFinite(n) ? n : null;
  };
  const toBool01 = v => {
    if (v === null || v === undefined || v === "") return null;
    if (typeof v === "number") return v === 1 ? 1 : 0;
    const s = String(v).trim().toLowerCase();
    if (["1","true","t","y","yes","ya","positif","positive"].includes(s)) return 1;
    if (["0","false","f","n","no","tidak","negatif","negative","non"].includes(s)) return 0;
    const n = Number(s);
    if (Number.isFinite(n)) return n === 1 ? 1 : 0;
    return null;
  };
  const normalizeGender = v => {
    if (v === null || v === undefined) return null;
    const s = String(v).trim().toLowerCase();
    if (["m","male","l","laki","laki-laki","pria"].includes(s)) return "male";
    if (["f","female","p","perempuan","wanita"].includes(s)) return "female";
    return s || null;
  };

  const setLoading = (loading) => {
    if (!btnPredict) return;
    btnPredict.disabled = loading;
    if (loading) {
      btnPredict.textContent = "Memproses...";
      if (btnReset) btnReset.disabled = true;
    } else {
      btnPredict.textContent = "Prediksi Sekarang";
      if (btnReset) btnReset.disabled = false;
    }
  };

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    msg.style.color = "#f6b26b";
    msg.textContent = "Memproses prediksi...";

    const fd = new FormData(form);
    const raw = {};
    for (const [k, v] of fd.entries()) raw[k] = v;

    const data = {
      age: toNum(raw.age),
      gender: normalizeGender(raw.gender),
      pulse_rate: toNum(raw.pulse_rate),
      systolic_bp: toNum(raw.systolic_bp),
      diastolic_bp: toNum(raw.diastolic_bp),
      glucose: toNum(raw.glucose),
      height: toNum(raw.height),
      weight: toNum(raw.weight),
      bmi: toNum(raw.bmi),
      family_diabetes: toBool01(raw.family_diabetes),
      hypertensive: toBool01(raw.hypertensive),
      family_hypertension: toBool01(raw.family_hypertension),
      cardiovascular_disease: toBool01(raw.cardiovascular_disease),
      stroke: toBool01(raw.stroke)
    };

    if (isEmpty(data.bmi) && data.height && data.weight) {
      try {
        const h_m = data.height / 100.0;
        const bmiCalc = (h_m > 0) ? (data.weight / (h_m * h_m)) : null;
        if (bmiCalc !== null && Number.isFinite(bmiCalc)) {
          data.bmi = Math.round(bmiCalc * 10) / 10;
        }
      } catch (_) {}
    }

    const requiredNumeric = ["age","pulse_rate","systolic_bp","diastolic_bp","glucose","height","weight"];
    const missing = requiredNumeric.filter(k => isEmpty(data[k]));
    if (isEmpty(data.gender)) missing.push("gender");
    const requiredBinary = ["family_diabetes","hypertensive","family_hypertension","cardiovascular_disease","stroke"];
    requiredBinary.forEach(k => { if (data[k] === null) missing.push(k); });

    if (missing.length > 0) {
      msg.style.color = "#ff7b7b";
      msg.textContent = "Isi semua kolom wajib: " + missing.join(", ");
      return;
    }

    setLoading(true);
    try {
      const res = await window.apiPost("/api/predict", data);
      sessionStorage.setItem("predict_result", JSON.stringify(res));
      sessionStorage.setItem("predict_features", JSON.stringify(data));
      setTimeout(() => location.href = "result.html", 200);
    } catch (err) {
      console.error("Prediction error:", err);
      msg.style.color = "#ff7b7b";
      msg.textContent = "Terjadi kesalahan saat memprediksi: " + (err.message || String(err));
    } finally {
      setLoading(false);
    }
  });

  form.addEventListener("reset", () => {
    msg.textContent = "";
  });
});
