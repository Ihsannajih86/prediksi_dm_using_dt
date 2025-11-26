// Frontend/js/quizHandler.js
import { apiPredict } from "./apiClient.js";

const quizForm = document.getElementById("quizForm");
if (quizForm) {
  quizForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const formData = new FormData(quizForm);
    const payload = {};
    for (let pair of formData.entries()) {
      payload[pair[0]] = pair[1];
    }
    try {
      const out = await apiPredict(payload);
      sessionStorage.setItem("predict_features", JSON.stringify(payload));
      sessionStorage.setItem("predict_result", JSON.stringify(out));
      window.location.href = "result.html";
    } catch (err) {
      alert("Gagal memproses: " + (err.message || err));
      console.error(err);
    }
  });

  const resetAll = document.getElementById("resetAll");
  resetAll?.addEventListener("click", () => quizForm.reset());
}
