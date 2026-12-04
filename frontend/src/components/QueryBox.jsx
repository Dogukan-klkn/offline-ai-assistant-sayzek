import { useState } from "react";
import { api } from "../api.js";

const SOURCE_LABELS = { veritabani: "veritabanı", vlm: "VLM", sistem: "sistem" };
const EXAMPLES = ["Son 5 dakikada kaç hayvan görüldü?", "Şu an kaç hayvan var?", "Son uyarılar neler?",
                  "Görüntüde ne görüyorsun?"];

/** Doğal dil sorgu kutusu. Sayısal sorular veritabanından, betimleme VLM'den yanıtlanır. */
export default function QueryBox() {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [history, setHistory] = useState([]);

  const ask = async (q) => {
    const text = (q ?? question).trim();
    if (!text || busy) return;
    setBusy(true);
    try {
      const r = await api.ask(text);
      setHistory((h) => [{ q: text, ...r }, ...h].slice(0, 20));
      setQuestion("");
    } catch (e) {
      setHistory((h) => [{ q: text, answer: e.message, source: "hata", elapsed_s: 0 }, ...h]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="query">
      <form onSubmit={(e) => (e.preventDefault(), ask())} className="query-form">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Soru sorun… (ör. son 5 dakikada kaç araç geçti?)"
          maxLength={500}
          disabled={busy}
        />
        <button type="submit" disabled={busy || !question.trim()}>{busy ? "Yanıtlanıyor…" : "Sor"}</button>
      </form>
      <div className="examples">
        {EXAMPLES.map((e) => (
          <button key={e} className="chip" onClick={() => ask(e)} disabled={busy}>{e}</button>
        ))}
      </div>
      <ul className="answers">
        {history.map((h, i) => (
          <li key={i}>
            <div className="q">{h.q}</div>
            <div className="a">{h.answer}</div>
            <div className="meta">
              <span className={`src src-${h.source}`}>{SOURCE_LABELS[h.source] || h.source}</span>
              {h.elapsed_s ? ` · ${h.elapsed_s.toFixed(1)} sn` : ""}
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
