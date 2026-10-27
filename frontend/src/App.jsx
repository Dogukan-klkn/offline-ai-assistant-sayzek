import { useEffect, useState } from "react";

/**
 * Karar Destek Paneli — iskelet.
 * Backend sağlık kontrolünü çağırır ve bağlantı durumunu gösterir.
 * Canlı görüntü, metrik panoları ve sorgu kutusu Hafta 12'de eklenecek.
 */
export default function App() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setError(true));
  }, []);

  return (
    <div className="app">
      <h1>Görüntü Asistanı — Karar Destek Paneli</h1>
      <p className="status">Kapalı ağda çalışan yapay zekâ destekli görüntü analizi</p>

      <div className="card">
        <h2>Backend Bağlantısı</h2>
        {error && <p className="status err">Backend'e ulaşılamadı (http://localhost:8000).</p>}
        {!error && !health && <p className="status">Bağlanılıyor…</p>}
        {health && (
          <p className="status ok">
            Bağlı — durum: {health.status}, sürüm: {health.version}
          </p>
        )}
      </div>

      <div className="card">
        <h2>Sıradaki Bileşenler (İskelet)</h2>
        <ul className="status">
          <li>Canlı görüntü + anotasyon (WebSocket)</li>
          <li>Metrik panoları (sayım, sınıf dağılımı)</li>
          <li>Uyarı listesi (kural motoru)</li>
          <li>Doğal dil sorgu kutusu (VLM asistanı)</li>
        </ul>
      </div>
    </div>
  );
}
