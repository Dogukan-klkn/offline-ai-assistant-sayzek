/**
 * Canlı doğruluk: modelin her karedeki tespitleri (güven >= 0,40), videonun gerçek
 * etiketleriyle karşılaştırılır (backend/app/services/groundtruth.py).
 * Doğruluk = F1: yanlış alarmda da, kaçırılan nesnede de düşer.
 */
const pct = (v) => (v == null ? "—" : `%${Math.round(v * 100)}`);
const tone = (v) => (v == null ? "" : v >= 0.8 ? "ok" : v >= 0.6 ? "warn" : "err");

export default function Accuracy({ acc, hasFrame, running, showGt, onShowGt }) {
  if (!acc) {
    return (
      <div className="card">
        <h2>Doğruluk</h2>
        <p className="muted">
          {running && hasFrame
            ? "Bu kaynağın etiket dosyası yok; doğruluk ölçülemiyor."
            : running ? "Bekleniyor…" : "Etiketli bir demo videosu başlatın; model her karede gerçek etiketlerle karşılaştırılır."}
        </p>
      </div>
    );
  }
  const { window: w, total: t, frame: f } = acc;
  return (
    <div className="card">
      <h2>Doğruluk <span className="muted">(model çıktısı ↔ gerçek etiket, her kare)</span></h2>
      <div className="acc-big">
        <div>
          <div className={`acc-num ${tone(w?.f1)}`}>{pct(w?.f1)}</div>
          <div className="count-sub">son {acc.window_s} sn</div>
        </div>
        <div>
          <div className={`acc-num ${tone(t.f1)}`}>{pct(t.f1)}</div>
          <div className="count-sub">bu çalıştırma</div>
        </div>
      </div>
      <div className="acc-bar"><span style={{ width: `${(w?.f1 ?? 0) * 100}%` }} /></div>
      <table className="acc-table">
        <tbody>
          <tr>
            <td title="Gösterilen kutuların ne kadarı gerçekten doğru">Kesinlik (isabet)</td>
            <td>{pct(w?.precision)}</td><td>{pct(t.precision)}</td>
          </tr>
          <tr>
            <td title="Gerçek nesnelerin ne kadarı yakalandı">Duyarlılık (yakalama)</td>
            <td>{pct(w?.recall)}</td><td>{pct(t.recall)}</td>
          </tr>
          <tr>
            <td>Doğru / yanlış alarm / kaçırılan</td>
            <td colSpan={2}>{t.tp} / {t.fp} / {t.fn}</td>
          </tr>
        </tbody>
      </table>
      <p className="muted acc-frame">
        {f ? (
          <>Bu kare: <span className="ok">{f.tp} doğru</span> · <span className={f.fp ? "err" : ""}>{f.fp} yanlış alarm</span> ·{" "}
            <span className={f.fn ? "warn" : ""}>{f.fn} kaçırılan</span></>
        ) : (
          "Bu bölüm etiketsiz; ölçüm etiketli karede devam eder."
        )}
      </p>
      <label className="toggle gt-toggle">
        <input type="checkbox" checked={showGt} onChange={(e) => onShowGt(e.target.checked)} />
        Gerçek etiketleri görüntüde göster
      </label>
      {showGt && (
        <p className="muted acc-legend">
          beyaz kesikli = gerçek nesne · turuncu = etikette "hayvan değil" (sıcak cisim) · gri = yok sayılan bölge
        </p>
      )}
    </div>
  );
}
