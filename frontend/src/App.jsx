import { useEffect, useMemo, useState } from "react";
import { api } from "./api.js";
import { colorOf } from "./classes.js";
import { useLive } from "./useLive.js";
import Accuracy from "./components/Accuracy.jsx";
import Counts from "./components/Counts.jsx";
import EventList from "./components/EventList.jsx";
import LiveCanvas from "./components/LiveCanvas.jsx";
import QueryBox from "./components/QueryBox.jsx";
import TimeSeries from "./components/TimeSeries.jsx";

/**
 * Karar Destek Paneli.
 * Silah ve teçhizat sınıfları backend'de süzülür; panel yalnız /api/config'teki
 * görünür sınıfları gösterir.
 */
export default function App() {
  const [config, setConfig] = useState(null);
  const [health, setHealth] = useState(null);
  const [source, setSource] = useState("");
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [storedEvents, setStoredEvents] = useState([]);
  const [showGt, setShowGt] = useState(false);
  const [status, setStatus] = useState(null); // hat durumu: REST yanıtları + akıştaki durum paketleri
  const live = useLive();

  useEffect(() => {
    if (live.status) setStatus(live.status);
  }, [live.status]);

  useEffect(() => {
    Promise.all([api.config(), api.health(), api.events(50)])
      .then(([c, h, e]) => {
        setConfig(c);
        setHealth(h);
        setStatus(h.pipeline);
        setSource(c.default_source);
        setStoredEvents(e.events);
      })
      .catch(() => setError("Backend'e ulaşılamadı. Backend'i başlatın: python backend/run.py"));
  }, []);

  const running = Boolean(status?.running);
  const meta = live.frame?.meta;
  const labels = useMemo(() => Object.fromEntries((config?.classes ?? []).map((c) => [c.name, c.label])), [config]);
  const events = useMemo(() => [...live.events, ...storedEvents].slice(0, 100), [live.events, storedEvents]);

  // Yeni çalıştırma: uyarılar listesi yalnız bu çalıştırmanın olaylarını gösterir.
  const startRun = async (uri = source, startFrame = null) => {
    const r = await api.start(uri, startFrame);
    setStoredEvents([]);
    live.clearEvents();
    return r;
  };

  // Hazır kaynak: çalışan hattı durdurup seçilen videoyu tek tıkla başlatır.
  const switchTo = (p) =>
    act(async () => {
      if (running) await api.stop();
      setSource(p.uri);
      return startRun(p.uri, p.start_frame);
    });

  const act = async (fn) => {
    setBusy(true);
    setError(null);
    try {
      const r = await fn();
      if (r && "running" in r) setStatus(r);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  if (!config) {
    return (
      <div className="app">
        <h1>Sayzek — Karar Destek Paneli</h1>
        <p className={error ? "err" : "muted"}>{error || "Bağlanılıyor…"}</p>
      </div>
    );
  }

  const enhance = meta?.enhance ?? status?.enhance ?? false;
  return (
    <div className="app">
      <header className="top">
        <div>
          <h1>Sayzek — Karar Destek Paneli</h1>
          <p className="muted">Kapalı ağda çalışan termal İHA görüntü asistanı</p>
        </div>
        <div className="health">
          <span className={live.connected ? "dot ok" : "dot err"} /> akış {live.connected ? "bağlı" : "kopuk"}
          <span className={health?.model.exists ? "dot ok" : "dot err"} /> model
          <span className={health?.vlm.ok ? "dot ok" : "dot warn"} title={health?.vlm.message} /> VLM
        </div>
      </header>

      <section className="controls card">
        <input value={source} onChange={(e) => setSource(e.target.value)} disabled={running}
               placeholder="Video dosyası, kamera no (0) veya rtsp://" />
        {running ? (
          <button disabled={busy} onClick={() => act(api.stop)}>Durdur</button>
        ) : (
          <button className="primary" disabled={busy} onClick={() => act(() => startRun())}>
            {busy ? "Başlatılıyor…" : "Başlat"}
          </button>
        )}
        <label className="toggle" title="Termal kare için CLAHE + gürültü azaltma">
          <input type="checkbox" checked={enhance} onChange={(e) => act(() => api.setEnhance(e.target.checked))} />
          Görüntü iyileştirme
        </label>
        {status?.finished && <span className="muted">Video bitti.</span>}
        {status?.error && <span className="err">{status.error}</span>}
        {error && <span className="err pre">{error}</span>}
        {health && !health.vlm.ok && <span className="warn">{health.vlm.message}</span>}
        {config.presets?.length > 0 && (
          <div className="presets">
            <span className="muted">Demo:</span>
            {config.presets.map((p) => (
              <button key={p.uri} title={p.note} disabled={busy}
                      className={`chip${status?.running && status.source === p.uri ? " active" : ""}`}
                      onClick={() => switchTo(p)}>
                {p.name}
              </button>
            ))}
          </div>
        )}
      </section>

      <main className="grid">
        <div className="col-main">
          <LiveCanvas frame={live.frame} rois={config.rois} labels={labels} showGt={showGt} />
          <div className="card">
            <h2>Zaman serisi <span className="muted">(son 10 dk, benzersiz nesne / 10 sn)</span></h2>
            <TimeSeries classes={config.classes} running={running} />
          </div>
        </div>

        <aside className="col-side">
          <Counts classes={config.classes} active={meta?.active ?? {}} totals={meta?.totals ?? status?.totals ?? {}} />
          <Accuracy acc={meta?.accuracy} hasFrame={Boolean(meta)} running={running} showGt={showGt} onShowGt={setShowGt} />

          <div className="card">
            <h2>Öncelikli hedefler</h2>
            {meta?.priorities?.length ? (
              <ol className="prio">
                {meta.priorities.map((p) => (
                  <li key={p.track_id}>
                    <span className="swatch" style={{ background: colorOf(p.cls_name) }} />
                    {labels[p.cls_name] || p.cls_name} #{p.track_id}
                    <span className="muted"> · puan {p.score.toFixed(2)}{p.in_roi.length ? ` · ${p.in_roi.join(", ")}` : ""}</span>
                  </li>
                ))}
              </ol>
            ) : (
              <p className="muted">Kadrajda sayılmış nesne yok.</p>
            )}
          </div>

          <div className="card">
            <h2>Asistan <span className="muted">({config.vlm_model})</span></h2>
            <QueryBox />
          </div>

          <div className="card">
            <h2>Uyarılar</h2>
            <EventList events={events} />
          </div>
        </aside>
      </main>
    </div>
  );
}
