import { EVENT_LABELS } from "../classes.js";

const time = (ts) => new Date(ts * 1000).toLocaleTimeString("tr-TR");

/** Kural motoru uyarıları, en yeni üstte. */
export default function EventList({ events }) {
  if (!events.length) return <p className="muted">Henüz uyarı yok.</p>;
  return (
    <ul className="events">
      {events.map((e, i) => (
        <li key={`${e.ts}-${e.kind}-${e.track_id}-${i}`} className={`event lvl-${e.level}`}>
          <span className="event-time">{time(e.ts)}</span>
          <span className="event-kind">{EVENT_LABELS[e.kind] || e.kind}</span>
          <span className="event-msg">{e.message}</span>
        </li>
      ))}
    </ul>
  );
}
