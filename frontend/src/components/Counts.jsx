import { colorOf } from "../classes.js";

/** Sınıf bazında sayım kartları: şu an kadrajda / oturum toplamı (benzersiz). */
export default function Counts({ classes, active, totals }) {
  return (
    <div className="counts">
      {classes.map((c) => (
        <div key={c.name} className="count-card" style={{ borderTopColor: colorOf(c.name) }}>
          <div className="count-label">{c.label}</div>
          <div className="count-now">{active[c.name] || 0}</div>
          <div className="count-sub">şu an · toplam {totals[c.name] || 0}</div>
        </div>
      ))}
    </div>
  );
}
