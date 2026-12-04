import { useEffect, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api.js";
import { colorOf } from "../classes.js";

const MINUTES = 10;
const BUCKET_S = 10;
const time = (ts) => new Date(ts * 1000).toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit", second: "2-digit" });

/** Son 10 dakikada her 10 sn'lik dilimde görünen benzersiz nesne sayısı (veritabanından). */
export default function TimeSeries({ classes, running }) {
  const [points, setPoints] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    let alive = true;
    const load = () =>
      api
        .timeseries(MINUTES, BUCKET_S)
        .then((d) => alive && (setPoints(d.points), setError(null)))
        .catch((e) => alive && setError(e.message));
    load();
    const id = running ? setInterval(load, 5000) : null;
    return () => {
      alive = false;
      if (id) clearInterval(id);
    };
  }, [running]);

  if (error) return <p className="err">{error}</p>;
  if (!points.length) return <p className="muted">Son {MINUTES} dakikada kayıt yok.</p>;
  const data = points.map((p) => ({ ...Object.fromEntries(classes.map((c) => [c.name, 0])), ...p }));
  return (
    <ResponsiveContainer width="100%" height={200}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: -16 }}>
        <CartesianGrid stroke="#2a2f3a" vertical={false} />
        <XAxis dataKey="ts" tickFormatter={time} stroke="#9aa4b2" fontSize={11} minTickGap={40} />
        <YAxis allowDecimals={false} stroke="#9aa4b2" fontSize={11} />
        <Tooltip
          labelFormatter={time}
          contentStyle={{ background: "#1a1d24", border: "1px solid #2a2f3a", fontSize: 12 }}
        />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {classes.map((c) => (
          <Line key={c.name} dataKey={c.name} name={c.label} stroke={colorOf(c.name)} dot={false}
                strokeWidth={2} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
