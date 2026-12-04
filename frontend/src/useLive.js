import { useEffect, useRef, useState } from "react";
import { liveUrl } from "./api.js";

/**
 * Canlı akış bağlantısı (/api/live).
 * Backend her paketi iki mesajla gönderir: JSON üst veri, ardından JPEG kare.
 * Bağlantı koparsa 2 sn sonra yeniden bağlanır.
 */
export function useLive() {
  const [connected, setConnected] = useState(false);
  const [status, setStatus] = useState(null);   // son durum paketi
  const [frame, setFrame] = useState(null);     // { meta, bitmap }
  const [events, setEvents] = useState([]);     // akıştan gelen yeni olaylar (en yeni başta)
  const pendingMeta = useRef(null);
  const lastFrame = useRef(null);

  useEffect(() => {
    let ws;
    let closed = false;
    let retry;

    const connect = () => {
      ws = new WebSocket(liveUrl());
      ws.binaryType = "blob";
      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        if (!closed) retry = setTimeout(connect, 2000);
      };
      ws.onmessage = async (msg) => {
        if (typeof msg.data === "string") {
          const meta = JSON.parse(msg.data);
          if (meta.type === "status") {
            setStatus(meta);
          } else {
            pendingMeta.current = meta;
            if (meta.events?.length) {
              setEvents((old) => [...meta.events.slice().reverse(), ...old].slice(0, 200));
            }
          }
          return;
        }
        const meta = pendingMeta.current;
        pendingMeta.current = null;
        if (!meta) return;
        const next = { meta, bitmap: await createImageBitmap(msg.data) };
        const prev = lastFrame.current;
        lastFrame.current = next;
        setFrame(next);
        prev?.bitmap.close(); // önceki kare çizildi; belleği bırak
      };
    };

    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      ws?.close();
    };
  }, []);

  return { connected, status, frame, events };
}
