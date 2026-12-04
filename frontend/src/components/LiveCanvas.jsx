import { useEffect, useRef } from "react";
import { colorOf } from "../classes.js";

/**
 * Canlı kare + kutular + ID'ler + ilgi bölgeleri.
 * Kutular normalize (0..1) gelir; tuval boyutundan bağımsız çizilir.
 * Onaylanmamış (henüz sayılmamış) izler kesikli ve soluk çizilir.
 */
export default function LiveCanvas({ frame, rois, labels }) {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !frame) return;
    const { bitmap, meta } = frame;
    if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
    }
    const W = canvas.width;
    const H = canvas.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap, 0, 0);

    // İlgi bölgeleri
    ctx.lineWidth = 2;
    for (const roi of rois) {
      ctx.strokeStyle = "rgba(250, 204, 21, 0.9)";
      ctx.setLineDash([8, 6]);
      ctx.beginPath();
      roi.polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H)));
      ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(250, 204, 21, 0.9)";
      ctx.font = "bold 13px system-ui";
      ctx.fillText(roi.name, roi.polygon[0][0] * W + 4, roi.polygon[0][1] * H + 16);
    }

    // İzler
    ctx.font = "12px system-ui";
    for (const t of meta.tracks) {
      const [x0, y0, x1, y1] = [t.box[0] * W, t.box[1] * H, t.box[2] * W, t.box[3] * H];
      const color = colorOf(t.cls);
      ctx.globalAlpha = t.confirmed ? 1 : 0.5;
      ctx.strokeStyle = color;
      ctx.lineWidth = t.in_roi.length ? 3 : 2;
      ctx.setLineDash(t.confirmed ? [] : [4, 3]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.setLineDash([]);
      const text = `${labels[t.cls] || t.cls} #${t.id}`;
      const tw = ctx.measureText(text).width + 6;
      ctx.fillStyle = color;
      ctx.fillRect(x0, y0 - 16, tw, 16);
      ctx.fillStyle = "#000";
      ctx.fillText(text, x0 + 3, y0 - 4);
      ctx.globalAlpha = 1;
    }
  }, [frame, rois, labels]);

  return (
    <div className="live">
      <canvas ref={ref} width={960} height={960} />
      {!frame && <div className="live-empty">Görüntü yok — kaynağı başlatın.</div>}
      {frame && (
        <div className="live-badge">
          kare {frame.meta.frame_idx} · {frame.meta.fps} FPS
          {frame.meta.enhance ? " · iyileştirme açık" : ""}
        </div>
      )}
    </div>
  );
}
