import { useEffect, useRef } from "react";
import { colorOf } from "../classes.js";

/**
 * Canlı kare + kutular + ID'ler + ilgi bölgeleri.
 * Kutular normalize (0..1) gelir; tuval boyutundan bağımsız çizilir.
 * Onaylanmamış (henüz sayılmamış) izler kesikli ve soluk çizilir.
 * showGt: videonun gerçek etiketleri beyaz kesikli, yok sayılan bölgeler gri,
 * etikette "hayvan değil" denen sıcak cisimler turuncu kesikli çizilir.
 */
export default function LiveCanvas({ frame, rois, labels, showGt = false }) {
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

    // Gerçek etiketler (doğruluk ölçümünün karşılaştırdığı kutular)
    const gt = showGt ? meta.accuracy?.frame : null;
    if (gt) {
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "rgba(156, 163, 175, 0.8)";
      for (const [x0, y0, x1, y1] of gt.ignore) ctx.strokeRect(x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H);
      ctx.strokeStyle = "#fff";
      for (const [, x0, y0, x1, y1] of gt.gt) {
        const p = 3;  // modelin kutusuyla üst üste binmesin diye biraz dışarıdan
        ctx.strokeRect(x0 * W - p, y0 * H - p, (x1 - x0) * W + 2 * p, (y1 - y0) * H + 2 * p);
      }
      // Etiketçinin "hayvan değil" dediği sıcak cisimler: model burada kutu verirse yanlış alarm
      ctx.strokeStyle = "#fb923c";
      ctx.fillStyle = "#fb923c";
      ctx.font = "11px system-ui";
      for (const [x0, y0, x1, y1] of gt.negative ?? []) {
        ctx.strokeRect(x0 * W - 3, y0 * H - 3, (x1 - x0) * W + 6, (y1 - y0) * H + 6);
        ctx.fillText("hayvan değil", x0 * W, y1 * H + 14);
      }
      ctx.setLineDash([]);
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
  }, [frame, rois, labels, showGt]);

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
