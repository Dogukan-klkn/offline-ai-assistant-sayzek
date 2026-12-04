// Sınıf renkleri (tracking/track.py ile aynı renk ailesi) ve olay etiketleri.
export const CLASS_COLORS = {
  insan: "#ff5a5a",
  hayvan: "#4ade80",
  arac: "#38bdf8",
};

export const colorOf = (cls) => CLASS_COLORS[cls] || "#c8c8c8";

export const EVENT_LABELS = {
  tespit: "Tespit",
  bolge_ihlali: "Bölge ihlali",
  yogunluk: "Yoğunluk",
};
