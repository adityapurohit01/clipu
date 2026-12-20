/** Parse backend ISO timestamps (treating naive SQLite ISO strings as UTC). */
export function parseUtcMs(iso?: string | null): number | null {
  if (!iso) return null;
  const trimmed = iso.trim();
  if (!trimmed) return null;
  const normalized = trimmed.includes("T") ? trimmed : trimmed.replace(" ", "T");
  const hasZone = /([Zz]|[+-]\d{2}:?\d{2})$/.test(normalized);
  const ms = Date.parse(hasZone ? normalized : `${normalized}Z`);
  return Number.isNaN(ms) ? null : ms;
}

/** Format duration in seconds into compact MM:SS or H:MM:SS studio readout. */
export function formatElapsedClock(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

/** Format duration in seconds into human-readable summary ("3m 24s" or "42s"). */
export function formatProcessDuration(
  createdAt?: string | null,
  updatedAt?: string | null,
  nowMs?: number
): string | null {
  const startMs = parseUtcMs(createdAt);
  if (startMs === null) return null;
  const endMs = nowMs !== undefined ? nowMs : parseUtcMs(updatedAt);
  if (endMs === null) return null;
  const sec = Math.max(1, Math.round((endMs - startMs) / 1000));
  const hrs = Math.floor(sec / 3600);
  const mins = Math.floor((sec % 3600) / 60);
  const rem = sec % 60;
  if (hrs > 0) return `${hrs}h ${mins}m ${rem}s`;
  if (mins > 0) return `${mins}m ${rem}s`;
  return `${rem}s`;
}
