/**
 * The RL episode's `hour` field starts at 0 but physically represents 06:00 WIB
 * (p_pv > 0 at step 0, matching sunrise). Add HOUR_OFFSET so the displayed clock
 * and day/night logic are correct:
 *   data hour 0  → display 06:00 (sunrise, p_pv starts)
 *   data hour 6  → display 12:00 (noon, p_pv = 0 means solar window closed)
 *   data hour 12 → display 18:00 (sunset)
 *   data hour 18 → display 00:00 (midnight)
 */
export const HOUR_OFFSET = 6

/** Convert raw data hour → display hour (0–24) */
export function displayHour(rawHour) {
  return (rawHour + HOUR_OFFSET) % 24
}

/** Format display hour as HH:MM string */
export function fmtTime(rawHour) {
  const dh = displayHour(rawHour)
  const h  = Math.floor(dh)
  const m  = Math.round((dh % 1) * 60)
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`
}

/** True when displayed clock is in daytime (06:00–18:00) */
export function isDay(rawHour) {
  const dh = displayHour(rawHour)
  return dh >= 6 && dh < 18
}

/** True when displayed clock is nighttime */
export function isNight(rawHour) {
  return !isDay(rawHour)
}
