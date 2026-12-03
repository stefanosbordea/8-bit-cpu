# LS design system

One look for everything the project shows: the README, the report figures, the slides and the demo screen. It follows the same rules as MIRAGE so the two projects read as one body of work.

## Canvas

| Token | Value |
|---|---|
| Background | radial gradient, `#161618` at the centre to `#000000` at the edge |
| Grid | dots of 1 px, `#1c1c1e`, every 24 px |
| Frame | 1 px, `#c7c7cc` at 18% opacity, corner radius 22 |

## Colour

| Role | Value |
|---|---|
| Title text | `#f5f5f7` |
| Code text | `#aeaeb2` |
| Labels | `#86868b` |
| Notes | `#636366` |
| Lines | `#48484a`, 1.6 px, arrowhead `#636366` |
| Card | gradient `#1c1c1e` to `#111113`, border `#3a3a3c` |
| Highlighted card | border `#e5e5ea`, 1.6 px: only the parts that carry the idea (`STREAM`, `WAITIO`, the data memory, the MAC unit) |
| Corner caption | `#3a3a3c`, mono, tracked |

No other colour. Emphasis comes from brightness and weight only.

## Type

| Use | Face | Size and weight |
|---|---|---|
| Wordmark | SF Pro Display, Helvetica Neue | 54, light, tracking 22 |
| Tagline | same | 14, regular, tracking 5, capitals |
| Card title | same | 15, bold, tracking 1.2, capitals |
| Labels | same | 12.5, regular |
| Codes, signals, numbers | SF Mono, Menlo, IBM Plex Mono | 12, tracking 1 |

## Components

- **Card**: radius 12, title on top, its code or size underneath in mono.
- **Edge**: right angles only, label beside the line, never on it.
- **Corner caption**: bottom left, mono capitals, says what the figure is, for example `CONTROL FSM / 10 STATES`.
- **Mark**: the letters L and S as chrome strokes over a perspective grid of points, with their reflection below the horizon.

## Files

`assets/ls-logo.svg`, `assets/ls-states.svg`, `assets/ls-system.svg`. They are drawn by `assets/make.py`, so a change of colour or label is one edit and one run.
