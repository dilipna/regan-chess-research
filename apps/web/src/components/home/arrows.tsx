// The two lettered arrows drawn over the game board (an 800x800 drawing laid on the 8x8 squares).
export type Side = "white" | "black";
type Point = [number, number];

/** Centre of a square, with the board seen from `side`. */
export function squareCentre(square: string, side: Side): Point {
  const file = square.charCodeAt(0) - 97, rank = Number(square[1]) - 1;
  return side === "white" ? [file * 100 + 50, (7 - rank) * 100 + 50] : [(7 - file) * 100 + 50, rank * 100 + 50];
}

const along = ([a, b]: [Point, Point], t: number): Point => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
const apart = (p: Point, q: Point) => Math.hypot(p[0] - q[0], p[1] - q[1]);
const inside = (v: number) => Math.min(766, Math.max(34, v));

/** A short arrow (a knight's move or less) has no room for a letter on it, so the letter sits beside it, toward the middle. */
function letterAt(arrow: [Point, Point], t: number): Point {
  const p = along(arrow, t), length = apart(...arrow);
  if (length >= 230) return p;
  let nx = -(arrow[1][1] - arrow[0][1]) / length, ny = (arrow[1][0] - arrow[0][0]) / length;
  if ((400 - p[0]) * nx + (400 - p[1]) * ny < 0) [nx, ny] = [-nx, -ny];
  return [inside(p[0] + nx * 54), inside(p[1] + ny * 54)];
}

/** Where the two letters go: halfway along each arrow, slid apart along the arrows if they would collide there. */
export function letterSpots(a: [Point, Point], b: [Point, Point]): [Point, Point] {
  for (const [ta, tb] of [[0.5, 0.5], [0.35, 0.65], [0.65, 0.35], [0.2, 0.8], [0.8, 0.2], [0.25, 0.25], [0.75, 0.75]]) {
    const p = letterAt(a, ta), q = letterAt(b, tb);
    if (apart(p, q) >= 66) return [p, q];
  }
  return [letterAt(a, 0.1), letterAt(b, 0.9)];
}

export function Arrows({ moves, side, faded }: {
  moves: { uci: string; color: string; letter: string }[]; side: Side; faded?: number;
}) {
  const lines = moves.map((m) => [squareCentre(m.uci.slice(0, 2), side), squareCentre(m.uci.slice(2, 4), side)] as [Point, Point]);
  const spots = letterSpots(lines[0], lines[1]);
  return (
    <svg viewBox="0 0 800 800" aria-hidden="true" className="pointer-events-none absolute inset-px">
      {moves.map((m, i) => {
        const [from, to] = lines[i];
        const length = apart(from, to), ux = (to[0] - from[0]) / length, uy = (to[1] - from[1]) / length;
        const tip: Point = [to[0] - ux * 8, to[1] - uy * 8];
        const neck: Point = [tip[0] - ux * 40, tip[1] - uy * 40];
        const head = `${tip[0]},${tip[1]} ${neck[0] - uy * 26},${neck[1] + ux * 26} ${neck[0] + uy * 26},${neck[1] - ux * 26}`;
        const shaft = { x1: from[0] + ux * 24, y1: from[1] + uy * 24, x2: neck[0] + ux * 4, y2: neck[1] + uy * 4 };
        return (
          <g key={m.letter} opacity={faded === i ? 0.25 : 0.9}>
            <line {...shaft} stroke={m.color} strokeWidth="15" strokeLinecap="round" />
            <polygon points={head} fill={m.color} strokeLinejoin="round" />
          </g>
        );
      })}
      {moves.map((m, i) => (
        <g key={m.letter} transform={`translate(${spots[i][0]} ${spots[i][1]})`} opacity={faded === i ? 0.35 : 1}>
          <circle r="28" fill={m.color} stroke="#fff" strokeWidth="5" />
          <text y="12" textAnchor="middle" fontSize="34" fontWeight="700" fill="#fff">{m.letter}</text>
        </g>
      ))}
    </svg>
  );
}
