// Non-attenuated sprites still pass through the camera projection. Cancel its
// vertical scale using the CSS viewport height, not the drawing-buffer height.
export function spritePixelScale(height: number, projectionY: number): number {
  return 2 / (Math.max(1, height) * projectionY);
}

export const CLOUD_PIXELS = {
  labelHeight: 24, labelFont: 14, labelOffsetX: 12, labelOffsetY: 8,
  marker: 14, selectedMarker: 18, line: 2, point: 2.3,
  dash: 8, gap: 5,
} as const;
