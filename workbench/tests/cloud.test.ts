import assert from 'node:assert/strict';
import test from 'node:test';
import { PerspectiveCamera, Vector4 } from 'three';
import { CLOUD_PIXELS, spritePixelScale } from '../src/cloud-metrics.ts';

test('cloud sprites project to CSS pixels across source resolutions, depths, zoom and viewports', () => {
  for (const sourceHeight of [512, 1024]) {
    const focal = sourceHeight * 1.4;
    for (const height of [320, 780]) for (const aspect of [.65, 1.8]) {
      const fit = Math.max(1, 1.5 / aspect) * 1.08;
      const camera = new PerspectiveCamera(2 * Math.atan(sourceHeight / (2 * focal) * fit) * 180 / Math.PI, aspect);
      for (const zoom of [.5, 1, 3]) for (const depth of [.001, 1, 10000]) {
        camera.zoom = zoom;
        camera.updateProjectionMatrix();
        const scale = spritePixelScale(height, camera.projectionMatrix.elements[5]);
        // Match the non-attenuated sprite vertex shader, then project both edges.
        const bottom = new Vector4(0, -CLOUD_PIXELS.labelHeight * scale * depth / 2, -depth, 1)
          .applyMatrix4(camera.projectionMatrix);
        const top = new Vector4(0, CLOUD_PIXELS.labelHeight * scale * depth / 2, -depth, 1)
          .applyMatrix4(camera.projectionMatrix);
        assert.ok(Math.abs((top.y / top.w - bottom.y / bottom.w) * height / 2 - CLOUD_PIXELS.labelHeight) < 1e-9);
      }
    }
  }
});
