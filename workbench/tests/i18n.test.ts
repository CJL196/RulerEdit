import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { agentPromptForDisplay, localeKey, serverText, t } from '../src/i18n.ts';

const root = fileURLToPath(new URL('..', import.meta.url));

function* files(directory: string): Generator<string> {
  for (const entry of readdirSync(join(root, directory), { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) yield* files(path);
    else if (entry.isFile()) yield path;
  }
}

test('index and frontend sources have no Han characters outside the dictionary', () => {
  const violations: string[] = [];
  for (const path of ['index.html', ...files('src')]) {
    if (path === join('src', 'i18n.ts')) continue;
    for (const [index, text] of readFileSync(join(root, path), 'utf8').split('\n').entries()) {
      const decoded = text.replace(/\\u(?:\{([\da-f]+)\}|([\da-f]{4}))|&#(?:x([\da-f]+)|(\d+));/gi,
        (_, braced, fixed, hex, decimal) => {
          const code = decimal ? Number(decimal) : parseInt(braced ?? fixed ?? hex, 16);
          return code <= 0x10ffff ? String.fromCodePoint(code) : '';
        });
      if (/\p{Script=Han}/u.test(decoded)) violations.push(`${path}:${index + 1}`);
    }
  }
  assert.deepEqual(violations, []);
});

test('English default and localized backend parameters preserve values', () => {
  assert.equal(t('start'), 'Start');
  assert.equal(agentPromptForDisplay({
    edit_prompt: '\u79fb\u52a8\u6c99\u53d1',
    edit_prompt_en: 'Move the sofa.',
  }), 'Move the sofa.');
  assert.equal(serverText('\u6df1\u5ea6\u5df2\u5c31\u7eea'), 'Depth ready');
  assert.equal(serverText('ValueError: \u8def\u5f84\u5fc5\u987b\u4f4d\u4e8e /work \u4e2d'), 'ValueError: Paths must stay relative to /work');
  assert.equal(serverText('2 \u56fe\u6761\u4ef6\u5df2\u751f\u6210'), 'Model inputs ready: 2 images');
  assert.equal(serverText('raw diagnostic'), 'raw diagnostic');
});

test('worker messages retain model names and sampling progress', () => {
  assert.equal(serverText('\u6b63\u5728\u8f7d\u5165 BF16 \u6269\u6563\u6a21\u578b\u4e0e LoRA'),
    'Loading BF16 diffusion model and LoRA');
  assert.equal(serverText('\u91c7\u6837 12/40 \u00b7 RulerEdit'),
    'Sampling 12/40 \u00b7 RulerEdit');
  assert.equal(t('editProgress'), 'View edit progress');
  assert.equal(serverText('\u6784\u5c3a\u667a\u80fd\u4f53 \u00b7 gpt-6-astra'),
    'Ruler-construction agent \u00b7 gpt-6-astra');
  assert.equal(t('moveField'), 'Shifted scene');
  assert.equal(t('resizeSpan'), 'Swept surface');
});

test('stored Chinese selection localizes labels and API errors', async () => {
  const property = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true, value: { getItem: (key: string) => key === localeKey ? 'zh' : null },
  });
  try {
    const { t, serverText, locale } = await import(new URL('../src/i18n.ts?stored=zh', import.meta.url).href);
    assert.equal(locale, 'zh');
    assert.equal(t('runPython'), '\u8fd0\u884c Python');
    assert.equal((await import(new URL('../src/i18n.ts?stored=zh', import.meta.url).href))
      .agentPromptForDisplay({ edit_prompt: '\u79fb\u52a8\u6c99\u53d1', edit_prompt_en: 'Move the sofa.' }),
      'Move the sofa.');
    assert.equal(serverText('Depth not ready'), '\u6df1\u5ea6\u5c1a\u672a\u5c31\u7eea');
    assert.equal(serverText('Loading BF16 diffusion model and LoRA'),
      '\u6b63\u5728\u8f7d\u5165 BF16 \u6269\u6563\u6a21\u578b\u4e0e LoRA');
    assert.equal(serverText('Sampling 12/40 \u00b7 RulerEdit'),
      '\u91c7\u6837 12/40 \u00b7 RulerEdit');
  } finally {
    if (property) Object.defineProperty(globalThis, 'localStorage', property);
    else Reflect.deleteProperty(globalThis, 'localStorage');
  }
});
