#!/usr/bin/env node
/**
 * Smoke tests for the skia-rs Node.js bindings.
 *
 * Requires the native module to be built first (`pnpm build` or
 * `pnpm build:debug`), which generates `index.js` next to this file.
 * Set SKIA_RS_NODE_BINDING to load a specific `.node` binary instead.
 */

'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

const bindingPath = process.env.SKIA_RS_NODE_BINDING
    ? path.resolve(process.env.SKIA_RS_NODE_BINDING)
    : path.join(__dirname, 'index.js');

let skia;
try {
    skia = require(bindingPath);
} catch (e) {
    console.error(`Could not load the native binding from ${bindingPath}.`);
    console.error('Build it first with: pnpm build');
    console.error(e.message);
    process.exit(1);
}

const tests = [];
function test(name, fn) {
    tests.push({ name, fn });
}

/** Read the RGBA bytes of pixel (x, y) from a surface. */
function pixelAt(surface, x, y) {
    const pixels = surface.getPixels();
    const offset = y * surface.getRowBytes() + x * 4;
    return Array.from(pixels.subarray(offset, offset + 4));
}

test('surface reports its dimensions and buffer size', () => {
    const surface = new skia.Surface(8, 4);
    assert.equal(surface.width, 8);
    assert.equal(surface.height, 4);
    assert.equal(surface.getRowBytes(), 32);
    assert.equal(surface.getPixels().length, 8 * 4 * 4);
});

test('clear writes RGBA bytes', () => {
    const surface = new skia.Surface(2, 2);
    surface.clear(skia.argb(255, 10, 20, 30));
    assert.deepEqual(pixelAt(surface, 1, 1), [10, 20, 30, 255]);
});

test('drawRect fills only the rectangle', () => {
    const surface = new skia.Surface(8, 8);
    surface.clear(skia.WHITE);
    const paint = new skia.Paint();
    paint.setColor(skia.RED);
    surface.drawRect(2, 2, 6, 6, paint);
    assert.deepEqual(pixelAt(surface, 4, 4), [255, 0, 0, 255]);
    assert.deepEqual(pixelAt(surface, 0, 0), [255, 255, 255, 255]);
});

test('getPixels returns straight (unpremultiplied) alpha', () => {
    const surface = new skia.Surface(1, 1);
    surface.clear(skia.argb(128, 255, 0, 0));
    assert.deepEqual(pixelAt(surface, 0, 0), [255, 0, 0, 128]);
});

test('invalid surface dimensions throw instead of aborting', () => {
    assert.throws(() => new skia.Surface(0, 10), /Invalid surface dimensions/);
    assert.throws(() => new skia.Surface(-1, 10), /Invalid surface dimensions/);
    assert.throws(() => new skia.Surface(100000, 100000), /Invalid surface dimensions/);
    assert.throws(
        () => new skia.Surface(2147483647, 2147483647),
        /Invalid surface dimensions/,
    );
});

test('paint accessors round-trip', () => {
    const paint = new skia.Paint();
    paint.setColor(0xff112233);
    assert.equal(paint.getColor(), 0xff112233);
    paint.setStrokeWidth(3);
    assert.equal(paint.getStrokeWidth(), 3);
    paint.setAntiAlias(true);
    assert.equal(paint.getAntiAlias(), true);
    paint.setAlpha(128);
    assert.equal(paint.getAlpha(), 128);
});

test('setStyle accepts 0..2 and rejects anything else', () => {
    const paint = new skia.Paint();
    for (const style of [0, 1, 2]) {
        paint.setStyle(style);
        assert.equal(paint.getStyle(), style);
    }
    paint.setStyle(1);
    assert.throws(() => paint.setStyle(3), /Invalid style 3/);
    assert.equal(paint.getStyle(), 1, 'a rejected style must not change the paint');
});

test('path builder chains and produces geometry', () => {
    const builder = new skia.PathBuilder();
    builder.moveTo(0, 0).lineTo(10, 0).lineTo(10, 10).lineTo(0, 10).close();
    const path = builder.build();
    assert.equal(path.isEmpty(), false);
    const bounds = path.getBounds();
    assert.deepEqual(
        [bounds.left, bounds.top, bounds.right, bounds.bottom],
        [0, 0, 10, 10],
    );
    assert.equal(path.contains(5, 5), true);
    assert.equal(path.contains(20, 20), false);
    assert.equal(new skia.Path().isEmpty(), true);
});

test('drawPath rasterizes a built path', () => {
    const surface = new skia.Surface(8, 8);
    surface.clear(skia.WHITE);
    const builder = new skia.PathBuilder();
    builder.addRect(2, 2, 6, 6);
    const paint = new skia.Paint();
    paint.setColor(skia.BLUE);
    surface.drawPath(builder.build(), paint);
    assert.deepEqual(pixelAt(surface, 4, 4), [0, 0, 255, 255]);
    assert.deepEqual(pixelAt(surface, 0, 7), [255, 255, 255, 255]);
});

test('geometry helpers', () => {
    const rect = skia.Rect.fromXywh(10, 20, 30, 40);
    assert.deepEqual([rect.left, rect.top, rect.right, rect.bottom], [10, 20, 40, 60]);
    assert.equal(rect.width, 30);
    assert.equal(rect.height, 40);
    assert.equal(rect.contains(10, 20), true);
    assert.equal(rect.contains(40, 60), false);

    const p = new skia.Point(3, 4);
    assert.equal(p.length(), 5);

    const mapped = skia.Matrix.translate(5, 7).mapPoint(1, 1);
    assert.deepEqual([mapped.x, mapped.y], [6, 8]);
    assert.equal(skia.Matrix.scale(0, 0).invert(), null);
});

test('color helpers', () => {
    assert.equal(skia.argb(255, 255, 0, 0), skia.RED);
    assert.equal(skia.rgb(0, 0, 255), skia.BLUE);
    assert.equal(skia.TRANSPARENT, 0);
});

// A native object of the wrong class must be rejected with an error
// before the binding reads it: napi_unwrap alone does not check the class,
// and reading one class's fields from another's allocation crashed Node
// (`surface.drawRect(0, 0, 4, 4, new Point(1, 2))` was a segfault).
const WRONG_CLASS = /^Error: Expected a \w+ object$/;

test('class arguments of the wrong type are rejected', () => {
    const surface = new skia.Surface(4, 4);
    const paint = new skia.Paint();
    const point = new skia.Point(1, 2);
    const path = new skia.PathBuilder().addRect(0, 0, 2, 2).build();
    assert.throws(() => surface.drawRect(0, 0, 4, 4, point), WRONG_CLASS);
    assert.throws(() => surface.drawCircle(1, 1, 1, path), WRONG_CLASS);
    assert.throws(() => surface.drawPath(paint, paint), WRONG_CLASS);
    assert.throws(() => surface.drawPath(path, {}), WRONG_CLASS);
    assert.throws(() => point.add(new skia.Matrix()), WRONG_CLASS);
    assert.throws(() => point.sub(surface), WRONG_CLASS);
    assert.throws(() => new skia.Matrix().concat(point), WRONG_CLASS);
    // A prototype swap defeats `instanceof`, not the class check.
    const fake = Object.setPrototypeOf(new skia.Point(0, 0), skia.Paint.prototype);
    assert.throws(() => surface.drawRect(0, 0, 4, 4, fake), WRONG_CLASS);
    // The right classes still work.
    surface.drawRect(0, 0, 4, 4, paint);
    surface.drawPath(path, paint);
    assert.equal(point.add(new skia.Point(1, 1)).x, 2);
});

// V8 itself rejects a method called on an object of another class
// ("Illegal invocation"), but not a getter or setter: before the class
// check, `width` read on a Point returned bytes of the Point's allocation.
const WRONG_THIS = /^(Error: Expected a \w+ object|TypeError: Illegal invocation)$/;

test('methods and accessors called on an object of the wrong class are rejected', () => {
    const point = new skia.Point(1e9, 1e9);
    const paint = new skia.Paint();
    const accessor = (cls, name) => Object.getOwnPropertyDescriptor(cls.prototype, name);
    assert.throws(() => accessor(skia.Surface, 'width').get.call(point), WRONG_CLASS);
    assert.throws(() => accessor(skia.Surface, 'height').get.call(paint), WRONG_CLASS);
    assert.throws(() => accessor(skia.Rect, 'width').get.call(paint), WRONG_CLASS);
    assert.throws(() => accessor(skia.Rect, 'bottom').get.call(point), WRONG_CLASS);
    assert.throws(() => accessor(skia.Point, 'x').get.call(new skia.Path()), WRONG_CLASS);
    assert.throws(() => accessor(skia.Point, 'y').set.call(paint, 1), WRONG_CLASS);
    const fakeRect = Object.setPrototypeOf(new skia.Point(0, 0), skia.Rect.prototype);
    assert.throws(() => fakeRect.width, WRONG_CLASS);
    const fakePoint = Object.setPrototypeOf(new skia.Paint(), skia.Point.prototype);
    assert.throws(() => { fakePoint.x = 5; }, WRONG_CLASS);

    assert.throws(
        () => skia.Surface.prototype.drawRect.call(point, 0, 0, 4, 4, paint),
        WRONG_THIS,
    );
    assert.throws(() => skia.Matrix.prototype.getValues.call(point), WRONG_THIS);
    assert.throws(() => skia.PathBuilder.prototype.lineTo.call(paint, 1, 1), WRONG_THIS);
    const fakeSurface = Object.setPrototypeOf(new skia.Point(0, 0), skia.Surface.prototype);
    assert.throws(() => fakeSurface.getPixels(), WRONG_THIS);
});

let failed = 0;
for (const { name, fn } of tests) {
    try {
        fn();
        console.log(`ok - ${name}`);
    } catch (e) {
        failed += 1;
        console.error(`not ok - ${name}`);
        console.error(e);
    }
}

console.log(`\n${tests.length - failed}/${tests.length} tests passed`);
process.exit(failed === 0 ? 0 : 1);
