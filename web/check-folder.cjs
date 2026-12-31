// Optional browser regression test. Requires playwright-core, Chrome and
// web/pkg/folder.html. Pass a running desktop URL to exercise the native engine.
const assert = require('node:assert/strict');
const {readFile} = require('node:fs/promises');
const {join} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright-core');

async function check(page) {
  const errors = [];
  page.on('pageerror', error => { errors.push(error.message); console.error(error); });
  await page.goto(process.argv[2] || pathToFileURL(join(__dirname,'pkg/folder.html')).href);
  assert(await page.evaluate(() => {
    const digits = new TextEncoder().encode('123456789');
    if (crc32(digits)!==0xcbf43926) return false;
    const buffer = Uint8Array.from({length:4099},(_,i) => (i*73+i*i) & 255);
    for (let start=0;start<8;start++) {
      const bytes = buffer.subarray(start);
      let expected = -1;
      for (const byte of bytes) {
        expected ^= byte;
        for (let i=0;i<8;i++) expected = (expected>>>1) ^ (expected&1 ? 0xedb88320 : 0);
      }
      for (let cut=0;cut<17;cut++) {
        const first = crc32(bytes.subarray(0,cut));
        if (crc32(bytes.subarray(cut),first)!==(~expected>>>0)) return false;
      }
    }
    return true;
  }), 'streamed ZIP checksum');
  await page.check('#convert');
  const paths = await page.evaluate(() => {
    // Fail specific jobs at the worker boundary, keeping the encoder real
    // for every successful attempt, including the recovered images.
    const post = Worker.prototype.postMessage;
    window.calls = [];
    window.fail = true;
    Worker.prototype.postMessage = function(message) {
      const name = message.file.name;
      window.calls.push(name);
      if (window.fail && /^00[0-7]\./.test(name)) {
        queueMicrotask(() => this.onmessage({data:{error:'out of memory'}}));
        return;
      }
      return post.call(this,message);
    };
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 16;
    const ctx = canvas.getContext('2d');
    const items = [];
    for (let i=0;i<120;i++) {
      ctx.fillStyle = 'rgb('+i+',80,40)';
      ctx.fillRect(0,0,16,16);
      const bytes = Uint8Array.from(atob(canvas.toDataURL().split(',')[1]), c => c.charCodeAt(0));
      const path = '相册/'+(i%2 ? '风景' : '旅行')+'/'+String(i).padStart(3,'0')+'.png';
      items.push({path,blob:new Blob([bytes]),crc:crc32(bytes)});
    }
    const files = new DataTransfer();
    files.items.add(new File([zip(items)],'相册.zip',{type:'application/zip'}));
    const input = document.querySelector('#images');
    input.files = files.files;
    input.dispatchEvent(new Event('change'));
    return items.map(item => item.path.replace('.png','.webp'));
  });

  async function idle(failed) {
    await page.waitForFunction(() => !document.querySelector('#result').hidden &&
      document.querySelector('#cancel').hidden, null, {timeout:120000});
    console.log(await page.innerText('#status'),await page.innerText('#stats'));
    assert.equal(await page.locator('#failedList li').count(),failed);
    assert.equal(await page.locator('#list button').count(),paths.length-failed);
  }
  // The app writes stored ZIP entries with UTF-8 names and no data descriptor.
  async function download(expected) {
    const event = page.waitForEvent('download');
    await page.click('#download');
    const data = await readFile(await (await event).path());
    const files = new Map();
    assert.equal(data.readUInt16LE(data.length-12),expected);
    for (let pos=0;data.readUInt32LE(pos)===0x04034b50;) {
      const start = pos+30+data.readUInt16LE(pos+26);
      const name = data.toString('utf8',pos+30,start);
      pos = start+data.readUInt32LE(pos+18);
      assert.equal(data.toString('ascii',start+8,start+12),'WEBP');
      files.set(name,data.subarray(start,pos));
    }
    assert.equal(files.size,expected);
    return files;
  }

  await idle(8);
  const initial = await download(112);
  await page.getByRole('button',{name:'重试 相册/旅行/000.png'}).click();
  await idle(8);
  assert.match(await page.innerText('#failedList'),/重试 1 次后仍失败/);
  assert.equal(await page.isVisible('#updated'),false);
  await page.evaluate(() => { window.fail = false; });
  await page.fill('#failedFilter','风景');
  assert.equal(await page.locator('#failedList li:visible').count(),4);
  await page.click('#retryFailed');
  await idle(4);
  assert(await page.isVisible('#updated'));
  assert(await page.isDisabled('#retryFailed'));
  await page.fill('#failedFilter','');
  await page.getByRole('button',{name:'重试 相册/旅行/000.png'}).click();
  await idle(3);
  await page.click('#retryFailed');
  await idle(0);
  const final = await download(120);
  assert.deepEqual([...final.keys()].sort(),paths.sort());
  for (const [path,bytes] of initial) assert.deepEqual(final.get(path),bytes);
  assert.equal(await page.isVisible('#updated'),false);
  const calls = await page.evaluate(() => window.calls);
  assert.equal(calls.length,129);
  assert(calls.slice(120).every(name => /^00[0-7]\./.test(name)));
  assert.deepEqual(errors,[]);
  console.log('120 paths, 8 failures, single and filtered retries, unchanged successful files and updated ZIP verified.');
}

(async () => {
  const browser = await chromium.launch({channel:'chrome'});
  try { await check(await browser.newPage()); }
  finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
