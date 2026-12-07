// Kiểm thử đầu-cuối giao diện live với camera GIẢ của Chrome (phát lại file .y4m), không dùng webcam thật.
//   node e2e/live_e2e.mjs <url> <file.y4m> <giây> [--headed]
// In ra JSON: chuỗi số liệu mỗi giây (window.__visign) và các câu nhận được.
import { chromium } from "playwright-core";

const [url, y4m, secondsArg] = process.argv.slice(2);
const seconds = Number(secondsArg || 40);
const headed = process.argv.includes("--headed");

const browser = await chromium.launch({
  channel: "chrome",
  headless: !headed,
  args: [
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    `--use-file-for-fake-video-capture=${y4m}`,
  ],
});
const context = await browser.newContext({ permissions: ["camera"] });
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
await page.goto(url);
await page.waitForFunction(() => window.__visign && window.__visign.status === "live", null, { timeout: 60000 });
const series = [];
for (let i = 0; i < seconds; i++) {
  await page.waitForTimeout(1000);
  series.push(await page.evaluate(() => {
    const v = window.__visign;
    return { t: performance.now(), server: v.serverStats, client: v.clientStats, pending: v.pending.length };
  }));
}
const sentences = await page.evaluate(() => window.__visign.sentences.map((s) => ({
  sentence_vi: s.sentence_vi, glosses: s.glosses, source: s.source, trace: s.trace,
})));
await browser.close();
console.log("__RESULT__" + JSON.stringify({ series, sentences, errors }));
