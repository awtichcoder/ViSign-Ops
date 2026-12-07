// Mở trang kiểm thử so khớp bằng Chrome đã cài trên máy (playwright-core, không tải trình duyệt).
//   node parity/run_web.mjs <url> [--headed] [--channel chrome|msedge]
// Thường được gọi bởi: python -m tools.mediapipe_parity
import { chromium } from "playwright-core";

const args = process.argv.slice(2);
const url = args.find((a) => !a.startsWith("--"));
if (!url) {
  console.error("thiếu url");
  process.exit(2);
}
const headed = args.includes("--headed");
const channel = args.includes("--channel") ? args[args.indexOf("--channel") + 1] : "chrome";

const browser = await chromium.launch({
  channel,
  headless: !headed,
  // bật WebGL bằng GPU thật nếu có (headless mặc định có thể dùng SwiftShader)
  args: ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11"],
});
const page = await browser.newPage();
page.on("console", (m) => console.log(`[trang] ${m.text()}`));
page.on("pageerror", (e) => console.error(`[trang lỗi] ${e}`));
await page.goto(url);
const status = await page.waitForFunction(() => window.__parityDone, null, { timeout: 0, polling: 1000 });
const result = await status.jsonValue();
await browser.close();
console.log(`kết thúc: ${result}`);
process.exit(result === "ok" ? 0 : 1);
