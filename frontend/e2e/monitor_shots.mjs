// GĐ5: chụp dashboard giám sát trong lúc trang live chạy với camera GIẢ của Chrome (không dùng webcam thật).
//   node e2e/monitor_shots.mjs <url gốc> <file.y4m> <giây> <thư mục ảnh> [phoenix url]
// Chỉ chụp trang /monitor.html và Phoenix (không chụp trang live: trang đó hiện video tham chiếu QIPEDC).
import { chromium } from "playwright-core";

const [base, y4m, secondsArg, outDir, phoenix] = process.argv.slice(2);
const seconds = Number(secondsArg || 60);

const browser = await chromium.launch({
  channel: "chrome",
  headless: true,
  args: [
    "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-video-capture=${y4m}`,
    "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
  ],
});
const errors = [];
const context = await browser.newContext({ permissions: ["camera"], viewport: { width: 1360, height: 900 } });
const live = await context.newPage();
live.on("pageerror", (e) => errors.push(String(e)));
await live.goto(`${base}/?autostart=1`);
await live.waitForFunction(() => window.__visign && window.__visign.status === "live", null, { timeout: 60000 });

// dashboard ở cửa sổ (context) riêng: tab live phải là tab đang hiện trong cửa sổ của nó, nếu không Chrome headless
// ngừng đưa frame camera vào trang (đo được: còn ~1-2 FPS khi hai trang chung một cửa sổ)
const monContext = await browser.newContext({ viewport: { width: 1360, height: 900 } });
const mon = await monContext.newPage();
mon.on("pageerror", (e) => errors.push(String(e)));
await mon.goto(`${base}/monitor.html`);
await mon.waitForTimeout(seconds * 1000);
// cửa sổ 5 phút để thấy cả các câu đầu phiên
await mon.getByRole("button", { name: "5 phút", exact: true }).click({ timeout: 10000 });
await mon.waitForTimeout(1500);
await mon.screenshot({ path: `${outDir}/dashboard_fake_camera.png`, fullPage: true });
const snap = await mon.evaluate(() => window.__visignMonitor);

if (phoenix) {
  const ph = await monContext.newPage();
  await ph.setViewportSize({ width: 1500, height: 900 });
  await ph.goto(phoenix);
  await ph.waitForTimeout(3000);
  const link = ph.getByRole("link", { name: /visign-live/ }).first();
  if (await link.count()) {
    await link.click();
    await ph.waitForTimeout(4000);
  }
  await ph.screenshot({ path: `${outDir}/phoenix_traces.png` });
  // mở một trace có gọi LLM: lọc span theo tên llm.attempt rồi mở span đầu tiên (thấy sentence -> compose -> llm.attempt)
  const box = ph.locator(".cm-content").first();
  if (await box.count()) {
    await box.click();
    await ph.keyboard.press("Control+A");
    await ph.keyboard.type("name == 'llm.attempt'");
    await ph.keyboard.press("Enter");
    await ph.waitForTimeout(3000);
    const att = ph.getByText("llm.attempt", { exact: true }).first();
    if (await att.count()) {
      await att.click();
      await ph.waitForTimeout(3000);
      await ph.mouse.move(1490, 890); // rời chuột: không để tooltip che nội dung
      await ph.waitForTimeout(500);
      await ph.screenshot({ path: `${outDir}/phoenix_sentence_trace.png` });
    }
  }
}
await browser.close();
console.log("__RESULT__" + JSON.stringify({ errors, snap }));
