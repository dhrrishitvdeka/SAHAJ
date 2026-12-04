import { test, expect } from "@playwright/test";

import { execFileSync } from "node:child_process";
import { resolve } from "node:path";

// The original static-camera obstacle fixture has no braking response.
test.beforeAll(() => {
  execFileSync(resolve("../.venv/Scripts/python.exe"), ["-c", `
import sys
sys.path.insert(0, "tests")
from brake_fixtures import road_frame
import cv2, numpy as np
sky = np.random.default_rng(7).integers(60, 200, (145, 640, 3), dtype=np.uint8)
out = cv2.VideoWriter("tests/.generated/brake_response.avi", cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
assert out.isOpened()
try:
    for i in range(180):
        frame = road_frame(i / 30)
        frame[:145] = np.roll(sky, -max(0, min(15, i - 75)), axis=0)
        out.write(frame)
finally:
    out.release()
`], { cwd: resolve("..") });
});

test("brake evidence updates an open Zen map and survives a verified MP4 replay", async ({
  page,
  context,
  request,
}) => {
  await request.post("/api/tier3/reset_demo");
  await context.route("**/*.basemaps.cartocdn.com/**", (route) =>
    route.abort(),
  );
  const city = await context.newPage();
  await city.goto("/", { waitUntil: "domcontentloaded" });
  await city.getByRole("button", { name: /Zen map/ }).click();
  await expect(city.getByText("0 active markers")).toBeVisible();
  await page.goto("/", { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: /Causal fairness/ }).click();
  await page.getByLabel("Video clip").selectOption("brake_response.avi");
  await expect(
    page.getByRole("button", { name: "Trigger harsh brake" }),
  ).toBeEnabled();
  await request.post("/api/engine2/playback", {
    data: { playing: false, seek_sec: 3 },
  });
  await expect(page.getByRole("button", { name: /play/i })).toBeEnabled();
  await page.getByRole("button", { name: "Trigger harsh brake" }).click();
  await expect(page.getByText("Rewarded · Defensive evasion")).toBeVisible({
    timeout: 60000,
  });
  await expect(page.getByText(/OFFLINE_FALLBACK/)).toBeVisible();
  await expect
    .poll(() =>
      page
        .getByAltText("Three dashcam frames submitted for review")
        .evaluate((el) => (el as HTMLImageElement).naturalWidth),
    )
    .toBe(1536);
  await page.getByRole("button", { name: /Verify SHA-256/ }).click();
  await expect(page.getByText("Verified · SHA-256 matches")).toBeVisible();
  await expect
    .poll(() => page.locator("video").evaluate((v) => v.duration))
    .toBeCloseTo(3, 1);
  const raw = await page.locator("pre").innerText();
  await expect(
    page.getByText(new TextEncoder().encode(raw).length + " / 500 B"),
  ).toBeVisible();
  const routes = await (await request.get("/api/tier3/routes")).json();
  const marker = routes.markers.find(
    (m: { kind: string }) => m.kind === "friction",
  );
  const wire = await request.get("/api/tier3/friction/" + marker.id.slice(1));
  expect(await wire.text()).toBe(raw);
  expect(Number(wire.headers()["content-length"])).toBe(
    new TextEncoder().encode(raw).length,
  );
  await expect(city.getByText("1 active markers")).toBeVisible();
  await expect(city.getByText("+Defensive Skill")).toBeVisible();
  await expect(city.getByText(/Avoids F/)).toBeVisible();
  await expect(city.getByText(/Offline map/)).toBeVisible();
  await page.getByRole("button", { name: "Trigger harsh brake" }).click();
  await expect(page.getByText("This episode was already reviewed. No additional token or score change.", { exact: true })).toBeVisible({ timeout: 60000 });
  await expect(city.getByText("+Defensive Skill")).toHaveCount(1);
  const replay = await (await request.get("/api/tier3/routes")).json();
  expect(replay.markers.filter((m: { kind: string }) => m.kind === "friction")).toHaveLength(1);
  await page.getByLabel("Video clip").selectOption("clip3_avoidable_risk.mp4");
  await expect(
    page.getByRole("button", { name: "Trigger harsh brake" }),
  ).toBeEnabled();
  await page.getByRole("button", { name: "Trigger harsh brake" }).click();
  await expect(page.getByText("Review · Insufficient evidence")).toBeVisible({
    timeout: 60000,
  });
  await expect(city.getByText("Evidence review")).toBeVisible();
  await expect(city.getByText("1 active markers")).toBeVisible();
  await city.close();
});
