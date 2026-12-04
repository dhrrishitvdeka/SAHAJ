import { expect, test } from "@playwright/test";

test("directional ping and spoken cue reach the requested stereo channel", async ({
  page,
}) => {
  await page.goto("/audio/watch-left.wav", { waitUntil: "domcontentloaded" });
  const energies = await page.evaluate(async () => {
    // Render the production audio graph to PCM so the assertion needs no speakers.
    let context: OfflineAudioContext;
    class Recorder extends OfflineAudioContext {
      constructor() {
        super(2, 96000, 48000);
        context = this;
      }
      get state(): AudioContextState {
        return "running";
      }
      resume() {
        return Promise.resolve();
      }
    }
    Object.defineProperty(window, "AudioContext", {
      value: Recorder,
      configurable: true,
    });
    const modulePath = "/src/audio/stereoAlert.ts";
    const { StereoAlert } = await import(modulePath);
    const samples: number[][] = [];
    for (const direction of [-1, 1]) {
      const alert = new StereoAlert();
      await alert.enable();
      if (
        !alert.play({
          event_id: 1,
          track_id: 1,
          pan: direction,
          message: direction < 0 ? "Watch Left" : "Watch Right",
          urgent: false,
        })
      )
        throw Error("Silent command");
      const data = await context!.startRendering();
      samples.push(
        [0, 1].flatMap((channel) => {
          const signal = data.getChannelData(channel);
          return [signal.subarray(0, 8000), signal.subarray(11000)].map(
            (part) => part.reduce((sum, v) => sum + v * v, 0),
          );
        }),
      );
    }
    const priority = new StereoAlert();
    await priority.enable();
    const cmd = {track_id:1,event_id:3,urgent:true,pan:0,message:"Watch Ahead"};
    if (!priority.play({...cmd,ttc_sec:.8}) || !priority.play({...cmd,ttc_sec:.4}) ||
        priority.play({...cmd,ttc_sec:.8})) throw Error("Incorrect urgent TTC arbitration");
    return samples;
  });
  for (const [i, values] of energies.entries()) {
    const active = i * 2,
      quiet = (1 - i) * 2;
    for (const segment of [0, 1]) {
      expect(values[active + segment]).toBeGreaterThan(1);
      expect(values[quiet + segment]).toBeLessThan(
        values[active + segment] * 0.001,
      );
    }
  }
});
