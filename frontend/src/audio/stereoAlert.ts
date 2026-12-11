import type { AudioCommand, WatchMessage } from "../types/sahaj";

const voiceFiles: Record<WatchMessage, string> = {
  "Watch Left": "watch-left.wav",
  "Watch Right": "watch-right.wav",
  "Watch Ahead": "watch-ahead.wav",
};

export class StereoAlert {
  private context: AudioContext | undefined;
  private voice = new Map<WatchMessage, AudioBuffer>();
  private nextAvailable = 0;
  private cancelCurrent?: () => void;
  private urgentPlaying = false;

  private urgentTtc = Infinity;
  get status() {
    if (this.context?.state !== "running" || !this.voice.size) return "locked";
    return this.context.currentTime < this.nextAvailable ? "busy" : "ready";
  }

  async enable() {
    this.context ??= new AudioContext();
    const context = this.context;
    await context.resume();
    if (this.voice.size === Object.keys(voiceFiles).length) return;

    const clips = await Promise.all(
      Object.entries(voiceFiles).map(async ([message, filename]) => {
        const response = await fetch(
          `${import.meta.env.BASE_URL}audio/${filename}`,
        );
        if (!response.ok)
          throw new Error("Could not load directional voice cues.");
        const buffer = await context.decodeAudioData(
          await response.arrayBuffer(),
        );
        return [message as WatchMessage, buffer] as const;
      }),
    );
    this.voice = new Map(clips);
  }

  play(command: AudioCommand) {
    const context = this.context;
    const buffer = this.voice.get(command.message);
    if (context?.state !== "running" || !buffer) return false;

    const now = context.currentTime;
    const ttc = Number.isFinite(command.ttc_sec) && command.ttc_sec! > 0 ? command.ttc_sec! : Infinity;
    if (now < this.nextAvailable) {
      if (!command.urgent || (this.urgentPlaying && ttc >= this.urgentTtc)) return false;
      this.cancelCurrent?.();
    }

    const pan = context.createStereoPanner();
    pan.pan.value = Math.max(-1, Math.min(1, command.pan));
    pan.connect(context.destination);
    const frequencies = command.urgent ? [740, 1110] : [520, 780];
    const tones = frequencies.map((frequency, index) => {
      const time = now + index * 0.085;
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      oscillator.frequency.value = frequency;
      gain.gain.setValueAtTime(0.0001, time);
      gain.gain.exponentialRampToValueAtTime(
        command.urgent ? 0.14 : 0.1,
        time + 0.015,
      );
      gain.gain.exponentialRampToValueAtTime(0.0001, time + 0.095);
      oscillator.connect(gain).connect(pan);
      oscillator.start(time);
      oscillator.stop(time + 0.1);
      return oscillator;
    });

    // Voice uses the same directional class and plays fully on the indicated side.
    const voicePan = context.createStereoPanner();
    voicePan.pan.value =
      command.message === "Watch Left"
        ? -1
        : command.message === "Watch Right"
          ? 1
          : 0;
    voicePan.connect(context.destination);
    const voice = context.createBufferSource();
    const voiceGain = context.createGain();
    voiceGain.gain.value = 0.6;
    voice.buffer = buffer;
    voice.connect(voiceGain).connect(voicePan);
    const cleanup = () => {
      pan.disconnect();
      voicePan.disconnect();
      if (this.cancelCurrent === cancel) {
        this.cancelCurrent = undefined;
        this.urgentPlaying = false;
      }
    };
    const cancel = () => {
      tones.forEach((tone) => {
        try {
          tone.stop();
        } catch {}
      });
      try {
        voice.stop();
      } catch {}
      cleanup();
    };
    voice.onended = cleanup;
    voice.start(now + 0.2);
    this.nextAvailable = now + 0.2 + buffer.duration;
    this.urgentTtc = ttc;
    this.urgentPlaying = command.urgent;
    this.cancelCurrent = cancel;
    return true;
  }

  async close() {
    const context = this.context;
    this.context = undefined;
    this.voice.clear();
    this.nextAvailable = 0;
    this.urgentPlaying = false;
    this.cancelCurrent = undefined;
    await context?.close();
  }
}
