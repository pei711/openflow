import type { BusyPolicy, Origin } from "./protocol.js";

interface QueuedTask<T> {
  id: string;
  origin: Origin;
  run: (signal: AbortSignal) => Promise<T>;
  resolve: (value: T) => void;
  reject: (err: Error) => void;
}

/**
 * TypeScript lane coordinator guaranteeing per-session serial execution,
 * cross-session parallelism, and separate foreground/background concurrency
 * pools matching the Rust scheduler contract.
 */
export class SessionLaneBridge {
  private readonly lanes = new Map<
    string,
    {
      queue: QueuedTask<unknown>[];
      running: boolean;
      controller?: AbortController;
    }
  >();
  private userActive = 0;
  private systemActive = 0;
  private readonly waiters: Array<() => void> = [];

  constructor(
    private readonly userPoolSize = 4,
    private readonly systemPoolSize = 2,
  ) {}

  submit<T>(
    sessionKey: string,
    taskId: string,
    origin: Origin,
    policy: BusyPolicy,
    run: (signal: AbortSignal) => Promise<T>,
  ): Promise<T> {
    let lane = this.lanes.get(sessionKey);
    if (!lane) {
      lane = { queue: [], running: false };
      this.lanes.set(sessionKey, lane);
    }

    return new Promise<T>((resolve, reject) => {
      const task: QueuedTask<unknown> = {
        id: taskId,
        origin,
        run,
        resolve: resolve as (v: unknown) => void,
        reject,
      };

      if (policy === "interrupt" && lane!.running) {
        lane!.controller?.abort();
        lane!.queue.unshift(task);
      } else {
        lane!.queue.push(task);
      }

      if (!lane!.running) {
        void this.pump(sessionKey);
      }
    });
  }

  cancelLane(sessionKey: string): number {
    const lane = this.lanes.get(sessionKey);
    if (!lane) return 0;
    let count = lane.queue.length;
    for (const item of lane.queue.splice(0)) {
      item.reject(new Error("Turn cancelled"));
    }
    if (lane.running && lane.controller) {
      lane.controller.abort();
      count += 1;
    }
    return count;
  }

  private async acquire(origin: Origin): Promise<() => void> {
    const isUser = origin === "user";
    while (true) {
      if (isUser && this.userActive < this.userPoolSize) {
        this.userActive += 1;
        return () => {
          this.userActive -= 1;
          this.wakeAll();
        };
      }
      if (!isUser && this.systemActive < this.systemPoolSize) {
        this.systemActive += 1;
        return () => {
          this.systemActive -= 1;
          this.wakeAll();
        };
      }
      await new Promise<void>((res) => this.waiters.push(res));
    }
  }

  private wakeAll(): void {
    const list = this.waiters.splice(0);
    for (const fn of list) fn();
  }

  private async pump(sessionKey: string): Promise<void> {
    const lane = this.lanes.get(sessionKey);
    if (!lane) return;
    lane.running = true;

    while (lane.queue.length > 0) {
      const task = lane.queue.shift()!;
      const controller = new AbortController();
      lane.controller = controller;
      const release = await this.acquire(task.origin);
      try {
        const result = await task.run(controller.signal);
        task.resolve(result);
      } catch (err) {
        task.reject(err instanceof Error ? err : new Error(String(err)));
      } finally {
        lane.controller = undefined;
        release();
      }
    }

    lane.running = false;
  }
}
